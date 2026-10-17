"""
Staged training for the heterogeneous mixture of experts.

Nothing in data/ changes, and neither train.py nor models/lifemoe.py is
touched, so the two-expert results stay reproducible alongside this.

The four stages exist to stop the mixture collapsing. Trained from
scratch all at once, a gate will settle on whichever expert happens to be
useful first and starve the rest before they have learned anything. So
each expert is fitted where it is meant to operate, the gate is then
trained with the experts held still, and only at the end is everything
allowed to move together, slowly.

    1  zero and warm, together with the item table and the biases.
       The few-shot expert takes no part.

    2  the few-shot expert alone, meta-trained on short histories only,
       with everything from stage one frozen.

    3  the gate alone, with all three experts frozen.

    4  everything, at a low learning rate.

Run it as one command. Stage lengths are set by flags and any of them can
be set to zero to skip it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.movielens import load_ratings
from data.splits import build_histories, split_users, truncate, K_VALUES
from data.features import (
    encode_items, build_user_attributes, lifecycle_state, StateScaler
)
from data.dataset import (
    LifecycleDataset, collate, build_item_index, build_user_row
)
from models.hetero import HeteroMoE, loss_function


RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

NAMES = {"zero": "E_zero", "few": "E_few", "warm": "E_warm"}
RELEVANT = 4.0

ITEM_COLUMNS = ("item", "item_id", "movie_id", "movieId", "itemId", "movie")
RATING_COLUMNS = ("rating", "ratings", "score", "value")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experts", default="zero,few,warm",
                   help="comma separated subset of zero, few, warm")
    p.add_argument("--meta", default="reptile", choices=["reptile", "fomaml"],
                   help="how the few-shot expert's outer update is formed")
    p.add_argument("--inner-steps", type=int, default=5)
    p.add_argument("--inner-lr", type=float, default=0.5)
    p.add_argument("--decay", type=float, default=0.5,
                   help="starting value of the recency decay in E_few's "
                        "inner loop; learned thereafter. Zero makes the "
                        "expert time blind, which is what would make it "
                        "substitutable with E_warm")
    p.add_argument("--reptile-weight", type=float, default=1.0,
                   help="strength of the pull from the initialisation "
                        "towards the adapted vector")
    p.add_argument("--few-max-k", type=int, default=8,
                   help="stage two meta-trains on truncations up to this "
                        "length, which is the range the expert is for")

    p.add_argument("--gcn-layers", type=int, default=3)
    p.add_argument("--latent-dim", type=int, default=64)

    p.add_argument("--band-strength", type=float, default=2.0,
                   help="softmax logit bonus given to the expert that "
                        "owns each lifecycle stage: E_zero at k=0, "
                        "E_few from 1 to --band-few-max, E_warm above "
                        "that. The gate stays a softmax and can "
                        "overrule the prior; 0 removes it entirely and "
                        "is the comparison row")
    p.add_argument("--band-few-max", type=int, default=8,
                   help="last truncation length that belongs to the "
                        "few-shot expert under banded routing")
    p.add_argument("--few-window", type=int, default=8,
                   help="the few-shot expert reads only this many of "
                        "the most recent ratings, which is what makes "
                        "it few-shot by construction. 0 removes the "
                        "limit")
    p.add_argument("--few-prior", choices=("global", "attributes"),
                   default="global",
                   help="what the few-shot expert starts from. global is "
                        "one learned vector, so the expert reads ratings "
                        "only. attributes maps the registration record to "
                        "a starting point, which makes the expert a "
                        "superset of E_zero and lets it absorb E_zero's "
                        "share of the gate")
    p.add_argument("--few-ridge", type=float, default=0.0,
                   help="pre-softplus pull back towards the "
                        "initialisation during adaptation, divided by the "
                        "effective support count. Lower is weaker; -6 is "
                        "effectively off")
    p.add_argument("--stage1-mode", choices=("joint", "split"),
                   default="split",
                   help="joint fits the zero-shot and warm experts "
                        "together across all history lengths; split fits "
                        "each in the regime where it is the only "
                        "explainer, which is what stops the two "
                        "collapsing onto the same direction")
    p.add_argument("--warm-min-k", type=int, default=13,
                   help="split stage one fits the warm expert on "
                        "truncations at or above this length")
    p.add_argument("--stage1", type=int, default=40)
    p.add_argument("--stage2", type=int, default=20)
    p.add_argument("--stage3", type=int, default=15)
    p.add_argument("--stage4", type=int, default=20)

    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--gate-lr", type=float, default=1e-2,
                   help="stage three trains a small network on its own, so "
                        "it needs a larger step than the experts did; at "
                        "the shared rate it barely leaves its initial "
                        "uniform weighting")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--entropy", type=float, default=0.05,
                   help="entropy reward on the gate during stage three")
    p.add_argument("--bias-shrinkage", type=float, default=5.0)

    p.add_argument("--mode", default="pairs", choices=["pairs", "sample"])
    p.add_argument("--negatives", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="hetero")
    return p.parse_args()


# ----------------------------------------------------------------------
# The interaction graph for the warm expert
# ----------------------------------------------------------------------

def find_columns(history):
    item = next((c for c in ITEM_COLUMNS if c in history.columns), None)
    rating = next((c for c in RATING_COLUMNS if c in history.columns), None)
    if item is None or rating is None:
        raise KeyError(
            "could not identify the item and rating columns. Columns "
            f"present: {list(history.columns)}")
    return item, rating


def build_adjacency(users, histories, item_index, n_items, device):
    """
    The degree-normalised item-by-user adjacency of the training split.

    Built from training users only. Held-out users never enter the graph,
    which is the point: their vectors are aggregated from propagated item
    embeddings at prediction time rather than looked up.
    """
    item_column, _ = find_columns(histories[users[0]])

    highest = max(item_index)
    lookup = np.full(highest + 1, -1, dtype=np.int64)
    for identifier, row in item_index.items():
        lookup[identifier] = row

    rows, cols = [], []
    for position, user in enumerate(users):
        ids = histories[user][item_column].to_numpy()
        inside = (ids >= 0) & (ids <= highest)
        mapped = np.where(inside, lookup[np.clip(ids, 0, highest)], -1)
        mapped = mapped[mapped >= 0]
        rows.append(mapped)
        cols.append(np.full(len(mapped), position, dtype=np.int64))

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)

    item_degree = np.bincount(rows, minlength=n_items).astype(np.float32)
    user_degree = np.bincount(cols, minlength=len(users)).astype(np.float32)
    values = 1.0 / np.sqrt(
        np.maximum(item_degree[rows], 1.0) * np.maximum(user_degree[cols], 1.0))

    index = torch.tensor(np.stack([rows, cols]), dtype=torch.long)
    adjacency = torch.sparse_coo_tensor(
        index, torch.tensor(values, dtype=torch.float32),
        (n_items, len(users))).coalesce().to(device)

    print(f"  interaction graph: {len(rows):,} edges, "
          f"{n_items} items, {len(users)} users")
    return adjacency


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------

def evaluate(model, loader, device, n_negatives, n_items, seed, experts):
    """
    Four measures at every truncation length.

    RMSE and MAE say how close the predicted ratings are and differ in
    how harshly they treat large errors. Hit rate and NDCG at ten say
    whether the films a user liked reach the top of a ranked list, which
    is what a recommender is used for. Reporting only one of these pairs
    would leave half the question unanswered.
    """
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)

    totals = {"se": 0.0, "ae": 0.0, "n": 0.0, "hit": 0.0, "gain": 0.0,
              "pos": 0.0}
    by_k = {}
    per_user = []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            mask = batch["query_mask"]
            targets = batch["query_ratings"]

            z, bu, weights, _, _ = model.user_vector(batch)
            predictions = model.score(z, bu, batch["query_items"]).clamp(1.0, 5.0)

            squared = ((predictions - targets) ** 2) * mask
            absolute = (predictions - targets).abs() * mask
            counts = mask.sum(dim=1)

            positives = (targets >= RELEVANT) & (mask > 0)
            negatives = torch.randint(0, n_items, (mask.shape[0], n_negatives),
                                      device=device, generator=generator)
            rank = (model.score(z, bu, negatives).unsqueeze(1)
                    > predictions.unsqueeze(2)).sum(dim=2) + 1
            hit = ((rank <= 10) & positives).float().sum(dim=1)
            gain = (torch.where(rank <= 10,
                                1.0 / torch.log2(rank.float() + 1.0),
                                torch.zeros_like(rank, dtype=torch.float32))
                    * positives.float()).sum(dim=1)
            n_pos = positives.float().sum(dim=1)

            totals["se"] += squared.sum().item()
            totals["ae"] += absolute.sum().item()
            totals["n"] += counts.sum().item()
            totals["hit"] += hit.sum().item()
            totals["gain"] += gain.sum().item()
            totals["pos"] += n_pos.sum().item()
            per_user.extend(
                (squared.sum(dim=1) / counts.clamp(min=1.0)).sqrt().tolist())

            ws = weights.cpu().numpy()
            ov = model.last_overlap.cpu().numpy()
            for i, k in enumerate(batch["k"].tolist()):
                row = by_k.setdefault(
                    k, {"se": 0.0, "ae": 0.0, "n": 0.0, "hit": 0.0,
                        "gain": 0.0, "pos": 0.0, "overlap": 0.0,
                        "w": np.zeros(ws.shape[1]), "rows": 0})
                row["overlap"] += float(ov[i])
                row["se"] += squared[i].sum().item()
                row["ae"] += absolute[i].sum().item()
                row["n"] += counts[i].item()
                row["hit"] += hit[i].item()
                row["gain"] += gain[i].item()
                row["pos"] += n_pos[i].item()
                row["w"] += ws[i]
                row["rows"] += 1

    def finish(d):
        n, pos = max(d["n"], 1.0), max(d["pos"], 1.0)
        return {"rmse": (d["se"] / n) ** 0.5, "mae": d["ae"] / n,
                "hr": d["hit"] / pos, "ndcg": d["gain"] / pos}

    overall = finish(totals)
    overall["per_user_sd"] = float(np.std(per_user)) if per_user else 0.0

    detail = {}
    for k in sorted(by_k):
        row = finish(by_k[k])
        row["blend"] = (by_k[k]["w"] / by_k[k]["rows"]).tolist()
        row["overlap"] = by_k[k]["overlap"] / max(by_k[k]["rows"], 1)
        detail[k] = row
    return overall, detail


def report(overall, detail, experts):
    labels = [NAMES[name] for name in experts]
    header = (f"{'k':>5}  {'RMSE':>7} {'MAE':>7} {'HR@10':>7} {'NDCG@10':>8}   "
              + "  ".join(f"{s:>8}" for s in labels)
              + f"   {'cos(A,C)':>8}")
    print(header)
    print("-" * len(header))
    for k in sorted(detail):
        row = detail[k]
        shares = "  ".join(f"{w:>8.3f}" for w in row["blend"])
        print(f"{k:>5}  {row['rmse']:>7.4f} {row['mae']:>7.4f} "
              f"{row['hr']:>7.4f} {row['ndcg']:>8.4f}   {shares}"
              f"   {row.get('overlap', 0.0):>8.3f}")
    print(f"\noverall   RMSE {overall['rmse']:.4f}   MAE {overall['mae']:.4f}"
          f"   HR@10 {overall['hr']:.4f}   NDCG@10 {overall['ndcg']:.4f}"
          f"   per-user RMSE sd {overall['per_user_sd']:.4f}")


# ----------------------------------------------------------------------
# One stage
# ----------------------------------------------------------------------

def set_trainable(model, groups):
    """Switch gradients on for the named groups and off for everything else."""
    pieces = {
        "shared": [model.item_table, model.item_bias],
        "zero": [model.expert_zero] if model.expert_zero is not None else [],
        "few": [model.expert_few] if model.expert_few is not None else [],
        "warm": [model.expert_warm] if model.expert_warm is not None else [],
        "gate": [model.gate],
        "align": [model.align],
    }
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name in groups:
        for module in pieces.get(name, []):
            for parameter in module.parameters():
                parameter.requires_grad_(True)


def run_stage(name, model, loaders, device, args, epochs, groups, active,
              lr, entropy_coefficient, reptile_coefficient, train_k=None,
              n_items=None, regime=None):
    if epochs <= 0:
        print(f"\nstage {name}: skipped")
        return None

    print(f"\nstage {name}   epochs {epochs}   training {', '.join(groups)}   "
          f"active {', '.join(active)}")
    model.set_active(active)
    set_trainable(model, groups)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        print("  nothing to train in this stage")
        return None

    # The gate is excluded from weight decay. It is a very small network
    # whose entire job is to be sensitive to its input, and the signal
    # reaching it is weak because the experts it weights are already
    # close to each other. Decay then wins, the first layer collapses
    # towards zero, and the gate degenerates into a constant that looks
    # exactly like the experts being interchangeable.
    no_decay = ("bias", "item_bias", "log_temperature", "gate.", "raw_decay",
                "log_gain", "raw_ridge", "phi0")
    decayed, plain = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (plain if any(m in n for m in no_decay) else decayed).append(p)
    optimiser = torch.optim.Adam(
        [{"params": decayed, "weight_decay": args.weight_decay},
         {"params": plain, "weight_decay": 0.0}], lr=lr)

    best = {"val": float("inf"), "state": None, "epoch": -1}
    stale = 0

    # A stage restricted to short histories is validated on short
    # histories too. Scored over the full range, the lengths it is not
    # being trained for dominate, validation barely moves, and early
    # stopping fires on the first epoch regardless of what the expert is
    # actually learning.
    if regime is None:
        regime = "few" if train_k is not None else None
    suffix = f"_{regime}" if regime else ""
    loader = loaders["train" + suffix]
    validation = loaders["val" + suffix]

    for epoch in range(1, epochs + 1):
        started = time.time()
        if model.expert_warm is not None and "warm" in active:
            model.expert_warm.propagate(loaders["adjacency"])

        model.train()
        running, seen = 0.0, 0
        coefficient = entropy_coefficient * max(
            0.0, 1.0 - (epoch - 1) / max(epochs * 0.5, 1.0))

        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            predictions, weights, adapted, initial = model(batch)
            total, mse = loss_function(
                predictions, batch["query_ratings"], batch["query_mask"],
                weights, coefficient, adapted, initial, reptile_coefficient)

            if not torch.isfinite(total):
                raise RuntimeError(f"non-finite loss in stage {name}")

            optimiser.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimiser.step()

            running += mse.item() * batch["query_mask"].sum().item()
            seen += batch["query_mask"].sum().item()

        if model.expert_warm is not None and "warm" in active:
            model.expert_warm.propagate(loaders["adjacency"])
        overall, _ = evaluate(model, validation, device, args.negatives,
                              n_items, args.seed, model.use_experts)

        flag = ""
        if overall["rmse"] < best["val"] - 1e-5:
            best = {"val": overall["rmse"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
            stale, flag = 0, "  *"
        else:
            stale += 1

        print(f"  epoch {epoch:>3}   train {(running / max(seen, 1)) ** 0.5:.4f}"
              f"   val {overall['rmse']:.4f}   "
              f"{time.time() - started:5.1f}s{flag}")

        if stale >= args.patience:
            print(f"  no improvement for {args.patience} epochs, stopping")
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"], strict=False)
    print(f"  best epoch {best['epoch']}   val {best['val']:.4f}")
    return best


# ----------------------------------------------------------------------

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    experts = tuple(x.strip() for x in args.experts.split(",") if x.strip())
    print(f"device: {device}   experts: {', '.join(experts)}   "
          f"meta: {args.meta}   inner steps: {args.inner_steps}   "
          f"latent: {args.latent_dim or 'encoder'}\n")

    print("preparing data")
    ratings = load_ratings()
    histories = build_histories(ratings)
    train_users, val_users, test_users = split_users(ratings, seed=args.seed)

    item_vectors, item_ids = encode_items()
    item_index = build_item_index(item_ids)
    attributes, user_ids, _ = build_user_attributes()
    user_row = build_user_row(user_ids)
    mu = ratings["rating"].mean()

    print(f"  global mean rating: {mu:.4f}")
    print(f"  train {len(train_users)}  val {len(val_users)}  "
          f"test {len(test_users)}")

    states = []
    for user in train_users[:1000]:
        history = histories[user]
        for k in K_VALUES:
            result = truncate(history, k)
            if result is None:
                continue
            support, query = result
            states.append(lifecycle_state(support, query["timestamp"].iloc[0]))
    scaler = StateScaler().fit(states)
    scaler.save(RESULTS / f"{args.tag}_scaler.npz")

    def make(users, sample_targets, mode, k_values=None):
        return LifecycleDataset(
            users, histories, item_index, attributes, user_row,
            scaler=scaler, sample_targets=sample_targets, mode=mode,
            seed=args.seed, k_values=k_values)

    few_k = [k for k in K_VALUES if k <= args.few_max_k]
    zero_k = [0]
    warm_k = [k for k in K_VALUES if k >= args.warm_min_k]
    loaders = {
        "train": DataLoader(make(train_users, True, args.mode),
                            batch_size=args.batch_size, shuffle=True,
                            collate_fn=collate),
        "train_few": DataLoader(make(train_users, True, args.mode, few_k),
                                batch_size=args.batch_size, shuffle=True,
                                collate_fn=collate),
        "train_zero": DataLoader(make(train_users, True, args.mode, zero_k),
                                 batch_size=args.batch_size, shuffle=True,
                                 collate_fn=collate),
        "train_warm": DataLoader(make(train_users, True, args.mode, warm_k),
                                 batch_size=args.batch_size, shuffle=True,
                                 collate_fn=collate),
        "val": DataLoader(make(val_users, False, "pairs"),
                          batch_size=args.batch_size, collate_fn=collate),
        "val_few": DataLoader(make(val_users, False, "pairs", few_k),
                              batch_size=args.batch_size, collate_fn=collate),
        "val_zero": DataLoader(make(val_users, False, "pairs", zero_k),
                               batch_size=args.batch_size, collate_fn=collate),
        "val_warm": DataLoader(make(val_users, False, "pairs", warm_k),
                               batch_size=args.batch_size, collate_fn=collate),
        "test": DataLoader(make(test_users, False, "pairs"),
                           batch_size=args.batch_size, collate_fn=collate),
    }

    if "warm" in experts:
        loaders["adjacency"] = build_adjacency(
            train_users, histories, item_index, len(item_ids), device)
    else:
        loaders["adjacency"] = None

    model = HeteroMoE(
        n_items=len(item_ids), n_attributes=attributes.shape[1],
        item_vectors=item_vectors, mu=mu, latent_dim=args.latent_dim,
        dropout=args.dropout, use_experts=experts,
        inner_steps=args.inner_steps, inner_lr=args.inner_lr, meta=args.meta,
        decay=args.decay,
        gcn_layers=args.gcn_layers, temperature=args.temperature,
        bias_shrinkage=args.bias_shrinkage,
        few_prior=args.few_prior, few_ridge=args.few_ridge,
        few_window=args.few_window, band_strength=args.band_strength,
        band_few_max=args.band_few_max,
    ).to(device)

    print(f"\ntrainable parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    first = [e for e in ("zero", "warm") if e in experts]
    n_items = len(item_ids)

    # Stage one, joint: both non-adaptive experts are summed under a
    # near-uniform fixed blend and trained on one loss across every
    # history length. Nothing in that objective asks them to be
    # different, so they are free to converge on the same direction, and
    # once they have, the gate in stage three is splitting a weight that
    # the loss no longer cares about.
    #
    # Stage one, split: each expert is fitted where it is the only
    # explainer. E_zero sees k=0 alone, where ratings do not exist, so
    # the only thing it can learn is the attribute-to-taste map. E_warm
    # then fits the long histories with E_zero frozen, so it is trained
    # on what attributes have already failed to explain. That is the
    # same logic as the truncation curriculum, applied to the members
    # rather than to the users.
    if first:
        if args.stage1_mode == "split" and len(first) == 2:
            run_stage("1a (zero, k=0 only)", model, loaders, device, args,
                      args.stage1, ["shared", "align", "zero"], ["zero"],
                      args.lr, 0.0, 0.0, n_items=n_items, regime="zero")
            # The item table stays trainable here. It is shared
            # infrastructure rather than a member, and freezing it at
            # what k=0 alone could learn would handicap the warm expert
            # for reasons that have nothing to do with the graph. Stage
            # four re-tunes everything jointly, so any drift away from
            # what E_zero needs is recoverable.
            run_stage("1b (warm, long histories)", model, loaders, device,
                      args, args.stage1, ["shared", "align", "warm"],
                      ["warm"], args.lr, 0.0, 0.0, n_items=n_items,
                      regime="warm")
        else:
            run_stage("1 (zero and warm)", model, loaders, device, args,
                      args.stage1, ["shared", "align"] + first, first,
                      args.lr, 0.0, 0.0, n_items=n_items)

    if "few" in experts:
        # "align" is included for the same reason it was in stages 1a
        # and 1b. Only the active expert's alignment layer receives
        # gradient, because the others enter the blend at weight zero,
        # so this cannot disturb what the earlier stages fitted.
        run_stage("2 (few shot, meta-trained)", model, loaders, device, args,
                  args.stage2, ["few", "align"], ["few"], args.lr, 0.0,
                  args.reptile_weight if args.meta == "reptile" else 0.0,
                  train_k=few_k, n_items=n_items)

    run_stage("3 (gate only)", model, loaders, device, args, args.stage3,
              ["gate"], list(experts), args.gate_lr, args.entropy, 0.0,
              n_items=n_items)

    run_stage("4 (joint fine tune)", model, loaders, device, args, args.stage4,
              ["shared", "align", "gate"] + list(experts), list(experts),
              args.finetune_lr, 0.0,
              args.reptile_weight if args.meta == "reptile" else 0.0,
              n_items=n_items)

    model.set_active(list(experts))
    if model.expert_warm is not None:
        model.expert_warm.propagate(loaders["adjacency"])
    overall, detail = evaluate(model, loaders["test"], device, args.negatives,
                               n_items, args.seed, experts)

    print(f"\ntest RMSE {overall['rmse']:.4f}\n")
    report(overall, detail, experts)

    if model.expert_few is not None:
        import torch.nn.functional as NF
        fitted = NF.softplus(model.expert_few.raw_decay).item()
        print(f"\nE_few fitted recency decay: {fitted:.4f}")
        if fitted < 0.05:
            print("  the expert has chosen to be time blind, which removes "
                  "what distinguishes it from E_warm")

    blends = np.array([detail[k]["blend"] for k in sorted(detail)])
    spread = float(blends.std(axis=0).max())
    print(f"gate spread across truncation lengths: {spread:.4f}")

    # Fitted output gains. A member stuck near 1.0 while the others grew
    # has not been allowed to calibrate its scale, which looks exactly
    # like a member the gate has decided to ignore.
    owner = {"zero": model.expert_zero, "few": model.expert_few,
             "warm": model.expert_warm}
    gains = "   ".join(
        f"{NAMES[n]} {float(owner[n].log_gain.detach().exp()):.3f}"
        for n in model.use_experts if owner[n] is not None)
    print(f"fitted output gains: {gains}")
    if spread < 0.01:
        print("  the gate is flat, so the experts are not distinguishable "
              "as built. Raise --gate-lr, set --entropy 0, and check that "
              "--gcn-layers is above zero.")

    floor = detail[0]["rmse"] if 0 in detail else None
    if floor is not None:
        above = [k for k, v in detail.items()
                 if k > 0 and v["rmse"] > floor + 1e-4]
        print(f"\nwarning: worse than the zero-rating floor at k = {above}"
              if above else
              "\nno truncation is worse than the zero-rating floor.")

    out = RESULTS / f"{args.tag}.json"
    out.write_text(json.dumps(
        {"config": vars(args), "experts": list(experts),
         "test": overall, "by_k": detail}, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()