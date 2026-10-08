"""
Training and evaluation for LifeMoE.

Nothing in data/ changes. The lifecycle state vector is still built and
still travels in the batch; the model no longer reads it, because the
handover between prior and evidence is now derived from the evidence
itself rather than predicted from summary features.

Ablations are selected from the command line:

    --experts ABC            the full framework
    --experts AC             without the neighbourhood prior
    --experts A              attributes only
    --experts C              the user's own ratings only
    --fixed-noise            every rating equally informative
    --combine isotropic      handover depends only on how many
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
from models.lifemoe import LifeMoE, loss_function


RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

EXPERTS = ["A attributes", "B neighbours", "C own ratings"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experts", default="AC",
                   help="which experts to use, e.g. ABC, AC, A, C")
    p.add_argument("--expert-b", default="neighbour",
                   choices=["neighbour", "hyper", "none"],
                   help="which form Expert B takes: nearest-neighbour "
                        "retrieval, or the meta-learned hypernetwork")
    p.add_argument("--arch", default="parallel",
                   choices=["parallel", "sequence"],
                   help="'parallel' puts Expert B in the prior beside "
                        "Expert A; 'sequence' gives it only what Experts "
                        "A and C leave unexplained, starting at zero")
    p.add_argument("--latent-dim", type=int, default=None,
                   help="size of the latent space; the default matches "
                        "the encoder at 384, which is far more room than "
                        "eighty ratings can fill")
    p.add_argument("--negatives", type=int, default=100,
                   help="sampled negatives per example for the ranking "
                        "metrics")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--mode", default="pairs", choices=["pairs", "sample"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=10,
                   help="stop when validation has not improved for this "
                        "many epochs")

    p.add_argument("--bias-shrinkage", type=float, default=5.0,
                   help="lambda in the user-bias estimate")
    p.add_argument("--crossover", type=float, default=5.0,
                   help="history length at which prior and evidence start "
                        "out roughly balanced")

    p.add_argument("--neighbours", type=int, default=20,
                   help="how many reference users Expert B averages")
    p.add_argument("--neighbour-temperature", type=float, default=0.1)
    p.add_argument("--bank-frac", type=float, default=0.25,
                   help="share of the training split reserved as the "
                        "reference bank; these users are never targets")
    p.add_argument("--bank-max-history", type=int, default=200)
    p.add_argument("--reserve-bank", action="store_true",
                   help="carve out the bank split even when Expert B is "
                        "absent, so an ablation without B trains on exactly "
                        "the same users as one with it")

    p.add_argument("--fixed-noise", action="store_true",
                   help="hold every rating precision at one instead of "
                        "learning one per item")
    p.add_argument("--combine", default="posterior",
                   choices=["posterior", "isotropic"],
                   help="'isotropic' assumes every item vector is "
                        "orthogonal and of equal length, so the handover "
                        "depends only on how many ratings there are")

    p.add_argument("--max-train-k", type=int, default=None,
                   help="train only on truncations up to this length; "
                        "evaluation always uses the full set")
    p.add_argument("--tag", default="lifemoe")
    return p.parse_args()


# ----------------------------------------------------------------------
# The reference bank for Expert B
# ----------------------------------------------------------------------

ITEM_COLUMNS = ("item_id", "movie_id", "movieId", "itemId", "item", "movie")
RATING_COLUMNS = ("rating", "ratings", "score", "value")


def find_columns(history):
    """
    Work out what the history frame calls its item and rating columns.

    data/splits.py is not modified by this work, so the column names are
    whatever it already produces. Guessing one name and failing at the
    first epoch is worse than looking.
    """
    item = next((c for c in ITEM_COLUMNS if c in history.columns), None)
    rating = next((c for c in RATING_COLUMNS if c in history.columns), None)
    if item is None or rating is None:
        raise KeyError(
            "could not identify the item and rating columns of a history "
            f"frame. Columns present: {list(history.columns)}. Add the "
            "correct names to ITEM_COLUMNS and RATING_COLUMNS in train.py."
        )
    return item, rating


def build_bank(model, users, histories, item_index, attributes, user_row,
               device, max_history=200, chunk=256):
    """
    Encode the reference users.

    Called once per epoch, because the vectors depend on the item table
    and that table is still being trained. Within an epoch the bank is
    held fixed, so a training step does not back propagate through the
    whole reference population.

    These users come from a slice of the training split that is never
    used as a target, so no user can ever retrieve itself. That is the
    guard against leakage and it is enforced here rather than left to a
    filter inside the model.
    """
    was_training = model.training
    model.eval()

    item_column, rating_column = find_columns(histories[users[0]])

    # A lookup array rather than a dictionary probe per rating, so the
    # whole bank is rebuilt in a second or two rather than a minute.
    highest = max(item_index)
    lookup = np.full(highest + 1, -1, dtype=np.int64)
    for identifier, row in item_index.items():
        lookup[identifier] = row

    keys, values = [], []

    for start in range(0, len(users), chunk):
        block = users[start:start + chunk]

        rows, rates = [], []
        for user in block:
            history = histories[user]
            identifiers = history[item_column].to_numpy()[:max_history]
            scores = history[rating_column].to_numpy()[:max_history]

            inside = (identifiers >= 0) & (identifiers <= highest)
            mapped = np.where(inside, lookup[np.clip(identifiers, 0, highest)], -1)
            keep = mapped >= 0

            rows.append(mapped[keep])
            rates.append(scores[keep])

        length = max(1, max(len(r) for r in rows))

        support_items = torch.zeros(len(block), length, dtype=torch.long)
        support_ratings = torch.zeros(len(block), length)
        mask = torch.zeros(len(block), length)

        for i, (items, scores) in enumerate(zip(rows, rates)):
            n = len(items)
            if n == 0:
                continue
            support_items[i, :n] = torch.as_tensor(items, dtype=torch.long)
            support_ratings[i, :n] = torch.as_tensor(
                np.asarray(scores, dtype="float32"))
            mask[i, :n] = 1.0

        block_attributes = torch.tensor(
            np.stack([attributes[user_row[u]] for u in block]),
            dtype=torch.float32,
        )

        key, value = model.encode_bank(
            support_items.to(device),
            support_ratings.to(device),
            mask.to(device),
            block_attributes.to(device),
        )
        keys.append(key.detach())
        values.append(value.detach())

    if was_training:
        model.train()

    return torch.cat(keys), torch.cat(values)


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------

def report_nonfinite(model, batch, predictions):
    """
    Say which quantity went bad, so a NaN can be traced in one run.

    Checked in the order the forward pass computes them, so the first
    line that reports trouble is the first place it arose.
    """
    lines = ["", "non-finite value during training", "=" * 34]

    for name, tensor in batch.items():
        if tensor.dtype.is_floating_point and not torch.isfinite(tensor).all():
            lines.append(f"  batch[{name!r}] contains non-finite values")

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            lines.append(f"  parameter {name} is already non-finite")

    with torch.no_grad():
        support_items = batch["support_items"]
        support_ratings = batch["support_ratings"]
        mask = batch["support_mask"]

        stages = []
        bu = model.user_bias(support_items, support_ratings, mask)
        stages.append(("user bias", bu))
        res = model.residuals(support_items, support_ratings, mask, bu)
        stages.append(("residuals", res))
        vectors = model.item_table(support_items)
        stages.append(("item vectors of the support", vectors))

        if model.expert_c is not None:
            tau = model.expert_c.rating_precision_raw(support_items)
            stages.append(("rating precisions", tau))
            information, precision, _ = model.expert_c(
                vectors, res, mask, support_items)
            stages.append(("information", information))
            stages.append(("precision", precision))
        else:
            information = vectors.new_zeros(vectors.shape[0], model.d)

        part_a, part_b = model.prior(batch["attributes"], information, mask)
        stages.append(("Expert A contribution", part_a))
        stages.append(("Expert B contribution", part_b))

        z = model.posterior(part_a + part_b, vectors, res, mask, support_items)
        stages.append(("posterior mean", z))
        stages.append(("predictions", predictions))

        for label, tensor in stages:
            if torch.isfinite(tensor).all():
                biggest = tensor.abs().max().item()
                lines.append(f"  ok    {label:<28} largest |value| {biggest:.4g}")
            else:
                lines.append(f"  BAD   {label:<28} first non-finite here")
                break

    lines.append("")
    lines.append(f"  support lengths in this batch: "
                 f"{int(batch['support_mask'].sum(dim=1).min())} to "
                 f"{int(batch['support_mask'].sum(dim=1).max())}")
    lines.append("")
    return "\n".join(lines)


RELEVANT = 4.0          # a rating at or above this counts as a hit


def ranking_scores(model, batch, z, bu, n_negatives, n_items, generator):
    """
    Hit rate and NDCG at ten, against sampled negatives.

    The rating metrics say how close a prediction is; they say nothing
    about whether the right films reach the top of a list, which is what
    a recommender is actually used for. Here each query item the user
    rated at four or five is placed in a pool with randomly drawn items
    and the pool is ranked by predicted rating.

    Random items are treated as negatives. With roughly a hundred ratings
    per user out of nearly four thousand films, a drawn item is one the
    user rated about three times in a hundred, so the measure is slightly
    pessimistic rather than wrong. This is the standard sampled-negative
    protocol and the limitation belongs in the paper.
    """
    mask = batch["query_mask"]
    ratings = batch["query_ratings"]
    positives = (ratings >= RELEVANT) & (mask > 0)

    negatives = torch.randint(0, n_items, (mask.shape[0], n_negatives),
                              device=mask.device, generator=generator)
    negative_scores = model.score(z, bu, negatives)          # (B, N)
    positive_scores = model.score(z, bu, batch["query_items"])

    # How many negatives outrank each positive. Rank one means none do.
    rank = (negative_scores.unsqueeze(1)
            > positive_scores.unsqueeze(2)).sum(dim=2) + 1   # (B, Q)

    hit = ((rank <= 10) & positives).float()
    gain = torch.where(rank <= 10, 1.0 / torch.log2(rank.float() + 1.0),
                       torch.zeros_like(rank, dtype=torch.float32))
    gain = gain * positives.float()

    per_hit = hit.sum(dim=1)
    per_gain = gain.sum(dim=1)
    per_n = positives.float().sum(dim=1)
    return per_hit, per_gain, per_n


def evaluate(model, loader, device, n_negatives=100, n_items=None, seed=0):
    """
    Accuracy as a function of how much history the model was given.

    The breakdown by truncation length is the protocol this work
    contributes: existing evaluations report a figure for users with no
    ratings and another for users with many, leaving the range through
    which every account passes unmeasured.

    Four measures are reported at each length. RMSE and MAE describe how
    close the predicted ratings are, and differ in how harshly they treat
    large errors. Hit rate and NDCG at ten describe whether the films the
    user liked reach the top of a ranked list. A model can do well on one
    pair and poorly on the other, so reporting both is not padding.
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

            z, bu, part_a, part_b, part_c = model.user_vector(batch)
            predictions = model.score(z, bu, batch["query_items"]).clamp(1.0, 5.0)
            weights = model.blend_weights(
                model.item_table(batch["query_items"]), mask,
                part_a, part_b, part_c)

            squared = ((predictions - targets) ** 2) * mask
            absolute = (predictions - targets).abs() * mask
            counts = mask.sum(dim=1)

            hits, gains, n_pos = ranking_scores(
                model, batch, z, bu, n_negatives, n_items, generator)

            totals["se"] += squared.sum().item()
            totals["ae"] += absolute.sum().item()
            totals["n"] += counts.sum().item()
            totals["hit"] += hits.sum().item()
            totals["gain"] += gains.sum().item()
            totals["pos"] += n_pos.sum().item()

            safe = counts.clamp(min=1.0)
            per_user.extend((squared.sum(dim=1) / safe).sqrt().tolist())

            ws = weights.cpu().numpy()
            for i, k in enumerate(batch["k"].tolist()):
                row = by_k.setdefault(
                    k, {"se": 0.0, "ae": 0.0, "n": 0.0, "hit": 0.0,
                        "gain": 0.0, "pos": 0.0, "w": np.zeros(ws.shape[1]),
                        "rows": 0})
                row["se"] += squared[i].sum().item()
                row["ae"] += absolute[i].sum().item()
                row["n"] += counts[i].item()
                row["hit"] += hits[i].item()
                row["gain"] += gains[i].item()
                row["pos"] += n_pos[i].item()
                row["w"] += ws[i]
                row["rows"] += 1

    def finish(d):
        n = max(d["n"], 1.0)
        pos = max(d["pos"], 1.0)
        return {"rmse": (d["se"] / n) ** 0.5, "mae": d["ae"] / n,
                "hr": d["hit"] / pos, "ndcg": d["gain"] / pos}

    overall = finish(totals)
    overall["per_user_sd"] = float(np.std(per_user)) if per_user else 0.0

    detail = {}
    for k in sorted(by_k):
        row = finish(by_k[k])
        row["blend"] = (by_k[k]["w"] / by_k[k]["rows"]).tolist()
        detail[k] = row
    return overall, detail


def report(overall, detail):
    header = (f"{'k':>5}  {'RMSE':>7} {'MAE':>7} {'HR@10':>7} {'NDCG@10':>8}   "
              + "  ".join(f"{s:>13}" for s in EXPERTS))
    print(header)
    print("-" * len(header))
    for k in sorted(detail):
        row = detail[k]
        shares = "  ".join(f"{w:>13.3f}" for w in row["blend"])
        print(f"{k:>5}  {row['rmse']:>7.4f} {row['mae']:>7.4f} "
              f"{row['hr']:>7.4f} {row['ndcg']:>8.4f}   {shares}")
    print(f"\noverall   RMSE {overall['rmse']:.4f}   MAE {overall['mae']:.4f}"
          f"   HR@10 {overall['hr']:.4f}   NDCG@10 {overall['ndcg']:.4f}"
          f"   per-user RMSE sd {overall['per_user_sd']:.4f}")


# ----------------------------------------------------------------------

def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # The posterior solve is sensitive to matmul precision: TF32 keeps
    # only ten mantissa bits, which is not enough for the Gram matrix of
    # a long support of highly correlated item vectors. Turning it off
    # costs little at this scale and removes a source of silent NaN on
    # Ampere and later cards.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    experts = tuple(args.experts)
    uses_bank = "B" in experts and args.expert_b == "neighbour"
    print(f"device: {device}   experts: {''.join(experts)}"
          f"{'/' + args.expert_b if 'B' in experts else ''}   "
          f"arch: {args.arch}   "
          f"latent: {args.latent_dim or 'encoder'}   "
          f"noise: {'fixed' if args.fixed_noise else 'learned'}\n")

    # --- data ---------------------------------------------------------
    print("preparing data")
    ratings = load_ratings()
    histories = build_histories(ratings)
    train_users, val_users, test_users = split_users(ratings, seed=args.seed)

    item_vectors, item_ids = encode_items()
    item_index = build_item_index(item_ids)

    attributes, user_ids, attribute_names = build_user_attributes()
    user_row = build_user_row(user_ids)

    mu = ratings["rating"].mean()
    print(f"  global mean rating: {mu:.4f}")
    print(f"  attribute dimensions: {attributes.shape[1]}")

    # The reference bank is carved out of the training split before
    # anything else, so a bank user is never seen as a target. Without
    # this a user would match itself, copy its own fully observed vector,
    # and report an accuracy that vanishes on the test split.
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train_users))
    shuffled = [train_users[i] for i in order]

    # The bank is carved out of the training split, so a run with Expert B
    # has fewer users to fit on than one without. Comparing the two
    # directly would charge Expert B for the missing users as well as for
    # its own contribution. Passing --reserve-bank holds the same users
    # back without using them, which makes the ablation honest.
    if uses_bank or args.reserve_bank:
        n_bank = max(int(round(args.bank_frac * len(shuffled))), 1)
    else:
        n_bank = 0

    bank_users = shuffled[:n_bank]
    fit_users = shuffled[n_bank:]

    print(f"  training users: {len(fit_users)}")
    print(f"  bank users:     {len(bank_users)}")
    print(f"  val users:      {len(val_users)}")
    print(f"  test users:     {len(test_users)}")

    assert not (set(bank_users) & set(fit_users))
    assert not (set(bank_users) & set(val_users))
    assert not (set(bank_users) & set(test_users))

    # The scaler is fitted on training states only. Fitting it on every
    # user would let the test split influence the model's inputs. It is
    # retained because data/dataset.py still builds the state vector,
    # even though the model no longer reads it.
    states = []
    for user in fit_users[:1000]:
        history = histories[user]
        for k in K_VALUES:
            result = truncate(history, k)
            if result is None:
                continue
            support, query = result
            states.append(
                lifecycle_state(support, query["timestamp"].iloc[0])
            )
    scaler = StateScaler().fit(states)
    scaler.save(RESULTS / f"{args.tag}_scaler.npz")

    if args.max_train_k is None:
        train_k = None
    else:
        train_k = [k for k in K_VALUES if k <= args.max_train_k]
        print(f"  training truncations restricted to {train_k}")

    def make(users, sample_targets, mode, k_values=None):
        return LifecycleDataset(
            users, histories, item_index, attributes, user_row,
            scaler=scaler, sample_targets=sample_targets,
            mode=mode, seed=args.seed, k_values=k_values,
        )

    train_set = make(fit_users, True, args.mode, k_values=train_k)
    val_set = make(val_users, False, "pairs")
    test_set = make(test_users, False, "pairs")

    print(f"\n  train examples: {len(train_set)}")
    print(f"  val examples:   {len(val_set)}")
    print(f"  test examples:  {len(test_set)}\n")

    loaders = {
        "train": DataLoader(train_set, batch_size=args.batch_size,
                            shuffle=True, collate_fn=collate),
        "val": DataLoader(val_set, batch_size=args.batch_size,
                          shuffle=False, collate_fn=collate),
        "test": DataLoader(test_set, batch_size=args.batch_size,
                           shuffle=False, collate_fn=collate),
    }

    # --- model --------------------------------------------------------
    model = LifeMoE(
        n_items=len(item_ids),
        n_attributes=attributes.shape[1],
        item_vectors=item_vectors,
        mu=mu,
        dropout=args.dropout,
        use_experts=experts,
        expert_b=args.expert_b,
        architecture=args.arch,
        latent_dim=args.latent_dim,
        bias_shrinkage=args.bias_shrinkage,
        n_neighbours=args.neighbours,
        neighbour_temperature=args.neighbour_temperature,
        learn_noise=not args.fixed_noise,
        combine=args.combine,
        crossover=args.crossover,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable:,}\n")

    # Weight decay belongs on the weight matrices, not on the precisions.
    # Those parameters carry a scale that means something: decaying the
    # prior precision towards softplus(0) would silently set the pace of
    # the handover, and decaying the per-item precisions would erase the
    # very distinction Expert C is meant to learn. Biases are excluded
    # for the same reason.
    no_decay_names = (
        "raw_prior_precision", "raw_a_precision", "raw_b_precision",
        "item_log_precision", "log_temperature", "item_bias",
    )
    decayed, plain = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(marker in name for marker in no_decay_names) \
                or name.endswith(".bias"):
            plain.append(parameter)
        else:
            decayed.append(parameter)

    optimiser = torch.optim.Adam(
        [{"params": decayed, "weight_decay": args.weight_decay},
         {"params": plain, "weight_decay": 0.0}],
        lr=args.lr,
    )

    # --- training -----------------------------------------------------
    best = {"val": float("inf"), "epoch": -1, "state": None}
    since_improvement = 0

    for epoch in range(1, args.epochs + 1):
        started = time.time()

        if uses_bank:
            keys, values = build_bank(
                model, bank_users, histories, item_index, attributes,
                user_row, device, max_history=args.bank_max_history,
            )
            model.expert_b.set_bank(keys, values)

        model.train()
        running, seen = 0.0, 0

        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}

            predictions, weights = model(batch)
            total, mse = loss_function(
                predictions, batch["query_ratings"], batch["query_mask"])

            # Stop at the first non-finite loss and say what produced it.
            # Running on silently turns every later epoch into NaN and
            # loses all trace of where the trouble began.
            if not torch.isfinite(total):
                raise RuntimeError(report_nonfinite(model, batch, predictions))

            optimiser.zero_grad()
            total.backward()

            bad = [n for n, q in model.named_parameters()
                   if q.grad is not None and not torch.isfinite(q.grad).all()]
            if bad:
                raise RuntimeError(
                    "non-finite gradients on: " + ", ".join(bad) +
                    "\n" + report_nonfinite(model, batch, predictions))

            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

            running += mse.item() * batch["query_mask"].sum().item()
            seen += batch["query_mask"].sum().item()

        train_rmse = (running / max(seen, 1)) ** 0.5
        val_overall, _ = evaluate(model, loaders["val"], device,
                                  args.negatives, len(item_ids), args.seed)
        val_rmse = val_overall["rmse"]

        flag = ""
        if val_rmse < best["val"] - 1e-5:
            best = {
                "val": val_rmse,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
            }
            since_improvement = 0
            flag = "  *"
        else:
            since_improvement += 1

        print(f"epoch {epoch:>3}   train {train_rmse:.4f}   "
              f"val {val_rmse:.4f}   {time.time() - started:5.1f}s{flag}")

        if since_improvement >= args.patience:
            print(f"\nno improvement for {args.patience} epochs, stopping")
            break

    # --- test ---------------------------------------------------------
    if best["state"] is not None:
        model.load_state_dict(best["state"], strict=False)

    if uses_bank:
        keys, values = build_bank(
            model, bank_users, histories, item_index, attributes,
            user_row, device, max_history=args.bank_max_history,
        )
        model.expert_b.set_bank(keys, values)

    overall, detail = evaluate(model, loaders["test"], device,
                               args.negatives, len(item_ids), args.seed)
    test_rmse = overall["rmse"]

    print(f"\nbest epoch {best['epoch']}   val {best['val']:.4f}   "
          f"test {test_rmse:.4f}\n")
    report(overall, detail)

    floor = detail[0]["rmse"] if 0 in detail else None
    if floor is not None:
        above = [k for k, v in detail.items()
                 if k > 0 and v["rmse"] > floor + 1e-4]
        if above:
            print(f"\nwarning: worse than the zero-rating floor at k = "
                  f"{above}. The estimate is taking more from the "
                  f"evidence than the evidence is worth.")
        else:
            print("\nno truncation is worse than the zero-rating floor.")

    payload = {
        "config": vars(args),
        "n_train_users": len(fit_users),
        "n_bank_users": len(bank_users),
        "best_epoch": best["epoch"],
        "val_rmse": best["val"],
        "test": overall,
        "by_k": detail,
        "blend_order": EXPERTS,
    }
    out = RESULTS / f"{args.tag}.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()