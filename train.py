"""
Training LifeMoE.

One set of parameters serves every phase of the lifecycle, so training
presents users at every phase. A truncation length is drawn for each
example, the history is cut there, and targets are taken from the ratings
that follow, so no rating is predicted from a history that already
contains it.

Run an ablation by passing a shorter expert set:

    python train.py --experts AC      two experts, no few-shot component
    python train.py --experts C       asymmetric factorisation alone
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experts", default="ABC",
                   help="which experts to use, e.g. ABC, AC, C")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--entropy", type=float, default=0.05,
                   help="starting entropy coefficient")
    p.add_argument("--entropy-epochs", type=int, default=10,
                   help="epochs over which it is annealed to zero")
    p.add_argument("--mode", default="pairs", choices=["pairs", "sample"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-k", type=int, default=None,
                   help="train only on truncations up to this length; "
                        "evaluation always uses the full set")
    p.add_argument("--tag", default="lifemoe")
    return p.parse_args()


def evaluate(model, loader, device):
    """
    Accuracy as a function of how much history the model was given.

    The breakdown by truncation length is the protocol this work
    contributes: existing evaluations report a figure for users with no
    ratings and another for users with many, leaving the range through
    which every account passes unmeasured.
    """
    model.eval()

    total_error = 0.0
    total_count = 0.0
    by_k_error, by_k_count = {}, {}
    by_k_weights, by_k_n = {}, {}

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            predictions, weights = model(batch)
            predictions = predictions.clamp(1.0, 5.0)

            error = ((predictions - batch["query_ratings"]) ** 2) \
                * batch["query_mask"]

            total_error += error.sum().item()
            total_count += batch["query_mask"].sum().item()

            per_error = error.sum(dim=1).tolist()
            per_count = batch["query_mask"].sum(dim=1).tolist()
            ks = batch["k"].tolist()
            ws = weights.cpu().numpy()

            for i, k in enumerate(ks):
                by_k_error[k] = by_k_error.get(k, 0.0) + per_error[i]
                by_k_count[k] = by_k_count.get(k, 0.0) + per_count[i]
                if k not in by_k_weights:
                    by_k_weights[k] = np.zeros(ws.shape[1])
                    by_k_n[k] = 0
                by_k_weights[k] += ws[i]
                by_k_n[k] += 1

    rmse = (total_error / max(total_count, 1)) ** 0.5
    by_k = {
        k: (by_k_error[k] / max(by_k_count[k], 1)) ** 0.5
        for k in sorted(by_k_error)
    }
    gate_by_k = {
        k: (by_k_weights[k] / by_k_n[k]).tolist()
        for k in sorted(by_k_weights)
    }

    return rmse, by_k, gate_by_k


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    experts = tuple(args.experts)
    print(f"device: {device}   experts: {''.join(experts)}\n")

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

    # The scaler is fitted on training states only. Fitting it on every
    # user would let the test split influence the model's inputs.
    states = []
    for user in train_users[:1000]:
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

        # Training may be restricted to a range of truncation lengths so that
    # an expert is fitted where it is meant to operate. Validation and
    # test always use the full set, so the comparison is unaffected.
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

    train_set = make(train_users, True, args.mode, k_values=train_k)
    val_set = make(val_users, False, "pairs")
    test_set = make(test_users, False, "pairs")

    print(f"  train examples: {len(train_set)}")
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
        temperature=args.temperature,
        use_experts=experts,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model: {n_params:,} trainable parameters\n")

    optimiser = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # --- training -----------------------------------------------------
    best_val = float("inf")
    best_state = None
    history_log = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()

        # The entropy reward is annealed to zero once every expert has had
        # a chance to become useful, after which the gate is free to
        # specialise.
        if epoch <= args.entropy_epochs:
            coefficient = args.entropy * (
                1.0 - (epoch - 1) / max(args.entropy_epochs, 1)
            )
        else:
            coefficient = 0.0

        running_mse = 0.0
        n_batches = 0

        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}

            predictions, weights = model(batch)
            total, mse = loss_function(
                predictions, batch["query_ratings"], batch["query_mask"],
                weights, entropy_coefficient=coefficient,
            )

            optimiser.zero_grad()
            total.backward()
            optimiser.step()

            running_mse += mse.item()
            n_batches += 1

        train_rmse = (running_mse / n_batches) ** 0.5
        val_rmse, _, _ = evaluate(model, loaders["val"], device)
        elapsed = time.time() - started

        marker = ""
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            marker = "  *"

        print(f"epoch {epoch:>3}  train {train_rmse:.4f}  "
              f"val {val_rmse:.4f}  ent {coefficient:.3f}  "
              f"({elapsed:.0f}s){marker}")

        history_log.append({
            "epoch": epoch,
            "train_rmse": train_rmse,
            "val_rmse": val_rmse,
            "entropy_coefficient": coefficient,
        })

    # --- results ------------------------------------------------------
    print("\nrestoring the best epoch by validation error")
    model.load_state_dict(best_state)

    test_rmse, by_k, gate_by_k = evaluate(model, loaders["test"], device)

    print(f"\ntest RMSE: {test_rmse:.4f}\n")
    print(f"{'k':>4}  {'RMSE':>7}   gate weights ({''.join(experts)})")
    for k in sorted(by_k):
        weights = "  ".join(f"{w:.3f}" for w in gate_by_k[k])
        print(f"{k:>4}  {by_k[k]:>7.4f}   {weights}")

    torch.save(best_state, RESULTS / f"{args.tag}.pt")
    with open(RESULTS / f"{args.tag}.json", "w") as f:
        json.dump({
            "config": vars(args),
            "test_rmse": test_rmse,
            "rmse_by_k": by_k,
            "gate_by_k": gate_by_k,
            "history": history_log,
            "n_parameters": n_params,
        }, f, indent=2)

    print(f"\nsaved to {RESULTS / args.tag}.pt and .json")


if __name__ == "__main__":
    main()