"""
Find the non-finite value, in your environment, in under a minute.

Run from the repository root:

    python diagnose.py

It loads the data exactly as train.py does, inspects the inputs, then
pushes one batch at each truncation length through the model and reports
the first quantity that goes bad. Nothing is trained and nothing is
written.
"""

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


def check(label, array):
    array = np.asarray(array, dtype=np.float64)
    finite = np.isfinite(array).all()
    print(f"  {'ok ' if finite else 'BAD'}  {label:<34} "
          f"min {np.nanmin(array):>11.4g}   max {np.nanmax(array):>11.4g}"
          f"{'' if finite else '   CONTAINS NON-FINITE VALUES'}")
    return finite


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}\n")

    print("inputs")
    print("-" * 70)

    ratings = load_ratings()
    check("ratings", ratings["rating"].to_numpy())

    item_vectors, item_ids = encode_items()
    check("item vectors", item_vectors)

    norms = np.linalg.norm(item_vectors, axis=1)
    check("item vector norms", norms)
    zero_rows = int((norms < 1e-8).sum())
    print(f"       item vectors of zero length: {zero_rows}")
    print(f"       mean squared norm: {float((item_vectors ** 2).sum(1).mean()):.4f}")
    print(f"       so the prior precision starts at "
          f"{5.0 * float((item_vectors ** 2).sum(1).mean()):.4f}")

    attributes, user_ids, _ = build_user_attributes()
    check("user attributes", attributes)

    histories = build_histories(ratings)
    train_users, val_users, test_users = split_users(ratings, seed=42)
    item_index = build_item_index(item_ids)
    user_row = build_user_row(user_ids)
    mu = ratings["rating"].mean()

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

    print("\nmodel, untrained, one batch at each truncation length")
    print("-" * 70)

    model = LifeMoE(
        n_items=len(item_ids),
        n_attributes=attributes.shape[1],
        item_vectors=item_vectors,
        mu=mu,
        use_experts=("A", "C"),
    ).to(device)

    dataset = LifecycleDataset(
        test_users, histories, item_index, attributes, user_row,
        scaler=scaler, sample_targets=False, mode="pairs", seed=42,
    )
    loader = DataLoader(dataset, batch_size=256, shuffle=False,
                        collate_fn=collate)

    seen = {}
    for batch in loader:
        for k in batch["k"].tolist():
            seen.setdefault(int(k), None)
        batch = {key: value.to(device) for key, value in batch.items()}

        predictions, weights = model(batch)
        loss, _ = loss_function(
            predictions, batch["query_ratings"], batch["query_mask"])

        lengths = batch["support_mask"].sum(dim=1)
        label = (f"k {int(lengths.min()):>3} to {int(lengths.max()):>3}")

        if torch.isfinite(loss):
            print(f"  ok   {label}   loss {loss.item():>9.4f}   "
                  f"largest |prediction| {predictions.abs().max().item():>9.4f}")
        else:
            print(f"  BAD  {label}   loss is non-finite")
            from train import report_nonfinite
            print(report_nonfinite(model, batch, predictions))
            return

        loss.backward()
        bad = [n for n, q in model.named_parameters()
               if q.grad is not None and not torch.isfinite(q.grad).all()]
        if bad:
            print(f"  BAD  {label}   non-finite gradients on: {bad}")
            return
        model.zero_grad()

    print("\nforward and backward are finite at every truncation length.")
    print("If training still produces NaN, it appears after some number of "
          "updates rather than at the start, and train.py will now stop at "
          "the first bad step and name the quantity.")


if __name__ == "__main__":
    main()