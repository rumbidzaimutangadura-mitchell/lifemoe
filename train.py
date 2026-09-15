"""
Training Expert C on its own.

This is the checkpoint that validates everything built so far. Expert C is
a known quantity: asymmetric factorisation reaches a well-documented
accuracy on MovieLens-1M. If it lands there, the loading, splitting and
truncation are correct and the remaining experts can be built on top with
confidence. If it does not, something earlier is wrong and finding it now
saves a great deal of trouble later.
"""

import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.movielens import load_ratings
from data.splits import build_histories, split_users, K_VALUES
from data.features import encode_items, lifecycle_state, StateScaler
from data.dataset import LifecycleDataset, collate, build_item_index
from models.experts import ExpertC


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

SEED = 42
EPOCHS = 80
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def masked_mse(predictions, targets, mask):
    """
    Squared error, ignoring padded entries.

    Every batch is padded to its longest query, and those padded positions
    hold zeros that are not real ratings. Multiplying by the mask removes
    them, and dividing by the mask's sum averages over real targets only.
    """
    error = (predictions - targets) ** 2
    return (error * mask).sum() / mask.sum().clamp(min=1.0)


def evaluate(model, loader, device):
    """
    Root mean squared error over a whole dataset, and broken down by k.

    The breakdown is the protocol the paper contributes: accuracy reported
    as a function of how much history the model was given, rather than
    aggregated over a mixed population.
    """
    model.eval()

    total_error = 0.0
    total_count = 0.0

    # Running totals per truncation length.
    by_k_error = {}
    by_k_count = {}

    # No gradients are needed here, and switching them off saves memory
    # and time.
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            z, bu = model(
                batch["support_items"],
                batch["support_ratings"],
                batch["support_mask"],
            )
            predictions = model.score(z, bu, batch["query_items"])

            # Ratings run from 1 to 5, so a prediction outside that range
            # is certainly wrong and clipping it can only help.
            predictions = predictions.clamp(1.0, 5.0)

            error = ((predictions - batch["query_ratings"]) ** 2) \
                * batch["query_mask"]

            total_error += error.sum().item()
            total_count += batch["query_mask"].sum().item()

            # Per-example totals, so each can be filed under its own k.
            per_example_error = error.sum(dim=1)
            per_example_count = batch["query_mask"].sum(dim=1)

            for k, e, c in zip(
                batch["k"].tolist(),
                per_example_error.tolist(),
                per_example_count.tolist(),
            ):
                by_k_error[k] = by_k_error.get(k, 0.0) + e
                by_k_count[k] = by_k_count.get(k, 0.0) + c

    rmse = (total_error / max(total_count, 1)) ** 0.5
    by_k = {
        k: (by_k_error[k] / max(by_k_count[k], 1)) ** 0.5
        for k in sorted(by_k_error)
    }

    return rmse, by_k


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"device: {DEVICE}\n")

    # --- data ---------------------------------------------------------
    print("preparing data")
    ratings = load_ratings()
    histories = build_histories(ratings)
    train_users, val_users, test_users = split_users(ratings, seed=SEED)

    item_vectors, item_ids = encode_items()
    item_index = build_item_index(item_ids)

    mu = ratings["rating"].mean()
    print(f"  global mean rating: {mu:.4f}")

    # The scaler is fitted on training states only. Fitting it on all
    # users would let information about the test set influence the
    # model's inputs.
    print("  fitting the state scaler")
    from data.splits import truncate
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

    train_set = LifecycleDataset(
        train_users, histories, item_index, scaler,
        sample_targets=True, seed=SEED,
    )
    val_set = LifecycleDataset(
        val_users, histories, item_index, scaler,
        sample_targets=False,
    )
    test_set = LifecycleDataset(
        test_users, histories, item_index, scaler,
        sample_targets=False,
    )

    print(f"  train examples: {len(train_set)}")
    print(f"  val examples:   {len(val_set)}")
    print(f"  test examples:  {len(test_set)}\n")

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate,
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate,
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate,
    )

    # --- model --------------------------------------------------------
    model = ExpertC(
        n_items=len(item_ids),
        item_vectors=item_vectors,
        mu=mu,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model: {n_params:,} trainable parameters\n")

    with torch.no_grad():
        norms = model.item_table.weight.norm(dim=1)
        print(f"  item vector norms: mean {norms.mean():.3f}, "
            f"max {norms.max():.3f}")

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --- training -----------------------------------------------------
    best_val = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        started = time.time()

        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            batch = {key: value.to(DEVICE) for key, value in batch.items()}

            z, bu = model(
                batch["support_items"],
                batch["support_ratings"],
                batch["support_mask"],
            )
            predictions = model.score(z, bu, batch["query_items"])

            loss = masked_mse(
                predictions, batch["query_ratings"], batch["query_mask"]
            )

            # The three lines that make learning happen: clear the old
            # gradients, compute new ones from the loss, then step the
            # parameters in the direction that reduces it.
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            running_loss += loss.item()
            n_batches += 1

        train_rmse = (running_loss / n_batches) ** 0.5
        val_rmse, _ = evaluate(model, val_loader, DEVICE)
        elapsed = time.time() - started

        marker = ""
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            marker = "  *"

        print(f"epoch {epoch:>3}  train {train_rmse:.4f}  "
              f"val {val_rmse:.4f}  ({elapsed:.0f}s){marker}")

    # --- results ------------------------------------------------------
    print("\nrestoring the best epoch by validation error")
    model.load_state_dict(best_state)

    test_rmse, by_k = evaluate(model, test_loader, DEVICE)

    print(f"\ntest RMSE: {test_rmse:.4f}")
    print("\nby truncation length")
    for k in sorted(by_k):
        print(f"  k = {k:>3}: {by_k[k]:.4f}")


if __name__ == "__main__":
    main()