"""
Turning truncated histories into batches PyTorch can read.

A batch is a stack of examples, and PyTorch wants every example in a stack
to be the same shape. Ours are not: one user is presented with 3 ratings
in their support, another with 50. The usual answer is padding — every
support is stretched to the length of the longest in the batch, and a mask
records which entries are real.

Two curriculum modes:

  "pairs"   every (user, k) combination is an example. One pass covers
            every user at every phase, which gives a large epoch and
            guarantees coverage.

  "sample"  one example per user per epoch, with k drawn afresh each
            time. Smaller epochs, and a user is seen at different phases
            across epochs rather than within one.

Both expose one set of parameters to every phase, which is what the
curriculum is for. "pairs" is the default because it gives more examples
per pass and makes coverage deterministic.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from data.splits import truncate, usable_k_values
    from data.features import lifecycle_state
except ImportError:
    from splits import truncate, usable_k_values
    from features import lifecycle_state


class LifecycleDataset(Dataset):

    def __init__(self, users, histories, item_index, attributes,
                 user_row, scaler=None, sample_targets=True,
                 mode="pairs", seed=0):
        """
        users           which users this split contains
        histories       the dictionary of per-user rating tables
        item_index      maps an item id to a row in the item table
        attributes      the one-hot attribute matrix, one row per user
        user_row        maps a user id to a row in that matrix
        scaler          fitted StateScaler, or None to leave state raw
        sample_targets  True during training, False at evaluation
        mode            "pairs" or "sample"
        """
        self.users = list(users)
        self.histories = histories
        self.item_index = item_index
        self.attributes = attributes
        self.user_row = user_row
        self.scaler = scaler
        self.sample_targets = sample_targets
        self.mode = mode
        self.rng = np.random.default_rng(seed)

        if mode == "pairs":
            self.pairs = [
                (user, k)
                for user in self.users
                for k in usable_k_values(histories[user])
            ]
        elif mode == "sample":
            self.pairs = None
        else:
            raise ValueError(f"unknown mode: {mode}")

    def __len__(self):
        return len(self.users) if self.mode == "sample" else len(self.pairs)

    def __getitem__(self, i):
        if self.mode == "sample":
            user = self.users[i]
            # A fresh k each time the example is drawn, so the same user
            # appears at different phases across epochs.
            options = usable_k_values(self.histories[user])
            k = int(self.rng.choice(options))
        else:
            user, k = self.pairs[i]

        history = self.histories[user]

        rng = self.rng if self.sample_targets else None
        support, query = truncate(history, k, rng=rng)

        predict_time = query["timestamp"].iloc[0]
        state = lifecycle_state(support, predict_time)
        if self.scaler is not None:
            state = self.scaler.transform(state.reshape(1, -1))[0]

        support_items = np.array(
            [self.item_index[int(i)] for i in support["item"]],
            dtype=np.int64,
        )
        query_items = np.array(
            [self.item_index[int(i)] for i in query["item"]],
            dtype=np.int64,
        )

        return {
            "support_items": torch.from_numpy(support_items),
            "support_ratings": torch.tensor(
                support["rating"].to_numpy(), dtype=torch.float32
            ),
            "query_items": torch.from_numpy(query_items),
            "query_ratings": torch.tensor(
                query["rating"].to_numpy(), dtype=torch.float32
            ),
            "attributes": torch.from_numpy(
                self.attributes[self.user_row[user]]
            ),
            "state": torch.from_numpy(
                np.asarray(state, dtype=np.float32)
            ),
            "k": k,
        }


def collate(batch):
    """
    Stack a list of examples into padded tensors.

    Supports and queries vary in length, so each is padded to the longest
    in this batch and accompanied by a mask holding 1 where an entry is
    real and 0 where it is padding. Every sum over a support multiplies by
    the mask first, so the padding contributes nothing.
    """
    size = len(batch)
    max_support = max(1, max(len(b["support_items"]) for b in batch))
    max_query = max(len(b["query_items"]) for b in batch)
    n_attributes = batch[0]["attributes"].shape[0]

    support_items = torch.zeros(size, max_support, dtype=torch.long)
    support_ratings = torch.zeros(size, max_support)
    support_mask = torch.zeros(size, max_support)

    query_items = torch.zeros(size, max_query, dtype=torch.long)
    query_ratings = torch.zeros(size, max_query)
    query_mask = torch.zeros(size, max_query)

    attributes = torch.zeros(size, n_attributes)
    states = torch.zeros(size, 4)
    ks = torch.zeros(size, dtype=torch.long)

    for i, b in enumerate(batch):
        ns = len(b["support_items"])
        nq = len(b["query_items"])

        if ns > 0:
            support_items[i, :ns] = b["support_items"]
            support_ratings[i, :ns] = b["support_ratings"]
            support_mask[i, :ns] = 1.0

        query_items[i, :nq] = b["query_items"]
        query_ratings[i, :nq] = b["query_ratings"]
        query_mask[i, :nq] = 1.0

        attributes[i] = b["attributes"]
        states[i] = b["state"]
        ks[i] = b["k"]

    return {
        "support_items": support_items,
        "support_ratings": support_ratings,
        "support_mask": support_mask,
        "query_items": query_items,
        "query_ratings": query_ratings,
        "query_mask": query_mask,
        "attributes": attributes,
        "state": states,
        "k": ks,
    }


def build_item_index(item_ids):
    """
    Map each item id to a row number in the item table.

    MovieLens ids run to 3952 but only 3883 films exist, so the ids are
    not contiguous and cannot be used as positions directly.
    """
    return {int(item_id): i for i, item_id in enumerate(item_ids)}


def build_user_row(user_ids):
    """Map each user id to a row number in the attribute matrix."""
    return {int(user_id): i for i, user_id in enumerate(user_ids)}