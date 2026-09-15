"""
Turning truncated histories into batches PyTorch can read.

A batch is a stack of examples, and PyTorch wants every example in a stack
to be the same shape. Our examples are not: one user is presented with 3
ratings in their support, another with 50. The usual answer is padding —
every support is stretched to the length of the longest in the batch, and
a mask records which entries are real.

One example is a (user, k) pair:

  support   the first k ratings, what the model may read
  query     up to ten later ratings, what it is scored on
  state     the four gate features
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
    """
    One entry per (user, truncation length) pair.

    A user with 96 ratings can be cut at every k, so they appear about ten
    times in the dataset, once per phase of their lifecycle. This is what
    exposes one set of parameters to every phase during training.

    sample_targets  True during training, so a different subset of a
                    user's later ratings is scored each epoch and most of
                    the data eventually contributes. False at evaluation,
                    so the same targets are scored every time and the
                    numbers are comparable between runs.
    """

    def __init__(self, users, histories, item_index, scaler=None,
                 sample_targets=True, seed=0):
        self.histories = histories
        self.item_index = item_index
        self.scaler = scaler
        self.sample_targets = sample_targets
        self.rng = np.random.default_rng(seed)

        # Every (user, k) pair that leaves enough ratings to score on.
        self.pairs = []
        for user in users:
            for k in usable_k_values(histories[user]):
                self.pairs.append((user, k))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        user, k = self.pairs[i]
        history = self.histories[user]

        rng = self.rng if self.sample_targets else None
        support, query = truncate(history, k, rng=rng)

        predict_time = query["timestamp"].iloc[0]
        state = lifecycle_state(support, predict_time)
        if self.scaler is not None:
            state = self.scaler.transform(state.reshape(1, -1))[0]

        # Item ids are not contiguous, so they are mapped to row numbers
        # in the item table before being handed to the model.
        support_items = np.array(
            [self.item_index[i] for i in support["item"]], dtype=np.int64
        )
        query_items = np.array(
            [self.item_index[i] for i in query["item"]], dtype=np.int64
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
            "state": torch.from_numpy(np.asarray(state, dtype=np.float32)),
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
    max_support = max(len(b["support_items"]) for b in batch)
    max_query = max(len(b["query_items"]) for b in batch)

    # max_support is zero when every example in the batch is k = 0.
    max_support = max(max_support, 1)

    support_items = torch.zeros(size, max_support, dtype=torch.long)
    support_ratings = torch.zeros(size, max_support)
    support_mask = torch.zeros(size, max_support)

    query_items = torch.zeros(size, max_query, dtype=torch.long)
    query_ratings = torch.zeros(size, max_query)
    query_mask = torch.zeros(size, max_query)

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

        states[i] = b["state"]
        ks[i] = b["k"]

    return {
        "support_items": support_items,
        "support_ratings": support_ratings,
        "support_mask": support_mask,
        "query_items": query_items,
        "query_ratings": query_ratings,
        "query_mask": query_mask,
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