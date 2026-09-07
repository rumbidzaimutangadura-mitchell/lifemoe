"""
Splits and truncation.

Two jobs:

  1. Divide users into train, validation and test. The split is by user,
     so a test user never appears during training and is genuinely unseen
     when we serve them.

  2. Truncate a user's history. Given a user and a length k, return the
     first k ratings they gave (the support) and some of the ratings that
     came after (the query). The model reads the support and is scored on
     the query, so a rating is never predicted from a history that already
     contains it.
"""

import numpy as np
import pandas as pd

from movielens import load_ratings


# The truncation lengths we draw from during training.
# Dense at the low end, where the few-shot condition lives, and sparse at
# the high end, where the difference between 50 and 80 ratings is small.
K_VALUES = [0, 1, 2, 3, 5, 8, 13, 20, 35, 50, 80]

# How many of a user's later ratings to score against. This is a maximum;
# a user with fewer remaining supplies fewer.
MAX_TARGETS = 10

# Below this many targets the loss is too noisy to be useful, so the
# example is skipped.
MIN_TARGETS = 2


def split_users(ratings, seed=42, val_frac=0.10, test_frac=0.20):
    """
    Divide the users into three disjoint groups.

    Returns three arrays of user ids. A user appears in exactly one.

    The seed fixes the split, so every experiment sees the same users and
    results remain comparable between runs.
    """
    users = ratings["user"].unique()

    # A random number generator with a fixed starting point. Same seed,
    # same shuffle, every time.
    rng = np.random.default_rng(seed)
    rng.shuffle(users)

    n = len(users)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)

    test = users[:n_test]
    val = users[n_test:n_test + n_val]
    train = users[n_test + n_val:]

    return train, val, test


def build_histories(ratings):
    """
    Reorganise the ratings table into one entry per user.

    Returns a dictionary mapping each user id to their ratings, sorted by
    time. Sorting matters: MovieLens does not guarantee that a user's rows
    arrive in chronological order, and 'the first k ratings' is meaningless
    unless we impose that order ourselves.

    Each value is a DataFrame with columns: item, rating, timestamp.
    """
    ordered = ratings.sort_values(["user", "timestamp"])

    histories = {}
    for user, group in ordered.groupby("user"):
        # reset_index so each user's ratings are numbered from 0, which
        # makes slicing by position straightforward below.
        histories[user] = group[["item", "rating", "timestamp"]].reset_index(
            drop=True
        )

    return histories


def truncate(history, k, max_targets=MAX_TARGETS, rng=None):
    """
    Split one user's history at position k.

    history      a DataFrame of that user's ratings, sorted by time
    k            how many ratings the model is allowed to read
    max_targets  the most targets to return
    rng          a random generator, if the targets should be sampled

    Returns (support, query), both DataFrames.

    support is the first k ratings. query is drawn from the ratings that
    came after the kth, so the two never overlap.

    Returns None if too few ratings remain to score against.
    """
    n = len(history)

    # Not enough ratings to cut here and still leave targets.
    if n - k < MIN_TARGETS:
        return None

    # .iloc slices by position rather than by label.
    support = history.iloc[:k]
    remaining = history.iloc[k:]

    if len(remaining) <= max_targets:
        query = remaining
    elif rng is None:
        # Deterministic: take the earliest ones. Used at evaluation, so
        # that the same targets are scored every time.
        query = remaining.iloc[:max_targets]
    else:
        # Sampled: a different subset each epoch, so that over training
        # most of a user's ratings are eventually used.
        idx = rng.choice(len(remaining), size=max_targets, replace=False)
        query = remaining.iloc[np.sort(idx)]

    return support, query


def usable_k_values(history, k_values=K_VALUES):
    """
    Which truncation lengths are possible for this user.

    A user with 25 ratings cannot be cut at k = 80, and cutting at k = 20
    leaves only 5 ratings to score against. This returns the values of k
    that leave at least MIN_TARGETS behind.
    """
    n = len(history)
    return [k for k in k_values if n - k >= MIN_TARGETS]


# ----------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------

def _check_no_leakage(histories, n_users=200, seed=0):
    """
    Verify that no target ever appears in its own support.

    This is the failure that would inflate every result in the paper
    without producing an error message, so it is worth testing directly
    rather than trusting the code to be correct.
    """
    rng = np.random.default_rng(seed)
    users = list(histories.keys())[:n_users]

    checked = 0
    for user in users:
        history = histories[user]
        for k in usable_k_values(history):
            result = truncate(history, k, rng=rng)
            if result is None:
                continue

            support, query = result

            # The items in each set, as Python sets so we can intersect.
            support_items = set(support["item"])
            query_items = set(query["item"])

            overlap = support_items & query_items
            if overlap:
                raise AssertionError(
                    f"leak: user {user}, k={k}, items {overlap}"
                )

            # The support must be exactly the first k ratings.
            assert len(support) == k, f"support is {len(support)}, expected {k}"

            # Every target must come after every support rating in time.
            if k > 0 and len(query) > 0:
                latest_support = support["timestamp"].max()
                earliest_query = query["timestamp"].min()
                assert earliest_query >= latest_support, (
                    f"user {user}, k={k}: a target predates the support"
                )

            checked += 1

    print(f"  checked {checked} (user, k) pairs, no leakage found")


if __name__ == "__main__":
    ratings = load_ratings()

    print("building histories...")
    histories = build_histories(ratings)
    print(f"  {len(histories)} users\n")

    print("splitting users...")
    train, val, test = split_users(ratings)
    print(f"  train: {len(train)}")
    print(f"  val:   {len(val)}")
    print(f"  test:  {len(test)}")

    # The three groups must not overlap.
    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val) & set(test)) == 0
    print("  no user appears in more than one group\n")

    print("checking truncation...")
    _check_no_leakage(histories)
    print()

    # A worked example, so the mechanism is visible rather than abstract.
    user = train[0]
    history = histories[user]
    print(f"user {user} has {len(history)} ratings")
    print(f"  usable k values: {usable_k_values(history)}\n")

    for k in [0, 2, 5]:
        result = truncate(history, k)
        if result is None:
            continue
        support, query = result
        print(f"  k = {k}: support {len(support)}, query {len(query)}")
        if k > 0:
            print(f"    support items: {list(support['item'])}")
        print(f"    query items:   {list(query['item'])}")
        print()

    # How many training examples the curriculum yields in one pass.
    total = sum(len(usable_k_values(histories[u])) for u in train)
    print(f"one epoch over the training users gives {total} examples")
    print(f"  from {len(train)} users, an average of "
          f"{total / len(train):.1f} truncations each")