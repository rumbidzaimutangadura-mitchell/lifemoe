"""
Features.

Three things the model needs that are not ratings:

  a_u   the user's registration record, one-hot encoded. Expert A reads
        this, and it is all that exists at k = 0.

  E     a vector per item, produced by a pretrained sentence encoder from
        the title and genres. Every expert scores against this table, so
        their outputs are comparable.

  s_u   a description of how much evidence the system holds about a user.
        The gate reads this, and nothing else.


DESIGN DECISIONS
----------------

These four choices are not forced by the method and should be stated in
the experimental section of the paper.

1. Zip codes are reduced to their first digit.
   MovieLens records a full five-digit zip for each user, which takes
   thousands of distinct values and cannot be one-hot encoded without
   producing a vector wider than the number of users. Only the first
   digit is kept, corresponding to a broad postal region of the United
   States, which gives ten columns. Together with gender, age band and
   occupation the attribute vector is roughly forty dimensions.

2. Profile completeness is constant on this dataset.
   The gate reads four features, one of which is the proportion of
   registration fields a user has filled in. Every MovieLens user has all
   four fields present, so this feature is 1.0 for everyone and carries no
   information. The scaler detects the zero variance and leaves it
   unscaled rather than dividing by zero, so nothing breaks, but the gate
   has three informative inputs on this dataset rather than four. The
   feature is retained because it is informative wherever registration
   records are incomplete, and because removing it would make the gate's
   input differ between datasets.

3. Prediction time is taken from the target rating.
   Two of the gate's features are elapsed times, and an elapsed time needs
   a point to measure from. A deployed system always knows the current
   time, but MovieLens is a static file with no clock and no registration
   dates, so a reference must be chosen. We use the timestamp of the
   rating being predicted. This reveals when a user was active, not what
   they thought of anything, and it mirrors the deployed case where the
   time of a request is always known. The alternative, fixing a single
   reference for the whole dataset, would make recency meaningless for
   any user whose activity ended early.

4. Item vectors are computed once and cached.
   Encoding is the only slow step in the pipeline: a few minutes on a CPU,
   seconds on a GPU. The result is written to data/processed/, which is
   excluded from version control because computed data does not belong in
   a code repository. A consequence is that a fresh environment, such as a
   new Kaggle session, encodes again on first use. This is quick on a GPU
   and the result is reused for the rest of that session.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from movielens import load_users, load_items


# Where computed features are cached. Excluded from version control.
PROCESSED = Path(__file__).resolve().parent / "processed"
PROCESSED.mkdir(exist_ok=True)

ITEM_VECTORS = PROCESSED / "item_vectors.npy"
ITEM_IDS = PROCESSED / "item_ids.npy"

# The encoder to use. Small, fast, and produces 384-dimensional vectors.
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


# ----------------------------------------------------------------------
# User attributes  ->  a_u
# ----------------------------------------------------------------------

def build_user_attributes(users=None):
    """
    Turn each user's registration record into a fixed-length vector.

    Gender, age band and occupation are small categorical sets and are
    one-hot encoded directly. The zip code is reduced to its first digit
    first; see decision 1 at the top of this file.

    Returns
      matrix    an array with one row per user
      user_ids  which user each row belongs to
      names     what each column means, for inspection later
    """
    if users is None:
        users = load_users()

    # The zip is stored as text because of leading zeros, so the first
    # character can be taken directly.
    users = users.copy()
    users["region"] = users["zip"].astype(str).str[0]

    # get_dummies turns a categorical column into one column per value,
    # holding 1 where the row has that value and 0 elsewhere.
    parts = [
        pd.get_dummies(users["gender"], prefix="gender"),
        pd.get_dummies(users["age"], prefix="age"),
        pd.get_dummies(users["occupation"], prefix="occ"),
        pd.get_dummies(users["region"], prefix="region"),
    ]

    frame = pd.concat(parts, axis=1)

    matrix = frame.to_numpy(dtype=np.float32)
    user_ids = users["user"].to_numpy()
    names = list(frame.columns)

    return matrix, user_ids, names


def profile_completeness(users=None):
    """
    The proportion of registration fields each user has filled in.

    Returns 1.0 for every MovieLens user, since the dataset has no missing
    values; see decision 2 at the top of this file. The function exists so
    that a dataset with incomplete records can be substituted without
    changing anything that calls it.
    """
    if users is None:
        users = load_users()

    fields = ["gender", "age", "occupation", "zip"]
    present = users[fields].notna().sum(axis=1)
    return dict(zip(users["user"], present / len(fields)))


# ----------------------------------------------------------------------
# Item text  ->  E
# ----------------------------------------------------------------------

def item_text(items):
    """
    The string given to the encoder for each film.

    Title and genres together, with the pipes replaced by commas so the
    genres read as a list rather than as one long token.
    """
    titles = items["title"]
    genres = items["genres"].str.replace("|", ", ", regex=False)
    return (titles + ". Genres: " + genres).tolist()


def encode_items(items=None, force=False):
    """
    Produce a vector for every film and save it.

    The only slow step in the pipeline; see decision 4 at the top of this
    file. Set force=True to encode again, for instance after changing the
    encoder or the text format.
    """
    if ITEM_VECTORS.exists() and not force:
        vectors = np.load(ITEM_VECTORS)
        item_ids = np.load(ITEM_IDS)
        print(f"loaded cached item vectors: {vectors.shape}")
        return vectors, item_ids

    if items is None:
        items = load_items()

    # Imported here rather than at the top of the file, so that the rest
    # of the module works without the encoder installed.
    from sentence_transformers import SentenceTransformer

    print(f"encoding {len(items)} items with {ENCODER}")
    model = SentenceTransformer(ENCODER)

    texts = item_text(items)
    vectors = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    item_ids = items["item"].to_numpy()

    np.save(ITEM_VECTORS, vectors)
    np.save(ITEM_IDS, item_ids)
    print(f"saved to {ITEM_VECTORS}")

    return vectors, item_ids


# ----------------------------------------------------------------------
# Lifecycle state  ->  s_u
# ----------------------------------------------------------------------

# One day, in seconds. MovieLens timestamps are in seconds since 1970.
DAY = 86400.0


def lifecycle_state(support, predict_time, completeness=1.0):
    """
    Describe how much evidence the system holds about a user.

    This is what the gate reads. It says nothing about the user's tastes,
    only about the quantity, age and completeness of what is known, which
    keeps the weighting decision separate from the personalisation the
    experts perform.

    support       the ratings the model is allowed to read
    predict_time  when the prediction is being made; see decision 3 at the
                  top of this file
    completeness  the proportion of registration fields filled in. Always
                  1.0 on MovieLens; see decision 2

    Returns four numbers:
      0  log(1 + k), the number of ratings on a logarithmic scale. The
         logarithm is used because the step from one rating to five
         changes what the system knows far more than the step from one
         hundred to one hundred and four, and a raw count would treat the
         two as equal.
      1  days since the first rating, which distinguishes a new account
         from a dormant one holding the same number of ratings
      2  days since the most recent rating, which discounts a history that
         is long but stale
      3  the proportion of registration fields completed. Constant on this
         dataset and therefore uninformative here; see decision 2.
    """
    k = len(support)

    if k == 0:
        # Nothing has been observed, so the two elapsed times have no
        # value to take. Zero is as good as anything, and the gate can
        # learn what it means because k = 0 always accompanies it.
        age_days = 0.0
        recency_days = 0.0
    else:
        first = support["timestamp"].min()
        last = support["timestamp"].max()
        age_days = (predict_time - first) / DAY
        recency_days = (predict_time - last) / DAY

    return np.array(
        [np.log1p(k), age_days, recency_days, completeness],
        dtype=np.float32,
    )


class StateScaler:
    """
    Standardise the state features.

    The four features are on wildly different scales: log(1 + k) is a small
    number, days since the first rating can be in the hundreds. A network
    reads them together, so they must be brought to comparable ranges or
    the larger ones dominate.

    The mean and standard deviation are computed once on the training set
    and then applied unchanged. They become part of the model: recomputing
    them on different data would change the gate's behaviour, so they are
    saved and loaded alongside the weights.
    """

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, states):
        """states: an array with one row per observed state."""
        states = np.asarray(states, dtype=np.float32)
        self.mean = states.mean(axis=0)
        self.std = states.std(axis=0)
        # A feature that never varies has zero spread, and dividing by it
        # would produce infinities. Profile completeness is such a feature
        # on this dataset; see decision 2.
        self.std[self.std < 1e-6] = 1.0
        return self

    def transform(self, states):
        states = np.asarray(states, dtype=np.float32)
        return (states - self.mean) / self.std

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        scaler = cls()
        scaler.mean = data["mean"]
        scaler.std = data["std"]
        return scaler


if __name__ == "__main__":
    from splits import build_histories, split_users, truncate, K_VALUES
    from movielens import load_ratings

    # --- user attributes ---------------------------------------------
    print("user attributes")
    attrs, user_ids, names = build_user_attributes()
    print(f"  matrix: {attrs.shape}")
    print(f"  {len(names)} columns, first eight: {names[:8]}")
    print(f"  user {user_ids[0]} has {int(attrs[0].sum())} fields set")

    completeness = profile_completeness()
    values = set(completeness.values())
    print(f"  completeness takes {len(values)} distinct value(s): {values}\n")

    # --- item vectors -------------------------------------------------
    print("item vectors")
    vectors, item_ids = encode_items()
    print(f"  matrix: {vectors.shape}")
    items = load_items()
    print(f"  example text: {item_text(items)[0]}\n")

    # --- lifecycle state ----------------------------------------------
    print("lifecycle state")
    ratings = load_ratings()
    histories = build_histories(ratings)
    train, _, _ = split_users(ratings)

    user = train[0]
    history = histories[user]

    for k in [0, 3, 20]:
        result = truncate(history, k)
        if result is None:
            continue
        support, query = result
        predict_time = query["timestamp"].iloc[0]
        state = lifecycle_state(support, predict_time)
        print(f"  k = {k:>2}: log(1+k)={state[0]:.2f}  "
              f"age={state[1]:.0f}d  recency={state[2]:.0f}d  "
              f"complete={state[3]:.1f}")

    # --- the scaler ---------------------------------------------------
    print("\nfitting the scaler on a sample of training states")
    states = []
    for u in train[:500]:
        h = histories[u]
        for k in K_VALUES:
            result = truncate(h, k)
            if result is None:
                continue
            support, query = result
            states.append(
                lifecycle_state(support, query["timestamp"].iloc[0])
            )

    scaler = StateScaler().fit(states)
    print(f"  fitted on {len(states)} states")
    print(f"  mean: {np.round(scaler.mean, 2)}")
    print(f"  std:  {np.round(scaler.std, 2)}")
    print("  note: the fourth standard deviation is 1.0 by substitution, "
          "not measurement")