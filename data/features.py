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



"""

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from data.movielens import load_users, load_items, active_dataset
except ImportError:
    from movielens import load_users, load_items, active_dataset


# Where computed features are cached: one directory per dataset, so the
# item vectors of ML-1M and ML-100K can never be mistaken for each other.
# Resolved lazily, because the active dataset is chosen at run time.

def cache_dir():
    path = Path(__file__).resolve().parent / "processed" / active_dataset()
    path.mkdir(parents=True, exist_ok=True)
    return path


def item_vectors_path():
    return cache_dir() / "item_vectors.npy"


def item_ids_path():
    return cache_dir() / "item_ids.npy"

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
    first.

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

    Returns 1.0 for every MovieLens user, since the dataset has no missing values.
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
    
    vectors_path, ids_path = item_vectors_path(), item_ids_path()

    if vectors_path.exists() and not force:
        vectors = np.load(vectors_path)
        item_ids = np.load(ids_path)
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

    np.save(vectors_path, vectors)
    np.save(ids_path, item_ids)
    print(f"saved to {vectors_path}")

    return vectors, item_ids


# ----------------------------------------------------------------------
# Lifecycle state  ->  s_u
# ----------------------------------------------------------------------

# One day, in seconds. MovieLens timestamps are in seconds since 1970.
DAY = 86400.0


def lifecycle_state(support, predict_time, completeness=1.0):
    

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

    states_arr = np.array(states)
    print("\n  age (days):     "
          f"min {states_arr[:,1].min():.2f}  "
          f"median {np.median(states_arr[:,1]):.2f}  "
          f"max {states_arr[:,1].max():.2f}")
    print("  recency (days): "
          f"min {states_arr[:,2].min():.2f}  "
          f"median {np.median(states_arr[:,2]):.2f}  "
          f"max {states_arr[:,2].max():.2f}")