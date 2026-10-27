"""
MovieLens loader, both sizes behind one interface.

Three frames with identical schemas whatever the dataset:

    load_ratings()   user, item, rating, timestamp
    load_users()     user, gender, age, occupation, zip
    load_items()     item, title, genres          (genres pipe-joined)

Everything downstream (features, splits, dataset, the trainer) is therefore
dataset agnostic, and the only thing that differs is the data itself.

Three conversions make ML-100K match ML-1M's conventions:

  age         ML-100K stores the actual age, ML-1M a bracket code. The
              ages are bucketed into ML-1M's seven brackets so E_zero
              receives the same kind of input on both.

  genres      ML-100K stores nineteen binary flags, ML-1M a pipe-joined
              string. The flags are joined so item_text() produces the
              same kind of sentence.

  occupation  ML-100K stores names, ML-1M integer codes. Both have
              twenty one values and get_dummies handles either, so the
              names are kept as they are.

Which dataset is active is module state, set once before any data is read:

    from data.movielens import set_dataset
    set_dataset("ml-100k")

Nothing is located at import time, so importing this module never fails
because a dataset is missing.
"""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
NAMES = ("ml-1m", "ml-100k")

# ML-1M's age bracket codes, from its README:
# 1: under 18, 18: 18-24, 25: 25-34, 35: 35-44, 45: 45-49, 50: 50-55, 56: 56+
AGE_EDGES = [(0, 17, 1), (18, 24, 18), (25, 34, 25), (35, 44, 35),
             (45, 49, 45), (50, 55, 50), (56, 200, 56)]

# The nineteen genre columns of ML-100K's u.item, in the order of u.genre.
GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's",
          "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
          "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
          "War", "Western"]

# Where each dataset's raw files may sit, tried in order. The first entry
# whose marker file exists wins.
LOCATIONS = {
    "ml-1m": [
        Path("/kaggle/input/datasets/mitchellmutangadura/movielens-1m/ml-1m"),
        HERE / "raw" / "ml-1m",
    ],
    "ml-100k": [
        HERE / "raw" / "ml-100k",
    ],
}
MARKER = {"ml-1m": "ratings.dat", "ml-100k": "u.data"}

_ACTIVE = "ml-1m"


# ----------------------------------------------------------------------
# Which dataset
# ----------------------------------------------------------------------

def set_dataset(name):
    """Choose the dataset. Call before any load_* or feature function."""
    global _ACTIVE
    name = str(name).strip().lower()
    if name not in NAMES:
        raise ValueError(f"unknown dataset {name!r}; choose from {NAMES}")
    _ACTIVE = name
    return _ACTIVE


def active_dataset():
    return _ACTIVE


def raw_dir(name=None):
    """Locate the raw files, searching the known locations plus Kaggle."""
    name = name or _ACTIVE
    marker = MARKER[name]

    candidates = list(LOCATIONS[name])
    # Any Kaggle input mount that happens to contain the dataset.
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        candidates += sorted(kaggle.glob(f"*/{name}"))
        candidates += sorted(kaggle.glob(f"*/*/{name}"))
        candidates += sorted(kaggle.glob("*"))

    for path in candidates:
        if (path / marker).exists():
            return path

    raise FileNotFoundError(
        f"{name} not found. Tried:\n  "
        + "\n  ".join(str(p) for p in candidates[:8])
        + f"\nPut the files in {HERE / 'raw' / name}/ "
          f"(expecting {marker})."
    )


def _bracket(age):
    for low, high, code in AGE_EDGES:
        if low <= age <= high:
            return code
    return 56


# ----------------------------------------------------------------------
# The three frames
# ----------------------------------------------------------------------

def load_ratings(name=None):
    """user, item, rating, timestamp. One row per rating."""
    name = name or _ACTIVE
    root = raw_dir(name)

    if name == "ml-1m":
        return pd.read_csv(
            root / "ratings.dat", sep="::", engine="python",
            names=["user", "item", "rating", "timestamp"],
            encoding="latin-1",
        )

    return pd.read_csv(
        root / "u.data", sep="\t", header=None,
        names=["user", "item", "rating", "timestamp"],
        dtype={"user": np.int64, "item": np.int64,
               "rating": np.float32, "timestamp": np.int64},
    )


def load_users(name=None):
    """user, gender, age, occupation, zip. One row per user."""
    name = name or _ACTIVE
    root = raw_dir(name)

    if name == "ml-1m":
        return pd.read_csv(
            root / "users.dat", sep="::", engine="python",
            names=["user", "gender", "age", "occupation", "zip"],
            encoding="latin-1",
        )

    frame = pd.read_csv(
        root / "u.user", sep="|", header=None,
        names=["user", "age", "gender", "occupation", "zip"],
        dtype={"user": np.int64, "age": np.int64, "gender": str,
               "occupation": str, "zip": str},
    )
    frame["age"] = frame["age"].map(_bracket)
    return frame[["user", "gender", "age", "occupation", "zip"]]


def load_items(name=None):
    """item, title, genres. One row per film, genres pipe-joined."""
    name = name or _ACTIVE
    root = raw_dir(name)

    if name == "ml-1m":
        return pd.read_csv(
            root / "movies.dat", sep="::", engine="python",
            names=["item", "title", "genres"],
            encoding="latin-1",
        )

    columns = ["item", "title", "release", "video_release", "url"] + GENRES
    frame = pd.read_csv(root / "u.item", sep="|", header=None,
                        names=columns, encoding="latin-1")

    flags = frame[GENRES].to_numpy(dtype=bool)
    labels = np.array(GENRES)
    frame["genres"] = [
        "|".join(labels[row]) if row.any() else "unknown" for row in flags
    ]
    frame["item"] = frame["item"].astype(np.int64)
    frame["title"] = frame["title"].astype(str)
    return frame[["item", "title", "genres"]]


# ----------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        set_dataset(sys.argv[1])

    print(f"dataset: {active_dataset()}")
    print(f"reading from: {raw_dir()}\n")

    ratings, users, items = load_ratings(), load_users(), load_items()
    print(f"ratings  {len(ratings):,} rows")
    print(f"users    {len(users):,}")
    print(f"items    {len(items):,}")
    print(f"global mean rating: {ratings['rating'].mean():.4f}")

    counts = ratings.groupby("user").size()
    print(f"\nratings per user: min {counts.min()}  "
          f"median {int(counts.median())}  mean {counts.mean():.1f}  "
          f"max {counts.max()}")

    print("\nhow many users survive each truncation:")
    for k in [0, 1, 2, 3, 5, 8, 13, 20, 35, 50, 80]:
        n = int((counts > k).sum())
        print(f"  k = {k:>3}   {n:>5} users  ({100 * n / len(counts):5.1f}%)")

    parts = [pd.get_dummies(users["gender"]), pd.get_dummies(users["age"]),
             pd.get_dummies(users["occupation"]),
             pd.get_dummies(users["zip"].astype(str).str[0])]
    widths = [p.shape[1] for p in parts]
    print(f"\nattribute one-hot width: gender {widths[0]}  age {widths[1]}  "
          f"occupation {widths[2]}  region {widths[3]}  "
          f"=> total {sum(widths)}")

    print(f"\nexample item text: {items['title'].iloc[0]}. "
          f"Genres: {items['genres'].iloc[0].replace('|', ', ')}")
