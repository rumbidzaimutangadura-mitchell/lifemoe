"""
MovieLens-100K loader.

Returns exactly the same three frames, with the same column names and the
same value conventions, as data/movielens.py does for ML-1M. Everything
downstream (features, splits, dataset, the trainer) therefore works
unchanged, and the only thing that differs between the two datasets is the
data itself.

Three conversions are needed to make the schemas match.

  age         ML-100K stores the actual age, ML-1M stores a bracket code.
              The ages are bucketed into ML-1M's seven brackets so that
              E_zero receives the same kind of input on both datasets.

  genres      ML-100K stores nineteen binary flags, ML-1M stores a
              pipe-joined string. The flags are joined back into that
              string so item_text() produces the same kind of sentence.

  occupation  ML-100K stores names, ML-1M stores integer codes. Both have
              twenty one values, and get_dummies handles either, so the
              names are kept as they are.

Download:
    wget https://files.grouplens.org/datasets/movielens/ml-100k.zip
    unzip ml-100k.zip -d data/raw
"""

from pathlib import Path

import numpy as np
import pandas as pd


RAW = Path(__file__).resolve().parent / "raw" / "ml-100k"

# ML-1M's age bracket codes, documented in its README as
# 1: under 18, 18: 18-24, 25: 25-34, 35: 35-44, 45: 45-49,
# 50: 50-55, 56: 56+
AGE_EDGES = [(0, 17, 1), (18, 24, 18), (25, 34, 25), (35, 44, 35),
             (45, 49, 45), (50, 55, 50), (56, 200, 56)]

# The nineteen genre columns of u.item, in the order given by u.genre.
GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's",
          "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
          "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
          "War", "Western"]


def _bracket(age):
    """Map a real age onto ML-1M's bracket code."""
    for low, high, code in AGE_EDGES:
        if low <= age <= high:
            return code
    return 56


def load_ratings(path=None):
    """user, item, rating, timestamp. One row per rating."""
    path = Path(path or RAW) / "u.data"
    frame = pd.read_csv(
        path, sep="\t", header=None,
        names=["user", "item", "rating", "timestamp"],
        dtype={"user": np.int64, "item": np.int64,
               "rating": np.float32, "timestamp": np.int64},
    )
    return frame


def load_users(path=None):
    """user, gender, age, occupation, zip. One row per user."""
    path = Path(path or RAW) / "u.user"
    frame = pd.read_csv(
        path, sep="|", header=None,
        names=["user", "age", "gender", "occupation", "zip"],
        dtype={"user": np.int64, "age": np.int64, "gender": str,
               "occupation": str, "zip": str},
    )
    # Bucket the age so the one-hot width matches ML-1M.
    frame["age"] = frame["age"].map(_bracket)
    # Column order to match ML-1M, though nothing downstream depends on it.
    return frame[["user", "gender", "age", "occupation", "zip"]]


def load_items(path=None):
    """item, title, genres. One row per film, genres pipe-joined."""
    path = Path(path or RAW) / "u.item"
    columns = (["item", "title", "release", "video_release", "url"] + GENRES)
    frame = pd.read_csv(
        path, sep="|", header=None, names=columns,
        encoding="latin-1",
    )

    flags = frame[GENRES].to_numpy(dtype=bool)
    names = np.array(GENRES)
    frame["genres"] = [
        "|".join(names[row]) if row.any() else "unknown" for row in flags
    ]

    frame["item"] = frame["item"].astype(np.int64)
    frame["title"] = frame["title"].astype(str)
    return frame[["item", "title", "genres"]]


if __name__ == "__main__":
    ratings = load_ratings()
    users = load_users()
    items = load_items()

    print(f"ratings  {len(ratings):,} rows")
    print(f"users    {len(users):,}")
    print(f"items    {len(items):,}")
    print(f"global mean rating: {ratings['rating'].mean():.4f}")
    print(f"rating sd (the predict-the-mean floor): "
          f"{ratings['rating'].std():.4f}")

    counts = ratings.groupby("user").size()
    print(f"\nratings per user: min {counts.min()}  "
          f"median {int(counts.median())}  mean {counts.mean():.1f}  "
          f"max {counts.max()}")

    print("\nhow many users survive each truncation:")
    for k in [0, 1, 2, 3, 5, 8, 13, 20, 35, 50, 80]:
        n = int((counts > k).sum())
        print(f"  k = {k:>3}   {n:>4} users  ({100 * n / len(counts):5.1f}%)")

    print("\nattribute one-hot width:")
    parts = [pd.get_dummies(users["gender"]),
             pd.get_dummies(users["age"]),
             pd.get_dummies(users["occupation"]),
             pd.get_dummies(users["zip"].astype(str).str[0])]
    widths = [p.shape[1] for p in parts]
    print(f"  gender {widths[0]}  age {widths[1]}  "
          f"occupation {widths[2]}  region {widths[3]}  "
          f"=> total {sum(widths)}")
    print("  (ML-1M is 2 + 7 + 21 + 10 = 40)")

    print(f"\nexample item text: {items['title'].iloc[0]}. "
          f"Genres: {items['genres'].iloc[0].replace('|', ', ')}")