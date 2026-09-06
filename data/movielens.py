"""
Loading MovieLens-1M.

Three files, all '::' separated with no header row:
  ratings.dat  user::item::rating::timestamp
  users.dat    user::gender::age::occupation::zip
  movies.dat   item::title::genres
"""

from pathlib import Path
import pandas as pd


def _find_data():
    """
    Locate the MovieLens files.

    The data sits in different places depending on where the code runs,
    so we try each known location and use the first that exists.
    """
    candidates = [
        # On Kaggle, attached as a dataset
        Path("/kaggle/input/datasets/mitchellmutangadura/movielens-1m/ml-1m"),
        # On the laptop, unzipped into the project
        Path(__file__).resolve().parent / "raw" / "ml-1m",
    ]

    for path in candidates:
        if (path / "ratings.dat").exists():
            return path

    raise FileNotFoundError(
        "MovieLens-1M not found. Tried:\n  "
        + "\n  ".join(str(p) for p in candidates)
    )


RAW = _find_data()


def load_ratings():
    """The interactions: who rated what, how highly, and when."""
    df = pd.read_csv(
        RAW / "ratings.dat",
        sep="::",
        engine="python",          # the C parser cannot handle '::'
        names=["user", "item", "rating", "timestamp"],
        encoding="latin-1",
    )
    return df


def load_users():
    """Registration attributes. This is what Expert A reads."""
    df = pd.read_csv(
        RAW / "users.dat",
        sep="::",
        engine="python",
        names=["user", "gender", "age", "occupation", "zip"],
        encoding="latin-1",
    )
    return df


def load_items():
    """Titles and genres, which the sentence encoder turns into vectors."""
    df = pd.read_csv(
        RAW / "movies.dat",
        sep="::",
        engine="python",
        names=["item", "title", "genres"],
        encoding="latin-1",       # accented titles are not valid UTF-8
    )
    return df


if __name__ == "__main__":
    # Runs only when this file is executed directly, not when imported.
    print("reading from:", RAW, "\n")

    ratings = load_ratings()
    users = load_users()
    items = load_items()

    print("ratings:", ratings.shape)
    print(ratings.head(), "\n")

    print("users:", users.shape)
    print(users.head(), "\n")

    print("items:", items.shape)
    print(items.head())

    # How many ratings does each user have?
    # groupby("user") splits the table into one group per user;
    # .size() counts the rows in each group.
    counts = ratings.groupby("user").size()

    print("\nratings per user")
    print("  minimum:", counts.min())
    print("  median: ", counts.median())
    print("  mean:   ", round(counts.mean(), 1))
    print("  maximum:", counts.max())

    # How many users fall in each band of the lifecycle?
    # (counts >= lo) & (counts <= hi) gives a column of True/False;
    # .sum() counts the Trues.
    n = len(counts)
    for lo, hi in [(1, 5), (6, 20), (21, 50), (51, 200), (201, 10000)]:
        in_band = ((counts >= lo) & (counts <= hi)).sum()
        print(f"  {lo:>4}-{hi:<5} ratings: {in_band:>5} users "
              f"({100 * in_band / n:.1f}%)")