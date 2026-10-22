"""
Build a standalone pipeline for another dataset.

Nothing in data/ or train_hetero.py is modified. This copies them into a
separate package and swaps the loader, so each dataset has its own set of
scripts and your MovieLens-1M results cannot be affected by anything you
do to the others.

    python make_dataset_variant.py ml100k  data/movielens100k.py
    python make_dataset_variant.py bx      data/bookcrossing.py

Each run produces:

    data_<name>/          a copy of data/, with movielens.py replaced by
                          the new loader, so every internal import still
                          works unchanged
    data_<name>/processed/ its own feature cache, kept separate from yours
    train_<name>.py       a copy of train_hetero.py importing data_<name>

Then train with the new script instead of train_hetero.py:

    python train_ml100k.py --entropy 0 --band-strength 3 --seed 0 \
        --tag ml100k_final_s0

models/ is shared and never touched, and results/ is shared, which is why
every tag should carry the dataset prefix.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Dataset-specific edits applied to the copied package. Each entry is
# (file, pattern to find, replacement). An entry that does not match
# stops the script rather than producing a half-configured copy.
EDITS = {
    "bx": [
        ("splits.py",
         r"^K_VALUES\s*=\s*\[.*?\]$",
         "# Book-Crossing has no timestamps, so no truncation above zero\n"
         "# corresponds to a state a user actually occupied.\n"
         "K_VALUES = [0]"),
        ("features.py",
         r'^(\s*)fields\s*=\s*\["gender",\s*"age",\s*"occupation",\s*"zip"\]$',
         r'\1# Book-Crossing has no gender and no occupation.\n'
         r'\1fields = ["age", "zip"]'),
    ],
}


def rewrite_imports(text, name):
    """data.foo -> data_<name>.foo, in every import form used."""
    text = re.sub(r"\bfrom\s+data\.", f"from data_{name}.", text)
    text = re.sub(r"\bimport\s+data\.", f"import data_{name}.", text)
    text = re.sub(r"\bfrom\s+data\s+import\b", f"from data_{name} import", text)
    return text


def apply_edits(package, name):
    for filename, pattern, replacement in EDITS.get(name, []):
        path = package / filename
        if not path.exists():
            sys.exit(f"  ERROR: {path} not found, cannot apply its edit")
        text = path.read_text()
        new_text, count = re.subn(pattern, replacement, text,
                                  flags=re.MULTILINE)
        if count == 0:
            sys.exit(
                f"  ERROR: pattern not found in {filename}:\n"
                f"         {pattern}\n"
                f"         The file differs from what this script expects. "
                f"Edit data_{name}/{filename} by hand instead.")
        path.write_text(new_text)
        print(f"  edited  data_{name}/{filename}  ({count} change)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", help="short dataset name, e.g. ml100k or bx")
    p.add_argument("loader", help="path to the loader, e.g. data/bookcrossing.py")
    p.add_argument("--trainer", default="train_hetero.py")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing variant")
    args = p.parse_args()

    name = args.name.strip().lower()
    source = ROOT / "data"
    loader = ROOT / args.loader
    trainer = ROOT / args.trainer
    package = ROOT / f"data_{name}"
    new_trainer = ROOT / f"train_{name}.py"

    for path in (source, loader, trainer):
        if not path.exists():
            sys.exit(f"ERROR: {path} not found. Run this from the repo root.")

    if package.exists():
        if not args.force:
            sys.exit(f"ERROR: {package} already exists. Use --force to rebuild.")
        shutil.rmtree(package)

    # 1. copy the package, leaving the original untouched
    shutil.copytree(
        source, package,
        ignore=shutil.ignore_patterns(
            "processed", "raw", "__pycache__", "*.pyc",
            # the loaders live in data/ only as sources; the chosen one is
            # copied in below as movielens.py, and the copy should not
            # carry the others around
            "movielens100k.py", "bookcrossing.py", "datasets.py"))
    print(f"copied  data/  ->  data_{name}/")

    # 2. swap in the loader, keeping the name movielens.py so that every
    #    internal import inside the package continues to resolve
    shutil.copy2(loader, package / "movielens.py")
    print(f"  loader  {loader.name}  ->  data_{name}/movielens.py")

    # 3. its own raw and cache folders
    (package / "raw").mkdir(exist_ok=True)
    (package / "processed").mkdir(exist_ok=True)

    # 4. rewrite imports inside the copied package
    for path in sorted(package.glob("*.py")):
        path.write_text(rewrite_imports(path.read_text(), name))
    print(f"  rewrote imports inside data_{name}/")

    # 5. dataset-specific edits
    apply_edits(package, name)

    # 6. the trainer
    new_trainer.write_text(rewrite_imports(trainer.read_text(), name))
    print(f"wrote   {new_trainer.name}")

    print(f"\nNothing in data/ or {trainer.name} was modified.")
    print(f"\nNext:")
    print(f"  put the raw files in  data_{name}/raw/")
    print(f"  check the loader:     python -m data_{name}.movielens")
    print(f"  then train with:      python train_{name}.py ... "
          f"--tag {name}_final_s0")


if __name__ == "__main__":
    main()