# LifeMoE: one codebase, both datasets

Replaces the `make_dataset_variant.py` arrangement. There is now one
`data/` package, one `train_hetero.py`, and a `--dataset` flag.

## What to do with these files

Copy them over your repo, keeping your own `data/__init__.py` and
`models/__init__.py`:

    data/movielens.py      replaced   (ML-1M and ML-100K in one loader)
    data/features.py       replaced   (per-dataset feature cache)
    data/splits.py         unchanged  (included for completeness)
    data/dataset.py        unchanged  (included for completeness)
    models/hetero.py       replaced   (needed_experts removed)
    train_hetero.py        replaced   (--dataset added)

Then delete, as they are now dead:

    data/movielens100k.py
    data_ml100k/
    train_ml100k.py

`make_dataset_variant.py` still works and is still the route for
Book-Crossing. It is simply no longer needed for these two.

## Running

    python train_hetero.py --dataset ml-100k --entropy 0 --band-strength 3 \
        --seed 0 --tag ml100k_final_s0

    python train_hetero.py --dataset ml-1m   --entropy 0 --band-strength 3 \
        --seed 0 --tag ml1m_final_s0

`results/` is still shared, so keep the dataset in every tag.

Raw files go in `data/raw/ml-1m/` and `data/raw/ml-100k/`. On Kaggle the
loader also searches `/kaggle/input/*/`, so an attached dataset is found
without any path edit.

Feature caches are now separate, `data/processed/ml-1m/` and
`data/processed/ml-100k/`, so the MiniLM item vectors of the two datasets
can never be mistaken for each other.

Nothing is located at import time any more, so importing the package no
longer fails because one dataset's files are absent. That was the
`FileNotFoundError: MovieLens-1M not found` at the top of `train_hetero.py`.

## The one behavioural change

`needed_experts` is gone. It used to ask, per expert, whether ANY user in
the batch fell inside that expert's lifecycle band, and if none did it
replaced that expert's output with zeros for the whole batch. Under per-k
evaluation every user shares one k, so only the owning expert produced a
real vector and the other gate weights multiplied nothing. The mixture was
a selection, not a blend, at any band strength above zero.

Every expert now computes a real vector for every batch, so the weights
the gate reports are the shares the experts actually receive, and
`--band-strength` controls how peaked the blend is rather than whether
blending happens at all.

The guarantee is unchanged: with logits bounded at +/- 0.5, the band owner
leads its stage for any band strength above 1.0. Lower values blend more:

    psi = 3.0   owner 0.844, others 0.114 and 0.042
    psi = 2.0   owner 0.665, others 0.245 and 0.090
    psi = 1.5   owner 0.547, others 0.331 and 0.122
    psi = 1.0   a three-way tie; the guarantee fails

## What this does not change

Your existing result files. But the code no longer reproduces them, since
they came from runs that had the shortcut. Re-run both datasets from this
codebase before building any table on them.
