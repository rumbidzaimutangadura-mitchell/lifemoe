"""
Build the paper's tables from the JSON files written by train_hetero.py.

Every run writes results/<tag>.json. This reads whichever tags you name,
averages over seeds where several share a prefix, and prints the two
tables in a form you can paste into a manuscript, plus a CSV for each.

    python collect_results.py                 # everything in results/
    python collect_results.py --headline final --csv
"""

import argparse
import csv
import json
from pathlib import Path

RESULTS = Path("results")
TABLES = Path("tables")

K_ORDER = [0, 1, 2, 3, 5, 8, 13, 20, 35, 50, 80]
NAMES = {"zero": "E_zero", "few": "E_few", "warm": "E_warm"}


def load(tag):
    path = RESULTS / f"{tag}.json"
    if not path.exists():
        return None
    blob = json.loads(path.read_text())
    blob["by_k"] = {int(k): v for k, v in blob["by_k"].items()}
    return blob


def group(tags):
    """
    Collect runs that differ only by a trailing _s<digit> seed suffix.
    Returns {stem: [run, run, ...]} preserving the order first seen.
    """
    out = {}
    for tag in tags:
        blob = load(tag)
        if blob is None:
            continue
        stem = tag
        if "_s" in tag and tag.rsplit("_s", 1)[1].isdigit():
            stem = tag.rsplit("_s", 1)[0]
        out.setdefault(stem, []).append(blob)
    return out


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def sd(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def cell(values, places=4):
    """One number, or mean plus or minus sd when there are several seeds."""
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.{places}f}"
    return f"{mean(values):.{places}f} ± {sd(values):.{places}f}"


def collect(runs, field, k=None):
    out = []
    for r in runs:
        if k is None:
            if field in r["test"]:
                out.append(r["test"][field])
        elif k in r["by_k"]:
            out.append(r["by_k"][k][field])
    return out


def ks_present(groups):
    seen = set()
    for runs in groups.values():
        for r in runs:
            seen |= set(r["by_k"])
    return [k for k in K_ORDER if k in seen] or sorted(seen)


def markdown(header, rows):
    widths = [max(len(str(r[i])) for r in [header] + rows)
              for i in range(len(header))]
    def line(cells):
        return "| " + " | ".join(
            str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
    out = [line(header),
           "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    out += [line(r) for r in rows]
    return "\n".join(out)


def write_csv(name, header, rows):
    TABLES.mkdir(exist_ok=True)
    path = TABLES / name
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def table_per_k(groups, csv_out):
    """RMSE at each truncation length, one row per configuration."""
    ks = ks_present(groups)
    header = ["Configuration"] + [f"k={k}" for k in ks] + ["Overall RMSE"]
    rows = []
    for stem, runs in groups.items():
        row = [f"{stem} (n={len(runs)})"]
        row += [cell(collect(runs, "rmse", k)) for k in ks]
        row.append(cell(collect(runs, "rmse")))
        rows.append(row)
    print("\n\nTABLE: RMSE by truncation length\n")
    print(markdown(header, rows))
    if csv_out:
        print(f"\nwritten to {write_csv('rmse_by_k.csv', header, rows)}")


def table_overall(groups, csv_out):
    """All four metrics on the full test set."""
    header = ["Configuration", "RMSE", "MAE", "HR@10", "NDCG@10",
              "per-user RMSE sd"]
    rows = []
    for stem, runs in groups.items():
        rows.append([
            f"{stem} (n={len(runs)})",
            cell(collect(runs, "rmse")),
            cell(collect(runs, "mae")),
            cell(collect(runs, "hr")),
            cell(collect(runs, "ndcg")),
            cell(collect(runs, "per_user_sd")),
        ])
    print("\n\nTABLE: overall test metrics\n")
    print(markdown(header, rows))
    if csv_out:
        print(f"\nwritten to {write_csv('overall.csv', header, rows)}")


def table_gate(groups, headline, csv_out):
    """
    Gate weight against truncation length for the headline model. This is
    the figure that shows the handover between experts, so it is printed
    separately and averaged over seeds.
    """
    runs = groups.get(headline)
    if not runs:
        print(f"\n\n(no runs found for --headline {headline}, "
              "skipping the gate table)")
        return
    experts = runs[0]["experts"]
    ks = [k for k in K_ORDER if k in runs[0]["by_k"]]
    header = ["k"] + [NAMES.get(e, e) for e in experts] + ["cos(A,C)"]
    rows = []
    for k in ks:
        weights = [[r["by_k"][k]["blend"][i] for r in runs]
                   for i in range(len(experts))]
        row = [k] + [f"{mean(w):.3f}" for w in weights]
        row.append(f"{mean(collect(runs, 'overlap', k)):.3f}")
        rows.append(row)
    print(f"\n\nTABLE: gate weights for {headline} (n={len(runs)})\n")
    print(markdown(header, rows))
    if csv_out:
        print(f"\nwritten to {write_csv('gate_weights.csv', header, rows)}")


def table_gains(groups, csv_out):
    """
    Lifecycle gain: how much of the total achievable improvement has been
    realised by each truncation length, relative to the k=0 floor and the
    best length available. This is the number that quantifies the
    lifecycle claim rather than merely illustrating it.
    """
    header = ["Configuration", "k", "RMSE", "share of achievable gain"]
    rows = []
    for stem, runs in groups.items():
        ks = [k for k in K_ORDER if k in runs[0]["by_k"]]
        floor = mean(collect(runs, "rmse", 0)) if 0 in ks else None
        if floor is None:
            continue
        best = min(mean(collect(runs, "rmse", k)) for k in ks)
        span = floor - best
        for k in ks:
            here = mean(collect(runs, "rmse", k))
            share = "" if span <= 0 else f"{(floor - here) / span * 100:.0f}%"
            rows.append([stem, k, f"{here:.4f}", share])
    if not rows:
        return
    print("\n\nTABLE: share of achievable gain realised by each length\n")
    print(markdown(header, rows))
    if csv_out:
        print(f"\nwritten to {write_csv('lifecycle_gain.csv', header, rows)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="*",
                   help="run tags to include. Default: every json in "
                        "results/. Tags ending _s<digit> are averaged "
                        "together as seeds of one configuration")
    p.add_argument("--headline", default="final",
                   help="configuration stem to use for the gate table")
    p.add_argument("--csv", action="store_true",
                   help="also write each table to tables/ as CSV")
    args = p.parse_args()

    tags = args.tags or sorted(f.stem for f in RESULTS.glob("*.json"))
    if not tags:
        print("no result files found in results/")
        return

    groups = group(tags)
    if not groups:
        print("none of the named tags exist in results/")
        return

    print(f"{len(groups)} configuration(s) from {sum(len(v) for v in groups.values())} run(s)")
    table_overall(groups, args.csv)
    table_per_k(groups, args.csv)
    table_gate(groups, args.headline, args.csv)
    table_gains(groups, args.csv)


if __name__ == "__main__":
    main()