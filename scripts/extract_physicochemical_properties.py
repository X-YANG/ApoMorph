#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
extract_physicochemical_properties.py

Collect per-molecule molecular properties from the evaluation results of all
datasets and write ONE CSV PER PROPERTY.

Input layout (per dataset folder):
    <dataset>/evaluation/metrics_detailed.csv    (written by evaluate_baselines.py)

Output (default <ROOT>/property_extracts/):
    SA_score.csv
    QED.csv
    cLogP.csv
    TPSA.csv
    MW.csv
    + summary_<property>.csv   (per-dataset aggregate: count / mean / std / median ...)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

ROOT = Path("/path/to/the/results/")  # TODO: change to your actual path)

# friendly column name  ->  column name inside metrics_detailed.csv
PROPERTIES = {
    "SA_score": "medchem.sa",
    "QED": "medchem.qed",
    "cLogP": "medchem.logp",
    "TPSA": "medchem.tpsa",
    "MW": "medchem.mol_wt",
}

# columns used to identify where each molecule came from
ID_COLUMNS = ["dataset", "sample", "subdir", "sdf_file"]

# candidate names of the per-molecule table (supports job-split outputs too)
DETAILED_NAMES = ["metrics_detailed.csv"]
DETAILED_GLOB = "metrics_detailed*.csv"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def find_detailed_table(eval_dir: Path):
    """
    Return the per-molecule table(s) inside an evaluation folder.
    Prefers the plain 'metrics_detailed.csv'; otherwise falls back to the
    job-split files 'metrics_detailed_<job_id>.csv'.
    """
    for name in DETAILED_NAMES:
        f = eval_dir / name
        if f.is_file():
            return [f]

    files = sorted(eval_dir.glob(DETAILED_GLOB))
    return [f for f in files if f.is_file()]


def iter_datasets(root: Path):
    """Yield (dataset_name, [detailed_table_paths]) for each dataset folder."""
    for d in sorted(root.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue

        eval_dir = d / "evaluation"
        if not eval_dir.is_dir():
            print(f"[skip] {d.name}: no 'evaluation' folder")
            continue

        tables = find_detailed_table(eval_dir)
        if not tables:
            print(f"[skip] {d.name}: no metrics_detailed*.csv found")
            continue

        yield d.name, tables


def load_property(paths, metric_col, dataset):
    """
    Load one dataset's per-molecule values for a single property.
    Returns a DataFrame with columns: ID_COLUMNS + [friendly-value-column],
    or None if the property is unavailable.
    """
    frames = []
    for p in paths:
        try:
            df = pd.read_csv(p)
        except Exception as e:
            print(f"[warn] could not read {p}: {e}")
            continue

        if metric_col not in df.columns:
            print(f"[warn] {p} has no column '{metric_col}' -> skipped")
            continue

        keep = [c for c in ["sample", "subdir", "sdf_file", "pdb_file",
                            "source_idx", "target"] if c in df.columns]
        sub = df[keep + [metric_col]].copy()
        sub.insert(0, "dataset", dataset)
        sub = sub.rename(columns={metric_col: "value"})
        frames.append(sub)

    if not frames:
        return None

    out = pd.concat(frames, ignore_index=True)
    # ensure a stable, complete set of id columns
    for c in ID_COLUMNS:
        if c not in out.columns:
            out[c] = pd.NA
    out = out[ID_COLUMNS + [c for c in out.columns if c not in ID_COLUMNS]]
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out


def summarize(df):
    """Per-dataset aggregate statistics for one property."""
    return (
        df.groupby("dataset")["value"]
        .agg(n="count", mean="mean", std="std",
             median="median", min="min", max="max")
        .reset_index()
        .sort_values("dataset")
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help=f"Root folder holding the 32 dataset folders (default: {ROOT})")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="Output folder (default: <root>/property_extracts)")
    parser.add_argument("--drop_duplicates", action="store_true",
                        help="Drop duplicated molecules (per dataset, on 'subdir'+'sample')")
    args = parser.parse_args()

    root = args.root
    if not root.is_dir():
        sys.exit(f"ERROR: root folder does not exist: {root}")

    out_dir = args.out_dir or (Path(str(ROOT) + "_postdata") / "property_extracts")
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = list(iter_datasets(root))
    print(f"\nFound {len(datasets)} dataset folders with a detailed table.\n")

    # collect everything first so a property file is written even if some
    # datasets lack it
    collected = {name: [] for name in PROPERTIES}

    for dataset, paths in datasets:
        for friendly, metric_col in PROPERTIES.items():
            sub = load_property(paths, metric_col, dataset)
            if sub is not None:
                collected[friendly].append(sub)

    written = []
    for friendly, metric_col in PROPERTIES.items():
        frames = collected[friendly]
        if not frames:
            print(f"[warn] property '{friendly}' ({metric_col}) not found anywhere -> no file")
            continue

        df = pd.concat(frames, ignore_index=True)

        if args.drop_duplicates:
            df = df.drop_duplicates(subset=["dataset", "subdir", "sample"],
                                    keep="first").reset_index(drop=True)

        # ---- one CSV per property: long format ------------------------------
        out_file = out_dir / f"{friendly}.csv"
        df.to_csv(out_file, index=False)

        # ---- companion per-dataset summary ---------------------------------
        summ = summarize(df)
        summ_file = out_dir / f"summary_{friendly}.csv"
        summ.to_csv(summ_file, index=False)

        n_ds = df["dataset"].nunique()
        n_valid = int(df["value"].notna().sum())
        print(f"{friendly:<9} [{metric_col}]  rows={len(df):>7}  "
              f"non-null={n_valid:>7}  datasets={n_ds:>3}  ->  {out_file.name}")

        written.append(out_file)

    print(f"\nDone. {len(written)} property file(s) written to: {out_dir}")


if __name__ == "__main__":
    main()

