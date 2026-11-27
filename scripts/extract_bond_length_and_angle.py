#!/usr/bin/env python
"""
Extract bond lengths and bond angles from DrugFlow evaluation metrics_data.pkl
across all target subfolders under a benchmark root (e.g. SBDD_Apo2Mol).

Writes:
  1) one combined CSV per geometry type (default), OR one CSV per (target, type)
     with --per-target;
  2) a summary CSV with, for every geometry type:
        - one row per target           (aggregation = per_target)
        - an ALL_TARGETS row           (aggregation = pooled_molecule)
              mean / std over ALL molecules pooled together
        - an ALL_TARGETS_MACRO row     (aggregation = macro_target)
              unweighted mean / std over the per-target means, i.e. every
              target counts exactly once (target-level average)
  3) a wide-format summary (one row per target, plus the ALL_TARGETS and
     ALL_TARGETS_MACRO rows, with <type>_mean / <type>_std columns).

Expected layout:
    ROOT/
        <target_1>/evaluation/metrics_data.pkl
        <target_2>/evaluation/metrics_data.pkl
        ...

Usage:
    python extract_bond_length_and_angle.py --root /path/to/SBDD_Apo2Mol
    python extract_bond_length_and_angle.py --root ... --per-target
    python extract_bond_length_and_angle.py --root ... --out /path/to/out
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
DEFAULT_ROOT = "/path/to/the/results/"  # TODO: change to your actual path
# e.g.,
# DEFAULT_ROOT = "./ApoMorph/results/SBDD-benchmarks/SBDD_ApoMorph"

BOND_MAP = {
    "C-C":  "geometry.C-C",
    "C=C":  "geometry.C=C",
    "C-O":  "geometry.C-O",
    "C=O":  "geometry.C=O",
    "C-N":  "geometry.C-N",
    "C-F":  "geometry.C-F",
    "C=N":  "geometry.C=N",
    "C-Cl": "geometry.C-Cl",
    "C-S":  "geometry.C-S",
}

ANGLE_MAP = {
    "C-C-C": "geometry.C-C-C",
    "C-C=C": "geometry.C-C=C",
    "O-C=O": "geometry.O-C=O",
    "N-C=O": "geometry.N-C=O",
    "C-N-C": "geometry.C-N-C",
    "C-O-C": "geometry.C-O-C",
    "C-N=C": "geometry.C-N=C",
    "C-S-C": "geometry.C-S-C",
}

VALID_KEY = "medchem.valid"

BOND_METRIC = "bond_length"
ANGLE_METRIC = "bond_angle"

SUMMARY_FILE = "geometry_summary.csv"
SUMMARY_WIDE_FILE = "geometry_summary_wide.csv"
POOLED_FILE = "geometry_pooled.csv"   # reference-matched: mean ± std over ALL molecules

# aggregate row labels
OVERALL_LABEL = "ALL_TARGETS"          # pooled over all molecules
MACRO_LABEL = "ALL_TARGETS_MACRO"      # unweighted over per-target means
AGG_LABELS = (OVERALL_LABEL, MACRO_LABEL)

# pandas .std() default (ddof=1, sample std) -- same convention as
# evaluation.py's aggregated_metrics (numeric.std()).
STD_DDOF = 1

# aggregation tags written into the long summary
AGG_PER_TARGET = "per_target"
AGG_POOLED = "pooled_molecule"
AGG_MACRO = "macro_target"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def safe_name(name: str) -> str:
    """Avoid '=' and '-' in filenames."""
    return name.replace("=", "double").replace("-", "_")


def load_records(pkl_path: Path):
    """metrics_data.pkl is normally a list of per-molecule dicts."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        for key in ("data", "records", "molecules"):
            if key in data and isinstance(data[key], list):
                return data[key]
        return [data]                       # single record
    if isinstance(data, pd.DataFrame):
        return data.to_dict(orient="records")
    return data                              # already a list


def iter_pkl_files(root: Path):
    """Yield (target_name, pkl_path) for every metrics_data.pkl under root."""
    for pkl in sorted(root.rglob("metrics_data.pkl")):
        rel = pkl.relative_to(root)
        target = rel.parts[0] if len(rel.parts) > 1 else pkl.parent.name
        yield target, pkl


def collect(root: Path, only_valid: bool):
    """Return {target_name: records_list}, optionally filtered by medchem.valid."""
    per_target = {}
    pkl_files = list(iter_pkl_files(root))
    if not pkl_files:
        raise FileNotFoundError(f"No metrics_data.pkl found under {root}")

    print(f"Found {len(pkl_files)} metrics_data.pkl files:\n")
    for target, pkl in pkl_files:
        records = load_records(pkl)
        if only_valid:
            records = [r for r in records if bool(r.get(VALID_KEY, False))]
        per_target[target] = records
        print(f"  [{target:<20}] {len(records):>6} valid molecules  <- {pkl}")

    return per_target


def _to_float(v):
    """Best-effort finite float; None / NaN / non-numeric -> None."""
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if np.isfinite(fv) else None


def gather(per_target, key, value_col):
    """{target: [{'sample': s, value_col: float}, ...]} for one metric key."""
    grouped = {}
    for target, records in per_target.items():
        rows = []
        for r in records:
            sample = r.get("sample", None)
            vals = r.get(key, [])
            if vals is None:
                continue
            # guard against unexpected scalars
            if isinstance(vals, (int, float, np.integer, np.floating)):
                vals = [vals]
            for v in vals:
                fv = _to_float(v)
                if fv is not None:
                    rows.append({"sample": sample, value_col: fv})
        grouped[target] = rows
    return grouped


def rows_to_frame(grouped, value_col):
    """Single tidy DataFrame [target, sample, value_col] over all targets."""
    records = []
    for target, rows in grouped.items():
        for row in rows:
            records.append((target, row["sample"], row[value_col]))
    return pd.DataFrame(records, columns=["target", "sample", value_col])


def write_grouped(grouped, out_dir, kind, name, value_col, per_target_files):
    """Write one combined CSV (default) or one CSV per target."""
    safe = safe_name(name)
    if per_target_files:
        folder = out_dir / kind / safe
        folder.mkdir(parents=True, exist_ok=True)
        for target, rows in grouped.items():
            df = pd.DataFrame(rows, columns=["sample", value_col])
            df.insert(0, "target", target)
            df.to_csv(folder / f"{target}.csv", index=False)
        total = sum(len(r) for r in grouped.values())
        print(f"  {name:<6}: {total:>9} values -> {folder}/<target>.csv")
    else:
        df = rows_to_frame(grouped, value_col)
        out_file = out_dir / f"{kind}_{safe}.csv"
        df.to_csv(out_file, index=False)
        print(f"  {name:<6}: {len(df):>9} values -> {out_file}")


def summarize(grouped, value_col):
    recs = []
    pooled = []
    target_means = []

    for target, rows in grouped.items():
        vals = [row[value_col] for row in rows]
        pooled.extend(vals)
        s = pd.Series(vals, dtype="float64")
        mean = float(s.mean()) if len(vals) else np.nan

        recs.append({
            "target": target,
            "aggregation": AGG_PER_TARGET,
            "n": int(len(vals)),
            "mean": mean,
            "std": float(s.std(ddof=STD_DDOF)) if len(vals) > 1 else np.nan,
        })
        if np.isfinite(mean):
            target_means.append(mean)

    # ---- pooled over all molecules ---------------------------------------- #
    s_all = pd.Series(pooled, dtype="float64")
    recs.append({
        "target": OVERALL_LABEL,
        "aggregation": AGG_POOLED,
        "n": int(len(pooled)),
        "mean": float(s_all.mean()) if len(pooled) else np.nan,
        "std": float(s_all.std(ddof=STD_DDOF)) if len(pooled) > 1 else np.nan,
    })

    # ---- unweighted over the per-target means ------------------------------ #
    s_tgt = pd.Series(target_means, dtype="float64")
    recs.append({
        "target": MACRO_LABEL,
        "aggregation": AGG_MACRO,
        "n": int(len(target_means)),      # NOTE: here n = number of TARGETS
        "mean": float(s_tgt.mean()) if len(target_means) else np.nan,
        "std": float(s_tgt.std(ddof=STD_DDOF)) if len(target_means) > 1 else np.nan,
    })
    return recs


def _summary_frame(recs, metric_type, name):
    df = pd.DataFrame(recs)
    df.insert(0, "metric_type", metric_type)
    df.insert(1, "name", name)
    return df[["metric_type", "name", "target", "aggregation", "n", "mean", "std"]]


def write_wide_summary(summary: pd.DataFrame, out_dir: Path):
    """One row per target (plus the aggregate rows); '<type>_mean'/'<type>_std'."""
    names = list(BOND_MAP) + list(ANGLE_MAP)

    base_targets = sorted({t for t in summary["target"] if t not in AGG_LABELS})
    targets = base_targets + [OVERALL_LABEL, MACRO_LABEL]

    lookup = {(r["name"], r["target"]): (r["mean"], r["std"], r["n"])
              for _, r in summary.iterrows()}

    records = []
    for t in targets:
        rec = {"target": t}
        for name in names:
            mean, std, n = lookup.get((name, t), (np.nan, np.nan, np.nan))
            sn = safe_name(name)
            rec[f"{sn}_mean"] = mean
            rec[f"{sn}_std"] = std
            rec[f"{sn}_n"] = n
        records.append(rec)

    out_file = out_dir / SUMMARY_WIDE_FILE
    pd.DataFrame(records).to_csv(out_file, index=False)
    return out_file


def write_pooled_summary(summary: pd.DataFrame, out_dir: Path):
    """Compact reference-matched table: pooled mean ± std over ALL molecules.
    """
    pooled = summary[summary["target"] == OVERALL_LABEL].copy()
    recs = []
    for _, r in pooled.iterrows():
        recs.append({
            "metric_type": r["metric_type"],
            "name": r["name"],
            "n": r["n"],
            "mean": r["mean"],
            "std": r["std"],
        })
    out_file = out_dir / POOLED_FILE
    pd.DataFrame(recs).to_csv(out_file, index=False)
    return out_file


# --------------------------------------------------------------------------- #
# Main extraction
# --------------------------------------------------------------------------- #
def extract(per_target, out_dir: Path, per_target_files: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_frames = []

    # ---- bond lengths ----------------------------------------------------- #
    print("\n=== Bond lengths ===")
    for name, key in BOND_MAP.items():
        grouped = gather(per_target, key, "bond_length")
        write_grouped(grouped, out_dir, BOND_METRIC, name, "bond_length", per_target_files)
        summary_frames.append(_summary_frame(summarize(grouped, "bond_length"), BOND_METRIC, name))

    # ---- bond angles ------------------------------------------------------ #
    print("\n=== Bond angles ===")
    for name, key in ANGLE_MAP.items():
        grouped = gather(per_target, key, "bond_angle")
        write_grouped(grouped, out_dir, ANGLE_METRIC, name, "bond_angle", per_target_files)
        summary_frames.append(_summary_frame(summarize(grouped, "bond_angle"), ANGLE_METRIC, name))

    # ---- summary ---------------------------------------------------------- #
    print("\n=== Summary (per-target + ALL_TARGETS + ALL_TARGETS_MACRO) ===")
    summary = pd.concat(summary_frames, ignore_index=True) if summary_frames else \
        pd.DataFrame(columns=["metric_type", "name", "target", "aggregation",
                              "n", "mean", "std"])

    long_path = out_dir / SUMMARY_FILE
    summary.to_csv(long_path, index=False)
    print(f"  long  -> {long_path}")

    wide_path = write_wide_summary(summary, out_dir)
    print(f"  wide  -> {wide_path}")

    pooled_path = write_pooled_summary(summary, out_dir)
    print(f"  pooled -> {pooled_path}  (reference-matched mean ± std)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT),
                        help="Root dir containing the target subfolders.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output directory (default: <root>_postdata/extracted_geometry).")
    parser.add_argument("--per-target", action="store_true",
                        help="Write one CSV per (target, type) instead of "
                             "one combined CSV per type.")
    parser.add_argument("--all-molecules", action="store_true",
                        help="Do NOT filter by medchem.valid (default: only valid).")
    args = parser.parse_args()

    out_dir = args.out if args.out is not None else Path(str(args.root) + "_postdata") / "extracted_geometry"

    per_target = collect(args.root, only_valid=not args.all_molecules)
    extract(per_target, out_dir, per_target_files=args.per_target)

    print(f"\nDone. Output in: {out_dir}")


if __name__ == "__main__":
    main()
