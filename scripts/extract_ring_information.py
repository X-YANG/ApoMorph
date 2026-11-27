#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
extract_ring_information.py

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 默认路径与常量
# --------------------------------------------------------------------------- #
DEFAULT_ROOT = "/path/to/the/results/"  # TODO: change to your actual path
DEFAULT_OUT = "/path/to/the/results_postdata/ring_information"  # TODO: change to your actual path

VALID_COL = "medchem.valid"
N_RINGS_COL = "ring_complexity.n_rings"

RING_SIZE_PREFIX = "ring_count.num_"
RING_SIZE_SUFFIX = "_rings"

RING_SIZE_MIN_EXACT = 5
RING_SIZE_MAX_EXACT = 8
RING_SIZE_LOW_LABEL = f"<={RING_SIZE_MIN_EXACT - 1}"    # "<=4"
RING_SIZE_HIGH_LABEL = f">={RING_SIZE_MAX_EXACT + 1}"   # ">=9"
RING_SIZE_BUCKET_COLS = [RING_SIZE_LOW_LABEL] + \
                        [str(s) for s in range(RING_SIZE_MIN_EXACT, RING_SIZE_MAX_EXACT + 1)] + \
                        [RING_SIZE_HIGH_LABEL]          # ["<=4","5","6","7","8",">=9"]


def size_to_bucket(size: int) -> str:
    if size < RING_SIZE_MIN_EXACT:
        return RING_SIZE_LOW_LABEL
    if size > RING_SIZE_MAX_EXACT:
        return RING_SIZE_HIGH_LABEL
    return str(size)

TOPOLOGY_MAP = {
    "simple_fused_bicyclic": "ring_complexity.has_simple_fused_bicyclic",
    "small_strained_ring": "ring_complexity.has_small_strained_ring",
    "medium_ring": "ring_complexity.has_medium_ring",
    "macrocycle": "ring_complexity.has_macrocycle",
    "spiro": "ring_complexity.has_spiro",
    "bridged": "ring_complexity.has_bridged",
    "complex_polycyclic": "ring_complexity.has_complex_polycyclic",
}

PER_MOLECULE_ID_COLS = ["subdir", "sample", "representation.smiles", "sdf_file", "pdb_file"]


def _is_bool_like(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def as_bool(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def as_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def ring_size_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns
            if c.startswith(RING_SIZE_PREFIX) and c.endswith(RING_SIZE_SUFFIX)]


def ring_related_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if "ring" in str(c).lower()]


def find_evaluation_dirs(root: Path) -> List[Tuple[str, Path, List[Path]]]:

    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root}")

    grouped: Dict[Path, List[Path]] = {}
    for detailed in sorted(root.rglob("metrics_detailed*.csv")):
        grouped.setdefault(detailed.parent, []).append(detailed)

    results: List[Tuple[str, Path, List[Path]]] = []
    used = set()
    for eval_dir, files in sorted(grouped.items(), key=lambda kv: str(kv[0])):
        rel = eval_dir.relative_to(root)
        parts = list(rel.parts)
        if parts and parts[-1] == "evaluation":
            parts = parts[:-1]
        target = "_".join(parts) if parts else eval_dir.name
        while target in used:
            target += "_dup"
        used.add(target)
        results.append((target, eval_dir, sorted(files)))
    return results


def load_detailed(files: List[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(f, low_memory=False) for f in files]
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)


def compute_ring_size_summary(det_valid: pd.DataFrame) -> pd.DataFrame:
    cols = ring_size_columns(det_valid)
    if not cols:
        return pd.DataFrame(columns=["ring_size", "count", "total_rings",
                                     "percent_of_all_rings", "n_valid_molecules"])

    tbl = det_valid[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    sums = tbl.sum(axis=0)

    rows = []
    for col, val in sums.items():
        size = int(col[len(RING_SIZE_PREFIX):-len(RING_SIZE_SUFFIX)])
        rows.append({"ring_size": size, "count": int(val)})

    df = pd.DataFrame(rows)
    df = df[df["count"] > 0].sort_values("ring_size").reset_index(drop=True)

    total = int(df["count"].sum()) if len(df) else 0
    df["total_rings"] = total
    df["percent_of_all_rings"] = (df["count"] / total * 100) if total > 0 else 0.0
    df["n_valid_molecules"] = int(len(det_valid))
    return df


def compute_ring_size_bucket_stats(det_valid: pd.DataFrame) -> Tuple[Dict[str, int], Dict[str, int]]:

    ring_counts = {b: 0 for b in RING_SIZE_BUCKET_COLS}
    mol_counts = {b: 0 for b in RING_SIZE_BUCKET_COLS}

    cols = ring_size_columns(det_valid)
    if not cols:
        return ring_counts, mol_counts

    tbl = det_valid[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    col_size = {}
    for col in cols:
        try:
            col_size[col] = int(col[len(RING_SIZE_PREFIX):-len(RING_SIZE_SUFFIX)])
        except ValueError:
            continue

    for col, size in col_size.items():
        ring_counts[size_to_bucket(size)] += int(tbl[col].sum())

    for b in RING_SIZE_BUCKET_COLS:
        cols_b = [c for c, sz in col_size.items() if size_to_bucket(sz) == b]
        if cols_b:
            mol_counts[b] = int((tbl[cols_b].sum(axis=1) > 0).sum())

    return ring_counts, mol_counts


def compute_ring_topology_summary(det_valid: pd.DataFrame) -> pd.DataFrame:
    cols = ["topology_type", "count",
            "n_ring_containing_valid_molecules",
            "percent_of_ring_containing_valid_molecules"]
    if N_RINGS_COL not in det_valid.columns:
        return pd.DataFrame(columns=cols)

    n_rings = as_numeric(det_valid[N_RINGS_COL]).fillna(0)
    det_ring = det_valid[n_rings > 0]
    n_ring_valid = len(det_ring)

    rows = []
    for topo, col in TOPOLOGY_MAP.items():
        if col not in det_ring.columns:
            continue
        mask = as_bool(det_ring[col])
        rows.append({
            "topology_type": topo,
            "count": int(mask.sum()),
            "n_ring_containing_valid_molecules": int(n_ring_valid),
            "percent_of_ring_containing_valid_molecules":
                float(mask.mean()) * 100 if n_ring_valid > 0 else 0.0,
        })

    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("topology_type").reset_index(drop=True) if len(df) else df


def summarize_columns(det_valid: pd.DataFrame, target: str, columns: List[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        nonnull = det_valid[col].dropna()
        n_nonnull = int(len(nonnull))

        base = {"target": target, "column": col, "n_nonnull": n_nonnull,
                "sum": np.nan, "mean": np.nan, "std": np.nan,
                "min": np.nan, "max": np.nan,
                "percent_true": np.nan, "n_unique": np.nan, "top_value": ""}

        if n_nonnull == 0:
            base["kind"] = "empty"
            rows.append(base)
            continue

        if nonnull.map(_is_bool_like).all():
            base["kind"] = "bool"
            vals = nonnull.astype(bool).astype(float)
            base.update({"sum": float(vals.sum()), "mean": float(vals.mean()),
                         "std": float(vals.std(ddof=0)), "min": float(vals.min()),
                         "max": float(vals.max()), "percent_true": float(vals.mean() * 100),
                         "n_unique": int(nonnull.nunique())})
        else:
            num = pd.to_numeric(nonnull, errors="coerce")
            if num.notna().all():
                base["kind"] = "numeric"
                vals = num.astype(float)
                base.update({"sum": float(vals.sum()), "mean": float(vals.mean()),
                             "std": float(vals.std(ddof=0)), "min": float(vals.min()),
                             "max": float(vals.max()), "n_unique": int(nonnull.nunique())})
            else:
                base["kind"] = "non_numeric"
                base.update({"n_unique": int(nonnull.nunique()),
                             "top_value": str(nonnull.value_counts().index[0])})

        rows.append(base)

    return pd.DataFrame(rows)


def load_aggregated_ring_metrics(eval_dir: Path, target: str) -> pd.DataFrame:
    path = Path(eval_dir) / "metrics_aggregated.csv"
    if not path.exists():
        return pd.DataFrame(columns=["target", "metric", "value", "std"])

    agg = pd.read_csv(path)
    if "metric" not in agg.columns:
        return pd.DataFrame(columns=["target", "metric", "value", "std"])

    mask = agg["metric"].astype(str).str.contains("ring", case=False, na=False)
    sub = agg[mask].copy()
    sub.insert(0, "target", target)
    return sub


def process_target(target: str, eval_dir: Path, files: List[Path]) -> Dict:
    det = load_detailed(files)
    n_rows = len(det)

    if VALID_COL in det.columns:
        det_valid = det[as_bool(det[VALID_COL])].copy()
    else:
        det_valid = det.copy()
    n_valid = len(det_valid)

    n_ring_valid = 0
    if N_RINGS_COL in det_valid.columns:
        n_ring_valid = int((as_numeric(det_valid[N_RINGS_COL]).fillna(0) > 0).sum())

    size_df = compute_ring_size_summary(det_valid)
    topo_df = compute_ring_topology_summary(det_valid)
    cols_df = summarize_columns(det_valid, target, ring_related_columns(det_valid))
    ring_bucket_counts, mol_bucket_counts = compute_ring_size_bucket_stats(det_valid)

    return {
        "target": target,
        "eval_dir": str(eval_dir),
        "n_detailed_files": len(files),
        "n_rows": n_rows,
        "n_valid": n_valid,
        "n_ring_valid": n_ring_valid,
        "size_df": size_df,
        "topo_df": topo_df,
        "cols_df": cols_df,
        "ring_bucket_counts": ring_bucket_counts,
        "mol_bucket_counts": mol_bucket_counts,
        "det_valid": det_valid,
    }


def main():
    parser = argparse.ArgumentParser(description="Extract ring information across targets.")
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT),
                        help="根目录, 其下每个子文件夹包含 evaluation/")
    parser.add_argument("--out_dir", type=Path, default=Path(DEFAULT_OUT),
                        help="输出目录")
    parser.add_argument("--per_molecule", action="store_true",
                        help="额外导出所有 target 合并后的逐分子 ring 明细 (文件可能较大)")
    args = parser.parse_args()

    root, out_dir = args.root, args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    per_target_dir = out_dir / "per_target"
    per_target_dir.mkdir(exist_ok=True)

    targets = find_evaluation_dirs(root)
    print(f"[INFO] root     : {root}")
    print(f"[INFO] out_dir  : {out_dir}")
    print(f"[INFO] found {len(targets)} evaluation directories")

    all_size, all_topo, all_cols, all_pm, all_agg, logs, pooled = [], [], [], [], [], [], []
    ring_bucket_stats = []

    for target, eval_dir, files in targets:
        try:
            res = process_target(target, eval_dir, files)
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {target}: {e}")
            logs.append({"target": target, "eval_dir": str(eval_dir),
                         "n_detailed_files": len(files), "n_rows": None,
                         "n_valid": None, "n_ring_containing_valid_molecules": None,
                         "status": f"ERROR: {e}"})
            continue

        size_df, topo_df, cols_df = res["size_df"], res["topo_df"], res["cols_df"]

        if len(size_df):
            out = size_df.assign(target=target)
            out = out[["target"] + [c for c in out.columns if c != "target"]]
            out.to_csv(per_target_dir / f"{target}_ring_size_summary.csv", index=False)
            all_size.append(out)

        if len(topo_df):
            out = topo_df.assign(target=target)
            out = out[["target"] + [c for c in out.columns if c != "target"]]
            out.to_csv(per_target_dir / f"{target}_ring_topology_summary.csv", index=False)
            all_topo.append(out)

        if len(cols_df):
            cols_df.to_csv(per_target_dir / f"{target}_ring_columns_summary.csv", index=False)
            all_cols.append(cols_df)

        all_agg.append(load_aggregated_ring_metrics(eval_dir, target))

        if args.per_molecule:
            id_cols = [c for c in PER_MOLECULE_ID_COLS if c in res["det_valid"].columns]
            rcols = ring_related_columns(res["det_valid"])
            pm = res["det_valid"][id_cols + rcols].copy()
            pm.insert(0, "target", target)
            all_pm.append(pm)

        keep = [c for c in res["det_valid"].columns
                if c == VALID_COL or "ring" in str(c).lower()]
        pooled.append(res["det_valid"][keep].assign(target=target))

        ring_bucket_stats.append({
            "target": target,
            "ring_counts": res["ring_bucket_counts"],
            "mol_counts": res["mol_bucket_counts"],
            "n_ring_valid": res["n_ring_valid"],
        })

        logs.append({"target": target, "eval_dir": str(eval_dir),
                     "n_detailed_files": res["n_detailed_files"],
                     "n_rows": res["n_rows"], "n_valid": res["n_valid"],
                     "n_ring_containing_valid_molecules": res["n_ring_valid"],
                     "status": "OK"})
        print(f"[INFO] {target}: n_rows={res['n_rows']}, n_valid={res['n_valid']}, "
              f"n_ring_valid={res['n_ring_valid']}")

    if all_size:
        combined = pd.concat(all_size, ignore_index=True)
        combined.to_csv(out_dir / "all_targets_ring_size_summary.csv", index=False)

        count_matrix = combined.pivot_table(index="target", columns="ring_size",
                                            values="count", aggfunc="sum", fill_value=0)
        count_matrix = count_matrix.reindex(sorted(count_matrix.columns), axis=1)
        count_matrix.to_csv(out_dir / "ring_size_matrix_count.csv")

        ring_rows, mol_rows = [], []
        for st in ring_bucket_stats:
            target = st["target"]
            rc, mc = st["ring_counts"], st["mol_counts"]
            n_ring_valid = st["n_ring_valid"]
            total_rings = sum(rc.values())

            mol_row = {"target": target}
            ring_row = {"target": target}
            for b in RING_SIZE_BUCKET_COLS:
                mol_row[b] = (mc.get(b, 0) / n_ring_valid * 100) if n_ring_valid > 0 else 0.0
                ring_row[b] = (rc.get(b, 0) / total_rings * 100) if total_rings > 0 else 0.0
            mol_rows.append(mol_row)
            ring_rows.append(ring_row)

        pd.DataFrame(mol_rows).set_index("target").reindex(
            columns=RING_SIZE_BUCKET_COLS
        ).to_csv(out_dir / "ring_size_matrix.csv")

        pd.DataFrame(ring_rows).set_index("target").reindex(
            columns=RING_SIZE_BUCKET_COLS
        ).to_csv(out_dir / "ring_size_matrix_ring_percent.csv")

        print(f"[INFO] saved: all_targets_ring_size_summary.csv / ring_size_matrix.csv (分子占比%) "
              f"/ ring_size_matrix_count.csv / ring_size_matrix_ring_percent.csv")

    if all_topo:
        combined = pd.concat(all_topo, ignore_index=True)
        combined.to_csv(out_dir / "all_targets_ring_topology_summary.csv", index=False)
        cnt = combined.pivot_table(index="target", columns="topology_type",
                                   values="count", aggfunc="sum", fill_value=0)
        pct = combined.pivot_table(index="target", columns="topology_type",
                                   values="percent_of_ring_containing_valid_molecules",
                                   aggfunc="first")
        cnt.to_csv(out_dir / "ring_topology_matrix_count.csv")
        pct.to_csv(out_dir / "ring_topology_matrix_percent.csv")
        print(f"[INFO] saved: all_targets_ring_topology_summary.csv / ring_topology_matrix_*.csv")

    if all_cols:
        pd.concat(all_cols, ignore_index=True).to_csv(
            out_dir / "all_targets_ring_columns_summary.csv", index=False)
        print(f"[INFO] saved: all_targets_ring_columns_summary.csv")

    agg_all = [a for a in all_agg if a is not None and len(a)]
    if agg_all:
        pd.concat(agg_all, ignore_index=True).to_csv(
            out_dir / "all_targets_ring_aggregated_metrics.csv", index=False)
        print(f"[INFO] saved: all_targets_ring_aggregated_metrics.csv")

    if args.per_molecule and all_pm:
        pd.concat(all_pm, ignore_index=True).to_csv(
            out_dir / "all_targets_ring_per_molecule.csv", index=False)
        print(f"[INFO] saved: all_targets_ring_per_molecule.csv")

    if pooled:
        pooled_df = pd.concat(pooled, ignore_index=True)
        compute_ring_size_summary(pooled_df).to_csv(
            out_dir / "overall_ring_size_summary.csv", index=False)
        compute_ring_topology_summary(pooled_df).to_csv(
            out_dir / "overall_ring_topology_summary.csv", index=False)
        print(f"[INFO] saved: overall_ring_size_summary.csv / overall_ring_topology_summary.csv")

    if logs:
        pd.DataFrame(logs).to_csv(out_dir / "extraction_log.csv", index=False)

    print("[INFO] Finished")


if __name__ == "__main__":
    main()
