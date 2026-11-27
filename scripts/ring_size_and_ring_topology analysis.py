import re
import pandas as pd
from pathlib import Path

TARGET_COL_CANDIDATES = [
    "target_id", "target", "target_name", "target_chembl_id",
    "protein_id", "protein", "uniprot_id", "uniprot",
    "pdb_id", "pdb", "pocket_id", "pocket",
    "complex_name", "complex",
]

def identify_target_col(df):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in TARGET_COL_CANDIDATES:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    raise KeyError(
        "Could not find a target column. Candidates tried: "
        + ", ".join(TARGET_COL_CANDIDATES)
    )

def to_bool(ser):
    if ser.dtype == bool:
        return ser
    s = ser.astype(str).str.strip().str.lower()
    return s.isin({"true", "1", "1.0", "t", "yes", "y"})

def parse_ring_size(col):
    """ring_count.num_5_rings -> 5"""
    m = re.match(r"ring_count\.num_(\d+)_rings$", col)
    return int(m.group(1)) if m else None

def compute_ring_statistics(data_path):
    data_path = Path(data_path)
    det = pd.read_csv(data_path / "metrics_detailed.csv", low_memory=False)

    target_col = identify_target_col(det)
    det[target_col] = det[target_col].astype(str)
    print(f"[INFO] {data_path.name}: target column = {target_col}")

    valid_mask = to_bool(det["medchem.valid"])
    det_valid = det[valid_mask].copy()
    print(f"[INFO] {data_path.name}: n_valid = {len(det_valid)}, n_targets = {det_valid[target_col].nunique()}")

    ring_cols = [c for c in det_valid.columns if c.startswith("ring_count.num_") and c.endswith("_rings")]
    if len(ring_cols) == 0:
        raise ValueError(f"No ring_count.num_*_rings columns found in {data_path}")

    det_valid[ring_cols] = det_valid[ring_cols].apply(pd.to_numeric, errors="coerce")
    det_valid[ring_cols] = det_valid[ring_cols].fillna(0)

    all_ring_sizes = sorted(parse_ring_size(c) for c in ring_cols)

    ring_rows = []
    for target_id, grp in det_valid.groupby(target_col, sort=True):
        ring_sum = grp[ring_cols].sum(axis=0)
        total_rings = float(ring_sum.sum())

        for size in all_ring_sizes:
            col = f"ring_count.num_{size}_rings"
            count = int(ring_sum.get(col, 0))
            pct = (count / total_rings * 100) if total_rings > 0 else float("nan")

            ring_rows.append({
                "target_id": target_id,
                "ring_size": size,
                "count": count,
                "total_rings_in_target": int(total_rings),
                "percent_of_all_rings_in_target": pct,
            })

    ring_by_target = pd.DataFrame(ring_rows)
    ring_by_target.to_csv(data_path / "ring_size_summary_by_target.csv", index=False)
    print(f"[INFO] saved: {data_path / 'ring_size_summary_by_target.csv'}")

    ring_across = (
        ring_by_target
        .groupby("ring_size")
        .agg(
            n_targets=("percent_of_all_rings_in_target", lambda s: int(s.notna().sum())),
            mean_percent=("percent_of_all_rings_in_target", "mean"),
            sd_percent=("percent_of_all_rings_in_target", lambda s: float(s.std(ddof=1)) if s.count() > 1 else 0.0),
        )
        .reset_index()
    )
    ring_across.to_csv(data_path / "ring_size_summary_across_targets.csv", index=False)
    print(f"[INFO] saved: {data_path / 'ring_size_summary_across_targets.csv'}")

    if "ring_complexity.n_rings" not in det_valid.columns:
        raise KeyError("Missing column: ring_complexity.n_rings")

    topology_map = {
        "simple_fused_bicyclic": "ring_complexity.has_simple_fused_bicyclic",
        "small_strained_ring": "ring_complexity.has_small_strained_ring",
        "medium_ring": "ring_complexity.has_medium_ring",
        "macrocycle": "ring_complexity.has_macrocycle",
        "spiro": "ring_complexity.has_spiro",
        "bridged": "ring_complexity.has_bridged",
        "complex_polycyclic": "ring_complexity.has_complex_polycyclic",
    }

    det_valid["ring_complexity.n_rings"] = pd.to_numeric(
        det_valid["ring_complexity.n_rings"], errors="coerce"
    ).fillna(0)

    topo_rows = []
    for target_id, grp in det_valid.groupby(target_col, sort=True):
        ring_grp = grp[grp["ring_complexity.n_rings"] > 0].copy()
        n_ring_valid = len(ring_grp)

        for topo_name, col in topology_map.items():
            if col not in ring_grp.columns:
                raise KeyError(f"Missing column: {col}")

            mask = to_bool(ring_grp[col])
            count = int(mask.sum())
            pct = (mask.mean() * 100) if n_ring_valid > 0 else float("nan")

            topo_rows.append({
                "target_id": target_id,
                "topology_type": topo_name,
                "count": count,
                "n_ring_containing_valid_molecules": n_ring_valid,
                "percent_of_ring_containing_valid_molecules": pct,
            })

    topo_by_target = pd.DataFrame(topo_rows)
    topo_by_target.to_csv(data_path / "ring_topology_summary_by_target.csv", index=False)
    print(f"[INFO] saved: {data_path / 'ring_topology_summary_by_target.csv'}")

    topo_across = (
        topo_by_target
        .groupby("topology_type")
        .agg(
            n_targets=("percent_of_ring_containing_valid_molecules", lambda s: int(s.notna().sum())),
            mean_percent=("percent_of_ring_containing_valid_molecules", "mean"),
            sd_percent=("percent_of_ring_containing_valid_molecules", lambda s: float(s.std(ddof=1)) if s.count() > 1 else 0.0),
        )
        .reset_index()
        .sort_values("topology_type")
    )
    topo_across.to_csv(data_path / "ring_topology_summary_across_targets.csv", index=False)
    print(f"[INFO] saved: {data_path / 'ring_topology_summary_across_targets.csv'}")

    return ring_by_target, ring_across, topo_by_target, topo_across


if __name__ == "__main__":
    # one needs to change to your actual path !
    model_dirs = [
        "/mnt/data1/home/xyang-gro/Code/ApoMorph-paper-IP23/results/De_novo_design_evaluation_data_aggregated",
        "/mnt/data1/home/xyang-gro/Code/TargetDiff/sampling_results/TargetDiff_evaluated_data_aggregated",
        "/mnt/data1/home/xyang-gro/Code/DiffSBDD/results/generated_DiffSBDD_evaluated_data_aggregated",
        "/mnt/data1/home/xyang-gro/Code/DrugFlow/examples/DrugFlow_evaluated_data_aggregated",
        "/mnt/data1/home/xyang-gro/Code/DrugFlow/examples/FlexFlow_evaluated_data_aggregated",
        "/mnt/data1/home/xyang-gro/Code/DrugFlow/crossdocked_relax/crossdocked_evaluated_for_pocket10/train",
    ]

    for d in model_dirs:
        try:
            compute_ring_statistics(d)
        except Exception as e:
            print(f"[ERROR] {d}: {e}")

    print("Finished")
