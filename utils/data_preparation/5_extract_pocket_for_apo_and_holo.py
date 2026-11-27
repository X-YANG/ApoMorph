import os
import argparse
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Set, Optional
import shutil
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import MDAnalysis as mda

from rdkit import Chem

from utils.ligand_utils import (
    read_ligand_coords_heavy_only,

)
from utils.protein_utils import (
    is_standard_aa,
residue_key,
residue_heavy_positions,
select_pocket_residue_keys_naive_all,
stable_residue_order,
)
from utils.general_utils import safe_universe



def log_print(*args):
    print("[INFO]", *args)



def build_residue_lookup(
    u: mda.Universe,
) -> Dict[Tuple[str, int, str], mda.core.groups.Residue]:
    return {residue_key(res): res for res in u.residues}


def resname(res) -> str:
    try:
        return str(res.resname).strip()
    except Exception:
        return ""


def atom_names(res) -> Tuple[str, ...]:
    return tuple(sorted(a.name.strip() for a in res.atoms))


def heavy_atom_names(res) -> Tuple[str, ...]:
    return tuple(
        sorted(a.name.strip() for a in res.atoms if a.element.upper() not in ("H",))
    )


def intersect_and_verify_pocket(
    holo_lut: Dict[Tuple[str, int, str], mda.core.groups.Residue],
    apo_lut: Dict[Tuple[str, int, str], mda.core.groups.Residue],
    pocket_keys: Iterable[Tuple[str, int, str]],
    require_same_resname: bool = False,
    fallback_heavy_atom_match: bool = True,
):
    consistent_keys: List[Tuple[str, int, str]] = []
    report: List[Dict] = []
    for k in pocket_keys:
        holo_res = holo_lut.get(k, None)
        apo_res = apo_lut.get(k, None)
        if holo_res is None or apo_res is None:
            report.append({"key": k, "reason": "missing_in_apo_or_holo"})
            continue

        if require_same_resname and resname(holo_res) != resname(apo_res):
            report.append(
                {
                    "key": k,
                    "reason": f"resname_mismatch:{resname(holo_res)}!={resname(apo_res)}",
                }
            )
            continue

        n_holo = atom_names(holo_res)
        n_apo = atom_names(apo_res)
        if n_holo == n_apo:
            consistent_keys.append(k)
            continue

        if fallback_heavy_atom_match:
            nh_holo = heavy_atom_names(holo_res)
            nh_apo = heavy_atom_names(apo_res)
            if nh_holo == nh_apo and len(nh_holo) > 0:
                consistent_keys.append(k)
                continue

        report.append({"key": k, "reason": "atom_name_set_mismatch"})
    return consistent_keys, report


def stable_atom_order_heavy(res: mda.core.groups.Residue) -> List[int]:
    heavy_atoms = [a for a in res.atoms if a.element.upper() != "H"]
    ordered = sorted(heavy_atoms, key=lambda a: (a.name.strip().upper(), a.index))
    return [a.index for a in ordered]



def export_residues_to_pdb_heavy_only_with_order(
    u: mda.Universe,
    residue_keys: Iterable[Tuple[str, int, str]],
    out_path: Path,
):
    ordered_keys = stable_residue_order(residue_keys)
    atom_indices: List[int] = []
    lut = build_residue_lookup(u)
    for k in ordered_keys:
        res = lut.get(k)
        if res is None:
            raise ValueError(f"Residue key {k} not found in universe {out_path}")
        atom_indices.extend(stable_atom_order_heavy(res))
    if not atom_indices:
        raise ValueError("No heavy atoms to export.")
    ag = u.atoms[atom_indices]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ag.write(str(out_path), bonds=None)


def get_residue_heavy_atom_map_by_name(
    res,
) -> Dict[str, mda.core.groups.Atom]:
    m = {}
    for a in res.atoms:
        if a.element.upper() == "H":
            continue
        name = a.name.strip().upper()
        if name not in m:
            m[name] = a
    return m


BACKBONE_NAMES = ("N", "CA", "C", "O")


def get_sidechain_heavy_coords_ordered(holo_res, apo_res):
    holo_map = get_residue_heavy_atom_map_by_name(holo_res)
    apo_map = get_residue_heavy_atom_map_by_name(apo_res)

    holo_side = sorted([n for n in holo_map.keys() if n not in BACKBONE_NAMES])
    apo_side = sorted([n for n in apo_map.keys() if n not in BACKBONE_NAMES])

    if holo_side != apo_side:
        raise ValueError(
            f"Sidechain heavy atom names mismatch at residue {residue_key(holo_res)}: "
            f"{holo_side} vs {apo_side}"
        )

    if not holo_side:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )

    holo_coords = np.stack(
        [np.asarray(holo_map[n].position, dtype=np.float64) for n in holo_side],
        axis=0,
    )
    apo_coords = np.stack(
        [np.asarray(apo_map[n].position, dtype=np.float64) for n in apo_side],
        axis=0,
    )
    return holo_coords, apo_coords


def compute_pocket_sidechain_rmsd(
    holo_u, apo_u, residue_keys: Iterable[Tuple[str, int, str]]
) -> float:
    holo_lut = build_residue_lookup(holo_u)
    apo_lut = build_residue_lookup(apo_u)

    holo_all = []
    apo_all = []

    for k in stable_residue_order(residue_keys):
        holo_res = holo_lut.get(k)
        apo_res = apo_lut.get(k)
        if holo_res is None or apo_res is None:
            raise ValueError(f"Residue missing in apo/holo during RMSD computation: {k}")

        hc, ac = get_sidechain_heavy_coords_ordered(holo_res, apo_res)
        if hc.size > 0:
            holo_all.append(hc)
            apo_all.append(ac)

    if not holo_all:
        return 0.0

    H = np.vstack(holo_all)
    A = np.vstack(apo_all)
    diffs = H - A
    rmsd = float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))
    return rmsd


def compute_pocket_backbone_rmsd(
    holo_u, apo_u, residue_keys: Iterable[Tuple[str, int, str]]
) -> float:
    holo_lut = build_residue_lookup(holo_u)
    apo_lut = build_residue_lookup(apo_u)

    diffs_all = []

    for k in stable_residue_order(residue_keys):
        holo_res = holo_lut.get(k)
        apo_res = apo_lut.get(k)
        if holo_res is None or apo_res is None:
            continue

        holo_map = get_residue_heavy_atom_map_by_name(holo_res)
        apo_map = get_residue_heavy_atom_map_by_name(apo_res)

        names = [n for n in BACKBONE_NAMES if n in holo_map and n in apo_map]
        if not names:
            continue
        for name in names:
            h = np.asarray(holo_map[name].position, dtype=float)
            a = np.asarray(apo_map[name].position, dtype=float)
            diffs_all.append(h - a)

    if not diffs_all:
        return 0.0

    D = np.vstack(diffs_all)
    rmsd_bb = float(np.sqrt(np.mean(np.sum(D * D, axis=1))))
    return rmsd_bb


def compute_pocket_all_heavy_rmsd(
    holo_u, apo_u, residue_keys: Iterable[Tuple[str, int, str]]
) -> float:
    holo_lut = build_residue_lookup(holo_u)
    apo_lut = build_residue_lookup(apo_u)

    diffs_all = []

    for k in stable_residue_order(residue_keys):
        holo_res = holo_lut.get(k)
        apo_res = apo_lut.get(k)
        if holo_res is None or apo_res is None:
            continue

        holo_map = get_residue_heavy_atom_map_by_name(holo_res)
        apo_map = get_residue_heavy_atom_map_by_name(apo_res)

        common_names = sorted(set(holo_map.keys()) & set(apo_map.keys()))
        if not common_names:
            continue

        for name in common_names:
            h = np.asarray(holo_map[name].position, dtype=float)
            a = np.asarray(apo_map[name].position, dtype=float)
            diffs_all.append(h - a)

    if not diffs_all:
        return 0.0

    D = np.vstack(diffs_all)
    rmsd_pocket = float(np.sqrt(np.mean(np.sum(D * D, axis=1))))
    return rmsd_pocket


def check_duplicate_residue_keys(u: mda.Universe, pdb_path: Path):
    seen = set()
    dups = []
    for res in u.residues:
        k = residue_key(res)
        if k in seen:
            dups.append(k)
        else:
            seen.add(k)

    if dups:
        head = ", ".join(str(k) for k in dups[:10])
        raise ValueError(
            f"Duplicate (chainID,resid,icode) keys in {pdb_path}: {head}"
        )


def get_protein_sequence_from_universe(
    u: mda.Universe, chain_id: Optional[str] = None
) -> str:
    seq = []
    for res in u.residues:
        if not is_standard_aa(res):
            continue
        if chain_id is not None and chain_of_res(res) != str(chain_id).strip():
            continue
        aa3 = res.resname.strip().upper()
        one = AA3_TO_1.get(aa3, "X")
        seq.append(one)
    return "".join(seq)


def save_rmsd_distribution(
    vals: np.ndarray,
    out_dir: Path,
    bin_width: float = 0.1,
    max_rmsd: float = 5.0,
    make_plot: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = np.arange(0.0, max_rmsd + bin_width, bin_width)
    hist, edges = np.histogram(vals, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    df = pd.DataFrame({"rmsd_bin_center": centers, "count": hist})
    csv_path = out_dir / "rmsd_hist.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def process_group(args, group_df: pd.DataFrame):
    results = []
    errors = []

    first_row = group_df.iloc[0]
    apo_rel = Path(first_row["apo_protein_fn"])
    protein_id = first_row.get("protein_id", None)

    apo_path = (args.apo_source / apo_rel).resolve()
    if not apo_path.exists():
        msg = f"apo PDB not found: {apo_path}"
        for idx, row in group_df.iterrows():
            errors.append(
                {
                    "idx": idx,
                    "apo_protein_fn": row["apo_protein_fn"],
                    "holo_protein_fn": row["holo_protein_fn"],
                    "ligand_fn": row["ligand_fn"],
                    "error": msg,
                }
            )
        return results, errors

    group_dir = apo_rel.parent
    out_dir = (args.dest / group_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    apo_base = apo_rel.name

    parts = apo_base.split("_")
    if len(parts) < 2:
        msg = f"Cannot parse chain ID from apo basename: {apo_base}"
        for idx, row in group_df.iterrows():
            errors.append(
                {
                    "idx": idx,
                    "apo_protein_fn": row["apo_protein_fn"],
                    "holo_protein_fn": row["holo_protein_fn"],
                    "ligand_fn": row["ligand_fn"],
                    "error": msg,
                }
            )
        return results, errors
    chain_id = parts[1]

    apo_pocket_out = out_dir / apo_base.replace(".pdb", "_pocket10.pdb")

    apo_u = safe_universe(apo_path)
    if getattr(apo_u, "trajectory", None) is not None and len(apo_u.trajectory) > 1:
        apo_u.trajectory[0]
    check_duplicate_residue_keys(apo_u, apo_path)
    apo_lut = build_residue_lookup(apo_u)

    apo_all_keys = {residue_key(res) for res in apo_u.residues if is_standard_aa(res)}

    per_holo_data = []

    radii = (10.0, 15.0)

    for idx, row in group_df.iterrows():
        holo_rel = Path(row["holo_protein_fn"])
        lig_rel = Path(row["ligand_fn"])

        holo_path = (args.holo_source / holo_rel).resolve()
        ligand_path = (args.ligand_source / lig_rel).resolve()

        if not holo_path.exists():
            errors.append(
                {
                    "idx": idx,
                    "apo_protein_fn": apo_rel.as_posix(),
                    "holo_protein_fn": holo_rel.as_posix(),
                    "ligand_fn": lig_rel.as_posix(),
                    "error": f"holo PDB not found: {holo_path}",
                }
            )
            continue

        if not ligand_path.exists():
            errors.append(
                {
                    "idx": idx,
                    "apo_protein_fn": apo_rel.as_posix(),
                    "holo_protein_fn": holo_rel.as_posix(),
                    "ligand_fn": lig_rel.as_posix(),
                    "error": f"ligand SDF not found: {ligand_path}",
                }
            )
            continue

        try:
            holo_u = safe_universe(holo_path)
            if getattr(holo_u, "trajectory", None) is not None and len(holo_u.trajectory) > 1:
                holo_u.trajectory[0]
            check_duplicate_residue_keys(holo_u, holo_path)

            lig_coords_heavy = read_ligand_coords_heavy_only(ligand_path)
            holo_lut = build_residue_lookup(holo_u)

            metrics_by_r = {}

            for r in radii:
                pocket_keys = select_pocket_residue_keys_naive_all(
                    holo_u, lig_coords_heavy, r
                )
                if not pocket_keys:
                    raise ValueError(
                        f"No pocket residues within {r} Å (heavy-only) for {holo_rel}"
                    )

                consistent_keys, filter_report = intersect_and_verify_pocket(
                    holo_lut,
                    apo_lut,
                    pocket_keys,
                    require_same_resname=args.require_same_resname,
                    fallback_heavy_atom_match=args.fallback_heavy_atom_match,
                )
                if not consistent_keys:
                    raise ValueError(
                        f"Pocket residues within {r} Å found but none pass apo/holo "
                        f"consistency for {holo_rel}"
                    )

                sc_rmsd = compute_pocket_sidechain_rmsd(
                    holo_u, apo_u, consistent_keys
                )
                bb_rmsd = compute_pocket_backbone_rmsd(
                    holo_u, apo_u, consistent_keys
                )
                all_rmsd = compute_pocket_all_heavy_rmsd(
                    holo_u, apo_u, consistent_keys
                )

                log_print(
                    f"{apo_base} (r={r:.1f} Å, all chains, holo={holo_rel.name}) → "
                    f"Backbone RMSD={bb_rmsd:.3f} Å, "
                    f"Sidechain RMSD={sc_rmsd:.3f} Å, "
                    f"Pocket(all-heavy) RMSD={all_rmsd:.3f} Å"
                )

                metrics_by_r[r] = {
                    "pocket_keys": pocket_keys,
                    "consistent_keys": consistent_keys,
                    "pocket_sidechain_rmsd": sc_rmsd,
                    "pocket_backbone_rmsd": bb_rmsd,
                    "pocket_allheavy_rmsd": all_rmsd,
                    "filter_report": filter_report,
                }

            per_holo_data.append(
                {
                    "idx": idx,
                    "row": row,
                    "holo_rel": holo_rel,
                    "lig_rel": lig_rel,
                    "metrics_by_r": metrics_by_r,
                }
            )

        except Exception as e:
            errors.append(
                {
                    "idx": idx,
                    "apo_protein_fn": apo_rel.as_posix(),
                    "holo_protein_fn": holo_rel.as_posix(),
                    "ligand_fn": lig_rel.as_posix(),
                    "error": str(e),
                }
            )
            continue

    if not per_holo_data:
        return results, errors

    key_sets_10 = [
        set(d["metrics_by_r"][10.0]["consistent_keys"]) for d in per_holo_data
    ]
    union_keys_10 = set().union(*key_sets_10)
    candidate_unified_10 = union_keys_10 & apo_all_keys

    if not candidate_unified_10:
        msg = (
            f"No unified pocket residues (union∩apo empty) for apo {apo_rel}"
        )
        for d in per_holo_data:
            row = d["row"]
            errors.append(
                {
                    "idx": d["idx"],
                    "apo_protein_fn": apo_rel.as_posix(),
                    "holo_protein_fn": row["holo_protein_fn"],
                    "ligand_fn": row["ligand_fn"],
                    "error": msg,
                }
            )
        return results, errors

    unified_keys_10 = candidate_unified_10
    log_print(
        f"Unified 10 Å pocket (union∩apo) for apo {apo_rel}: "
        f"{len(unified_keys_10)} residues over {len(per_holo_data)} holos"
    )

    export_residues_to_pdb_heavy_only_with_order(apo_u, unified_keys_10, apo_pocket_out)
    apo_pocket_rel = apo_pocket_out.relative_to(args.dest)

    kept_count = 0

    for d in per_holo_data:
        row = d["row"]
        holo_rel = d["holo_rel"]
        lig_rel = d["lig_rel"]
        metrics_by_r = d["metrics_by_r"]
        idx = d["idx"]

        holo_path = (args.holo_source / holo_rel).resolve()
        ligand_path = (args.ligand_source / lig_rel).resolve()

        try:
            holo_u = safe_universe(holo_path)
            if getattr(holo_u, "trajectory", None) is not None and len(holo_u.trajectory) > 1:
                holo_u.trajectory[0]
            check_duplicate_residue_keys(holo_u, holo_path)
            holo_lut = build_residue_lookup(holo_u)

            cons_u, filt_u = intersect_and_verify_pocket(
                holo_lut,
                apo_lut,
                unified_keys_10,
                require_same_resname=args.require_same_resname,
                fallback_heavy_atom_match=args.fallback_heavy_atom_match,
            )

            if set(cons_u) != unified_keys_10:
                errors.append(
                    {
                        "idx": idx,
                        "apo_protein_fn": apo_rel.as_posix(),
                        "holo_protein_fn": holo_rel.as_posix(),
                        "ligand_fn": lig_rel.as_posix(),
                        "error": (
                            f"Unified pocket residues not fully consistent for holo {holo_rel}; "
                            f"kept {len(cons_u)}/{len(unified_keys_10)} keys"
                        ),
                    }
                )
                continue

            holo_base = holo_rel.name
            holo_pocket_out = out_dir / holo_base.replace(".pdb", "_pocket10.pdb")
            export_residues_to_pdb_heavy_only_with_order(
                holo_u, unified_keys_10, holo_pocket_out
            )

            ligand_out = out_dir / lig_rel.name
            if not ligand_out.exists():
                ligand_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ligand_path, ligand_out)
            ligand_rel2 = ligand_out.relative_to(args.dest)

            fasta_rel = None
            if protein_id is not None:
                fasta_dir = args.dest / "seqs_fasta"
                fasta_dir.mkdir(parents=True, exist_ok=True)
                fasta_rel = Path("seqs_fasta") / f"{protein_id}.fasta"
                fasta_path = args.dest / fasta_rel
                if not fasta_path.exists():
                    seq = get_protein_sequence_from_universe(apo_u, chain_id=chain_id)
                    if seq:
                        with open(fasta_path, "w", encoding="utf-8") as f:
                            f.write(f">{protein_id}\n")
                            for i in range(0, len(seq), 60):
                                f.write(seq[i : i + 60] + "\n")
                    else:
                        log_print(
                            f"Empty protein sequence for {protein_id} from {apo_path}, "
                            f"skip writing fasta."
                        )

            if args.save_filter_report:
                filt = metrics_by_r[10.0]["filter_report"]
                if filt:
                    report_path = out_dir / (
                        holo_base.replace(".pdb", "_pocket10.filter_report.csv")
                    )
                    df_filt = pd.DataFrame(filt)
                    with open(report_path, "w", encoding="utf-8") as f:
                        df_filt.to_csv(f, index=False)

            holo_pocket_rel = holo_pocket_out.relative_to(args.dest)

            results.append(
                {
                    "ok": True,
                    "idx": idx,
                    "protein_fn": str(apo_rel),
                    "chain_id": chain_id,
                    "out_dir": str(out_dir),
                    "protein_id": protein_id,
                    "fasta_index": str(fasta_rel) if fasta_rel is not None else None,

                    "n_pocket_residues_10": len(
                        metrics_by_r[10.0]["pocket_keys"]
                    ),
                    "n_consistent_residues_10": len(
                        metrics_by_r[10.0]["consistent_keys"]
                    ),
                    "pocket_sidechain_rmsd_10": metrics_by_r[10.0][
                        "pocket_sidechain_rmsd"
                    ],
                    "pocket_backbone_rmsd_10": metrics_by_r[10.0][
                        "pocket_backbone_rmsd"
                    ],
                    "pocket_allheavy_rmsd_10": metrics_by_r[10.0][
                        "pocket_allheavy_rmsd"
                    ],

                    "n_pocket_residues_15": len(
                        metrics_by_r[15.0]["pocket_keys"]
                    ),
                    "n_consistent_residues_15": len(
                        metrics_by_r[15.0]["consistent_keys"]
                    ),
                    "pocket_sidechain_rmsd_15": metrics_by_r[15.0][
                        "pocket_sidechain_rmsd"
                    ],
                    "pocket_backbone_rmsd_15": metrics_by_r[15.0][
                        "pocket_backbone_rmsd"
                    ],
                    "pocket_allheavy_rmsd_15": metrics_by_r[15.0][
                        "pocket_allheavy_rmsd"
                    ],

                    "unified_n_residues_10": len(unified_keys_10),

                    "holo_pocket10": holo_pocket_rel.as_posix(),
                    "apo_pocket10": apo_pocket_rel.as_posix(),
                    "ligand": ligand_rel2.as_posix(),
                }
            )
            kept_count += 1

        except Exception as e:
            errors.append(
                {
                    "idx": idx,
                    "apo_protein_fn": apo_rel.as_posix(),
                    "holo_protein_fn": holo_rel.as_posix(),
                    "ligand_fn": lig_rel.as_posix(),
                    "error": str(e),
                }
            )

    if kept_count == 0:
        log_print(f"No valid holo for unified pocket of apo {apo_rel}")

    return results, errors


def str2bool(x):
    return str(x).lower() in {"1", "true", "yes", "y"}


# ulimit -n 614400
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holo_source", type=str, required=True)
    parser.add_argument("--apo_source", type=str, required=True)
    parser.add_argument("--ligand_source", type=str, required=True)
    parser.add_argument("--dest", type=str, required=True)

    parser.add_argument(
        "--require_same_resname", type=str2bool, default=True,
        help="Require same residue name between apo/holo (default: True)",
    )
    parser.add_argument(
        "--fallback_heavy_atom_match", type=str2bool, default=True,
        help="When atom-name sets mismatch, try matching heavy-atom names (default: True)",
    )
    parser.add_argument(
        "--save_filter_report", type=str2bool, default=True,
        help="Save per-holo pocket filter report CSV (default: True)",
    )

    args = parser.parse_args()

    args.holo_source = Path(args.holo_source)
    args.apo_source = Path(args.apo_source)
    args.ligand_source = Path(args.ligand_source)
    args.dest = Path(args.dest)
    os.makedirs(args.dest, exist_ok=False)

    index_file_path = args.holo_source / "index.csv"
    if not index_file_path.exists():
        rows = []
        for holo_pdb in args.holo_source.rglob("*_holo_min.pdb"):
            rel_holo = holo_pdb.relative_to(args.holo_source)
            parts = rel_holo.parts
            if len(parts) < 2:
                continue

            family = parts[0]

            stem = holo_pdb.stem  # 3upr_C_rec_Lig_3upr_C_rec_3upr_1kx_lig_tt_min_0_holo_min
            if not stem.endswith("_holo_min"):
                continue

            core = stem[:-len("_holo_min")]  # 3upr_C_rec_Lig_3upr_C_rec_3upr_1kx_lig_tt_min_0

            core_parts = core.split("_Lig_")[0].split("_")
            if len(core_parts) < 3:
                continue
            protein_id = "_".join(core_parts[:3])

            apo_rel = Path(family) / f"{protein_id}_apo_min.pdb"
            apo_abs = args.apo_source / apo_rel

            if "_Lig_" not in core:
                continue
            lig_core = core.split("_Lig_", 1)[1]
            lig_name = lig_core + ".sdf"
            lig_rel = Path(family) / lig_name
            lig_abs = args.ligand_source / lig_rel

            if not apo_abs.exists() or not lig_abs.exists():
                print(f"[WARN] Missing apo/ligand for holo {rel_holo}")
                continue

            rows.append({
                "apo_protein_fn": str(apo_rel).replace(os.sep, "/"),
                "holo_protein_fn": str(rel_holo).replace(os.sep, "/"),
                "ligand_fn": str(lig_rel).replace(os.sep, "/"),
                "protein_id": protein_id,
            })

        if not rows:
            raise RuntimeError(f"No valid holo/apo/ligand triplets found under {args.holo_source}")

        df_gen = pd.DataFrame(rows)
        df_gen.to_csv(index_file_path, index=False)
        print(f"[INFO] Generated new index.csv at {index_file_path} with {len(df_gen)} rows.")

    df_index = pd.read_csv(index_file_path)

    required_cols = {"apo_protein_fn", "holo_protein_fn", "ligand_fn"}
    missing = required_cols - set(df_index.columns)
    if missing:
        raise ValueError(f"index CSV missing columns: {missing}")

    results: List[Dict] = []
    errors: List[Dict] = []

    log_print(f"Total rows: {len(df_index)}")
    log_print(
        f"require_same_resname: {args.require_same_resname}, "
        f"fallback_heavy_atom_match: {args.fallback_heavy_atom_match}"
    )

    num_failed_groups = 0

    grouped = df_index.groupby("apo_protein_fn")
    pbar = tqdm(grouped, total=len(grouped))
    pbar.set_description(f"#failed_groups: {num_failed_groups}")

    for apo_name, group_df in pbar:
        try:
            group_results, group_errors = process_group(args, group_df)
            results.extend(group_results)
            errors.extend(group_errors)
        except Exception as e:
            num_failed_groups += 1
            pbar.set_description(f"#failed_groups: {num_failed_groups}")
            for idx, row in group_df.iterrows():
                errors.append(
                    {
                        "idx": idx,
                        "apo_protein_fn": row["apo_protein_fn"],
                        "holo_protein_fn": row["holo_protein_fn"],
                        "ligand_fn": row["ligand_fn"],
                        "error": str(e),
                    }
                )

    success_csv = (args.dest / "success_log.csv").resolve()
    error_csv = (args.dest / "error_log.csv").resolve()

    if results:
        df_success = pd.DataFrame(results)
        df_success.to_csv(success_csv, index=False)
        log_print(f"Success: {len(results)} (see {success_csv})")

        for col in [
            "pocket_backbone_rmsd_10",
            "pocket_sidechain_rmsd_10",
            "pocket_allheavy_rmsd_10",
        ]:
            if col in df_success.columns:
                vals = df_success[col].dropna().values.astype(float)
                dist_dir = args.dest / f"{col}_distribution"
                csv_path = save_rmsd_distribution(
                    vals,
                    out_dir=dist_dir,
                    bin_width=0.1,
                    max_rmsd=5.0,
                    make_plot=False,
                )
                log_print(f"RMSD distribution for {col} saved to {csv_path}")

    if errors:
        df_error = pd.DataFrame(errors)
        df_error.to_csv(error_csv, index=False)
        log_print(f"Errors: {len(errors)} (see {error_csv})")

    log_print("Done.")


if __name__ == "__main__":
    main()
    print("Finished.")
