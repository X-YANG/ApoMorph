############################
# pocket minimized#
############################
import sys
import argparse
from pathlib import Path
import os
from time import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed  # 改：用线程池监督子进程
import multiprocessing as mp
from rdkit import Chem
import functools
import traceback
import hashlib

print = functools.partial(print, flush=True)


# =========================
# Biopython/RDKit
# =========================
STD_AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"
}


def quick_validate_pdb(pdb_path: Path,
                       min_protein_res: int = 20,
                       min_bb_complete_ratio: float = 0.75):
    try:
        if not pdb_path.exists() or pdb_path.stat().st_size < 1024:
            return False, "PDB missing or too small"
        from Bio.PDB import PDBParser
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("x", str(pdb_path))

        try:
            model0 = next(iter(struct))
        except StopIteration:
            return False, "No model found"

        total_prot_res = 0
        bb_ok = 0
        for chain in model0:
            for res in chain:
                hetflag, resseq, icode = res.id
                if hetflag != ' ':
                    continue
                if res.get_resname().strip() not in STD_AA3:
                    continue
                total_prot_res += 1
                names = {a.get_name(): a for a in res.get_atoms()}
                if all(n in names for n in ("N", "CA", "C", "O")):
                    bb_ok += 1

        if total_prot_res < min_protein_res:
            return False, f"Too few protein residues ({total_prot_res})"
        ratio = bb_ok / max(1, total_prot_res)
        if ratio < min_bb_complete_ratio:
            return False, f"Backbone completeness too low ({ratio:.2f})"
        return True, "OK"
    except Exception as e:
        return False, f"Biopython parse error: {e}"


def quick_validate_sdf(sdf_path: Path):
    try:
        if not sdf_path.exists() or sdf_path.stat().st_size < 100:
            return False, "SDF missing or too small"
        sup = Chem.SDMolSupplier(str(sdf_path), removeHs=True)

        mol = None
        if sup:
            for m in sup:
                if m is not None:
                    mol = m
                    break
        if mol is None:
            return False, "RDKit read failed"

        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        if n == 0:
            return False, "No atoms"
        for i in range(n):
            p = conf.GetAtomPosition(i)
            if not (abs(p.x) < 1e6 and abs(p.y) < 1e6 and abs(p.z) < 1e6):
                return False, "Coord out of range"
        return True, "OK"
    except Exception as e:
        return False, f"RDKit error: {e}"


def _child_runner(q, args_tuple):
    try:
        res = minimize_one(*args_tuple)
        q.put(("ok", res))
    except Exception as e:
        tb = traceback.format_exc()
        q.put(("err", f"{type(e).__name__}: {e}\n{tb}"))
    finally:
        try:
            q.close()
        except Exception:
            pass


def run_job_with_timeout(args_tuple, timeout_sec=600, start_method="spawn"):
    ctx = mp.get_context(start_method)
    q = ctx.Queue()
    p = ctx.Process(target=_child_runner, args=(q, args_tuple))
    p.start()
    p.join(timeout=timeout_sec)
    pose_name = args_tuple[0]
    if p.is_alive():
        try:
            if hasattr(p, "kill"):
                p.kill()
            else:
                p.terminate()
        except Exception:
            pass
        p.join(2.0)
        try:
            q.close()
            if hasattr(q, "join_thread"):
                q.join_thread()
        except Exception:
            pass
        return pose_name, False, f"Timeout after {timeout_sec}s"
    else:
        try:
            status, payload = q.get(timeout=10.0)
        except Exception:
            try:
                q.close()
            except Exception:
                pass
            return pose_name, False, "No result from child process"
        finally:
            try:
                q.close()
            except Exception:
                pass
        if status == "ok":
            return payload
        else:
            return pose_name, False, payload


def stable_seed_from_name(name: str, base_seed: int) -> int:
    h = int(hashlib.blake2b(name.encode('utf-8'), digest_size=4).hexdigest(), 16)
    return (base_seed ^ h) % (2 ** 31 - 1)


# ============================================================
# Apo Minimize Worker
# ============================================================
def minimize_one(pose_name, lig_name, out_name, init_flags,
                 pocket_dist_cutoff: float = 15.0,
                 random_seed: int = 42,
                 rmsd_retry_threshold: float = 2.0,
                 max_resample: int = 8):
    try:
        from pathlib import Path
        from pyrosetta import init, pose_from_pdb, create_score_function
        from pyrosetta.rosetta.core.select.residue_selector import (
            ChainSelector,
            ResidueIndexSelector, NotResidueSelector
        )
        from pyrosetta.rosetta.protocols.minimization_packing import MinMover
        from pyrosetta.rosetta.core.select.movemap import MoveMapFactory, mm_enable, mm_disable
        from pyrosetta.rosetta.protocols.moves import (
            MonteCarlo, SequenceMover, RepeatMover,
        )
        from pyrosetta.rosetta.protocols.simple_moves import SmallMover, ShearMover
        from pyrosetta.rosetta import core
        from pyrosetta.rosetta.protocols.constraint_generator import (
            CoordinateConstraintGenerator,
            AddConstraints
        )
        import numpy as np
        from rdkit import Chem
        from pyrosetta.rosetta.core.scoring import all_atom_rmsd
        from pyrosetta import Pose
        from pyrosetta.rosetta.core.scoring import fa_rep

        def pose_from_first_model(pdb_path: str):
            with open(pdb_path, 'r') as f:
                lines = f.readlines()

            has_model = any(line.startswith("MODEL") for line in lines)
            if not has_model:
                return pose_from_pdb(pdb_path)

            buf = []
            in_model = False
            for line in lines:
                if line.startswith("MODEL"):
                    if in_model:
                        break
                    in_model = True
                    continue
                if line.startswith("ENDMDL") and in_model:
                    break
                if in_model:
                    buf.append(line)

            pdb_str = "".join(buf)
            if not pdb_str.endswith("\n"):
                pdb_str += "\n"

            try:
                from pyrosetta.rosetta.core.import_pose import pose_from_pdbstring as rosetta_pose_from_pdbstring
                temp_pose = Pose()
                rosetta_pose_from_pdbstring(temp_pose, pdb_str)
                return temp_pose
            except Exception:
                import tempfile, os
                with tempfile.NamedTemporaryFile("w", suffix="_model1.pdb", delete=False) as tmp:
                    tmp.write(pdb_str)
                    tmp_path = tmp.name
                try:
                    temp_pose = pose_from_pdb(tmp_path)
                finally:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
                return temp_pose

        prot_key = Path(pose_name).name  # 或者用相对路径/不含目录的唯一键
        seed_val = stable_seed_from_name(prot_key, random_seed)

        local_flags = init_flags + f" -constant_seed -seed_offset {seed_val}"
        init(local_flags)

        apo_pose = pose_from_first_model(str(pose_name))
        pose_original = apo_pose.clone()

        if not os.path.exists(lig_name):
            raise FileNotFoundError(f"Ligand file not found: {lig_name}")
        sup = Chem.SDMolSupplier(str(lig_name), removeHs=True)
        mol = None
        if sup:
            for m in sup:
                if m is not None:
                    mol = m
                    break
        if mol is None:
            raise RuntimeError(f"RDKit failed to read ligand: {lig_name}")
        conf = mol.GetConformer()
        lig_coords = np.array([[conf.GetAtomPosition(i).x,
                                conf.GetAtomPosition(i).y,
                                conf.GetAtomPosition(i).z]
                               for i in range(mol.GetNumAtoms())])
        lig_center = lig_coords.mean(axis=0)

        pocket_indices = []
        for i in range(1, apo_pose.total_residue() + 1):
            res = apo_pose.residue(i)
            if not res.is_protein():
                continue
            res_coords = np.array([[a.xyz().x, a.xyz().y, a.xyz().z] for a in res.atoms()])
            dmin = np.min(np.linalg.norm(res_coords[:, None, :] - lig_coords[None, :, :], axis=2))
            if dmin <= pocket_dist_cutoff:
                pocket_indices.append(i)
        if not pocket_indices:
            raise RuntimeError(f"No residues within {pocket_dist_cutoff} Å of ligand in {pose_name}")

        anchor_candidates = []
        for i in range(1, apo_pose.total_residue() + 1):
            r = apo_pose.residue(i)
            if r.is_protein() and r.has("CA"):
                pos = r.atom("CA").xyz()
                dist = np.linalg.norm(np.array([pos.x, pos.y, pos.z]) - lig_center)
                anchor_candidates.append((i, r.chain(), dist))
        anchor_candidates.sort(key=lambda x: x[2], reverse=True)

        anchor_ids = [a[0] for a in anchor_candidates[:5]]  # 改成5
        print(f"[INFO] Anchors: {anchor_ids}")

        pocket_sel = ResidueIndexSelector(",".join(map(str, pocket_indices)))
        not_pocket_sel = NotResidueSelector(pocket_sel)
        anchor_sel = ResidueIndexSelector(",".join(map(str, anchor_ids)))

        def all_atom_rmsd_subset(p1, p2, residue_indices, offset=0):
            c1, c2 = [], []
            for k, i in enumerate(residue_indices, 1):
                idx1 = k if (i > p1.total_residue()) else i
                idx2 = i
                if idx1 > p1.total_residue() or idx2 > p2.total_residue():
                    continue
                res1, res2 = p1.residue(idx1), p2.residue(idx2)
                nat = min(res1.natoms(), res2.natoms())
                for j in range(1, nat + 1):
                    a1, a2 = res1.atom(j), res2.atom(j)
                    c1.append((a1.xyz().x, a1.xyz().y, a1.xyz().z))
                    c2.append((a2.xyz().x, a2.xyz().y, a2.xyz().z))
            if not c1:
                return 0.0
            arr1, arr2 = np.array(c1), np.array(c2)
            diff = arr1 - arr2
            return np.sqrt((diff ** 2).sum() / len(diff))

        def run_once(bb_sigma_deg: float, chi_sigma_deg: float, mc_temp: float):
            trial_pose = pose_original.clone()
            try:
                trial_pose.remove_constraints()
            except Exception:
                pass

            # --- score + movemap ---
            scorefxn = create_score_function("ref2015")
            # w_rep = scorefxn.get_weight(fa_rep)
            # scorefxn.set_weight(fa_rep, w_rep * 2.0)

            mmf = MoveMapFactory()
            mmf.all_bb(False)
            mmf.all_chi(False)
            mmf.all_jumps(False)
            # pocket_sel = ResidueIndexSelector(",".join(str(i) for i in pocket_indices))
            # not_pocket_sel = NotResidueSelector(pocket_sel)
            mmf.add_bb_action(mm_enable, pocket_sel)
            mmf.add_chi_action(mm_enable, pocket_sel)
            mmf.add_bb_action(mm_disable, not_pocket_sel)
            mmf.add_chi_action(mm_disable, not_pocket_sel)
            # anchor_sel = ResidueIndexSelector(",".join(str(i) for i in anchor_ids))
            mmf.add_bb_action(mm_disable, anchor_sel)
            mmf.add_chi_action(mm_disable, anchor_sel)
            movemap = mmf.create_movemap_from_pose(trial_pose)

            ccg = CoordinateConstraintGenerator()
            ccg.set_residue_selector(not_pocket_sel)
            ccg.set_sd(0.5)
            ccg.set_ca_only(True)
            addc = AddConstraints()
            addc.add_generator(ccg)
            addc.apply(trial_pose)

            ccg_anchor = CoordinateConstraintGenerator()
            ccg_anchor.set_residue_selector(anchor_sel)
            ccg_anchor.set_sd(0.05)
            ccg_anchor.set_ca_only(True)
            addc2 = AddConstraints()
            addc2.add_generator(ccg_anchor)
            addc2.apply(trial_pose)

            for j in range(1, trial_pose.fold_tree().num_jump() + 1):
                movemap.set_jump(j, False)

            scorefxn.set_weight(core.scoring.coordinate_constraint, 2.0)

            for i in pocket_indices:
                if trial_pose.residue(i).is_protein():
                    trial_pose.set_phi(i,
                                       trial_pose.phi(i) + np.random.normal(0, bb_sigma_deg))
                    trial_pose.set_psi(i,
                                       trial_pose.psi(i) + np.random.normal(0, bb_sigma_deg))
                    for chi_idx in range(1, trial_pose.residue(i).nchi() + 1):
                        trial_pose.set_chi(
                            chi_idx, i,
                            trial_pose.chi(chi_idx, i) + np.random.normal(0, chi_sigma_deg))

            mc = MonteCarlo(trial_pose, scorefxn, mc_temp)
            small = SmallMover(movemap, 15.0, 1)
            shear = ShearMover(movemap, 15.0, 1)
            small.scorefxn(scorefxn)
            shear.scorefxn(scorefxn)
            seq_once = SequenceMover()
            seq_once.add_mover(small)
            seq_once.add_mover(shear)
            seq_repeat = RepeatMover(seq_once, 10)
            for _ in range(5):
                seq_repeat.apply(trial_pose)
                mc.boltzmann(trial_pose)
            mc.recover_low(trial_pose)

            min_mover = MinMover()
            min_mover.movemap(movemap)
            min_mover.score_function(scorefxn)
            min_mover.min_type("dfpmin_armijo_nonmonotone")
            min_mover.cartesian(False)
            min_mover.apply(trial_pose)

            rmsd_total = all_atom_rmsd(pose_original, trial_pose)
            rmsd_pocket = all_atom_rmsd_subset(pose_original, trial_pose, pocket_indices)
            non_pocket = [i for i in range(1, pose_original.total_residue() + 1)
                          if i not in pocket_indices and pose_original.residue(i).is_protein()]
            rmsd_non_pocket = all_atom_rmsd_subset(pose_original, trial_pose, non_pocket)

            if len(non_pocket) >= 2:
                r1 = pose_original.residue(non_pocket[0]).atom("CA").xyz()
                r2 = pose_original.residue(non_pocket[-1]).atom("CA").xyz()
                _rr1 = trial_pose.residue(non_pocket[0]).atom("CA").xyz()
                _rr2 = trial_pose.residue(non_pocket[-1]).atom("CA").xyz()
                inter_CA_distance_diff = ((r2 - r1).norm() - (_rr2 - _rr1).norm())
            else:
                inter_CA_distance_diff = None

            anchor_shifts = []
            for idx in anchor_ids:
                if idx <= pose_original.total_residue() and trial_pose.residue(idx).has("CA"):
                    xyz0 = pose_original.residue(idx).atom("CA").xyz()
                    xyz1 = trial_pose.residue(idx).atom("CA").xyz()
                    dx = xyz1.x - xyz0.x
                    dy = xyz1.y - xyz0.y
                    dz = xyz1.z - xyz0.z
                    shift = (dx ** 2 + dy ** 2 + dz ** 2) ** 0.5
                    anchor_shifts.append(shift)

            if anchor_shifts:
                max_shift = max(anchor_shifts)
                mean_shift = sum(anchor_shifts) / len(anchor_shifts)
                min_shift = min(anchor_shifts)
            else:
                min_shift, mean_shift, max_shift = None, None, None


            return trial_pose, {"rmsd_total": rmsd_total,
                                   "rmsd_pocket": rmsd_pocket,
                                   "rmsd_non_pocket": rmsd_non_pocket,
                                   "inter_CA_distance_diff": inter_CA_distance_diff,
                                   "min_shift": min_shift,
                                   "mean_shift": mean_shift,
                                   "max_shift": max_shift,
                                   }

        bb_sigmas = [2.0, 1.5, 1.5, 1.0, 1.0, 0.5, 0.0]
        chi_sigmas = [15.0, 15.0, 10.0, 10.0, 5.0, 5.0, 5.0]
        mc_temps = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]

        tries = min(max_resample + 1, len(bb_sigmas))
        best_pose, best_metrics, best_try = None, None, -1
        for attempt in range(tries):
            np.random.seed((seed_val ^ ((attempt + 1) * 0x9e3779b1)) % (2 ** 31 - 1))
            pose_try, metrics = run_once(bb_sigmas[attempt], chi_sigmas[attempt], mc_temps[attempt])
            print(f"[TRY {attempt + 1}/{tries}] pocket_rmsd={metrics['rmsd_pocket']:.3f} Å "
                  f"(total={metrics['rmsd_total']:.3f}, non_pocket={metrics['rmsd_non_pocket']:.3f})")

            if (best_metrics is None) or (metrics["rmsd_pocket"] < best_metrics["rmsd_pocket"]):
                best_pose, best_metrics, best_try = pose_try, metrics, attempt + 1

            if metrics["rmsd_pocket"] <= rmsd_retry_threshold:
                print(f"[ACCEPT] threshold {rmsd_retry_threshold} Å met at try {attempt + 1}")
                best_pose, best_metrics, best_try = pose_try, metrics, attempt + 1
                break

        print(f"[RMSD] {Path(pose_name).stem}: "
              f"total={best_metrics['rmsd_total']:.3f} | pocket={best_metrics['rmsd_pocket']:.3f} | "
              f"non_pocket={best_metrics['rmsd_non_pocket']:.3f}")
        if best_metrics['inter_CA_distance_diff'] is not None:
            print(f"[inter_CA_distance_diff] {Path(pose_name).stem}:", f"{best_metrics['inter_CA_distance_diff']:.3f}")
        if best_metrics['min_shift'] is not None:
            print(f"[ANCHOR-SHIFT] {Path(pose_name).stem}: "
              f"min={best_metrics['min_shift']:.4f} Å | max={best_metrics['max_shift']:.4f} Å | mean={best_metrics['mean_shift']:.4f} Å")

        Path(os.path.dirname(out_name)).mkdir(parents=True, exist_ok=True)
        best_pose.dump_pdb(out_name)
        print(f"[OK] {Path(pose_name).stem} minimized → {out_name} (best_try={best_try}, "
              f"pocket_rmsd={best_metrics['rmsd_pocket']:.3f} Å)")

        return pose_name, True, {
            "rmsd_total": best_metrics["rmsd_total"],
            "rmsd_pocket": best_metrics["rmsd_pocket"],
            "rmsd_non_pocket": best_metrics["rmsd_non_pocket"],
            "inter_CA_distance_diff": best_metrics["inter_CA_distance_diff"],
            "min_shift": best_metrics["min_shift"],
            "mean_shift": best_metrics["mean_shift"],
            "max_shift": best_metrics["max_shift"]
        }


    except Exception as e:
        return pose_name, False, f"{type(e).__name__}: {e}"


def is_pdb_complete(pdb_path: Path) -> bool:
    if not pdb_path.exists() or pdb_path.stat().st_size < 500:
        return False
    try:
        with open(pdb_path, "rb") as f:
            tail = f.read()[-4096:]
        return b"#END_POSE_ENERGIES_TABLE" in tail
    except Exception:
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dest', type=Path)
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--dist_cutoff', type=float, default=15.0)
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=max(1, int((os.cpu_count() or 1) * 0.5)))

    parser.add_argument('--timeout_sec', type=int, default=21600, help='Per-job hard timeout in seconds')  # 新增
    args = parser.parse_args()

    datadir: Path = args.dest

    processed_dir = args.outdir
    processed_dir.mkdir(parents=True, exist_ok=False)

    index = pd.read_csv(os.path.join(datadir, "index.csv"))

    init_flags = " ".join([
        "-ignore_unrecognized_res true",
        "-use_input_sc false",
        "-ex1 -ex2 -ex1aro -ex2aro",
    ])

    tic = time()

    failed, rmsd_records = [], []

    unique_proteins = sorted(set(index["protein_fn"]))
    print(f"Unique proteins (Apo minimize): {len(unique_proteins)}")

    job_args_list = []
    for prot in unique_proteins:
        pdb_in = (datadir / prot).resolve()

        ok_pdb, why_pdb = quick_validate_pdb(pdb_in)
        if not ok_pdb:
            failed.append((str(pdb_in), f"Precheck PDB: {why_pdb}"))
            continue

        rel_subdir = pdb_in.parent.relative_to(datadir.resolve())
        ligs = list(index.loc[index["protein_fn"] == prot, "ligand_fn"])
        lig_example = None
        reason = None
        for lig_rel in ligs:
            lig_path = datadir / lig_rel
            ok_sdf, why_sdf = quick_validate_sdf(lig_path)
            if ok_sdf:
                lig_example = str(lig_path)
                break
            else:
                reason = why_sdf
        if lig_example is None:
            failed.append((prot, f"No readable ligand ({reason})"))
            continue

        out_apo = processed_dir / rel_subdir / f"{Path(prot).stem}_apo_min.pdb"
        job_args_list.append((str(pdb_in), lig_example, str(out_apo),
                              init_flags, args.dist_cutoff, args.random_seed))

    total = len(job_args_list)
    print(f"Submitted {total} Apo jobs | Skipped (precheck)={len(failed)}")

    if total == 0:
        print("[STOP] Nothing to do.")
        failed_path = processed_dir / "failed_minimized.txt"
        with open(failed_path, 'w') as f:
            for pdb_in, err in failed:
                f.write(f"{pdb_in}\t{err}\n")
        return

    done = 0
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        fut2args = {}

        for job_args in job_args_list:
            fut = ex.submit(run_job_with_timeout, job_args, args.timeout_sec, "spawn")
            fut2args[fut] = job_args

        for fut in as_completed(fut2args):
            job_args = fut2args[fut]
            pdb_in, lig_example, out_apo, _init_flags, _cutoff, _seed = job_args

            pdb_in_ret, ok, info = fut.result()
            done += 1

            if str(pdb_in_ret) != str(pdb_in):
                print(f"[WARN] Return protein_fn mismatch: {pdb_in_ret} vs {pdb_in}")

            if not ok:
                out_path = Path(out_apo)
                if is_pdb_complete(out_path):
                    print(f"[APO {done}/{total}] OVERRIDE-OK: {pdb_in} | output exists and looks complete")
                    ok = True
                    info = {
                        "rmsd_total": None,
                        "rmsd_pocket": None,
                        "rmsd_non_pocket": None,
                        "inter_CA_distance_diff": None,
                        "min_shift": None,
                        "mean_shift": None,
                        "max_shift": None,
                        "recovered": True
                    }
                else:
                    failed.append((pdb_in, info))
                    print(f"[APO {done}/{total}] FAIL: {pdb_in} | {info}")
            if ok:
                rec = {
                    "protein_fn": pdb_in,
                    "rmsd_total": None,
                    "rmsd_pocket": None,
                    "rmsd_non_pocket": None,
                    "inter_CA_distance_diff": None,
                    "anchor_min_shift": None,
                    "anchor_mean_shift": None,
                    "anchor_max_shift": None,
                    "recovered": False
                }
                if isinstance(info, dict):
                    rec.update({
                        "rmsd_total": info.get("rmsd_total"),
                        "rmsd_pocket": info.get("rmsd_pocket"),
                        "rmsd_non_pocket": info.get("rmsd_non_pocket"),
                        "inter_CA_distance_diff": info.get("inter_CA_distance_diff"),
                        "anchor_min_shift": info.get("min_shift"),
                        "anchor_mean_shift": info.get("mean_shift"),
                        "anchor_max_shift": info.get("max_shift"),
                        "recovered": info.get("recovered", False)
                    })
                rmsd_records.append(rec)

            if done % 50 == 0 or done == total:
                print(f"[APO {done}/{total}] done")

    print(f"Processing took {(time() - tic) / 60:.2f} minutes")
    pd.DataFrame(rmsd_records).to_csv(processed_dir / "apo_rmsd_summary.csv", index=False)

    failed_path = processed_dir / "failed_minimized.txt"
    with open(failed_path, 'w') as f:
        for pdb_in, err in failed:
            f.write(f"{pdb_in}\t{err}\n")
    print(f"[DONE] Failed={len(failed)} | Results in {processed_dir}")


if __name__ == "__main__":
    main()
