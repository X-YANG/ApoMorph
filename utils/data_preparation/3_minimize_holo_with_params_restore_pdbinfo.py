#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp
import pandas as pd
import numpy as np
import signal


def _as_chain_char(ch):
    return ch if isinstance(ch, str) else chr(int(ch))

def minimize_one(prot_pdb: str, lig_pdb: str, out_pdb: str,
                 dist_cutoff: float = 15.0, relax_ligand: bool = False):
    from pyrosetta import Pose, pose_from_file, create_score_function
    from pyrosetta.rosetta import core
    from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector, NotResidueSelector
    from pyrosetta.rosetta.core.select.movemap import MoveMapFactory, mm_enable, mm_disable
    from pyrosetta.rosetta.protocols.minimization_packing import MinMover
    from pyrosetta.rosetta.protocols.constraint_generator import CoordinateConstraintGenerator, AddConstraints
    from pyrosetta.rosetta.protocols.moves import MonteCarlo, SequenceMover, RepeatMover
    from pyrosetta.rosetta.protocols.simple_moves import SmallMover, ShearMover
    from pyrosetta.rosetta.core.pose import PDBInfo
    from pyrosetta.rosetta.core.import_pose import pose_from_pdbstring
    from pyrosetta.rosetta.core.scoring import fa_rep

    def pose_from_first_model(pdb_path: str):
        with open(pdb_path, 'r') as f:
            lines = f.readlines()
        has_model = any(line.startswith("MODEL") for line in lines)
        if not has_model:
            return pose_from_file(pdb_path)

        buf, in_model = [], False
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
            p = Pose()
            pose_from_pdbstring(p, pdb_str)
            return p
        except Exception:
            import tempfile, os
            with tempfile.NamedTemporaryFile("w", suffix="_model1.pdb", delete=False) as tmp:
                tmp.write(pdb_str)
                tmp_path = tmp.name
            try:
                return pose_from_file(tmp_path)
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    prot_pose = pose_from_first_model(prot_pdb)
    lig_pose = pose_from_file(lig_pdb)

    if lig_pose.total_residue() == 0:
        return prot_pdb, False, f"Ligand pose empty: {lig_pdb}"

    holo_pose = prot_pose.clone()
    holo_pose.append_pose_by_jump(lig_pose, 1)

    total_res = holo_pose.total_residue()
    lig_res = lig_pose.total_residue()
    prot_res = total_res - lig_res

    # === pocket identification ===
    lig_xyzs = np.array([[lig_pose.residue(i).xyz(j).x,
                          lig_pose.residue(i).xyz(j).y,
                          lig_pose.residue(i).xyz(j).z]
                         for i in range(1, lig_res + 1)
                         for j in range(1, lig_pose.residue(i).natoms() + 1)])
    if lig_xyzs.size == 0:
        return prot_pdb, False, f"No ligand atoms in {lig_pdb}"

    lig_center = lig_xyzs.mean(axis=0)

    pocket = []
    for i in range(1, prot_res + 1):
        if not holo_pose.residue(i).is_protein():
            continue
        coords = np.array([[a.xyz().x, a.xyz().y, a.xyz().z]
                           for a in holo_pose.residue(i).atoms()])
        dmin = np.min(np.linalg.norm(coords[:, None] - lig_xyzs[None, :], axis=2))
        if dmin < dist_cutoff:
            pocket.append(i)
    if not pocket:
        print(f"[WARN] No pocket residues near {lig_pdb}")
        return (prot_pdb, False, "No pocket residues")

    pocket_sel = ResidueIndexSelector(",".join(map(str, pocket)))
    not_pocket_sel = NotResidueSelector(pocket_sel)

    anchor_candidates = []
    for i in range(1, prot_res + 1):
        r = holo_pose.residue(i)
        if r.is_protein() and r.has("CA"):
            pos = r.atom("CA").xyz()
            dist = np.linalg.norm(np.array([pos.x, pos.y, pos.z]) - lig_center)
            anchor_candidates.append((i, r.chain(), dist))
    anchor_candidates.sort(key=lambda x: x[2], reverse=True)

    anchor_ids = [a[0] for a in anchor_candidates[:5]]
    print(f"[Holo] Anchors: {anchor_ids}")

    # --- score + movemap ---
    scorefxn = create_score_function("ref2015")

    mmf = MoveMapFactory()
    mmf.all_bb(False)
    mmf.all_chi(False)
    mmf.all_jumps(False)
    mmf.add_bb_action(mm_enable, pocket_sel)
    mmf.add_chi_action(mm_enable, pocket_sel)
    mmf.add_bb_action(mm_disable, not_pocket_sel)
    mmf.add_chi_action(mm_disable, not_pocket_sel)
    anchor_sel = ResidueIndexSelector(",".join(str(i) for i in anchor_ids))
    mmf.add_bb_action(mm_disable, anchor_sel)
    mmf.add_chi_action(mm_disable, anchor_sel)
    movemap = mmf.create_movemap_from_pose(holo_pose)

    for r in range(prot_res + 1, total_res + 1):
        movemap.set_bb(r, relax_ligand)
        movemap.set_chi(r, relax_ligand)
    for j in range(1, holo_pose.fold_tree().num_jump() + 1):
        movemap.set_jump(j, relax_ligand)

    # --- coordinate constraints ---
    ccg = CoordinateConstraintGenerator()
    ccg.set_residue_selector(not_pocket_sel)
    ccg.set_sd(0.5)
    ccg.set_ca_only(True)
    addc = AddConstraints()
    addc.add_generator(ccg)
    addc.apply(holo_pose)

    ccg_anchor = CoordinateConstraintGenerator()
    ccg_anchor.set_residue_selector(anchor_sel)
    ccg_anchor.set_sd(0.05)
    ccg_anchor.set_ca_only(True)
    addc2 = AddConstraints()
    addc2.add_generator(ccg_anchor)
    addc2.apply(holo_pose)

    lig_sel = ResidueIndexSelector(",".join(str(i) for i in range(prot_res + 1, total_res + 1)))
    ccg_lig = CoordinateConstraintGenerator()
    ccg_lig.set_residue_selector(lig_sel)
    ccg_lig.set_ca_only(False)
    ccg_lig.set_sd(0.1)
    addc_lig = AddConstraints()
    addc_lig.add_generator(ccg_lig)
    addc_lig.apply(holo_pose)

    scorefxn.set_weight(core.scoring.coordinate_constraint, 2.0)

    start_pose = holo_pose.clone()

    max_attempts = 4
    rmsd_threshold = 2.0
    best_pose = None
    best_rmsd_pocket = float("inf")

    bb_sigmas = [1.0, 0.5, 0.5, 0.0]
    chi_sigmas = [10.0, 10.0, 5.0, 0.0]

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

    for attempt in range(1, max_attempts + 1):
        print(f"[Attempt {attempt}/{max_attempts}] {Path(prot_pdb).stem}")

        holo_pose.assign(start_pose)

        for i in pocket:
            if holo_pose.residue(i).is_protein():
                holo_pose.set_phi(i,
                                   holo_pose.phi(i) + np.random.normal(0,
                                                                       bb_sigmas[attempt-1]))
                holo_pose.set_psi(i,
                                   holo_pose.psi(i) + np.random.normal(0,
                                                                       bb_sigmas[attempt-1]))
                for chi_idx in range(1, holo_pose.residue(i).nchi() + 1):
                    holo_pose.set_chi(
                        chi_idx, i,
                        holo_pose.chi(chi_idx, i) + np.random.normal(0,
                                                                     chi_sigmas[attempt-1]))

        mc = MonteCarlo(holo_pose, scorefxn, 3.0)
        small = SmallMover(movemap, 15.0, 1)
        shear = ShearMover(movemap, 15.0, 1)
        small.scorefxn(scorefxn)
        shear.scorefxn(scorefxn)
        seq_once = SequenceMover()
        seq_once.add_mover(small)
        seq_once.add_mover(shear)
        seq_repeat = RepeatMover(seq_once, 10)
        for _ in range(5):
            seq_repeat.apply(holo_pose); mc.boltzmann(holo_pose)
        mc.recover_low(holo_pose)
        min_mover = MinMover()
        min_mover.movemap(movemap)
        min_mover.score_function(scorefxn)
        min_mover.min_type("dfpmin_armijo_nonmonotone")
        min_mover.cartesian(False)
        min_mover.apply(holo_pose)

        rmsd_pocket = all_atom_rmsd_subset(prot_pose, holo_pose, pocket)
        print(f"[RMSD pocket after attempt {attempt}] {rmsd_pocket:.3f}")

        if rmsd_pocket < best_rmsd_pocket:
            best_rmsd_pocket = rmsd_pocket
            best_pose = holo_pose.clone()

        if rmsd_pocket <= rmsd_threshold:
            print(f"[ACCEPT] RMSD_pocket {rmsd_pocket:.3f} < {rmsd_threshold:.2f}, accepted early.")
            break
        else:
            print(f"[RETRY] RMSD_pocket {rmsd_pocket:.3f} ≥ {rmsd_threshold:.2f}, try another perturbation.")

    if best_pose is not None:
        holo_pose = best_pose.clone()

    inter_CA_distance_diff = None
    min_shift = mean_shift = max_shift = None

    prot_indices = [i for i in range(1, prot_pose.total_residue() + 1) if prot_pose.residue(i).is_protein()]
    rmsd_total = all_atom_rmsd_subset(prot_pose, holo_pose, prot_indices)
    non_pocket = [i for i in range(1, holo_pose.total_residue() + 1)
                  if i not in pocket and holo_pose.residue(i).is_protein()]
    rmsd_non_pocket = all_atom_rmsd_subset(prot_pose, holo_pose, non_pocket)

    rmsd_lig = all_atom_rmsd_subset(
        lig_pose, holo_pose, range(prot_res + 1, total_res + 1)
    )

    print(f"[RMSD] {Path(prot_pdb).stem}: "
          f"total={rmsd_total:.3f} | pocket={best_rmsd_pocket:.3f} | "
          f"non_pocket={rmsd_non_pocket:.3f} | lig={rmsd_lig:.3f}")

    if non_pocket:
        r1 = prot_pose.residue(non_pocket[0]).atom("CA").xyz()
        r2 = prot_pose.residue(non_pocket[-1]).atom("CA").xyz()
        _rr1 = holo_pose.residue(non_pocket[0]).atom("CA").xyz()
        _rr2 = holo_pose.residue(non_pocket[-1]).atom("CA").xyz()
        inter_CA_distance_diff = ((r2 - r1).norm() - (_rr2 - _rr1).norm())
        print("[inter_CA_distance_diff]:", inter_CA_distance_diff)

    anchor_shifts = []
    for idx in anchor_ids:
        if idx <= holo_pose.total_residue() and holo_pose.residue(idx).has("CA"):
            xyz0 = prot_pose.residue(idx).atom("CA").xyz()
            xyz1 = holo_pose.residue(idx).atom("CA").xyz()
            dx = xyz1.x - xyz0.x; dy = xyz1.y - xyz0.y; dz = xyz1.z - xyz0.z
            shift = (dx ** 2 + dy ** 2 + dz ** 2) ** 0.5
            anchor_shifts.append(shift)
    if anchor_shifts:
        max_shift = max(anchor_shifts)
        mean_shift = sum(anchor_shifts) / len(anchor_shifts)
        min_shift = min(anchor_shifts)
        print(f"[ANCHOR‑SHIFT] {Path(prot_pdb).stem}: "
              f"min={min_shift:.4f} Å | max={max_shift:.4f} Å | mean={mean_shift:.4f} Å")
    info = {
        "rmsd_total": float(rmsd_total),
        "rmsd_pocket": float(best_rmsd_pocket),
        "rmsd_non_pocket": float(rmsd_non_pocket),
        "inter_CA_distance_diff": None if inter_CA_distance_diff is None else float(inter_CA_distance_diff),
        "anchor_min_shift": None if min_shift is None else float(min_shift),
        "anchor_mean_shift": None if mean_shift is None else float(mean_shift),
        "anchor_max_shift": None if max_shift is None else float(max_shift),
    }


    def apply_pdbinfo_mapping(holo_pose, prot_pose, lig_pose, prot_res, prefer_lig_chain="L"):
        pi_prot = prot_pose.pdb_info()
        pi_lig = lig_pose.pdb_info()
        pi_new = PDBInfo(holo_pose)

        used = set()
        if pi_prot is not None:
            for i in range(1, prot_pose.total_residue() + 1):
                used.add(_as_chain_char(pi_prot.chain(i)))
        candidates = [prefer_lig_chain] + list("XYZABCDEFGHIJKLMNOPQRSTUV")
        lig_chain = next((c for c in candidates if c not in used), prefer_lig_chain)

        for i in range(1, prot_res + 1):
            ch = _as_chain_char(pi_prot.chain(i)) if pi_prot is not None else 'A'
            num = pi_prot.number(i) if pi_prot is not None else i
            ic  = pi_prot.icode(i) if pi_prot is not None else ' '
            pi_new.chain(i, ch)
            pi_new.number(i, int(num))
            pi_new.icode(i, ic if ic else ' ')

        total_res = holo_pose.total_residue()
        lig_len = total_res - prot_res
        for k in range(1, lig_len + 1):
            i = prot_res + k
            if pi_lig is not None and k <= lig_pose.total_residue():
                num = int(pi_lig.number(k))
                ic  = pi_lig.icode(k)
            else:
                num, ic = k, ' '
            pi_new.chain(i, lig_chain)
            pi_new.number(i, num)
            pi_new.icode(i, ic if ic else ' ')

        holo_pose.pdb_info(pi_new)
        return lig_chain


    Path(os.path.dirname(out_pdb)).mkdir(parents=True, exist_ok=True)
    _ = apply_pdbinfo_mapping(holo_pose, prot_pose, lig_pose, prot_res, prefer_lig_chain="L")
    holo_pose.dump_pdb(out_pdb)

    def _residue_block_count(pdb_file: str) -> int:
        cnt, last = 0, None
        with open(pdb_file, "r") as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")) and len(line) >= 27:
                    key = (line[21], line[22:26], line[26])
                    if key != last:
                        cnt += 1
                        last = key
        return cnt

    blocks = _residue_block_count(out_pdb)
    if blocks != holo_pose.total_residue():
        msg = f"Residue blocks ({blocks}) != pose.total_residue({holo_pose.total_residue()})"
        print(f"[WARN] {msg}")
        return prot_pdb, False, msg

    print(f"[OK] {Path(prot_pdb).stem} minimized → {out_pdb}")
    return prot_pdb, True, info


def _holo_child_runner(q, args_tuple):
    try:
        import faulthandler, signal

        faulthandler.enable(all_threads=True)

        for sig in (signal.SIGSEGV, signal.SIGABRT, signal.SIGFPE, signal.SIGILL, signal.SIGBUS):
            try:
                faulthandler.register(sig, chain=True)
            except Exception:
                pass
    except Exception:
        pass

    try:
        prot_pdb, lig_param, lig_pdb, out_pdb, cutoff, relax_ligand = args_tuple
        print(f"[CHILD] prot={prot_pdb} | lig_pdb={lig_pdb} | lig_param={lig_param} | out={out_pdb}")
        from pyrosetta import init

        init_flags = f"-mute all -ignore_unrecognized_res true -extra_res_fa {lig_param}"
        init(init_flags)

        res = minimize_one(prot_pdb, lig_pdb, out_pdb, cutoff, relax_ligand)
        print("[CHILD] putting result to queue:", res, flush=True)
        q.put(("ok", res))
        print("[CHILD] put done", flush=True)
    except BaseException as e:

        tb = traceback.format_exc()
        try:
            q.put(("err", f"{type(e).__name__}: {e}\n{tb}"))
        except Exception:
            pass


def _decode_exitcode(ec: int) -> str:
    if ec is None:
        return "unknown"
    if ec < 0:
        sig = -ec
        name = next((n for n, v in signal.__dict__.items() if n.startswith("SIG") and getattr(signal, n) == sig), None)
        return f"terminated by signal {sig} ({name or 'UNKNOWN'})"
    return f"exit code {ec}"

def run_holo_with_timeout(args_tuple, timeout_sec=3600, start_method="spawn"):
    ctx = mp.get_context(start_method)
    q = ctx.Queue()

    p = ctx.Process(target=_holo_child_runner, args=(q, args_tuple))
    p.start()
    p.join(timeout=timeout_sec)
    if p.is_alive():

        try:
            p.kill() if hasattr(p, "kill") else p.terminate()
        except Exception:
            pass
        p.join(2.0)
        try:
            q.close()
            if hasattr(q, "join_thread"):
                q.join_thread()
        except Exception:
            pass
        prot_pdb = args_tuple[0]
        return prot_pdb, False, f"Timeout after {timeout_sec}s"
    else:

        try:
            status, payload = q.get(timeout=15.0)    # 等待15秒
        except Exception as e:
            print("[PARENT] q.get() failed:", type(e), e, "exitcode=", p.exitcode, flush=True)

            prot_pdb = args_tuple[0]
            reason = _decode_exitcode(p.exitcode)
            try:
                q.close()
                if hasattr(q, "join_thread"):
                    q.join_thread()
            except Exception:
                pass
            return prot_pdb, False, f"No result from child process ({reason})"
        finally:
            try:
                q.close()
                if hasattr(q, "join_thread"):
                    q.join_thread()
            except Exception:
                pass

        if status == "ok":
            return payload
        else:
            prot_pdb = args_tuple[0]
            return prot_pdb, False, payload


def is_pdb_complete(pdb_path: Path) -> bool:

    if not pdb_path.exists():
        return False
    size = pdb_path.stat().st_size
    if size < 500:
        return False
    try:
        with open(pdb_path, "rb") as f:
            back = min(2048, size)
            f.seek(-back, 2)
            tail = f.read().decode(errors="ignore")
        if "#END_POSE_ENERGIES_TABLE" in tail:
            return True
    except Exception:
        pass
    return False



def safe_worker_count(requested: int) -> int:
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        reserve = 128
        fds_per_job = 6
        max_by_fd = max(1, (soft - reserve) // fds_per_job)
    except Exception:
        max_by_fd = requested

    by_cpu = max(1, int((os.cpu_count() or 1) * 0.5))
    return max(1, min(requested, max_by_fd, by_cpu))


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Per-holo minimization with per-task hard timeout (PyRosetta params)")
    parser.add_argument("--prot_dir", required=True, type=Path)
    parser.add_argument("--lig_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--num_workers", type=int,
                        default=int(os.cpu_count() * 0.5 or 1),
                        help="Parallel workers supervising child processes")
    parser.add_argument("--relax_ligand", action="store_true",
                        help="Allow ligand torsion/jump minimization")
    parser.add_argument("--timeout_sec", type=int, default=21600,
                        help="Per-holo hard timeout in seconds (default 6h)")
    args = parser.parse_args()

    prot_dir, lig_dir, out_dir = args.prot_dir.resolve(), args.lig_dir.resolve(), args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    index_path = prot_dir / "index.csv"

    index = pd.read_csv(index_path)

    jobs = []
    for _, row in index.iterrows():
        pdb_in = prot_dir / row["protein_fn"]
        ligand_stem = Path(row["ligand_fn"]).parent.name
        lig_param = lig_dir / ligand_stem / f"LIG_{ligand_stem}_ligand_{Path(row['ligand_fn']).stem}.params"
        lig_pdb = lig_dir / ligand_stem / f"LIG_{ligand_stem}_ligand_{Path(row['ligand_fn']).stem}_0001.pdb"

        if not lig_param.exists() or not lig_pdb.exists():
            print(f"[WARN] Missing ligand params/pdb for {Path(row['ligand_fn']).stem}")
            continue

        rel_sub = pdb_in.parent.relative_to(prot_dir)
        out_pdb = out_dir / rel_sub / f"{pdb_in.stem}_Lig_{Path(row['ligand_fn']).stem}_holo_min.pdb"

        if is_pdb_complete(out_pdb):
            print(f"[SKIP] {out_pdb.name} already exists.")
            continue

        jobs.append((str(pdb_in), str(lig_param), str(lig_pdb), str(out_pdb)))

    total = len(jobs)
    print(f"[INFO] Total jobs: {total}")
    if total == 0:
        print("[STOP] No valid jobs found.")
        return

    adj_workers = safe_worker_count(args.num_workers)
    if adj_workers != args.num_workers:
        print(f"[INFO] Adjusted workers from {args.num_workers} to {adj_workers} (based on RLIMIT_NOFILE/CPU)")
        args.num_workers = adj_workers
    else:
        print(f"[INFO] Using {args.num_workers} workers")

    start = time.time()
    failed = []
    done = 0
    summary_rows = []

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {}
        for (prot_file, lig_param, lig_pdb, out_file) in jobs:
            args_tuple = (str(prot_file), str(lig_param), str(lig_pdb), str(out_file),
                          float(args.cutoff), bool(args.relax_ligand))
            fut = ex.submit(run_holo_with_timeout, args_tuple, args.timeout_sec, "spawn")

            futures[fut] = {
                "prot": str(prot_file),
                "lig_pdb": str(lig_pdb),
                "lig_param": str(lig_param),
                "out": str(out_file),
            }

        for fut in as_completed(futures):
            meta = futures[fut]
            prot, ok, info = fut.result()
            done += 1

            print("DEBUG parent: ok =", ok, "| info type =", type(info), "| info =", repr(info))

            out_path = Path(meta["out"])

            override_ok = False
            if not ok:
                if is_pdb_complete(out_path):
                    print(
                        f"[{done}/{total}] OVERRIDE‑OK: {meta['prot']} | lig_pdb={meta['lig_pdb']} "
                        f"| lig_param={meta['lig_param']} | previously: {info}"
                    )
                    ok = True
                    # info = "Completed despite reported failure (output pdb is complete)"
                    override_ok = True
                    info = {
                        "rmsd_total": None,
                        "rmsd_pocket": None,
                        "rmsd_non_pocket": None,
                        "inter_CA_distance_diff": None,
                        "anchor_min_shift": None,
                        "anchor_mean_shift": None,
                        "anchor_max_shift": None,
                    }
                else:
                    failed.append((meta["prot"], meta["lig_pdb"], meta["lig_param"], info))
                    print(
                        f"[{done}/{total}] FAIL: {meta['prot']} | lig_pdb={meta['lig_pdb']} "
                        f"| lig_param={meta['lig_param']} | {info}"
                    )

            if ok:
                print(f"[{done}/{total}] OK: {meta['prot']} | lig_pdb={meta['lig_pdb']}")

                metrics = info if isinstance(info, dict) else {}

                summary_rows.append({
                    "prot_pdb": meta["prot"],
                    "lig_pdb": meta["lig_pdb"],
                    "lig_param": meta["lig_param"],
                    "out_pdb": meta["out"],
                    "rmsd_total": metrics.get("rmsd_total"),
                    "rmsd_pocket": metrics.get("rmsd_pocket"),
                    "rmsd_non_pocket": metrics.get("rmsd_non_pocket"),
                    "inter_CA_distance_diff": metrics.get("inter_CA_distance_diff"),
                    "anchor_min_shift": metrics.get("anchor_min_shift"),
                    "anchor_mean_shift": metrics.get("anchor_mean_shift"),
                    "anchor_max_shift": metrics.get("anchor_max_shift"),
                })

            if done % 50 == 0 or done == total:
                print(f"[PROGRESS] {done}/{total}")

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = out_dir / "holo_rmsd_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"[INFO] RMSD summary saved to {summary_path}")
    else:
        print("[INFO] No successful jobs to summarize; holo_rmsd_summary.csv not created.")

    elapsed = (time.time() - start) / 60
    print(f"[DONE] Completed in {elapsed:.1f} min | Fail={len(failed)}")

    if failed:
        fpath = out_dir / "failed_minimization.txt"
        with open(fpath, "w") as f:
            for p, lig_pdb, lig_param, e in failed:
                f.write(f"{p}\t{lig_pdb}\t{lig_param}\t{e}\n")
        print(f"[WARN] failed list saved to {fpath}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()
