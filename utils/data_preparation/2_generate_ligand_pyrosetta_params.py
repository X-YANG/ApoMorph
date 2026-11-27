#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
import shutil
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("APOMORPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(PROJECT_ROOT))

import subprocess, tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
from utils.constants import dataset_params


# --------------------------
# C/N/O/F/P/S/Cl
# --------------------------
allowed_atom = set(dataset_params["crossdocked"]["atom_encoder"].keys())

TMP_ROOT = Path(os.environ.get("CROSSDOCKED_TMP", PROJECT_ROOT/"tmp"/"2_tmp"))
TMP_ROOT.mkdir(parents=True, exist_ok=True)

def sanitize_and_write_pdb(sdf_path: Path, pdb_out: Path):
    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
    if not mols:
        raise ValueError("unreadable SDF")
    mol = mols[0]

    mol = Chem.AddHs(mol, addCoords=True)
    Chem.MolToPDBFile(mol, str(pdb_out))
    return mol


# =============== ADD: Fix GAFF atom types ==================
def fix_gaff_mol2_atom_types(mol2_in, mol2_out):
    """Normalize GAFF atom types (C3,N3,CA,OS...) to elements for Rosetta."""
    mapping = {
        # ===================
        # Carbon (GAFF/GAFF2)
        # ===================
        'c': 'C', 'ca': 'C', 'cp': 'C', 'cq': 'C', 'cc': 'C', 'cd': 'C', 'ce': 'C', 'cf': 'C', 'cg': 'C', 'ch': 'C',
        'c1': 'C',
        'c2': 'C', 'c3': 'C', 'c4': 'C', 'c5': 'C', 'c6': 'C', 'cg': 'C', 'cz': 'C',
        'C': 'C', 'CT': 'C', 'CA': 'C', 'CB': 'C', 'CC': 'C', 'CD': 'C', 'CE': 'C', 'CF': 'C', 'CG': 'C', 'CH': 'C',
        'CI': 'C',
        'CJ': 'C', 'CK': 'C', 'CL': 'C', 'CM': 'C', 'CN': 'C', 'CO': 'C', 'CP': 'C', 'CQ': 'C', 'CR': 'C', 'CS': 'C',
        'CT1': 'C',
        'CT2': 'C', 'CT3': 'C', 'C1': 'C', 'C2': 'C', 'C3': 'C', 'C4': 'C', 'C5': 'C', 'C6': 'C', 'CV': 'C', 'CW': 'C',
        'CX': 'C',
        'CY': 'C', 'CZ': 'C', 'C*': 'C', 'C.': 'C',

        # ==========
        # Nitrogen
        # ==========
        'n': 'N', 'na': 'N', 'nb': 'N', 'nc': 'N', 'nd': 'N', 'ne': 'N', 'nf': 'N', 'nh': 'N', 'no': 'N', 'nt': 'N',
        'N': 'N', 'N1': 'N', 'N2': 'N', 'N3': 'N', 'NA': 'N', 'NB': 'N', 'NC': 'N', 'ND': 'N', 'NE': 'N', 'NF': 'N',
        'NH': 'N', 'NI': 'N', 'NJ': 'N', 'NK': 'N', 'NL': 'N', 'NM': 'N', 'NN': 'N', 'NO': 'N', 'NP': 'N', 'NQ': 'N',
        'NR': 'N', 'NS': 'N', 'NT': 'N', 'NU': 'N', 'NV': 'N', 'NW': 'N', 'NX': 'N', 'NY': 'N', 'NZ': 'N',
        'n7': 'N', 'n8': 'N', 'n9': 'N',

        # ========
        # Oxygen
        # ========
        'o': 'O', 'oh': 'O', 'os': 'O', 'ot': 'O', 'o2': 'O',
        'O': 'O', 'OH': 'O', 'OS': 'O', 'OT': 'O', 'O2': 'O', 'OC': 'O', 'OB': 'O', 'OA': 'O', 'OD': 'O', 'OE': 'O',
        'OF': 'O', 'OP': 'O', 'OR': 'O', 'OW': 'O',

        # =======
        # Fluorine
        # =======
        'f': 'F', 'F': 'F', 'F-': 'F',

        # =============
        # Phosphorus
        # =============
        'p': 'P', 'pb': 'P', 'pc': 'P', 'pd': 'P', 'pe': 'P', 'pf': 'P',
        'P': 'P', 'PA': 'P', 'PB': 'P', 'PC': 'P', 'PD': 'P', 'PE': 'P', 'PF': 'P',
        'p4': 'P', 'p5': 'P', 'p6': 'P',

        # =========
        # Sulfur
        # =========
        's': 'S', 'sh': 'S', 'ss': 'S', 'sx': 'S', 'sy': 'S', 'sd': 'S',
        'S': 'S', 'SH': 'S', 'SS': 'S', 'SX': 'S', 'SY': 'S', 'SM': 'S', 'SF': 'S', 'SD': 'S',
        's4': 'S', 's6': 'S', 's7': 'S',

        # ======
        # Chlorine
        # ======
        'cl': 'Cl', 'CL': 'Cl',

        # ========
        # Hydrogen
        # ========
        'h': 'H', 'ha': 'H', 'hc': 'H', 'hn': 'H', 'ho': 'H', 'hp': 'H', 'hs': 'H', 'hw': 'H', 'ht': 'H',
        'H': 'H', 'HA': 'H', 'HC': 'H', 'HN': 'H', 'HO': 'H', 'HP': 'H', 'HS': 'H', 'HW': 'H', 'HT': 'H',
        'HB': 'H', 'HX': 'H', 'HY': 'H', 'HZ': 'H', 'H1': 'H', 'H2': 'H', 'H3': 'H', 'H4': 'H', 'H5': 'H'
    }

    unmapped = set()
    with open(mol2_in) as fi, open(mol2_out, "w") as fo:
        in_atom = False
        for line in fi:
            if line.startswith("@<TRIPOS>ATOM"):
                in_atom = True
                fo.write(line)
                continue
            if line.startswith("@<TRIPOS>BOND"):
                in_atom = False
            if in_atom and not line.startswith("@") and line.strip():
                parts = line.strip().split()
                if len(parts) >= 8:
                    atype = parts[-4]
                    new = mapping.get(atype) or mapping.get(atype.upper()) or mapping.get(atype.lower())
                    if new is None:
                        unmapped.add(atype)
                        if atype.lower().startswith('cl'):
                            new = 'Cl'
                        else:
                            new = atype[0].upper()
                    parts[-4] = new
                    line = " ".join(parts) + "\n"
            fo.write(line)
    return unmapped


def compare_atom_elements(params_file: Path, sdf_path: Path):
    """Compare element types in .params and SDF."""
    params_elems = []
    with open(params_file) as f:
        for line in f:
            if line.startswith("ATOM"):
                parts = line.split()
                if len(parts) >= 2:
                    name = parts[1].upper()
                    # if first two letters match an element symbol
                    if name[:2] in {"CL"}:
                        elem = name[:2]
                    else:
                        elem = name[0]
                    params_elems.append(elem)

    mols = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]
    if not mols:
        raise ValueError("cannot read sdf")
    mol = mols[0]
    sdf_elems = [a.GetSymbol().upper() for a in mol.GetAtoms()]

    params_set, sdf_set = set(params_elems), set(sdf_elems)
    diff_params = params_set - sdf_set
    diff_sdf = sdf_set - params_set
    if diff_params or diff_sdf:
        return f"[check] {sdf_path.stem}: mismatch params={diff_params}, sdf={diff_sdf}"
    else:
        return f"[check] {sdf_path.stem}: OK"


def compute_rmsd_between_sdf_and_pdb(lig_sdf: Path, lig_pdb: Path) -> float:
    mol_sdf = [m for m in Chem.SDMolSupplier(str(lig_sdf), removeHs=False) if m is not None][0]
    mol_pdb = Chem.MolFromPDBFile(str(lig_pdb), removeHs=False)
    if mol_sdf is None or mol_pdb is None:
        raise ValueError("无法读取 SDF 或 PDB 文件")

    conf_sdf = mol_sdf.GetConformer()
    conf_pdb = mol_pdb.GetConformer()
    pos_sdf = np.array([list(conf_sdf.GetAtomPosition(i)) for i in range(mol_sdf.GetNumAtoms())])
    pos_pdb = np.array([list(conf_pdb.GetAtomPosition(i)) for i in range(mol_pdb.GetNumAtoms())])

    n = min(len(pos_sdf), len(pos_pdb))
    pos_sdf, pos_pdb = pos_sdf[:n], pos_pdb[:n]

    rmsd = np.sqrt(((pos_sdf - pos_pdb) ** 2).sum(axis=1).mean())
    return rmsd


def generate_one(lig_sdf: Path, root_src: Path, root_out: Path,
                 rosetta_script: Path):

    logs = []

    def log(x):
        logs.append(str(x))

    try:
        rel = lig_sdf.relative_to(root_src)
        out_dir = root_out / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        lig_stem = Path(lig_sdf).stem
        tag = f"LIG_{rel.parent}_ligand_{lig_stem}"

        tmp = TMP_ROOT / rel.parent / lig_stem
        tmp.mkdir(parents=True, exist_ok=True)
        pdb_tmp = tmp / f"{lig_stem}.pdb"

        mols = [m for m in Chem.SDMolSupplier(str(lig_sdf), removeHs=False) if m is not None]
        if not mols:
            raise ValueError("unreadable SDF")
        mol = mols[0]

        elements = {atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() != "H"}
        disallowed = elements - allowed_atom
        if disallowed:
            log(f"[skip] {lig_stem}: contains disallowed atoms {sorted(disallowed)}")
            shutil.rmtree(tmp, ignore_errors=True)
            return (lig_sdf, True, f"SKIPPED: contains {sorted(disallowed)}", None, logs)

        mol = sanitize_and_write_pdb(lig_sdf, pdb_tmp)
        sdf_tmp = tmp / f"{lig_stem}_rdkit.sdf"
        w = Chem.SDWriter(str(sdf_tmp))
        w.write(mol)
        w.close()
        mol2_tmp = tmp / f"{lig_stem}_rdkit.mol2"
        subprocess.run(
            ["obabel", str(sdf_tmp), "-O", str(mol2_tmp), "--addh"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        ANTECHAMBER = os.environ.get("ANTECHAMBER_BIN") or shutil.which("antechamber") or "antechamber"
        PARMCHK2 = os.environ.get("PARMCHK2_BIN") or shutil.which("parmchk2") or "parmchk2"

        mol2 = tmp / f"{lig_stem}.mol2"
        frcmod = tmp / f"{lig_stem}.frcmod"

        cmd_bcc = [
            ANTECHAMBER,
            "-i", mol2_tmp.name, "-fi", "mol2",
            "-o", mol2.name, "-fo", "mol2",
            "-c", "gas",
            "-at", "gaff2",
            "-pf", "y", "-s", "2",
        ]
        try:
            subprocess.run(cmd_bcc, cwd=tmp, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            log_path = out_dir / f"{lig_stem}_antechamber_bcc_fail.log"
            with open(log_path, "wb") as f:
                f.write(e.stderr)
            log(f"[retry] {lig_stem}: antechamber -c bcc failed, retrying ...")

            cmd_none = [
                ANTECHAMBER,
                "-i", mol2_tmp.name, "-fi", "mol2",
                "-o", mol2.name, "-fo", "mol2",
                "-c", "bcc", "-pf", "y", "-s", "2",
            ]
            try:
                subprocess.run(cmd_none, cwd=tmp, check=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as e2:
                log_path2 = out_dir / f"{lig_stem}_antechamber_none_fail.log"
                with open(log_path2, "wb") as f:
                    f.write(e2.stderr or b"[no stderr captured]")
                raise RuntimeError(
                    f"Antechamber both bcc and none failed ({lig_stem}). "
                    f"See {log_path} / {log_path2}"
                )

        try:
            subprocess.run(
                [PARMCHK2, "-i", mol2.name, "-f", "mol2", "-o", frcmod.name],
                cwd=tmp, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e3:
            log_path3 = out_dir / f"{lig_stem}_parmchk2_fail.log"
            with open(log_path3, "wb") as f:
                f.write(e3.stderr or b"[no stderr captured]")
            raise RuntimeError(f"parmchk2 failed for {lig_stem}, see {log_path3}")

        fixed_mol2 = tmp / f"{lig_stem}_fixed.mol2"
        log(f"[*] Fixing GAFF atom types in {lig_stem}")
        unmapped = fix_gaff_mol2_atom_types(mol2, fixed_mol2)
        if unmapped:
            log(f"[warn] {lig_stem}: unmapped GAFF types {sorted(unmapped)}")

        cmd = [
            sys.executable,
            str(rosetta_script),
            str(fixed_mol2),
            "-n", tag,
        ]

        try:
            run_res = subprocess.run(
                cmd, cwd=tmp, check=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError as e:
            log_path = out_dir / f"{lig_stem}_rosetta_fail.log"
            with open(log_path, "wb") as f:
                f.write(e.stderr or b"[no stderr captured]")
            raise RuntimeError(f"Rosetta failed ({lig_stem}). Unmapped={sorted(unmapped)}. "
                               f"See {log_path}")

        for f in tmp.glob(f"{tag}*"):
            shutil.move(str(f), out_dir / f.name)

        shutil.move(str(mol2), out_dir / mol2.name)
        shutil.move(str(frcmod), out_dir / frcmod.name)
        shutil.move(str(pdb_tmp), out_dir / pdb_tmp.name)

        params_file = out_dir / f"{tag}.params"
        pdb_generated = out_dir / f"{tag}_0001.pdb"

        missing_files = []
        if not params_file.exists():
            missing_files.append(params_file.name)
        if not pdb_generated.exists():
            missing_files.append(pdb_generated.name)

        if missing_files:
            log_path = out_dir / f"{lig_stem}_missing_output.log"
            with open(log_path, "w") as f:
                f.write(f"Missing files for {lig_stem}: {missing_files}\n")

            raise RuntimeError(
                f"Rosetta output missing ({lig_stem}): {missing_files} "
                f"| see {log_path}"
            )

        log(compare_atom_elements(params_file, lig_sdf))

        rmsd = None
        pdb_moved = out_dir / pdb_tmp.name
        try:
            rmsd = compute_rmsd_between_sdf_and_pdb(lig_sdf, pdb_moved)
        except Exception as e:
            log(f"[warn] {lig_stem}: failed to compute RMSD ({e})")

        return (lig_sdf, True, None, rmsd, logs)

    except Exception as e:
        return (lig_sdf, False, f"{type(e).__name__}: {e}", None, logs)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", required=True, type=Path,
                        help="原 CrossDocked2020_v1.3_RMSD1.0 根目录")
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--rosetta_script", required=True, type=Path,
                        help="molfile_to_params_poly.py 脚本路径 (推荐)")
    parser.add_argument("--num_workers", type=int, default=max(1, int((os.cpu_count() or 1) * 0.8)))
    args = parser.parse_args()

    src_dir, out_dir = args.src_dir.resolve(), args.out_dir.resolve()
    sdf_files = list(src_dir.glob("**/*.sdf"))
    print(f"[INFO] Found {len(sdf_files)} ligand SDFs under {src_dir}")

    out_dir.mkdir(parents=True, exist_ok=False)

    failed = []
    with ProcessPoolExecutor(max_workers=args.num_workers,
                             mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(generate_one, sdf, src_dir, out_dir, args.rosetta_script)
                for sdf in sdf_files]

        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if len(res) == 4:
                sdf, ok, err, rmsd = res
                logs = []
            else:
                sdf, ok, err, rmsd, logs = res

            for msg in logs:
                print(msg, flush=True)

            if not ok:
                failed.append((sdf, err))
                print(f"[{i}/{len(futs)}] FAIL {sdf}: {err}", flush=True)
            else:
                rmsd_str = f" | RMSD={rmsd:.3f} Å" if rmsd is not None else ""
                print(f"[{i}/{len(futs)}] OK {sdf.name}{rmsd_str}", flush=True)

            if i % 100 == 0 or i == len(futs):
                print(f"[progress] processed {i}/{len(futs)}", flush=True)

        if failed:
            fail_path = out_dir / "failed_ligands.txt"
            with open(fail_path, "w") as f:
                for s, e in failed:
                    f.write(f"{s}\t{e}\n")
            print(f"[WARN] {len(failed)} failed | {fail_path}")
        else:
            print("[OK] All ligands processed successfully.")


if __name__ == "__main__":
    main()
