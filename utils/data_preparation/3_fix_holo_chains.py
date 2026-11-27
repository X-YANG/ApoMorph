#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path
import argparse
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict, deque


def parse_residue_list_from_pdb(pdb_path: Path, keep_atom=True, keep_hetatm=True):
    keys = []
    last_key = None
    with open(pdb_path, "r") as f:
        for line in f:
            rec = line[:6].strip()
            if rec == "ATOM" and not keep_atom:
                continue
            if rec == "HETATM" and not keep_hetatm:
                continue
            if rec not in ("ATOM", "HETATM"):
                continue
            if len(line) < 27:
                continue
            chain = line[21]
            resseq = line[22:26]
            icode = line[26]
            key = (chain, resseq, icode)
            if key != last_key:
                keys.append(key)
                last_key = key
    return keys


def parse_residue_count_from_pdb(pdb_path: Path):
    return len(parse_residue_list_from_pdb(pdb_path, keep_atom=True, keep_hetatm=True))


def format_resseq(num: int) -> str:
    return f"{int(num):>4d}"


def build_mapping_from_prot_lig(prot_pdb: Path, lig_pdb: Path, prefer_lig_chain="L", preserve_lig_chain=False):
    prot_keys = parse_residue_list_from_pdb(prot_pdb, keep_atom=True, keep_hetatm=True)
    if len(prot_keys) == 0:
        raise ValueError(f"Protein PDB has no ATOM residues: {prot_pdb}")
    lig_keys = parse_residue_list_from_pdb(lig_pdb, keep_atom=True, keep_hetatm=True)
    if len(lig_keys) == 0:
        raise ValueError(f"Ligand PDB has no residues: {lig_pdb}")

    prot_len, lig_len = len(prot_keys), len(lig_keys)

    used_chains = {ch for (ch, _, _) in prot_keys}

    if preserve_lig_chain:
        lig_chain_candidate = lig_keys[0][0] if lig_keys[0][0].strip() else prefer_lig_chain
    else:
        lig_chain_candidate = prefer_lig_chain

    candidates = [lig_chain_candidate] + list("XYZABCDEFGHIJKLMNOPQRSTUV")
    lig_chain = next((c for c in candidates if c not in used_chains), prefer_lig_chain)

    mapping = {}
    for i, (ch, resseq, icode) in enumerate(prot_keys, 1):
        try:
            resnum = int(resseq)
        except ValueError:
            resnum = i
        mapping[i] = (ch if ch.strip() else 'A', resnum, icode if icode.strip() else ' ')
    for k, (ch, resseq, icode) in enumerate(lig_keys, 1):
        try:
            resnum = int(resseq)
        except ValueError:
            resnum = k
        mapping[prot_len + k] = (lig_chain, resnum, icode if icode.strip() else ' ')

    assert len(mapping) == prot_len + lig_len, "Mapping size incorrect"
    assert lig_chain not in used_chains, f"Ligand chain {lig_chain} conflicts with protein chains {used_chains}"

    return mapping, prot_len, lig_len, lig_chain


def patch_pdb_with_mapping(in_pdb: Path, out_pdb: Path, mapping: dict):
    res_index = 0
    last_key = None
    last_mapped = None
    new_block = False

    with open(in_pdb, "r") as fin, open(out_pdb, "w") as fout:
        for line in fin:
            rec = line[:6].strip()
            if rec in ("ATOM", "HETATM") and len(line) >= 27:
                chain_old = line[21]
                resseq_old = line[22:26]
                icode_old = line[26]
                key = (chain_old, resseq_old, icode_old)
                if key != last_key:
                    res_index += 1
                    last_key = key

                if res_index in mapping:
                    ch_new, num_new, ic_new = mapping[res_index]
                    ch_new = (ch_new or ' ')[0]
                    num_str = format_resseq(num_new)
                    ic_new = ic_new if isinstance(ic_new, str) and len(ic_new) > 0 else ' '

                    if new_block:
                        cur_mapped = (ch_new, num_new, ic_new)
                        if last_mapped is not None and cur_mapped == last_mapped:
                            fout.write("TER\n")
                        last_mapped = cur_mapped
                        new_block = False

                    line = line[:21] + ch_new + num_str + ic_new + line[27:]

            fout.write(line)


def parse_residue_blocks(pdb_path: Path, keep_atom=True, keep_hetatm=True, exclude_resnames=None):
    exclude = set(exclude_resnames or [])
    blocks = []
    last_key = None
    with open(pdb_path, "r") as f:
        for line in f:
            if len(line) < 27:
                continue
            rec = line[:6].strip()
            if rec == "ATOM" and not keep_atom:
                continue
            if rec == "HETATM" and not keep_hetatm:
                continue
            if rec not in ("ATOM", "HETATM"):
                continue
            resname = line[17:20].strip()
            if resname in exclude:
                continue
            chain = line[21]
            resseq = line[22:26]
            icode = line[26]
            key = (chain, resseq, icode)
            if key != last_key:
                blocks.append({
                    "chain": chain, "resseq": resseq, "icode": icode,
                    "resname": resname, "rec": rec
                })
                last_key = key
    return blocks


def _to_int_resseq(resseq: str, fallback: int):
    try:
        return int(resseq)
    except Exception:
        return int(fallback)


def _nw_align(a, b, match=2, mismatch=-1, gap=-2):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + gap;
        bt[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + gap;
        bt[0][j] = "L"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc = match if a[i - 1] == b[j - 1] else mismatch
            diag = dp[i - 1][j - 1] + sc
            up = dp[i - 1][j] + gap
            left = dp[i][j - 1] + gap
            if diag >= up and diag >= left:
                dp[i][j] = diag;
                bt[i][j] = "D"
            elif up >= left:
                dp[i][j] = up;
                bt[i][j] = "U"
            else:
                dp[i][j] = left;
                bt[i][j] = "L"
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if bt[i][j] == "D":
            if a[i - 1] == b[j - 1]:
                pairs.append((i - 1, j - 1))
            else:
                pairs.append((i - 1, j - 1))
            i -= 1;
            j -= 1
        elif bt[i][j] == "U":
            i -= 1
        else:  # "L"
            j -= 1
    pairs.reverse()
    return pairs


def build_mapping_from_prot_lig_and_holo(
        prot_pdb: Path, lig_pdb: Path, holo_in: Path,
        prefer_lig_chain="L", preserve_lig_chain=False,
        exclude_water=True
):
    excl = {"HOH", "DOD"} if exclude_water else None
    prot_blocks = parse_residue_blocks(prot_pdb, keep_atom=True, keep_hetatm=True, exclude_resnames=excl)
    lig_blocks = parse_residue_blocks(lig_pdb, keep_atom=True, keep_hetatm=True, exclude_resnames=excl)
    holo_blocks = parse_residue_blocks(holo_in, keep_atom=True, keep_hetatm=True, exclude_resnames=excl)

    if not prot_blocks:
        raise ValueError(f"Protein PDB has no residues: {prot_pdb}")
    if not lig_blocks:
        raise ValueError(f"Ligand PDB has no residues: {lig_pdb}")
    if not holo_blocks:
        raise ValueError(f"Holo PDB has no residues: {holo_in}")

    lig_len = len(lig_blocks)
    holo_total = len(holo_blocks)
    if holo_total < lig_len:
        raise ValueError(f"Holo residues ({holo_total}) < ligand residues ({lig_len})")

    holo_prot_len = holo_total - lig_len
    holo_prot = [(i, holo_blocks[i - 1]) for i in range(1, holo_prot_len + 1)]
    holo_atoms = [(i, b) for (i, b) in holo_prot if b["rec"] == "ATOM"]
    holo_hets = [(i, b) for (i, b) in holo_prot if b["rec"] == "HETATM"]

    holo_prot_len = holo_total - lig_len
    prot_seq = [b["resname"] for b in prot_blocks]
    holo_prot_seq = [b["resname"] for b in holo_blocks[:holo_prot_len]]

    prot_atoms = [b for b in prot_blocks if b["rec"] == "ATOM"]
    prot_hets = [b for b in prot_blocks if b["rec"] == "HETATM"]

    if not prot_atoms:
        raise ValueError(f"No ATOM residues in protein PDB: {prot_pdb}")

    prot_seq = [b["resname"] for b in prot_atoms]
    holo_atom_seq = [b["resname"] for _, b in holo_atoms]
    pairs = _nw_align(prot_seq, holo_atom_seq)

    pair_by_hidx = {hi + 1: pi + 1 for (pi, hi) in pairs
                    if 0 <= hi < len(holo_atoms) and 0 <= pi < len(prot_atoms)}

    atom_map = {}
    last_p = 0
    for local_hi, (i_holo, b_holo) in enumerate(holo_atoms, start=1):
        if local_hi in pair_by_hidx:
            p = pair_by_hidx[local_hi]
            if p <= last_p:
                p = last_p + 1
        else:
            p = last_p + 1
        if p > len(prot_atoms):
            p = len(prot_atoms)
        atom_map[i_holo] = p
        last_p = p

    het_buckets = defaultdict(deque)
    for idx, b in enumerate(prot_hets, start=1):
        het_buckets[b["resname"]].append(idx)

    used_prot_het = set()
    last_het_p = 0

    def _take_next_het(resname):
        nonlocal last_het_p
        if het_buckets[resname]:
            cand = het_buckets[resname][0]
            if cand <= last_het_p:
                while het_buckets[resname] and het_buckets[resname][0] <= last_het_p:
                    het_buckets[resname].popleft()
            if het_buckets[resname]:
                p = het_buckets[resname].popleft()
                used_prot_het.add(p)
                last_het_p = p
                return p
        for p in range(last_het_p + 1, len(prot_hets) + 1):
            if p not in used_prot_het:
                used_prot_het.add(p)
                last_het_p = p
                return p
        return len(prot_hets)

    het_map = {}
    for i_holo, b_holo in holo_hets:
        p = _take_next_het(b_holo["resname"])
        het_map[i_holo] = p

    mapping = {}

    for i_holo, b_holo in holo_atoms:
        p = atom_map[i_holo]
        b = prot_atoms[p - 1]
        ch = (b["chain"] or ' ')[0]
        num = _to_int_resseq(b["resseq"], p)
        ic = b["icode"] if b["icode"].strip() else ' '
        mapping[i_holo] = (ch, num, ic)

    for i_holo, b_holo in holo_hets:
        p = het_map[i_holo]
        b = prot_hets[p - 1]
        ch = (b["chain"] or ' ')[0]
        num = _to_int_resseq(b["resseq"], p)
        ic = b["icode"] if b["icode"].strip() else ' '
        mapping[i_holo] = (ch, num, ic)

    used_chains = {b["chain"] for b in prot_blocks if b["chain"].strip()}
    if preserve_lig_chain and lig_blocks and lig_blocks[0]["chain"].strip():
        lig_chain_cand = lig_blocks[0]["chain"]
    else:
        lig_chain_cand = prefer_lig_chain
    for c in [lig_chain_cand] + list("XYZABCDEFGHIJKLMNOPQRSTUV"):
        if c not in used_chains:
            lig_chain = c
            break

    for k in range(1, lig_len + 1):
        i = holo_prot_len + k
        b = lig_blocks[k - 1]
        num = _to_int_resseq(b["resseq"], k)
        ic = b["icode"] if b["icode"].strip() else ' '
        mapping[i] = (lig_chain, num, ic)

    prev = None
    for i in range(1, holo_prot_len + 1):
        rec = next((b["rec"] for (j, b) in holo_prot if j == i), "ATOM")
        if rec != "ATOM":
            prev = None
            continue
        ch, num, ic = mapping[i]
        if prev is not None and (ch, num, ic) == prev:
            mapping[i] = (ch, num + 1, ic)
            ch, num, ic = mapping[i]
        prev = (ch, num, ic)

    return mapping, holo_prot_len, lig_len, lig_chain


def verify_patched(out_pdb: Path, mapping: dict):
    res_index = 0
    last_key = None
    with open(out_pdb, "r") as f:
        for line in f:
            rec = line[:6].strip()

            if rec == "TER":
                last_key = None
                continue

            if rec in ("ATOM", "HETATM") and len(line) >= 27:
                key = (line[21], line[22:26], line[26])
                if key != last_key:
                    res_index += 1
                    last_key = key
                    if res_index in mapping:
                        ch_exp, num_exp, ic_exp = mapping[res_index]
                        if line[21] != (ch_exp or ' ')[0]:
                            raise AssertionError(
                                f"Chain mismatch at residue {res_index}: got {line[21]} expect {ch_exp}")
                        if line[22:26] != format_resseq(int(num_exp)):
                            raise AssertionError(
                                f"resSeq mismatch at residue {res_index}: got {line[22:26]} expect {format_resseq(int(num_exp))}")
                        if line[26] != (ic_exp if ic_exp else ' '):
                            raise AssertionError(
                                f"iCode mismatch at residue {res_index}: got {line[26]} expect {ic_exp or ' '}")
    if res_index != len(mapping):
        raise AssertionError(f"Patched residue count {res_index} != mapping size {len(mapping)}")


def job_runner(prot_pdb: Path, lig_pdb: Path, holo_in: Path, out_pdb: Path,
               prefer_lig_chain="L", preserve_lig_chain=False, overwrite=False):
    if not prot_pdb.exists():
        return False, f"Protein not found: {prot_pdb}"
    if not lig_pdb.exists():
        return False, f"Ligand PDB not found: {lig_pdb}"
    if not holo_in.exists():
        return False, f"Holo PDB not found: {holo_in}"
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    if out_pdb.exists() and not overwrite:
        return True, f"Skip exists: {out_pdb.name}"

    mapping, holo_prot_len, lig_len, lig_chain = build_mapping_from_prot_lig_and_holo(
        prot_pdb, lig_pdb, holo_in,
        prefer_lig_chain=prefer_lig_chain,
        preserve_lig_chain=preserve_lig_chain,
        exclude_water=True
    )

    holo_res_count = parse_residue_count_from_pdb(holo_in)
    assert holo_res_count == len(mapping), \
        f"Residue count mismatch: holo={holo_res_count}, mapping={len(mapping)} ({holo_in})"

    tmp_out = out_pdb.with_suffix(".tmp.pdb")
    patch_pdb_with_mapping(holo_in, tmp_out, mapping)

    verify_patched(tmp_out, mapping)

    os.replace(tmp_out, out_pdb)

    return True, f"Patched → {out_pdb.name} | prot_res={holo_prot_len} lig_res={lig_len} lig_chain={lig_chain}"


def make_jobs_from_index(prot_dir: Path, lig_dir: Path, holo_dir: Path, out_dir: Path, index_csv: Path):
    idx = pd.read_csv(index_csv)
    jobs = []
    for _, row in idx.iterrows():
        pdb_in = prot_dir / row["protein_fn"]
        ligand_stem = Path(row["ligand_fn"]).parent.name
        lig_pdb = lig_dir / ligand_stem / f"LIG_{ligand_stem}_ligand_{Path(row['ligand_fn']).stem}_0001.pdb"
        rel_sub = pdb_in.parent.relative_to(prot_dir)
        holo_in = holo_dir / rel_sub / f"{pdb_in.stem}_Lig_{Path(row['ligand_fn']).stem}_holo_min.pdb"
        out_pdb = out_dir / rel_sub / holo_in.name
        jobs.append((pdb_in, lig_pdb, holo_in, out_pdb))
    return jobs


def main():
    ap = argparse.ArgumentParser(description="修复已生成的 holo PDB 的链编号（mapping+patch）")
    ap.add_argument("--prot_dir", required=True, type=Path)
    ap.add_argument("--lig_dir", required=True, type=Path)
    ap.add_argument("--holo_dir", required=True, type=Path, help="已生成的最小化 holo PDB 根目录")
    ap.add_argument("--out_dir", required=True, type=Path, help="修复后的输出根目录；如需原地覆写可用 --inplace")
    ap.add_argument("--index_csv", type=Path, help="index.csv 路径，默认在 prot_dir 或 prot_dir/..")
    ap.add_argument("--num_workers", type=int, default=max(1, (os.cpu_count() or 1)))
    ap.add_argument("--prefer_lig_chain", type=str, default="L")
    ap.add_argument("--preserve_lig_chain", action="store_true",
                    help="尽量沿用 ligand PDB 的链字母（若与蛋白冲突则改用空闲链）")
    ap.add_argument("--inplace", action="store_true", help="原地覆写：out_dir = holo_dir")
    args = ap.parse_args()

    prot_dir = args.prot_dir.resolve()
    lig_dir = args.lig_dir.resolve()
    holo_dir = args.holo_dir.resolve()
    out_dir = (args.holo_dir if args.inplace else args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    index_csv = args.index_csv
    if index_csv is None:
        cand1 = prot_dir / "index.csv"
        cand2 = prot_dir.parent / "index.csv"
        index_csv = cand1 if cand1.exists() else cand2
    if not index_csv.exists():
        print(f"[FATAL] index.csv not found: {index_csv}", file=sys.stderr)
        sys.exit(2)

    jobs = make_jobs_from_index(prot_dir, lig_dir, holo_dir, out_dir, index_csv)
    total = len(jobs)
    print(f"[INFO] Jobs: {total} | threads={args.num_workers} | out_dir={out_dir}")

    ok_cnt, fail = 0, []

    def _one(job):
        prot_pdb, lig_pdb, holo_in, out_pdb = job
        try:
            ok, msg = job_runner(
                prot_pdb, lig_pdb, holo_in, out_pdb,
                prefer_lig_chain=args.prefer_lig_chain,
                preserve_lig_chain=args.preserve_lig_chain,
                overwrite=args.inplace
            )
            return ok, prot_pdb, msg
        except AssertionError as e:
            return False, prot_pdb, f"ASSERT: {e}"
        except Exception as e:
            return False, prot_pdb, f"ERROR: {e}"

    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            ok, prot_pdb, msg = fut.result()
            if ok:
                ok_cnt += 1
                print(f"[{i}/{total}] OK  | {Path(prot_pdb).name} | {msg}")
            else:
                fail.append((prot_pdb, msg))
                print(f"[{i}/{total}] FAIL| {Path(prot_pdb).name} | {msg}")

    print(f"[DONE] success={ok_cnt} fail={len(fail)}")
    if fail:
        fail_path = out_dir / "chain_fix_failed.txt"
        with open(fail_path, "w") as f:
            for p, e in fail:
                f.write(f"{p}\t{e}\n")
        print(f"[WARN] Failure list saved to {fail_path}")


if __name__ == "__main__":
    main()
    print("Finished.")
