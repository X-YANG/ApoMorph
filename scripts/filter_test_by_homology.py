"""
filter_test_by_homology.py

筛出与 Apo2Mol  CrossDocked (train+val) 蛋白质
序列同源性 <= 30% (pident) 的那部分 test 样本，并把对应的原始文件
(protein/apo/ligand) 复制到一个独立目录备用。

用法:
    python filter_test_by_homology.py \
        --apo2mol_root   ./apo2mol_dataset/data_folder \
        --apo2mol_index  ./apo2mol_dataset/apo2mol_version/selected_index_apo_druglike.pkl \
        --apo2mol_split  ./apo2mol_dataset/apo2mol_version/split_druglike.pt \
        --crossdock_dir  /path/to/0_rawdata_CrossDocked2020_v1.3 \
        --train_val_dir  /path/to/STAT_DIR \
        --outdir         ./filtered_test_30 \
        --mmseqs_bin     /path/to/mmseqs \
        --pident_thres   0.30
"""

import argparse
import subprocess
import shutil
import pickle
import os
from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
import re
import pandas as pd
import torch
from Bio.PDB import PDBParser, PPBuilder
from Bio.Data.IUPACData import protein_letters_3to1
import gzip
import shlex

AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

def pdb_block_to_full_seq(pdb_block: str) -> str:
    residues = {}
    for line in pdb_block.split("\n"):
        if not line.startswith("ATOM"):
            continue
        resname = line[17:20].strip()
        resseq  = int(line[22:26].strip())
        if resseq not in residues:
            residues[resseq] = AA3_TO_AA1.get(resname, "X")
    return "".join(residues[n] for n in sorted(residues))


def pdb_to_fasta(pdb_path: Path, out_fasta_path=None):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("s", str(pdb_path))
    model = structure[0]

    records = []
    for chain in model:
        seq_chars = []
        for res in chain:
            if res.id[0] != ' ':
                continue
            resname = res.get_resname().strip()
            one = protein_letters_3to1.get(resname.title(), None)
            if one is not None:
                seq_chars.append(one)

        seq = "".join(seq_chars).strip()
        if not seq:
            continue
        records.append(f">{pdb_path.stem}|chain_{chain.id}\n{seq}")

    fasta = "\n".join(records)
    if out_fasta_path is not None:
        Path(out_fasta_path).write_text(fasta)
    return fasta


def fasta_block_to_full_seq(fasta_block: str) -> str:
    seq_parts = []
    for line in fasta_block.split("\n"):
        line = line.strip()
        if not line or line.startswith(">"):
            continue
        seq_parts.append(line)
    return "".join(seq_parts)


def seq_similar_enough(seq1: str, seq2: str) -> bool:
    diff = sum(1 for a, b in zip(seq1, seq2) if a != b)
    return diff


def normalize_query_id(q: str) -> str:
    return q.split("|")[0]


def mmseqs_easy_search_pident(
    mmseqs_bin: str,
    query_fasta: Path,
    db_prefix: Path,
    out_tsv: Path,
    pident_threshold: float,
    threads: int,
) -> set:

    tmp_dir = out_tsv.parent / "mmseqs_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    min_seq_id = pident_threshold + 1e-6

    out_tsv.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            mmseqs_bin, "easy-search",
            str(query_fasta),
            str(db_prefix),
            str(out_tsv),
            str(tmp_dir),
            "--format-output", "query,target,pident",
            "--min-seq-id", str(min_seq_id),
            "--cov-mode", "1",
            "-c", "0.8",
            "--threads", str(threads),
        ],
        check=True,
    )

    if not out_tsv.exists() or out_tsv.stat().st_size == 0:
        return set()

    df = pd.read_csv(out_tsv, sep="\t", header=None)
    if df.shape[1] < 3:
        raise RuntimeError(
            f"mmseqs output columns unexpected for {out_tsv}, shape={df.shape}"
        )

    df.columns = ["query", "target", "pident"]
    df["pident"] = df["pident"].astype(float)

    bad = set(df.loc[df["pident"] > pident_threshold, "query"].astype(str).tolist())
    return bad


def get_bad_query_ids(
    mmseqs_bin: str,
    threads: int,
    pident_thres: float,
    query_fasta: Path,
    target_fasta: Path,
    out_tsv: Path,
    cache: dict,
) -> set:

    key = (str(query_fasta), str(target_fasta))
    if key not in cache:
        bad = mmseqs_easy_search_pident(
            mmseqs_bin=mmseqs_bin,
            query_fasta=query_fasta,
            db_prefix=target_fasta,
            out_tsv=out_tsv,
            pident_threshold=pident_thres,
            threads=threads,
        )
        cache[key] = bad
    return cache[key]


def filter_entries_by_bad_ids(entries: list, bad_ids: set, label: str):

    bad_norm = {normalize_query_id(q) for q in bad_ids}
    keep, dropped = [], []
    for e in entries:
        if normalize_query_id(e[-1]) in bad_norm:
            dropped.append(e)
        else:
            keep.append(e)
    print(f"[FILTER] {label}: total={len(entries)} keep={len(keep)} drop={len(dropped)}")
    return keep, dropped


def extract_ligand_conformer(ligand_raw_path: Path, ligand_id: int,
                             out_dir: Path) -> Path | None:
    if str(ligand_raw_path).endswith(".gz"):
        with gzip.open(ligand_raw_path, "rt") as f:
            content = f.read()
    else:
        with open(ligand_raw_path, "r") as f:
            content = f.read()

    records = content.split("$$$$\n")
    while records and records[-1].strip() == "":
        records.pop()

    if ligand_id >= len(records):
        print(f"[WARN][ligand] {ligand_raw_path}: ligand_id={ligand_id} 越界"
              f"（共 {len(records)} 个构象）")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ligand_raw_path.stem}_{ligand_id}.sdf"
    with open(out_path, "w") as f:
        f.write(records[ligand_id])
        if not records[ligand_id].rstrip().endswith("$$$$"):
            f.write("$$$$\n")
    return out_path


def resolve_receptor_ligand(entry, kind, args, tmp_ligand_dir: Path):
    if kind == "apo2mol":
        pos, holo_fn, apo_fn, ligand_fn, homolog_id = entry
        receptor = (args.Apo2Mol_root / holo_fn).with_name("receptor_holo_prot.pdb")
        if not receptor.is_file():
            receptor = (args.Apo2Mol_root / apo_fn).with_name("receptor_apo_prot.pdb")
        ligand = args.Apo2Mol_root / ligand_fn
        return receptor, ligand

    if kind == "original":
        ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id = entry
        receptor = args.OriginalCrossdocked_raw_dir / holo_fn
        ligand = extract_ligand_conformer(
            args.OriginalCrossdocked_raw_dir / ligand_raw_fn,
            ligand_id, tmp_ligand_dir)
        return receptor, ligand

    if kind == "relaxed":
        ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id = entry
        receptor = args.RelaxedCrossdocked_raw_dir / holo_fn
        ligand = extract_ligand_conformer(
            args.RelaxedCrossdocked_raw_dir / ligand_raw_fn,
            ligand_id, tmp_ligand_dir)
        return receptor, ligand

    raise ValueError(f"unknown kind: {kind}")


def parse_gnina_vina_score_stdout(stdout: str) -> float:
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if line.startswith("Affinity"):
            try:
                return float(parts[1])
            except (ValueError, IndexError):
                pass
    return float("inf")


def gnina_score(receptor: Path, ligand: Path, gnina_bin: str, cpus: int) -> float:

    gnina = shutil.which(gnina_bin)
    if gnina is None:
        cand = Path(gnina_bin).expanduser().resolve()
        if cand.is_file() and os.access(cand, os.X_OK):
            gnina = str(cand)
        else:
            print(f"[ERROR][gnina] 找不到 gnina 可执行文件: '{gnina_bin}'，"
                  f"请用 --gnina_bin 传入绝对路径，例如 "
                  f"/home/xyang-gro/anaconda3/envs/ApoMorph/bin/gnina")
            return float("inf")

    cmd = (
        f"{shlex.quote(gnina)} -r {shlex.quote(str(receptor))} "
        f"-l {shlex.quote(str(ligand))} "
        f"--score_only --seed 42 --no_gpu --cpu {cpus}"
    )
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=700
        )
    except subprocess.TimeoutExpired:
        print(f"[WARN][gnina] 打分超时 {ligand.name}")
        return float("inf")
    except Exception as e:
        print(f"[WARN][gnina] 打分失败 {ligand.name}: {e}")
        return float("inf")

    if result.returncode != 0:
        print(f"[WARN][gnina] 打分失败 {ligand.name}: "
              f"{result.stderr.strip()[:200]}")
        return float("inf")

    return parse_gnina_vina_score_stdout(result.stdout)



def gnina_filter_and_dedup(keep_lists, args):
    # ---- gnina  ----
    records = []
    for kind, entries in keep_lists.items():
        tmp_ligand_dir = args.outdir / "gnina_ligands" / kind
        for entry in entries:
            receptor, ligand = resolve_receptor_ligand(entry, kind, args, tmp_ligand_dir)
            homolog_id = entry[-1]
            if ligand is None or not receptor.is_file():
                print(f"[WARN][gnina] 跳过 {homolog_id}: 受体缺失或配体构象提取失败")
                continue

            vina = gnina_score(receptor, ligand, args.gnina_bin,
                               args.gnina_cpus)

            if vina == float("inf"):
                print(f"[WARN][gnina] 打分失败，剔除 {homolog_id}")
                continue
            if vina > args.gnina_score_thres:
                print(f"[GNINA] 剔除 {kind}:{homolog_id} "
                      f"(vina={vina:.2f} > {args.gnina_score_thres})")
                continue

            records.append({
                "kind": kind,
                "entry": entry,
                "homolog_id": homolog_id,
                "receptor": receptor,
                "vina": vina,
                "idx": len(records),
            })
    print(f"[GNINA] 打分过滤后剩余 {len(records)} 条")

    # ---- (2) all-vs-all 序列聚类去冗余 ----
    final_records = list(records)
    if len(records) > 1:
        fasta_path = args.outdir / "_all_kept_proteins.fasta"
        header2idx = {}
        with open(fasta_path, "w") as f:
            for rec in records:
                try:
                    seq = fasta_block_to_full_seq(pdb_to_fasta(rec["receptor"], None))
                except Exception as e:
                    print(f"[WARN][fasta] 提取序列失败 {rec['homolog_id']}: {e}")
                    continue
                header = f"rec{rec['idx']}"
                header2idx[header] = rec["idx"]
                f.write(f">{header}\n{seq}\n")

        cluster_prefix = args.outdir / "_clustered"
        tmp_dir = args.outdir / "mmseqs_cluster_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            args.mmseqs_bin, "easy-cluster",
            str(fasta_path), str(cluster_prefix), str(tmp_dir),
            "--min-seq-id", str(args.cluster_pident_thres),
            "--cov-mode", "1", "-c", "0.8",
            "--threads", str(args.mmseqs_threads),
        ], check=True)

        cluster_tsv = Path(str(cluster_prefix) + "_cluster.tsv")
        clusters = defaultdict(list)
        with open(cluster_tsv) as f:
            for line in f:
                rep, member = line.rstrip("\n").split("\t")
                if member in header2idx:
                    clusters[rep].append(header2idx[member])

        covered = set()
        chosen = []
        for idxs in clusters.values():
            covered.update(idxs)
            best = min((records[i] for i in idxs), key=lambda r: r["vina"])
            chosen.append(best)

        for rec in records:
            if rec["idx"] not in covered:
                chosen.append(rec)

        chosen.sort(key=lambda r: r["idx"])
        final_records = chosen

    result = {"apo2mol": [], "relaxed": [], "original": []}
    manifest = []
    for rec in final_records:
        result[rec["kind"]].append(rec["entry"])
        manifest.append({
            "kind": rec["kind"],
            "homolog_id": rec["homolog_id"],
            "vina_score": round(rec["vina"], 4),
            "entry": str(rec["entry"]),
        })
    pd.DataFrame(manifest).to_csv(args.outdir / "final_kept_manifest.csv", index=False)

    for kind, entries in result.items():
        print(f"[DEDUP] {kind}: 最终保留 {len(entries)} 条")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Apo2Mol_root", type=Path, required=True)
    ap.add_argument("--Apo2Mol_index", type=Path, required=True)
    ap.add_argument("--Apo2Mol_split", type=Path, required=True)
    ap.add_argument("--OriginalCrossdocked_split", type=Path, required=True)
    ap.add_argument("--OriginalCrossdocked_raw_dir", type=Path, required=True)
    ap.add_argument("--RelaxedCrossdocked_raw_dir", type=Path, required=True)
    ap.add_argument("--RelaxedCrossdocked_statistics_dir", type=Path, required=True, help="含 train/val_pairs_clean.csv")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--mmseqs_bin", type=str, default="mmseqs")
    ap.add_argument("--mmseqs_threads", type=int, default=16)
    ap.add_argument("--pident_thres", type=float, default=0.30)
    ap.add_argument("--gnina_bin", type=str, default="gnina")
    ap.add_argument("--gnina_score_thres", type=float, default=-4.7,
                    help="gnina vina 打分阈值，高于此值（更差）的样本被剔除")
    ap.add_argument("--gnina_cpus", type=int, default=1)
    ap.add_argument("--cluster_pident_thres", type=float, default=0.90,
                    help="蛋白序列聚类身份阈值，>= 该值的重复蛋白只保留 vina 最低的一个")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    with open(args.Apo2Mol_index, "rb") as f:
        index = pickle.load(f)
    Apo2Mol_split = torch.load(args.Apo2Mol_split)

    Apo2Mol_split_groups = {
        "test": Apo2Mol_split["test"],
        "trainvalid": Apo2Mol_split["train"] + Apo2Mol_split["valid"],
    }

    Apo2Mol_query_fasta = {
        "test": args.outdir / "Apo2Mol_test_proteins.fasta",
        "trainvalid": args.outdir / "Apo2Mol_trainvalid_proteins.fasta",
    }

    Apo2Mol_entries = {"test": [], "trainvalid": []}
    Apo2Mol_seen_query_ids = {"test": {}, "trainvalid": {}}

    for key in ['test', 'trainvalid']:
        if not Apo2Mol_query_fasta[key].is_file() or Apo2Mol_query_fasta[key].stat().st_size == 0:
            with open(Apo2Mol_query_fasta[key], "w") as qf:
                for pos in Apo2Mol_split_groups[key]:
                    item = index[pos]
                    holo_fn, apo_fn, ligand_fn = item[0], item[1], item[2]

                    # 改成完整蛋白
                    holo_fn = holo_fn.replace('pocket10', 'prot')
                    apo_fn = apo_fn.replace('pocket10', 'prot')

                    holo_path = args.Apo2Mol_root / holo_fn
                    apo_path = args.Apo2Mol_root / apo_fn
                    holo_src = holo_path.with_name('receptor_holo_prot.pdb')
                    apo_src = apo_path.with_name('receptor_apo_prot.pdb')

                    homolog_id = holo_src.parent.name

                    if homolog_id not in Apo2Mol_seen_query_ids[key]:
                        try:

                            holo_pocket_fasta_seq = pdb_block_to_full_seq((args.Apo2Mol_root / item[0]).read_text())
                            apo_pocket_fasta_seq = pdb_block_to_full_seq((args.Apo2Mol_root / item[1]).read_text())

                            diff = seq_similar_enough(holo_pocket_fasta_seq, apo_pocket_fasta_seq)
                            if diff > 0:
                                print(f"[WARN]: sequences differ too much: {item[0]} and {item[1]}. ({diff})")

                            apo_fasta_block = pdb_to_fasta(apo_src, None)

                            n_chains = sum(1 for line in apo_fasta_block.split('\n') if line.startswith('>'))
                            if n_chains > 1:
                                print(f"[WARN] {holo_fn} has more than one chain")

                            fasta_block = apo_fasta_block.replace(
                                f">{apo_src.stem}", f">{homolog_id}", 1)
                            qf.write(fasta_block + "\n")
                            Apo2Mol_seen_query_ids[key][homolog_id] = True
                            Apo2Mol_entries[key].append((pos, holo_fn, apo_fn, ligand_fn, homolog_id))

                        except Exception as e:
                            print(f"[WARN] cannot convert {holo_src}: {e}")
        else:
            print(f"[INFO] {Apo2Mol_query_fasta[key]} already exists, skip rebuilding")
            for pos in Apo2Mol_split_groups[key]:
                item = index[pos]
                holo_fn, apo_fn, ligand_fn = item[0], item[1], item[2]
                holo_fn = holo_fn.replace('pocket10', 'prot')
                apo_fn = apo_fn.replace('pocket10', 'prot')
                holo_path = args.Apo2Mol_root / holo_fn
                homolog_id = holo_path.parent.name
                if homolog_id not in Apo2Mol_seen_query_ids[key]:
                    Apo2Mol_seen_query_ids[key][homolog_id] = True
                    Apo2Mol_entries[key].append((pos, holo_fn, apo_fn, ligand_fn, homolog_id))


    OriginalCrossdocked_split = torch.load(args.OriginalCrossdocked_split)
    OriginalCrossdocked_split_groups = {
        "test": OriginalCrossdocked_split["test"],
        "train": OriginalCrossdocked_split["train"],
    }

    OriginalCrossdocked_query_fasta = {
        "test": args.outdir / "OriginalCrossdocked_test_proteins.fasta",
        "train": args.outdir / "OriginalCrossdocked_train_proteins.fasta",
    }

    OriginalCrossdocked_entries = {"test": [], "train": []}
    OriginalCrossdocked_seen_query_ids = {"test": {}, "train": {}}

    for key in ['test', 'train']:
        if not OriginalCrossdocked_query_fasta[key].is_file() or OriginalCrossdocked_query_fasta[key].stat().st_size == 0:
            with open(OriginalCrossdocked_query_fasta[key], "w") as qf:
                for item in OriginalCrossdocked_split_groups[key]:
                    holo_fn = re.sub(r'_rec_.*(?=\.pdb)', '_rec', item[0])
                    ligand_fn = item[1]
                    ligand_id = int(ligand_fn[ligand_fn.rfind('_') + 1:ligand_fn.rfind('.')])
                    ligand_raw_fn = ligand_fn[:ligand_fn.rfind('_')] + '.sdf'
                    homolog_id = holo_fn.split('.pdb')[0]
                    holo_path = args.OriginalCrossdocked_raw_dir / holo_fn
                    ligand_path = args.OriginalCrossdocked_raw_dir / ligand_raw_fn
                    if holo_path.is_file() and ligand_path.is_file():
                        if homolog_id not in OriginalCrossdocked_seen_query_ids[key]:
                            try:
                                OriginalCrossdocked_entries[key].append((ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id))
                                holo_fasta_block = pdb_to_fasta(holo_path, None)

                                n_chains = sum(1 for line in holo_fasta_block.split('\n') if line.startswith('>'))
                                if n_chains > 1:
                                    print(f"{holo_fn} has more than one chain in OriginalCrossdocked {key} set")

                                records = holo_fasta_block.strip().split('\n')
                                result = []
                                keep = False
                                for line in records:
                                    if line.startswith('>'):
                                        keep = (f"|chain_{Path(holo_path).stem.split('_')[1]}" in line)  # 命中目标链才保留
                                        if keep:
                                            result.append(line)
                                    elif keep:
                                        result.append(line)
                                holo_fasta_block_chain = "\n".join(result)

                                fasta_block = holo_fasta_block_chain.replace(
                                    f">{holo_path.stem}", f">{homolog_id}", 1)
                                if fasta_block.split('/')[0].split('>')[1] != homolog_id.split('/')[0]:
                                    print("Stop here for debug")
                                qf.write(fasta_block + "\n")
                                OriginalCrossdocked_seen_query_ids[key][homolog_id] = True

                            except Exception as e:
                                print(f"[WARN] cannot convert {holo_src}: {e}")
                    else:
                        if not holo_path.is_file():
                            print(f"[WARN] OriginalCrossdocked {holo_path} in {key} not exists in raw crossdocked folder.")
                        else:
                            print(
                                f"[WARN] OriginalCrossdocked {ligand_path} in {key} not exists in raw crossdocked folder.")
        else:
            print(f"[INFO] {OriginalCrossdocked_query_fasta[key]} already exists, skip rebuilding")
            for item in OriginalCrossdocked_split_groups[key]:
                holo_fn = re.sub(r'_rec_.*(?=\.pdb)', '_rec', item[0])
                ligand_fn = item[1]
                ligand_id = int(ligand_fn[ligand_fn.rfind('_') + 1:ligand_fn.rfind('.')])
                ligand_raw_fn = ligand_fn[:ligand_fn.rfind('_')] + '.sdf'

                homolog_id = holo_fn.split('.pdb')[0]

                holo_path = args.OriginalCrossdocked_raw_dir / holo_fn
                ligand_path = args.OriginalCrossdocked_raw_dir / ligand_raw_fn
                if holo_path.is_file() and ligand_path.is_file():
                    if homolog_id not in OriginalCrossdocked_seen_query_ids[key]:
                        OriginalCrossdocked_entries[key].append(
                            (ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id))
                        OriginalCrossdocked_seen_query_ids[key][homolog_id] = True
                else:
                    if not holo_path.is_file():
                        print(f"[WARN] OriginalCrossdocked {holo_path} in {key} not exists in raw crossdocked folder.")
                    else:
                        print(
                            f"[WARN] OriginalCrossdocked {ligand_path} in {key} not exists in raw crossdocked folder.")

    def clean_pid(x):
        x = x.replace(".pdb", "")
        x = x.replace("_apo_min", "")
        return x

    RelaxedCrossDocked_train_ids = set()
    RelaxedCrossDocked_val_ids = set()

    if (args.RelaxedCrossdocked_statistics_dir / "train_pairs_clean.csv").is_file():
        RelaxedCrossDocked_train_ids = set(
            pd.read_csv(args.RelaxedCrossdocked_statistics_dir / "train_pairs_clean.csv")["protein_fn"].astype(str).map(clean_pid))
    if (args.RelaxedCrossdocked_statistics_dir / "val_pairs_clean.csv").is_file():
        RelaxedCrossDocked_val_ids = set(
            pd.read_csv(args.RelaxedCrossdocked_statistics_dir / "val_pairs_clean.csv")["protein_fn"].astype(str).map(clean_pid))
    RelaxedCrossDocked_trainval_protein_ids = RelaxedCrossDocked_train_ids | RelaxedCrossDocked_val_ids

    if not (args.RelaxedCrossdocked_statistics_dir / "index_all_RMSD1.0.csv").is_file():
        raise FileNotFoundError(f"index_all_RMSD1.0.csv not found: {args.RelaxedCrossdocked_statistics_dir}")
    RelaxedCrossDocked_index_all_df = pd.read_csv(args.RelaxedCrossdocked_statistics_dir / "index_all_RMSD1.0.csv")
    if "protein_fn" not in RelaxedCrossDocked_index_all_df.columns:
        raise ValueError(f"index_all_RMSD1.0.csv missing required column 'protein_fn'. "
                         f"Available columns: {list(RelaxedCrossDocked_index_all_df.columns)}")

    RelaxedCrossDocked_index_all_df["protein_fn"] = RelaxedCrossDocked_index_all_df["protein_fn"].str.replace(
        ".pdb", "", regex=False)

    RelaxedCrossDocked_candidate_test_protein_ids = RelaxedCrossDocked_index_all_df[
        ~RelaxedCrossDocked_index_all_df["protein_fn"].isin(RelaxedCrossDocked_trainval_protein_ids)
    ].copy()

    RelaxedCrossDocked_candidate_test_protein_ids.to_csv(
        (args.RelaxedCrossdocked_statistics_dir / "CrossDocked_candidate_test_protein_ids.csv"),
        index=False)
    print(f"[INDEX] Generated test_pairs_clean.csv with {len(RelaxedCrossDocked_candidate_test_protein_ids)} rows "
          f"from index_all_RMSD1.0.csv (excluding train/val protein_fn)")

    RelaxedCrossDocked_candidate_test_protein_ids_path = args.RelaxedCrossdocked_statistics_dir / f"CrossDocked_candidate_test_protein_ids.csv"
    if RelaxedCrossDocked_candidate_test_protein_ids_path.is_file():
        RelaxedCrossDocked_candidate_test_protein_ids = pd.read_csv(
            RelaxedCrossDocked_candidate_test_protein_ids_path)
        if "protein_fn" in RelaxedCrossDocked_candidate_test_protein_ids.columns:
            RelaxedCrossDocked_candidate_test_protein_ids = set(RelaxedCrossDocked_candidate_test_protein_ids["protein_fn"].astype(str).tolist())
        else:
            print(f"[WARNING] {RelaxedCrossDocked_candidate_test_protein_ids_path} has no column 'protein_fn'")
    else:
        print(f"[WARNING] test csv not found: {RelaxedCrossDocked_candidate_test_protein_ids_path}")


    _df_tmp = pd.read_csv(args.RelaxedCrossdocked_statistics_dir / "val_pairs_clean.csv")
    RelaxedCrossDocked_val_pairs = list(
        zip(
            _df_tmp["protein_fn"].astype(str).map(clean_pid),
            _df_tmp["ligand"].astype(str),
        )
    )
    _df_tmp2 = pd.read_csv(args.RelaxedCrossdocked_statistics_dir / "train_pairs_clean.csv")
    RelaxedCrossDocked_train_pairs = list(
        zip(
            _df_tmp2["protein_fn"].astype(str).map(clean_pid),
            _df_tmp2["ligand"].astype(str),
        )
    )
    _df_tmp3 = pd.read_csv(args.RelaxedCrossdocked_statistics_dir / "CrossDocked_candidate_test_protein_ids.csv")
    RelaxedCrossDocked_candidate_test_pairs = list(
        zip(
            _df_tmp3["protein_fn"].astype(str),
            _df_tmp3["ligand_fn"].astype(str),
        )
    )
    RelaxedCrossdocked_split_groups = {
        "test": set(RelaxedCrossDocked_candidate_test_pairs),
        "trainval": set(RelaxedCrossDocked_val_pairs + RelaxedCrossDocked_train_pairs),
    }

    RelaxedCrossdocked_query_fasta = {
        "test": args.outdir / "RelaxedCrossdocked_candidate_test_proteins.fasta",
        "trainval": args.outdir / "RelaxedCrossdocked_trainval_proteins.fasta",
    }

    RelaxedCrossdocked_entries = {"test": [], "trainval": []}
    RelaxedCrossdocked_seen_query_ids = {"test": {}, "trainval": {}}

    for key in ['test', 'trainval']:
        if not RelaxedCrossdocked_query_fasta[key].is_file() or \
                RelaxedCrossdocked_query_fasta[key].stat().st_size == 0:
            with open(RelaxedCrossdocked_query_fasta[key], "w") as qf:
                for item in RelaxedCrossdocked_split_groups[key]:
                    holo_fn = item[0] + '.pdb'
                    ligand_fn = item[1]
                    ligand_id = int(ligand_fn[ligand_fn.rfind('_') + 1:ligand_fn.rfind('.')])
                    ligand_raw_fn = ligand_fn[:ligand_fn.rfind('_')] + '.sdf.gz'
                    homolog_id = item[0]
                    holo_path = args.RelaxedCrossdocked_raw_dir / holo_fn
                    ligand_path = args.RelaxedCrossdocked_raw_dir / ligand_raw_fn
                    if holo_path.is_file() and ligand_path.is_file():
                        if homolog_id not in RelaxedCrossdocked_seen_query_ids[key]:
                            try:
                                RelaxedCrossdocked_entries[key].append(
                                    (ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id))
                                holo_fasta_block = pdb_to_fasta(holo_path, None)

                                n_chains = sum(1 for line in holo_fasta_block.split('\n') if line.startswith('>'))
                                if n_chains > 1:
                                    print(f"{holo_fn} has more than one chain in RelaxedCrossdocked {key} set")

                                records = holo_fasta_block.strip().split('\n')
                                result = []
                                keep = False
                                for line in records:
                                    if line.startswith('>'):
                                        keep = (f"|chain_{Path(holo_path).stem.split('_')[1]}" in line)  # 命中目标链才保留
                                        if keep:
                                            result.append(line)
                                    elif keep:
                                        result.append(line)
                                holo_fasta_block_chain = "\n".join(result)

                                fasta_block = holo_fasta_block_chain.replace(
                                    f">{holo_path.stem}", f">{homolog_id}", 1)
                                if fasta_block.split('/')[0].split('>')[1] != homolog_id.split('/')[0]:
                                    print("Stop here for debug")
                                qf.write(fasta_block + "\n")
                                RelaxedCrossdocked_seen_query_ids[key][homolog_id] = True

                            except Exception as e:
                                print(f"[WARN] cannot convert {holo_src}: {e}")
                    else:
                        if not holo_path.is_file():
                            print(
                                f"[WARN] RelaxedCrossdocked {holo_path} in {key} not exists in raw crossdocked folder.")
                        else:
                            print(
                                f"[WARN] RelaxedCrossdocked {ligand_path} in {key} not exists in raw crossdocked folder.")
        else:
            print(f"[INFO] {RelaxedCrossdocked_query_fasta[key]} already exists, skip rebuilding")
            for item in RelaxedCrossdocked_split_groups[key]:
                holo_fn = item[0] + '.pdb'
                ligand_fn = item[1]
                ligand_id = int(ligand_fn[ligand_fn.rfind('_') + 1:ligand_fn.rfind('.')])
                ligand_raw_fn = ligand_fn[:ligand_fn.rfind('_')] + '.sdf.gz'
                homolog_id = item[0]
                holo_path = args.RelaxedCrossdocked_raw_dir / holo_fn
                ligand_path = args.RelaxedCrossdocked_raw_dir / ligand_raw_fn
                if holo_path.is_file() and ligand_path.is_file():
                    if homolog_id not in RelaxedCrossdocked_seen_query_ids[key]:
                        RelaxedCrossdocked_entries[key].append(
                            (ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id))
                        RelaxedCrossdocked_seen_query_ids[key][homolog_id] = True
                else:
                    if not holo_path.is_file():
                        print(
                            f"[WARN] RelaxedCrossdocked {holo_path} in {key} not exists in raw crossdocked folder.")
                    else:
                        print(
                            f"[WARN] RelaxedCrossdocked {ligand_path} in {key} not exists in raw crossdocked folder.")


    cache = {}

    bad_Apo2Mol_test = set()
    bad_Apo2Mol_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        Apo2Mol_query_fasta["test"],
        Apo2Mol_query_fasta["trainvalid"],
        args.outdir / "homology_Apo2Mol_test_vs_Apo2Mol_trainvalid.tsv",
        cache,
    )

    bad_Apo2Mol_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        Apo2Mol_query_fasta["test"],
        OriginalCrossdocked_query_fasta["train"],
        args.outdir / "homology_Apo2Mol_test_vs_OriginalCrossdocked_train.tsv",
        cache,
    )

    bad_Apo2Mol_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        Apo2Mol_query_fasta["test"],
        RelaxedCrossdocked_query_fasta["trainval"],
        args.outdir / "homology_Apo2Mol_test_vs_RelaxedCrossdocked_trainval.tsv",
        cache,
    )

    keep_Apo2Mol_test, dropped_Apo2Mol_test = filter_entries_by_bad_ids(
        Apo2Mol_entries["test"],
        bad_Apo2Mol_test,
        "Apo2Mol_test_filtered",
    )

    bad_Relaxed_test = set()

    bad_Relaxed_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        RelaxedCrossdocked_query_fasta["test"],
        Apo2Mol_query_fasta["trainvalid"],
        args.outdir / "homology_RelaxedCrossdocked_test_vs_Apo2Mol_trainvalid.tsv",
        cache,
    )

    bad_Relaxed_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        RelaxedCrossdocked_query_fasta["test"],
        OriginalCrossdocked_query_fasta["train"],
        args.outdir / "homology_RelaxedCrossdocked_test_vs_OriginalCrossdocked_train.tsv",
        cache,
    )

    bad_Relaxed_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        RelaxedCrossdocked_query_fasta["test"],
        RelaxedCrossdocked_query_fasta["trainval"],
        args.outdir / "homology_RelaxedCrossdocked_test_vs_RelaxedCrossdocked_trainval.tsv",
        cache,
    )

    keep_Relaxed_test, dropped_Relaxed_test = filter_entries_by_bad_ids(
        RelaxedCrossdocked_entries["test"],
        bad_Relaxed_test,
        "RelaxedCrossdocked_test_filtered",
    )

    bad_Original_test = set()

    bad_Original_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        OriginalCrossdocked_query_fasta["test"],
        Apo2Mol_query_fasta["trainvalid"],
        args.outdir / "homology_OriginalCrossdocked_test_vs_Apo2Mol_trainvalid.tsv",
        cache,
    )

    bad_Original_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        OriginalCrossdocked_query_fasta["test"],
        OriginalCrossdocked_query_fasta["train"],
        args.outdir / "homology_OriginalCrossdocked_test_vs_OriginalCrossdocked_train.tsv",
        cache,
    )

    bad_Original_test |= get_bad_query_ids(
        args.mmseqs_bin, args.mmseqs_threads, args.pident_thres,
        OriginalCrossdocked_query_fasta["test"],
        RelaxedCrossdocked_query_fasta["trainval"],
        args.outdir / "homology_OriginalCrossdocked_test_vs_RelaxedCrossdocked_trainval.tsv",
        cache,
    )

    keep_Original_test, dropped_Original_test = filter_entries_by_bad_ids(
        OriginalCrossdocked_entries["test"],
        bad_Original_test,
        "OriginalCrossdocked_test_filtered",
    )


    pd.DataFrame(keep_Apo2Mol_test).to_csv(
        args.outdir / "Apo2Mol_test_filtered_manifest.csv", index=False
    )
    pd.DataFrame(dropped_Apo2Mol_test).to_csv(
        args.outdir / "Apo2Mol_test_dropped_manifest.csv", index=False
    )

    pd.DataFrame(keep_Relaxed_test).to_csv(
        args.outdir / "RelaxedCrossdocked_test_filtered_manifest.csv", index=False
    )
    pd.DataFrame(dropped_Relaxed_test).to_csv(
        args.outdir / "RelaxedCrossdocked_test_dropped_manifest.csv", index=False
    )

    pd.DataFrame(keep_Original_test).to_csv(
        args.outdir / "OriginalCrossdocked_test_filtered_manifest.csv", index=False
    )
    pd.DataFrame(dropped_Original_test).to_csv(
        args.outdir / "OriginalCrossdocked_test_dropped_manifest.csv", index=False
    )


    final_lists = gnina_filter_and_dedup(
        {
            "apo2mol": keep_Apo2Mol_test,
            "relaxed": keep_Relaxed_test,
            "original": keep_Original_test,
        },
        args,
    )
    keep_Apo2Mol_test = final_lists["apo2mol"]
    keep_Relaxed_test = final_lists["relaxed"]
    keep_Original_test = final_lists["original"]


    prot_dir = args.outdir / "_filtered"
    if prot_dir.exists():
        shutil.rmtree(prot_dir)
    prot_dir.mkdir(exist_ok=False)

    rows = []
    for pos, holo_fn, apo_fn, ligand_fn, homolog_id in keep_Apo2Mol_test:

        subdir = args.Apo2Mol_root / homolog_id

        if not subdir.is_dir():
            print(f"[WARN] missing folder {subdir}")
            continue

        dst_dir = prot_dir / homolog_id  # 目标子文件夹，

        shutil.copytree(subdir, dst_dir, dirs_exist_ok=False)
        print(f"[COPY] {subdir} -> {dst_dir}")

        rows.append({
            "kind": "apo2mol",
            "homolog_id": homolog_id,
            "holo_fn": holo_fn,
            "apo_fn": apo_fn,
            "ligand_fn": ligand_fn,
        })

    for ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id in keep_Relaxed_test:
        protein_path = os.path.join(args.RelaxedCrossdocked_raw_dir, holo_fn)
        ligand_raw_path = os.path.join(args.RelaxedCrossdocked_raw_dir, ligand_raw_fn)
        if not (os.path.exists(protein_path) and os.path.exists(ligand_raw_path)):
            print(f"[WARN] missing file {protein_path} or {ligand_raw_path}")
            continue

        with gzip.open(ligand_raw_path, 'rt') as f:
            ligand_sdf = f.read().split('$$$$\n')[ligand_id]

        protein_dest = os.path.join(prot_dir, holo_fn)
        ligand_dest = os.path.join(prot_dir, ligand_fn)
        os.makedirs(os.path.dirname(protein_dest), exist_ok=True)
        os.makedirs(os.path.dirname(ligand_dest), exist_ok=True)
        shutil.copyfile(protein_path, protein_dest)
        with open(ligand_dest, 'w') as f:
            f.write(ligand_sdf)

        rows.append({
            "kind": "relaxed",
            "homolog_id": homolog_id,
            "holo_fn": holo_fn,
            "ligand_fn": ligand_fn,
        })


    for ligand_id, holo_fn, ligand_fn, ligand_raw_fn, homolog_id in keep_Original_test:
        protein_path = os.path.join(args.OriginalCrossdocked_raw_dir, holo_fn)
        ligand_raw_path = os.path.join(args.OriginalCrossdocked_raw_dir, ligand_raw_fn)
        if not (os.path.exists(protein_path) and os.path.exists(ligand_raw_path)):
            print(f"[WARN] missing file {protein_path} or {ligand_raw_path}")
            continue

        with open(ligand_raw_path, 'rt') as f:
            ligand_sdf = f.read().split('$$$$\n')[ligand_id]

        protein_dest = os.path.join(prot_dir, holo_fn)
        ligand_dest = os.path.join(prot_dir, ligand_fn)
        os.makedirs(os.path.dirname(protein_dest), exist_ok=True)
        os.makedirs(os.path.dirname(ligand_dest), exist_ok=True)
        shutil.copyfile(protein_path, protein_dest)
        with open(ligand_dest, 'w') as f:
            f.write(ligand_sdf)

        rows.append({
            "kind": "original",
            "homolog_id": homolog_id,
            "holo_fn": holo_fn,
            "ligand_fn": ligand_fn,
        })


    pd.DataFrame(rows).to_csv(args.outdir / "filtered_test_manifest.csv", index=False)
    print(f"[DONE] manifest: {args.outdir / 'filtered_test_manifest.csv'}")

    total_test = (len(Apo2Mol_entries["test"])
                  + len(RelaxedCrossdocked_entries["test"])
                  + len(OriginalCrossdocked_entries["test"]))
    print(f"[RESULT] test 总数（同源过滤前）: {total_test}")
    print(f"[RESULT] gnina+去冗余后最终保留: "
          f"Apo2Mol={len(keep_Apo2Mol_test)}, "
          f"Relaxed={len(keep_Relaxed_test)}, "
          f"Original={len(keep_Original_test)}")


if __name__ == "__main__":
    main()

"""
--Apo2Mol_root   /data1/Apo2Mol_Dataset/data_folder
--Apo2Mol_index  /data1/Apo2Mol_Dataset/selected_index_apo_druglike.pkl
--Apo2Mol_split  /data1/Apo2Mol_Dataset/split_druglike.pt
--OriginalCrossdocked_split  /data1/original_crossdocked/split_by_name.pt
--OriginalCrossdocked_raw_dir  /data1/original_crossdocked/0_rawdata_CrossDocked2020_v1.0 
--RelaxedCrossdocked_raw_dir  /data1/crossdocked_relax/0_rawdata_CrossDocked2020_v1.3 
--RelaxedCrossdocked_statistics_dir  /home/xyang-gro/Code/ApoMorph/statistics
--outdir         /data1/filtered_test
--mmseqs_bin     /home/xyang-gro/anaconda3/envs/ApoMorph/bin/mmseqs
--pident_thres   0.30
--gnina_bin /home/xyang-gro/anaconda3/envs/ApoMorph/bin/gnina
"""
