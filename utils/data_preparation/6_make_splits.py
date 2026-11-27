#!/usr/bin/env python
import os
from pathlib import Path
import pandas as pd
import random
import torch
from typing import Dict, List, Tuple, Iterable
from tqdm import tqdm
from rdkit import Chem
import argparse

random_seed = 2025
random.seed(random_seed)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MMseqs2-cluster-based train/val/test split with SMILES exclusivity")
    p.add_argument("--dest", type=Path, required=True,
                   help="Step-5 output dir containing success_log.csv, seqs_fasta/, mmseqs30_cluster.tsv")
    p.add_argument("--old_split_pt", type=Path, required=True,
                   help="external split_by_name.pt providing the held-out test protein list")
    return p

def load_external_test_proteins(pt_path: Path):
    data_split = torch.load(pt_path, map_location="cpu")
    test_list = data_split["test"]  # list[tuple(str pocket_pdb_rel, str sdf_rel)]

    protein_ids = set()
    for pocket_rel, sdf_rel in test_list:
        base = os.path.basename(pocket_rel)
        parts = base.split("_")
        if len(parts) < 3:
            continue
        pid = "_".join(parts[:3])  # '2z3h_A_rec'
        protein_ids.add(pid)

    return protein_ids

def add_smiles_from_sdf(
    df: pd.DataFrame,
    root_dir: Path,
    ligand_col: str = "ligand",
    smiles_col: str = "smiles",
) -> pd.DataFrame:
    if ligand_col not in df.columns:
        raise ValueError()

    lig_values = df[ligand_col].dropna().unique()

    lig2smi: dict[str, str | None] = {}

    for lig in tqdm(lig_values, desc="Compute SMILES from SDF"):
        lig_str = str(lig)
        path = Path(lig_str)
        if not path.is_absolute():
            path = root_dir / lig_str

        if not path.exists():
            lig2smi[lig_str] = None
            continue

        try:
            suppl = Chem.SDMolSupplier(str(path), removeHs=False)
            mol = None
            for m in suppl:
                if m is not None:
                    mol = m
                    break

            if mol is None:
                lig2smi[lig_str] = None
                continue

            smi = Chem.MolToSmiles(mol, isomericSmiles=True)
            lig2smi[lig_str] = smi

        except Exception as e:
            lig2smi[lig_str] = None

    def _map_smi(x):
        if pd.isna(x):
            return None
        return lig2smi.get(str(x), None)

    df[smiles_col] = df[ligand_col].map(_map_smi)

    return df



def canonical_smiles_from_sdf(sdf_path: str | Path) -> str | None:
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mol = next((m for m in suppl if m is not None), None)
        if mol is None:
            return None
        mol_noH = Chem.RemoveHs(mol, implicitOnly=False)
        return Chem.MolToSmiles(mol_noH, canonical=True)
    except Exception:
        return None


def ensure_disjoint_splits(
    df: pd.DataFrame,
    split_col: str = "split",
    ligand_col: str = "ligand",
    priority: Tuple[str, str, str] = ("val", "test", "train"),
    save_debug_to: Path | None = None,
) -> pd.DataFrame:
    assert set(priority) == {"train", "val", "test"}

    req_cols = {split_col, ligand_col}
    missing = req_cols - set(df.columns)
    if missing:
        raise ValueError()

    work = df.copy()
    work = work.reset_index(drop=True)

    smiles_list: List[str | None] = []
    for r in tqdm(work.itertuples(index=False), total=len(work), desc="compute canonical smiles"):
        row = r._asdict() if hasattr(r, "_asdict") else dict(r._asdict())  # pandas.NamedTuple
        s = canonical_smiles_from_sdf(row[ligand_col])
        smiles_list.append(s)

    work["_can_smiles"] = smiles_list

    before = len(work)
    work = work[work["_can_smiles"].notna()].copy()
    dropped_unparsed = before - len(work)

    grouped = work.groupby("_can_smiles")[split_col].unique()

    rank = {sp: i for i, sp in enumerate(priority)}

    final_split_for_smiles: Dict[str, str] = {}
    for s, splits in grouped.items():
        chosen = sorted(splits, key=lambda x: rank[x])[0]
        final_split_for_smiles[s] = chosen

    def keep_row(row) -> bool:
        s = row["_can_smiles"]
        sp = row[split_col]
        return final_split_for_smiles.get(s, None) == sp

    mask_keep = work.apply(keep_row, axis=1)
    filtered = work[mask_keep].drop(columns=["_can_smiles"]).reset_index(drop=True)

    after = len(filtered)
    dropped_conflicts = len(work) - after
    info = {
        "original_rows": len(df),
        "parsed_smiles_rows": len(work) + dropped_unparsed,
        "dropped_unparsed": dropped_unparsed,
        "dropped_conflicts": dropped_conflicts,
        "final_rows": after,
    }

    if save_debug_to is not None:
        save_debug_to.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_debug_to / "split_original.csv", index=False)
        work.to_csv(save_debug_to / "split_parsed.csv", index=False)
        filtered.to_csv(save_debug_to / "split_disjoint.csv", index=False)
        with (save_debug_to / "split_stats.txt").open("w") as f:
            for k, v in info.items():
                f.write(f"{k}: {v}\n")

    return filtered


def load_and_ensure_disjoint_splits(datadir: Path) -> dict:
    datadir = Path(datadir)
    split_files = {
        'train': datadir / 'train_pairs.csv',
        'val':   datadir / 'val_pairs.csv',
        'test':  datadir / 'test_pairs.csv',
    }

    dfs = []
    for sp, path in split_files.items():
        if not path.exists():
            raise FileNotFoundError(f"{sp}_pairs file not found: {path}")
        if path.suffix.lower() in ('.tsv', '.tab'):
            df_sp = pd.read_csv(path, sep='\t')
        else:
            df_sp = pd.read_csv(path)
        df_sp['split'] = sp
        dfs.append(df_sp)

    df_all = pd.concat(dfs, ignore_index=True)

    needed_cols = ['protein_id', 'ligand', 'holo_pocket', 'apo_pocket', 'holo_chain', 'chain_id', 'split']
    miss = [c for c in needed_cols if c not in df_all.columns]
    if miss:
        raise ValueError(f"[load_and_ensure_disjoint_splits] Missing required columns: {miss}")

    out_root_debug = datadir / 'debug_splits_from_three_files'
    out_root_debug.mkdir(parents=True, exist_ok=True)

    df_disjoint = ensure_disjoint_splits(
        df_all,
        split_col="split",
        ligand_col="ligand",
        priority=("val", "train", "test"),
        save_debug_to=out_root_debug
    )

    df_train = df_disjoint[df_disjoint['split'] == 'train'].reset_index(drop=True)
    df_val   = df_disjoint[df_disjoint['split'] == 'val'].reset_index(drop=True)
    df_test  = df_disjoint[df_disjoint['split'] == 'test'].reset_index(drop=True)

    for sp, d in [('train', df_train), ('val', df_val), ('test', df_test)]:
        print(f"  {sp:<5} pairs={len(d):>7}, proteins={d['protein_id'].nunique():>6}, ligands={d['ligand'].nunique():>6}")

    return {
        'train': df_train,
        'val': df_val,
        'test': df_test,
    }

def main():
    args = build_parser().parse_args()
    DEST = args.dest
    OLD_SPLIT_PT = args.old_split_pt

    success_csv = DEST / "success_log.csv"
    df = pd.read_csv(success_csv)

    if "protein_id" not in df.columns:
        raise ValueError("success_log.csv 中缺少 protein_id 列，请确认前面脚本已按要求写入。")

    df = add_smiles_from_sdf(df, DEST, ligand_col="ligand", smiles_col="smiles")

    available_proteins = set(df["protein_id"].unique())

    clu_tsv = DEST / "mmseqs30_cluster.tsv"
    df_clu = pd.read_csv(clu_tsv, sep="\t", header=None, names=["cluster_rep", "protein_id"])
    df_clu["cluster_id"] = df_clu["cluster_rep"]
    protein2cluster = df_clu.set_index("protein_id")["cluster_id"].to_dict()

    # 映射 cluster_id
    df["cluster_id"] = df["protein_id"].map(protein2cluster)
    missing_cluster = df["cluster_id"].isna().sum()
    if missing_cluster > 0:
        print(f"[WARN] 有 {missing_cluster} 条样本找不到 cluster_id（protein_id 不在 all.fasta/mmseqs 里）")

    external_test_proteins_all = load_external_test_proteins(OLD_SPLIT_PT)

    test_proteins_orig = external_test_proteins_all & available_proteins  # T'
    print("T' size:", len(test_proteins_orig))

    test_list = list(test_proteins_orig)
    random.shuffle(test_list)

    MAX_TEST_PROTEINS = 100
    final_test_proteins = set()

    for pid in test_list:
        cid = protein2cluster.get(pid, None)
        assert cid is not None

        cluster_proteins = set(df.loc[df["cluster_id"] == cid, "protein_id"].unique())

        new_size = len(final_test_proteins | cluster_proteins)
        if new_size <= MAX_TEST_PROTEINS:
            final_test_proteins |= cluster_proteins
        else:
            continue


    df["split"] = "unassigned"
    df.loc[df["protein_id"].isin(final_test_proteins), "split"] = "test"

    n_test_pairs = (df["split"] == "test").sum()
    n_test_proteins = df.loc[df["split"] == "test", "protein_id"].nunique()
    print("test pairs:", n_test_pairs)
    print("test proteins(去重):", n_test_proteins)

    df_rest = df[(df["split"] != "test") & (~df["cluster_id"].isna())].copy()

    print("可用于 train/val 的 pairs 数:", len(df_rest))
    print("可用于 train/val 的 proteins 数:", df_rest["protein_id"].nunique())
    print("可用于 train/val 的 clusters 数:", df_rest["cluster_id"].nunique())

    clusters_rest = df_rest["cluster_id"].unique().tolist()
    random.shuffle(clusters_rest)

    cluster_to_pairs = (
        df_rest.groupby("cluster_id")["protein_id"]
        .size()
        .to_dict()
    )

    val_clusters = []
    val_pair_count = 0
    for cid in clusters_rest:
        if val_pair_count >= 10_000:
            break
        val_clusters.append(cid)
        val_pair_count += cluster_to_pairs.get(cid, 0)

    print("val_clusters 数量:", len(val_clusters))
    print("val_pair_count (pairs):", val_pair_count)

    train_clusters = [c for c in clusters_rest if c not in val_clusters]
    print("train_clusters 数量:", len(train_clusters))

    def assign_split_rest(row):
        cid = row["cluster_id"]
        if cid in val_clusters:
            return "val"
        elif cid in train_clusters:
            return "train"
        else:
            return row["split"]

    df_rest["split"] = df_rest.apply(assign_split_rest, axis=1)

    df.update(df_rest[["split"]])

    smiles_col = "smiles"

    if smiles_col not in df.columns:
        raise ValueError(
            f"success_log.csv 中缺少 {smiles_col} 列，无法用 SMILES 做 ligand 互斥；"
            "请确认 add_smiles_from_sdf 已经正确执行。"
        )

    priority = ["test", "val", "train"]

    conflict_smiles = []
    for smi, g in df.groupby(smiles_col):
        splits = set(g["split"])
        splits.discard("unassigned")
        splits.discard("discard")

        if len(splits) <= 1:
            continue

        conflict_smiles.append(smi)

        chosen = None
        for sp in priority:
            if sp in splits:
                chosen = sp
                break
        assert chosen is not None

        mask_other = (
                (df[smiles_col] == smi)
                & (df["split"].isin(splits))
                & (df["split"] != chosen)
        )
        df.loc[mask_other, "split"] = "discard"

    if conflict_smiles:
        df_discard = df[df["split"] == "discard"].copy()
        discard_path = DEST / "discarded_pairs_due_to_smiles_conflict.csv"
        df_discard.to_csv(discard_path, index=False)
        print(
            f"[Info] 为实现基于 SMILES 的 ligand 互斥，丢弃了 {len(df_discard)} 条样本，"
            f"涉及 {df_discard[smiles_col].nunique()} 个 SMILES，详情见 {discard_path}"
        )
    else:
        print("[Info] 未检测到跨 split 重复出现的 SMILES。")

    # 6) 导出结果：只保留 train / val / test 三类
    df_final = df[df["split"].isin(["train", "val", "test"])].copy()

    out_all = DEST / "success_with_cluster_and_split_from_external_test.csv"
    df_final.to_csv(out_all, index=False)

    df_train = df_final[df_final["split"] == "train"].copy()
    df_val = df_final[df_final["split"] == "val"].copy()
    df_test = df_final[df_final["split"] == "test"].copy()

    df_train.to_csv(DEST / "train_pairs.csv", index=False)
    df_val.to_csv(DEST / "val_pairs.csv", index=False)
    df_test.to_csv(DEST / "test_pairs.csv", index=False)

    print("最终统计：")
    print("  train pairs:", len(df_train))
    print("  val pairs  :", len(df_val))
    print("  test pairs :", len(df_test))


if __name__ == "__main__":
    main()

