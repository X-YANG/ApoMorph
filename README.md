<div align="center">

# ApoMorph

**ApoMorph: Programmable receptor plasticity enables drug design against cryptic and dynamic binding pockets**

</div>

ApoMorph is a two-stage diffusion model for structure-based drug design. Stage 1 learns a diffusion that reconstructs holo structures from latent ligand states conditioned on the apo pocket; Stage 2 learns a diffusion prior over the latent space. At inference time the model generates ligand molecules *and* the induced protein holo conformation from only an apo structure (or a residue list / reference ligand).

---

## Table of Contents

- [Installation](#installation)
- [Model Weights](#model-weights)
- [Data Preparation](#1-data-preparation)
- [Training](#2-training)
- [Inference](#3-inference)
  - [3.1 PDB Recovery](#31-pdb-recovery)
  - [3.2 SBDD Benchmark (32 Targets)](#32-sbdd-benchmark-32-targets)
  - [3.3 Prospective Experiments (YTHDC1 & GPR22)](#33-prospective-experiments-ythdc1--gpr22)
- [License & Citation](#license--citation)
- [Acknowledgments](#acknowledgments)
- [Authors](#authors)

---

## Installation

ApoMorph is a PyTorch / PyTorch Lightning project. The environment is created with **mamba**
(installed into the base env), then PyTorch, PyG extensions, and a set of cheminformatics /
structural-biology tools are layered on top. The reference setup targets **Python 3.11** and
**CUDA 12.8** wheels.

> Requires a CUDA 12.8-capable NVIDIA driver if you plan to train/sample on GPU.

### Conda environment

```bash  
conda install -n base -c conda-forge --override-channels mamba -y  

mamba create -n ApoMorph -y --override-channels -c conda-forge \
  python=3.11.14 numpy=1.26.4 scipy=1.16.2 scikit-learn=1.7.2 h5py=3.15.1 \
  networkx=3.5 mdanalysis=2.10.0 mdtraj=1.11.0 pandas=2.3.3 wandb=0.22.2 \
  hdbscan=0.8.39 zarr=3.1.5 imageio=2.37.0 rdkit=2025.9.6 tensorboard=2.20.0 \
  ambertools=24.8 pdbfixer=1.11 openmm=8.3.1 openbabel  

conda activate ApoMorph 
conda clean --all --yes  

pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128  
pip install torch-cluster==1.6.3 torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.7.1+cu128.html  
pip install torch_geometric==2.7.0  
pip install lightning==2.5.5  
pip install fair-esm==2.0.0  

# Docking (used by the optional Vina-score filtering in Step 6.3 / evaluation)  
wget https://github.com/gnina/gnina/releases/download/v1.1/gnina -O $CONDA_PREFIX/bin/gnina  
chmod +x $CONDA_PREFIX/bin/gnina  

# Structure prep helper  
mamba install reduce -c bioconda -c conda-forge  

# Evaluation & interaction metrics  
pip install fcd  
pip install useful_rdkit_utils  
mamba install prody -c conda-forge  
pip install prolif  
pip install posebusters==0.6.5  

# Sequence clustering (data prep Step 6.1)  
mamba install -c conda-forge -c bioconda mmseqs2  
```
## Model Weights

Pretrained weights are hosted on the [Releases](https://github.com/X-YANG/ApoMorph/releases/tag/v1.0) page:

- `ApoMorph_latent_bank.pt` — latent bank → place under `weights/`
- `crossdocked/ApoMorph.ckpt` — CrossDocked checkpoint → place under `weights/crossdocked/`

Download them and put them at the paths shown above before running training or inference. For example:

```text  
weights/  
├── ApoMorph_latent_bank.pt  
└── crossdocked/  
    └── ApoMorph.ckpt  
```

## 1. Data Preparation
We provide the already preprocessed dataset at [Zenodo](https://zenodo.org/records/24574563) page. Download and extract it to use directly for training.

Alternatively, you can reproduce the processing from the original CrossDocked2020 v1.3 dataset following the steps below.

### Pipeline overview
```text
1_clean_crossdocked.py                           filter RMSD <= 1 A
2_generate_ligand_pyrosetta_params.py            ligand -> PyRosetta params (.params)
3_minimize_holo_with_params_restore_pdbinfo.py   minimize holo complexes (PyRosetta)
3_fix_holo_chains.py                             restore chain / resSeq / iCode of holo PDBs
4_generate_apo_from_holo.py                      minimize proteins -> apo conformations
5_extract_pocket_for_apo_and_holo.py             extract apo/holo 10 A pockets + copy ligands
6_make_splits.py                                 MMseqs2 clustering -> train/val/test (+ SMILES exclusivity)
7_build_dataset_from_splits.py                   build final Zarr / NumPy dataset
```

### Raw data
Download CrossDocked2020 v1.3 and lay it out as:

```text
data/CrossDocked2020_v1.3/
├── <protein>.pdb
├── <ligand>.sdf.gz
└── types/it2_tt_v1.3_completeset_train0.types
```
Also needed: an external split_by_name.pt (used by Step 6 only to obtain the held-out test protein list). 
Place it at data/split_by_name.pt.

Execution order
```text
Step 1  clean                       -> runs/1_holo_rmsd1.0/                 (+ index.csv)
Step 2  ligand params               -> runs/2_ligand_params/
Step 3a minimize holo  (PyRosetta)  -> runs/3_holo_minimized/
Step 3b fix holo chains             -> runs/3_holo_minimized_chainfixed/
Step 4  generate apo from holo      -> runs/4_apo_minimized/
Step 5  extract pockets             -> runs/5_apo_holo_pocket10/            (+ success_log.csv)
Step 6  make splits                 -> runs/5_apo_holo_pocket10/{train,val,test}_pairs.csv
Step 7  build dataset               -> runs/6_processed_dataset/            (train/val/test.zarr + *_np/)
```

All commands below are run from the repository root. runs/ is the output root and may be renamed freely.

### Step 1 · Filter structures with RMSD ≤ 1 Å

```bash
python utils/data_preparation/1_clean_crossdocked.py \
  --source   data/CrossDocked2020_v1.3 \
  --dest     runs/1_holo_rmsd1.0 \
  --types    data/CrossDocked2020_v1.3/types/it2_tt_v1.3_completeset_train0.types \
  --rmsd_thr 1.0
```
- --types is required (path to it2_tt_v1.3_completeset_train0.types).
- Keeps records with rmsd <= --rmsd_thr (default 1.0), copies each protein PDB, extracts the indexed ligand from the gzipped SDF.
- Output: runs/1_holo_rmsd1.0/ with copied *.pdb, extracted *.sdf, and index.csv (columns: protein_fn, ligand_fn, rmsd, protein_id).
- Records whose source files are missing are skipped.

### Step 2 · Generate ligand PyRosetta params
Per ligand: RDKit sanitize → OpenBabel MOL2 → antechamber + parmchk2 → molfile_to_params_*.py.
Only molecules containing C/N/O/F/P/S/Cl are kept; others are skipped.

```bash
export CROSSDOCKED_TMP="$(pwd)/tmp/2_tmp"           # optional intermediate dir

python utils/data_preparation/2_generate_ligand_pyrosetta_params.py \
  --src_dir        runs/1_holo_rmsd1.0 \
  --out_dir        runs/2_ligand_params \
  --rosetta_script path/to/molfile_to_params.py \
  --num_workers    32
```
- --rosetta_script: Rosetta's molfile_to_params script (given on CLI, not hard-coded).
- --src_dir is scanned recursively for **/*.sdf.
- AmberTools binaries come from PATH or ANTECHAMBER_BIN / PARMCHK2_BIN.
- Output per ligand under runs/2_ligand_params/<family>/:
- LIG_<family>_ligand_<ligand_stem>.params, LIG_..._0001.pdb, .mol2, .frcmod,
plus element-consistency / coordinate-RMSD checks in the log.
- Failures listed in runs/2_ligand_params/failed_ligands.txt.

### Step 3a · Parallel local minimization of holo (per-task hard timeout)
```bash
ulimit -n 614400        # recommended: raise file-descriptor limit

nohup python utils/data_preparation/3_minimize_holo_with_params_restore_pdbinfo.py \
  --prot_dir    runs/1_holo_rmsd1.0 \
  --lig_dir     runs/2_ligand_params \
  --out_dir     runs/3_holo_minimized \
  --cutoff      15.0 \
  --timeout_sec 21600 \
  > nohup_3a_minimize.out 2>&1 &
```

Behavior (PyRosetta ref2015):
- Each job runs in its own spawn subprocess (PyRosetta initialized once per job); the parent supervises via a thread pool and hard-kills jobs exceeding --timeout_sec (default 6 h).
- Multi-MODEL protein PDBs: only the first model is read.
- Pocket = protein residues with any atom within --cutoff Å of any ligand atom.
- Anchors = 5 CA atoms farthest from the ligand center; anchor bb/chi frozen.
- Coordinate constraints: non-pocket CA sd=0.5, anchor CA sd=0.05, ligand all-atom sd=0.1; weight 2.0.
- Up to 4 perturbation+minimization attempts (bb_sigma [1.0,0.5,0.5,0], chi_sigma [10,10,5,0]); early-accept when pocket RMSD < 2.0 Å, else keep the best.
- Ligand rigid by default; --relax_ligand frees ligand torsions/jumps.

Output:
- runs/3_holo_minimized/<family>/<protein_stem>_Lig_<ligand_stem>_holo_min.pdb
- runs/3_holo_minimized/holo_rmsd_summary.csv
- runs/3_holo_minimized/failed_minimization.txt
- Completed outputs (tail contains #END_POSE_ENERGIES_TABLE) are auto-[SKIP]ped → reruns resume.


### Step 3b · Restore holo chain / resSeq / iCode
```bash
nohup python utils/data_preparation/3_fix_holo_chains.py \
  --prot_dir    runs/1_holo_rmsd1.0 \
  --lig_dir     runs/2_ligand_params \
  --holo_dir    runs/3_holo_minimized \
  --out_dir     runs/3_holo_minimized_chainfixed \
  --num_workers 8 \
  > nohup_3b_fix_chains.out 2>&1 &
```
- Aligns each minimized holo PDB's protein residues back to the original protein PDB (Needleman–Wunsch on residue-name sequences); ions/cofactors matched by stable resname order; ligand assigned an unused chain (default L).
- File-level patch touches only columns 22–27 (chain/resSeq/iCode); coordinates untouched; verify_patched asserts the result matches the mapping.
- Output: runs/3_holo_minimized_chainfixed/<family>/<...>_holo_min.pdb; failures: chain_fix_failed.txt.
- index.csv auto-located in --prot_dir (or its parent); override with --index_csv.
- Options: --prefer_lig_chain L (default), --preserve_lig_chain, --inplace.

### Step 4 · Generate apo from holo (apo minimization)
Uses the ligand only to define the pocket; minimizes each unique protein once to obtain an apo conformation. Pre-screens PDBs (Biopython parse, ≥20 standard residues, ≥75% complete N-CA-C-O backbone) and SDFs (RDKit readable, finite coords); invalid entries are skipped.

```bash
nohup python utils/data_preparation/4_generate_apo_from_holo.py \
  --dest         runs/1_holo_rmsd1.0 \
  --outdir       runs/4_apo_minimized \
  --dist_cutoff  15.0 \
  --random_seed  42 \
  --timeout_sec  21600 \
  > nohup_4_apo.out 2>&1 &
```
- Reads runs/1_holo_rmsd1.0/index.csv, deduplicates protein_fn (one apo per protein).
- Reproducible per-pose seed: base_seed XOR blake2b(pose_name).
- Output: runs/4_apo_minimized/<family>/<protein_stem>_apo_min.pdb
- Summary: runs/4_apo_minimized/apo_rmsd_summary.csv; failures: failed_minimized.txt.

### Step 5 · Extract apo/holo pockets + copy ligands + FASTA
Groups by apo, computes 10 Å / 15 Å pockets, builds a unified pocket residue set per apo (union of per-holo 10 Å consistent residues ∩ apo standard-AA residues), keeps only holos consistent on that unified set, and exports apo_pocket10.pdb, holo_pocket10.pdb, ligand.sdf, and per-protein FASTA (seqs_fasta/).

```bash
ulimit -n 614400

nohup python utils/data_preparation/5_extract_pocket_for_apo_and_holo.py \
  --holo_source   runs/3_holo_minimized_chainfixed \
  --apo_source    runs/4_apo_minimized \
  --ligand_source runs/1_holo_rmsd1.0 \
  --dest          runs/5_apo_holo_pocket10 \
  > nohup_5_pocket.out 2>&1 &
```
- If --holo_source/index.csv is missing, it is auto-generated by scanning *_holo_min.pdb (reconstructs apo = <family>/<protein_id>_apo_min.pdb, ligand = <family>/<lig_core>.sdf), so steps 3b and 4 must already be done with matching names.
- Output runs/5_apo_holo_pocket10/:
success_log.csv (columns incl. protein_id, ligand, holo_pocket10, apo_pocket10, chain_id plus pocket RMSD stats)
error_log.csv, per-pair *_pocket10.pdb, seqs_fasta/<protein_id>.fasta
- Options: --require_same_resname True/False (default True), --fallback_heavy_atom_match True/False (default True), --save_filter_report True/False (default True).

### Step 6 · Make train / val / test splits
#### 6.1 Pre-cluster apo pocket sequences with MMseqs2 (30% identity, 80% coverage)

```bash
DEST=runs/5_apo_holo_pocket10
cd "$DEST/seqs_fasta"
cat *.fasta > all.fasta
mkdir -p "$DEST/mmseqs_tmp"
mmseqs easy-cluster all.fasta "$DEST/mmseqs30" "$DEST/mmseqs_tmp" \
  --min-seq-id 0.3 -c 0.8 --cov-mode 1
cd -   # back to repo root
```

#### 6.2 Run the split script
```bash
python utils/data_preparation/6_make_splits.py \
  --dest         runs/5_apo_holo_pocket10 \
  --old_split_pt data/split_by_name.pt
```
- --dest: step-5 output dir (must contain success_log.csv, seqs_fasta/, and mmseqs30_cluster.tsv).
- --old_split_pt: external split_by_name.pt providing the held-out test protein list.

What it does:
- Reads success_log.csv, computes canonical SMILES (RDKit) from each ligand SDF.
- Maps each protein_id to its MMseqs cluster via mmseqs30_cluster.tsv.
- Builds test from the external test-protein list (--old_split_pt), expanded to whole clusters, capped at MAX_TEST_PROTEINS = 100.
- Splits remaining clusters into val (until ≥ 10,000 pairs) then train.
- Enforces SMILES mutual exclusivity across splits (priority test > val > train); dropped rows → discarded_pairs_due_to_smiles_conflict.csv.
- Fixed constants in the file: random_seed = 2025, MAX_TEST_PROTEINS = 100, val 10_000 threshold.

- Output (inside ```--dest```, i.e. runs/5_apo_holo_pocket10/): train_pairs.csv, val_pairs.csv, test_pairs.csv, success_with_cluster_and_split_from_external_test.csv.

#### 6.3 Produce the *_pairs.filtered_-5vina.csv that Step 7 expects
7_build_dataset_from_splits.py reads train/val/test_pairs.filtered_-5vina.csv. Create them from the *_pairs.csv above using your docking-score criterion (e.g. Vina ≤ −5):

```bash
for sp in train val test; do
  python - "$sp" <<'PY'
import sys, pandas as pd
sp = sys.argv[1]
d = pd.read_csv(f"runs/5_apo_holo_pocket10/{sp}_pairs.csv")
# d = d[d["vina"] <= -5]          # <-- adapt to your score column / criterion
d.to_csv(f"runs/5_apo_holo_pocket10/{sp}_pairs.filtered_-5vina.csv", index=False)
PY
done
```

If you do not perform vina filtering, simply copy each *_pairs.csv to *_pairs.filtered_-5vina.csv (or rename the expected filenames inside Step 7).

### Step 7 · Build the final dataset (Zarr + NumPy)

```bash
nohup python utils/data_preparation/7_build_dataset_from_splits.py \
  --datadir          runs/5_apo_holo_pocket10 \
  --outdir           runs/6_processed_dataset \
  --esm_model        esm2_t33_650M_UR50D \
  --esm_chunk_atoms  512 \
  --random_seed      42 \
  > nohup_7_build.out 2>&1 &
```

Reads train/val/test_pairs.filtered_-5vina.csv (required columns: protein_id, ligand, holo_pocket10, apo_pocket10, smiles). It:
- verifies SMILES are non-empty and mutually exclusive across splits (fail-fast);
- builds per-sample features (ligand graph + half-edges, holo/apo pocket atoms, χ angles and relative χ (holo−apo), backbone frames + apo→holo relative transform (so3_log_map → w_rel), ESM atom embeddings, atom14 and side-chain heavy-atom targets);
- de-duplicates by ligand_id within each split;
- writes Zarr and NumPy versions; computes dataset statistics; saves training SMILES.

Output runs/6_processed_dataset/:
- train.zarr, val.zarr, test.zarr
- {train,val,test}_np/ (one compressed .npz per sample + index.csv)
- statistics/ (pocket/ligand size joint histograms, bond lengths/angles, edge-type counts, valency, node-type counts)
- train_smiles.npy
- duplicates_{split}.csv, failed_samples_{split}.csv, failed_samples_all.csv

Built-in fail-fast checks:
- missing SMILES → missing_smiles_rows.csv; empty SMILES → empty_smiles_rows.csv;
- SMILES across more than one split → smiles_conflict_across_splits.csv;
- holo/apo residue_keys and atom types must be strictly aligned (asserts).


## 2. Training
Training is split into two stages — first Stage 1, then Stage 2. Make sure to set the path in the ```general.datadir``` parameter inside the YAML config files.

```bash
python train.py --config ./configs/crossdocked_stage1.yml
python train.py --config ./configs/crossdocked_stage2.yml
```

train.py --config <yml> and optionally --resume <ckpt> (resume from a Lightning checkpoint). Stage 2 requires ```general.stage1_ckpt``` in the YAML — it loads Stage 1 weights from it and uses it to cache the latent statistics.

## 3. Inference
### 3.1 PDB Recovery
For the triple-filtered real PDB Bank dataset (manually collected + provided by the Apo2Mol authors), we can generate holo conformations from apo + ligand. Download the dataset on the [Releases](https://github.com/X-YANG/ApoMorph/releases/tag/v1.0) page.
You can use for example:
```bash
python PDB_Recovery.py \
  --ckpt ../weights/crossdocked/ApoMorph.ckpt \
  --apo_pdb  ../examples/6O8V-4GWL/4GWL-apo.pdb \
  --ligand_sdf ../examples/6O8V-4GWL/ligand.sdf \
  --outdir   ../results/PDB_Recovery/6O8V-4GWL \
  --datadir  ../ \
  --device cuda:0
```

### 3.2 SBDD Benchmark (32 Targets)
The dry benchmark comprises 32 targets under ./examples/SBDD/targets. Each subfolder contains the experimental apo, experimental holo, the holo ligand, and the apo/holo 10 Å pocket PDBs (defined with the ligand as reference). All structures are pre-aligned.

Sample 1000 molecules per target:

```bash
python sample.py \
  --ckpt ./weights/crossdocked/ApoMorph.ckpt \
  --pdbfile ./examples/SBDD/targets/8jh6__1__1.B__1.D/receptor_apo_prot.pdb \
  --ref_ligand ./examples/SBDD/targets/8jh6__1__1.B__1.D/1.D.sdf \
  --outdir ./results/SBDD/generated_ApoMorph/8jh6__1__1.B__1.D \
  --n_samples 1000 \
  --batch_size 25 \
  --latent_init_mode retrieval \
  --device cuda:0 \
  --datadir ./
```

### 3.3 Prospective Experiments (YTHDC1 & GPR22)
```bash
python sample.py \
  --ckpt ./weights/crossdocked/ApoMorph.ckpt \
  --pdbfile ./examples/YTHDC1/YTHDC1_6ZCN.pdb \
  --resi_list A:356 A:357 A:358 A:359 A:360 A:361 A:362 A:363 A:364 A:365 A:366 A:367 A:368 A:369 A:370 A:371 A:372 A:375 A:376 A:377 A:378 A:379 A:380 A:381 A:382 A:383 A:384 A:385 A:386 A:387 A:388 A:389 A:390 A:391 A:393 A:397 A:398 A:399 A:400 A:401 A:402 A:403 A:404 A:415 A:419 A:424 A:425 A:426 A:427 A:428 A:429 A:430 A:431 A:432 A:433 A:434 A:435 A:436 A:437 A:438 A:439 A:440 A:441 A:442 A:443 A:445 A:474 A:475 A:476 A:477 A:478 A:479 A:480 \
  --outdir ./results/YTHDC1/generated_ApoMorph_10000molecules \
  --n_samples 10000 \
  --batch_size 25 \
  --latent_init_mode retrieval \
  --device cuda:0 \
  --datadir ./
```
```bash
python sample.py \
  --ckpt ./weights/crossdocked/ApoMorph.ckpt \
  --pdbfile ./examples/GPR22/ClassA_gpr22_human_Active_AFMS_2024-05-15_GPCRdb.pdb \
  --resi_list A:36 A:44 A:48 A:51 A:91 A:94 A:95 A:96 A:97 A:98 A:99 A:100 A:101 A:102 A:103 A:104 A:105 A:107 A:111 A:112 A:113 A:114 A:115 A:116 A:117 A:118 A:119 A:120 A:121 A:122 A:123 A:124 A:125 A:126 A:127 A:128 A:129 A:130 A:170 A:171 A:172 A:173 A:174 A:175 A:176 A:177 A:178 A:179 A:195 A:196 A:197 A:198 A:199 A:204 A:205 A:207 A:208 A:209 A:210 A:211 A:212 A:213 A:215 A:216 A:217 A:220 A:321 A:322 A:323 A:324 A:325 A:326 A:327 A:328 A:329 A:330 A:331 A:332 A:333 A:334 A:336 A:337 A:346 A:347 A:348 A:349 A:350 A:351 A:352 A:353 A:354 A:355 A:356 A:357 A:358 A:359 \
  --outdir ./results/GPR22/generated_ApoMorph_10000molecules \
  --n_samples 10000 \
  --batch_size 25 \
  --latent_init_mode retrieval \
  --device cuda:0 \
  --datadir ./
```

We additionally provide pocket PDBs under ./examples/YTHDC1 and ./examples/GPR22 as direct inputs for pocket-PDB-based baseline models (e.g. TargetDiff).


## License & Citation
Copyright (C) 2026 The Authors.
Released under the Creative Commons Attribution 4.0 International License (CC BY 4.0).
Derived from CrossDocked2020 v1.3 (CC0 1.0).


## Acknowledgments
This work builds on and is evaluated against several outstanding open-source methods for structure-based drug design. We thank the authors of the following works for their valuable contributions, datasets, and benchmarks:

- Apo2Mol: generating ligand poses from apo protein structures.
- TargetDiff: 3D diffusion for binding-site-conditioned molecular generation.
- DiffSBDD: equivariant diffusion for structure-based de novo drug design.
- DrugFlow: flow-based SBDD.
- FlexFlow: flexible protein–ligand co-generation.

## Authors
Xin Yang, Yifei Wang, Shengyong Yang

