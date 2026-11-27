import torch.distributed as dist
import functools
from datetime import datetime
from argparse import Namespace
import copy
import warnings
from pytorch_lightning.loggers import WandbLogger
import pytorch_lightning as pl
import csv
import torch
import torch.nn.functional as F
import math
import os
import wandb
import json
import time
import uuid
import tempfile
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from rdkit import Chem
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB import PDBParser, Polypeptide, PDBIO
from Bio.SeqUtils import seq1
from Bio.PDB.Atom import Atom
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain

from torch_scatter import scatter_add, scatter_mean
import random

from utils.protein_utils import (
    residue_list, residue_vocab,
    res_atom_name_vocab, chi_angles_atoms,
modulo_with_wrapped_range,
residue_key,
residue_heavy_positions,
select_pocket_residue_keys_naive_all,
bio_residue_key,
stable_residue_order,
)
from utils.ligand_utils import (
    read_ligand_coords_heavy_only,
)
from utils.so3 import so3_exp_map, so3_log_map


def is_dist():
    return dist.is_available() and dist.is_initialized()


def get_global_rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        val = os.environ.get(key, None)
        if val is not None:
            return int(val)
    return 0


def is_global_zero():
    return get_global_rank() == 0


def make_run_name(dataset: str) -> str:
    return f"{datetime.now().strftime('%Y-%m-%d')}/{datetime.now().strftime('%H-%M-%S')}-{dataset}"

def make_resume_run_name(dataset: str, source_run_dir: Path) -> str:
    source_leaf = source_run_dir.name
    return (
        f"{datetime.now().strftime('%Y-%m-%d')}/"
        f"{datetime.now().strftime('%H-%M-%S')}-{dataset}-resume-from-{source_leaf}"
    )


def _dist_is_global_zero() -> bool:
    if not dist.is_available():
        return True
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0

def is_global_zero_preinit():
    for key in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        val = os.environ.get(key, None)
        if val is not None:
            return int(val) == 0
    return True

def _get_shared_job_key():
    for key in ("PL_JOB_ID", "SLURM_JOB_ID", "MASTER_PORT"):
        val = os.environ.get(key, None)
        if val is not None and str(val).strip() != "":
            return str(val)
    job_id = uuid.uuid4().hex
    os.environ["PL_JOB_ID"] = job_id
    return job_id

def resolve_output_dir(
    dataset: str,
    ckpt_path: Path | None = None,
    root: Path | None = None,
    timeout_s: int = 120,
    reuse_output_dir_on_resume: bool = False,
) -> Path:

    root = Path(os.getcwd()) / "outputs" if root is None else Path(root)
    root.mkdir(parents=True, exist_ok=True)

    existing = os.environ.get("PL_OUTPUT_DIR", None)
    if existing is not None and str(existing).strip() != "":
        return Path(existing)

    meta_dir = root / ".launch_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    job_key = _get_shared_job_key()

    if ckpt_path is not None:
        ckpt_path = Path(ckpt_path).expanduser().resolve()
        old_out_dir = ckpt_path.parents[2]

        if reuse_output_dir_on_resume:
            old_out_dir.mkdir(parents=True, exist_ok=True)
            os.environ["PL_OUTPUT_DIR"] = str(old_out_dir)
            os.environ["PL_RUN_NAME"] = old_out_dir.relative_to(root).as_posix()
            return old_out_dir

        sync_file = meta_dir / f"{job_key}_{dataset}_resume.json"

        if is_global_zero_preinit():
            run_name = make_resume_run_name(dataset, old_out_dir)
            out_dir = root / run_name
            out_dir.mkdir(parents=True, exist_ok=True)

            payload = {
                "run_name": run_name,
                "output_dir": str(out_dir),
                "source_ckpt": str(ckpt_path),
                "source_output_dir": str(old_out_dir),
            }
            tmp_file = sync_file.with_suffix(".tmp")
            tmp_file.write_text(json.dumps(payload))
            tmp_file.replace(sync_file)

            os.environ["PL_RUN_NAME"] = run_name
            os.environ["PL_OUTPUT_DIR"] = str(out_dir)
            return out_dir

        start = time.time()
        while not sync_file.exists():
            if time.time() - start > timeout_s:
                raise RuntimeError(f"Timed out waiting for output_dir sync file: {sync_file}")
            time.sleep(0.2)

        payload = json.loads(sync_file.read_text())
        out_dir = Path(payload["output_dir"])
        os.environ["PL_RUN_NAME"] = payload["run_name"]
        os.environ["PL_OUTPUT_DIR"] = str(out_dir)
        return out_dir

    sync_file = meta_dir / f"{job_key}_{dataset}_new.json"

    if is_global_zero_preinit():
        run_name = make_run_name(dataset)
        out_dir = root / run_name
        out_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "run_name": run_name,
            "output_dir": str(out_dir),
        }
        tmp_file = sync_file.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(payload))
        tmp_file.replace(sync_file)

        os.environ["PL_RUN_NAME"] = run_name
        os.environ["PL_OUTPUT_DIR"] = str(out_dir)
        return out_dir

    start = time.time()
    while not sync_file.exists():
        if time.time() - start > timeout_s:
            raise RuntimeError(f"Timed out waiting for output_dir sync file: {sync_file}")
        time.sleep(0.2)

    payload = json.loads(sync_file.read_text())
    out_dir = Path(payload["output_dir"])
    os.environ["PL_RUN_NAME"] = payload["run_name"]
    os.environ["PL_OUTPUT_DIR"] = str(out_dir)
    return out_dir


def build_wandb_logger(args, save_dir: Path):
    use_wandb = (
        getattr(args, "wandb", None) is not None
        and getattr(args.wandb, "mode", "disabled") != "disabled"
    )
    if not use_wandb:
        return False

    if not is_global_zero_preinit():
        return False

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    run_id_file = save_dir / "wandb_run_id.txt"

    is_resume = getattr(args, "resume", None) is not None
    reuse_run_id_on_resume = bool(getattr(args.wandb, "reuse_run_id_on_resume", False))

    run_id = getattr(args.wandb, "run_id", None)

    should_read_run_id_file = (not is_resume) or reuse_run_id_on_resume

    if (run_id is None or str(run_id).strip() == "") and should_read_run_id_file:
        if run_id_file.exists():
            run_id = run_id_file.read_text().strip()

    if run_id is None or str(run_id).strip() == "":
        run_id = wandb.util.generate_id()

    args.wandb.run_id = str(run_id)

    resume_mode = getattr(args.wandb, "resume", None)
    if resume_mode is None:
        if is_resume and reuse_run_id_on_resume:
            resume_mode = "allow"
        else:
            resume_mode = None

    run_name = getattr(args.wandb, "name", None)
    if run_name is None or str(run_name).strip() == "":
        run_name = save_dir.name

    project_name = f"{args.wandb.project_name}_{args.general.dataset}"

    logger = WandbLogger(
        name=run_name,
        project=project_name,
        save_dir=str(save_dir),
        log_model=False,
        mode=args.wandb.mode,
        id=str(run_id),
        resume=resume_mode,
    )

    logger.log_hyperparams(namespace_to_dict(args))

    try:
        run_id_file.write_text(str(run_id))
    except Exception:
        pass

    return logger


def dict_to_namespace(d):
    """Recursively convert dict to Namespace; leave others unchanged."""
    if isinstance(d, dict):
        return Namespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    return d

def deep_merge(base, incoming, allow_overwrite=None, key_path=(), changes=None):
    if changes is None:
        changes = []
    for k, v in incoming.items():
        kp = key_path + (k,)
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v, allow_overwrite, kp, changes)
        else:
            if k not in base:
                base[k] = v
            else:
                if allow_overwrite is None:
                    pass
                elif allow_overwrite(kp):
                    old = base[k]
                    base[k] = v
                    changes.append(('.'.join(kp), old, v))
                else:
                    pass
    return base


def make_allow_overwrite_fn():
    """
    Define overwrite policy:
    - deny_prefixes: never override (training strategy / runtime config)
    - allow_prefixes: allowed to override (model structure / training definition tied to weights)
    """
    deny_prefixes = [
        ("wandb", ),
        ("general", ),
    ]

    allow_prefixes = [
        ("model",),
    ]

    def starts_with(path, prefix):
        return len(path) >= len(prefix) and path[:len(prefix)] == prefix

    def allow_overwrite(key_path):
        for d in deny_prefixes:
            if starts_with(key_path, d):
                return False
        for a in allow_prefixes:
            if starts_with(key_path, a):
                return True
        return False

    return allow_overwrite


def namespace_to_dict(x):
    if isinstance(x, Namespace):
        return {k: namespace_to_dict(v) for k, v in vars(x).items()}
    if isinstance(x, dict):
        return {k: namespace_to_dict(v) for k, v in x.items()}
    if isinstance(x, list):
        return [namespace_to_dict(v) for v in x]
    return x


def _deep_merge_only_missing(dst: dict, src: dict):
    for k, v in src.items():
        if k not in dst:
            dst[k] = copy.deepcopy(v)
        else:
            if isinstance(dst[k], dict) and isinstance(v, dict):
                _deep_merge_only_missing(dst[k], v)

def merge_configs_safe(config: dict, resume_params: dict):

    cfg = copy.deepcopy(namespace_to_dict(config))
    res = namespace_to_dict(resume_params)

    _deep_merge_only_missing(cfg, res)

    overwrite_keys = ["model", "model_stage1", "model_stage2"]
    for k in overwrite_keys:
        if k in res:
            cfg[k] = copy.deepcopy(res[k])

    print("Resume merge policy:")
    for k in overwrite_keys:
        if k in res:
            print(f"  - overwrite from ckpt: {k}")
    print("  - keep YAML priority for: general / wandb / others")

    return cfg


def merge_args_and_yaml(params: Namespace, config_dict: dict, overwrite_cli=False) -> Namespace:
    arg_dict = vars(params)
    for key, value in config_dict.items():
        if key in arg_dict and overwrite_cli:
            warnings.warn(f"Command line argument '{key}' (value: {arg_dict[key]}) "
                          f"will be overwritten by YAML value {value}.")
        if isinstance(value, dict):
            val_ns = dict_to_namespace(value)
            if key not in arg_dict or overwrite_cli:
                arg_dict[key] = val_ns
        else:
            if key not in arg_dict or overwrite_cli:
                arg_dict[key] = value
    return params


def sanitize_resume_from_ckpt(raw_resume):
    if isinstance(raw_resume, dict) and "args" in raw_resume:
        raw_resume = raw_resume["args"]

    raw_resume = namespace_to_dict(raw_resume)

    out = {}
    for k in ["model", "model_stage1", "model_stage2"]:
        if k in raw_resume:
            out[k] = copy.deepcopy(raw_resume[k])
    return out



class EpochMetricsFileWriter(pl.Callback):
    def __init__(self, out_dir: Path, filename: str = "epoch_metrics.csv", keys=None):
        super().__init__()
        self.out_path = Path(out_dir) / filename
        self.keys = keys or ["train_epoch/epoch_loss", "val/epoch_loss", "lr"]
        self.header_written = False

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if is_global_zero():
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.out_path.exists():
                with self.out_path.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["epoch"] + self.keys)
                self.header_written = True
            else:
                self.header_written = True

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not is_global_zero():
            return

        meters = trainer.callback_metrics  # Dict[str, Tensor/Number]
        row = [int(trainer.current_epoch)]
        for k in self.keys:
            v = meters.get(k, None)
            if v is None:
                row.append("")
            else:
                try:
                    row.append(float(v))
                except Exception:
                    try:
                        row.append(float(v.item()))
                    except Exception:
                        row.append(str(v))

        with self.out_path.open("a", newline="") as f:
            w = csv.writer(f)
            w.writerow(row)


def get_residue_with_resi(pdb_chain, resi):
    res = [x for x in pdb_chain.get_residues() if x.id[1] == resi]
    assert len(res) == 1
    return res[0]


def safe_universe(pdb_path: Path) -> mda.Universe:
    if not pdb_path.exists():
        raise FileNotFoundError(f"PDB not found: {pdb_path}")
    return mda.Universe(str(pdb_path), format="PDB")


def get_pocket_from_ligand(pdb_model, ligand, dist_cutoff=10.0):

    if ligand is None:
        raise ValueError("ligand is None. Please provide either <chain>:<resi> or a ligand .sdf path.")

    ligand = str(ligand)

    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=True) as tmp:
        io = PDBIO()
        io.set_structure(pdb_model)
        io.save(tmp.name)

        holo_u = safe_universe(Path(tmp.name))

        if ligand.endswith(".sdf"):
            ligand_coords_heavy = read_ligand_coords_heavy_only(Path(ligand))
        else:
            chain, resi = ligand.split(":")
            resi = int(resi)

            lig_matches = [
                res for res in holo_u.residues
                if residue_key(res)[0] == chain and residue_key(res)[1] == resi
            ]
            if len(lig_matches) != 1:
                raise ValueError(
                    f"Expected exactly one ligand residue for {chain}:{resi}, got {len(lig_matches)}"
                )

            ligand_coords_heavy = residue_heavy_positions(lig_matches[0])
            if ligand_coords_heavy.size == 0:
                raise ValueError(f"No heavy atoms found in ligand residue {chain}:{resi}")

        pocket_keys = select_pocket_residue_keys_naive_all(
            holo_u=holo_u,
            ligand_coords_heavy=ligand_coords_heavy,
            r=dist_cutoff,
        )

    bio_lut = {bio_residue_key(res): res for res in pdb_model.get_residues()}

    pocket_residues = []
    for k in stable_residue_order(pocket_keys):
        res = bio_lut.get(k, None)
        if res is not None:
            pocket_residues.append(res)

    return pocket_residues


def parse_pocket_atoms_from_struct_or_residues(struct_or_residues):
    atom_names = []
    coords = []
    atom2res_keys = []
    res_keys_order = []
    reskey_to_ridx = {}
    residue_type_list = []

    if isinstance(struct_or_residues, (list, tuple)):
        residues_iter = struct_or_residues
    else:
        level = getattr(struct_or_residues, "level", None)
        if level == "S":
            model0 = next(struct_or_residues.get_models())
            residues_iter = model0.get_residues()
        elif hasattr(struct_or_residues, "get_residues"):
            residues_iter = struct_or_residues.get_residues()
        else:
            raise TypeError(
                f"Unsupported input type: {type(struct_or_residues)}. "
                "Expected Structure/Model/Chain or list of Residue."
            )

    for res in residues_iter:
        resname = res.get_resname().strip()
        if resname not in residue_list:
            continue

        res_idx = residue_vocab[resname]
        chain_id = res.get_parent().id  # parent is Chain
        resseq = res.id[1]
        icode = res.id[2] or ' '
        rkey = (chain_id, resseq, icode)

        if rkey not in reskey_to_ridx:
            reskey_to_ridx[rkey] = len(res_keys_order)
            res_keys_order.append(rkey)
            residue_type_list.append(res_idx)

        for atom in res:
            an = atom.get_name().strip()
            if an not in res_atom_name_vocab:
                raise KeyError(f"Atom name '{an}' not in vocab")
            atom_names.append(an)
            coords.append(atom.coord.astype(np.float32))
            atom2res_keys.append(rkey)

    if len(coords) == 0:
        raise ValueError("No pocket atoms found")

    coords_np = np.stack(coords, 0).astype(np.float32)             # (N,3)
    atom_type_np = np.array([res_atom_name_vocab[a] for a in atom_names], np.int64)  # (N,)
    atom2residue_np = np.array([reskey_to_ridx[k] for k in atom2res_keys], np.int64) # (N,)
    residue_type_np = np.array(residue_type_list, np.int64)        # (R,)
    R = int(residue_type_np.shape[0])

    # chi mask def (R,4)
    chi_mask_def = np.zeros((R,4), dtype=bool)
    for ridx, rt in enumerate(residue_type_np):
        res3 = residue_list[int(rt)]
        n_chi = min(4, len(chi_angles_atoms[res3]))
        if n_chi > 0:
            chi_mask_def[ridx, :n_chi] = True

    atom2res_type_np = np.array(
        [residue_type_list[reskey_to_ridx[k]] for k in atom2res_keys], np.int64
    )

    return dict(
        pocket_coords=coords_np,
        pocket_atom_type=atom_type_np,
        pocket_atom2res_type=atom2res_type_np,
        pocket_atom2res_keys=atom2res_keys,
        residue_keys=res_keys_order,
        atom2residue=atom2residue_np,
        residue_type=residue_type_np,
        chi_mask=chi_mask_def,
        num_residue=R
    )



def save_residues_as_pdb(residues, output_path):
    s = Structure("pocket")
    m = Model(0)
    s.add(m)

    chains = {}
    for res in residues:
        cid = res.get_parent().id
        if cid not in chains:
            chains[cid] = Chain(cid)
            m.add(chains[cid])
        chains[cid].add(res.copy())

    io = PDBIO()
    io.set_structure(s)
    io.save(output_path)



def extract_sequence_from_struct(struct):
    seq, keys = [], []
    for model in struct:
        for chain in model:
            for res in chain:
                if not Polypeptide.is_aa(res, standard=True):
                    continue
                resname = res.get_resname().strip()
                if resname not in residue_list:
                    continue
                seq.append(seq1(resname))
                resseq = res.id[1]
                icode = res.id[2] or ' '
                keys.append((chain.id, resseq, icode))
        break
    return "".join(seq), keys



def _prep_for_sdf(rdm: Chem.Mol) -> Chem.Mol:
    m = Chem.Mol(rdm)

    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    return m


def _write_sdf(mol: Chem.Mol, path, kekulize: bool):
    writer = Chem.SDWriter(str(path))
    writer.SetKekulize(kekulize)
    try:
        writer.write(mol)
    finally:
        writer.close()


def _validate_written_diffusion(path):
    rdmol = Chem.SDMolSupplier(str(path), sanitize=False)[0]
    if rdmol is None:
        raise ValueError(f"无法读回 SDF: {path}")

    _mol = Chem.Mol(rdmol)
    Chem.SanitizeMol(_mol)


def _write_diffusion_sdf(rdm: Chem.Mol, path):
    path = Path(path)
    tmp_path = path.with_name(path.stem + ".tmp.sdf")
    tmp_path.unlink(missing_ok=True)

    m = Chem.Mol(rdm)

    Chem.SanitizeMol(m)

    try:
        _write_sdf(m, tmp_path, kekulize=True)
        _validate_written_diffusion(tmp_path)

        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_raw_sdf(rdm: Chem.Mol, path):
    m = Chem.Mol(rdm)
    _write_sdf(m, path, kekulize=False)


def write_ligands_sdf(sampled_ligand, out_dir, prefix="sample"):
    os.makedirs(out_dir, exist_ok=True)

    for i, mol_obj in enumerate(sampled_ligand):
        rdm = mol_obj.rdkit_mol
        if rdm is None:
            continue

        path = Path(out_dir) / f"{prefix}_{i:03d}.sdf"
        bond_source = getattr(mol_obj, "bond_source", "raw")

        m = Chem.Mol(rdm)
        m.SetProp("bond_source", bond_source)

        if bond_source == "diffusion":
            _write_diffusion_sdf(m, path)
        else:
            _write_raw_sdf(m, path)


def write_holo_pdb(holo_proteins, out_dir, prefix="holo"):
    os.makedirs(out_dir, exist_ok=True)
    if not isinstance(holo_proteins, (list, tuple)):
        holo_proteins = [holo_proteins]

    io = PDBIO()
    for i, struct in enumerate(holo_proteins):
        path = os.path.join(out_dir, f"{prefix}_{i:03d}.pdb")
        io.set_structure(struct)
        io.save(path)


def write_holo_chain_pdb(holo_proteins_chain, out_dir, prefix="chain"):
    os.makedirs(out_dir, exist_ok=True)
    io = PDBIO()

    for b, frames in enumerate(holo_proteins_chain):
        for t, struct in enumerate(frames):
            path = os.path.join(out_dir, f"{prefix}_b{b:03d}_t{t:03d}.pdb")
            io.set_structure(struct)
            io.save(path)


def repeat_pocket_to_rec(pocket_one: dict, n_samples: int):
    device = pocket_one["pocket_coords"].device

    # ---------- sizes ----------
    Np = int(pocket_one["pocket_coords"].shape[0])  # num pocket atoms
    R = int(pocket_one["pocket_residue_type"].shape[0])  # num residues
    B = int(n_samples)

    # ---------- per-sample repeat & concat (like collate_fn) ----------
    def rep_atom(x):  # [Np,...] -> [B*Np,...]
        return x.repeat(B, *([1] * (x.ndim - 1)))

    def rep_res(x):  # [R,...] -> [B*R,...]
        return x.repeat(B, *([1] * (x.ndim - 1)))

    apo_pocket_coords = rep_atom(pocket_one["pocket_coords"].to(pocket_one["pocket_coords"].dtype))

    pocket_atom_type = rep_atom(pocket_one["pocket_atom_type"].to(pocket_one["pocket_atom_type"].dtype))
    pocket_atom2res_type = rep_atom(pocket_one["pocket_atom2res_type"].to(pocket_one["pocket_atom2res_type"].dtype))

    # atom2residue: local->global offset (like collate_fn step 5)
    pocket_atom2residue = torch.cat(
        [pocket_one["pocket_atom2residue"] + (k * R) for k in range(B)],
        dim=0
    )

    pocket_residue_type = rep_res(pocket_one["pocket_residue_type"].to(pocket_one["pocket_residue_type"].dtype))
    pocket_atom14index = rep_atom(pocket_one["pocket_atom14index"].to(pocket_one["pocket_atom14index"].dtype))
    pocket_num_node = torch.full((B,), Np, dtype=pocket_one["pocket_num_node"].dtype, device=device)
    pocket_num_residue = torch.full((B,), R, dtype=pocket_one["pocket_num_residue"].dtype, device=device)
    pocket_esm_atom = rep_atom(pocket_one["pocket_esm_atom"].to(pocket_one["pocket_esm_atom"].dtype))
    apo_backbone_coords = rep_res(
        pocket_one["apo_backbone_coords"].to(pocket_one["apo_backbone_coords"].dtype))  # [B*R,4,3]
    apo_backbone_frame = rep_res(
        pocket_one["apo_backbone_frame"].to(pocket_one["apo_backbone_frame"].dtype))  # [B*R,3,3]
    backbone_R_rel = rep_res(pocket_one["backbone_R_rel"].to(pocket_one["backbone_R_rel"].dtype))
    backbone_t_rel = rep_res(pocket_one["backbone_t_rel"].to(pocket_one["backbone_t_rel"].dtype))

    # chis
    chi_apo_1 = pocket_one["pocket_apo_chis"].view(R, 4).to(
        pocket_one["pocket_apo_chis"].dtype)
    pocket_apo_chis = rep_res(chi_apo_1)

    chi_mask_1 = pocket_one["pocket_chi_mask"].view(R, 4).to(pocket_one["pocket_chi_mask"].dtype)
    pocket_chi_mask = rep_res(chi_mask_1)

    chi_k_1 = pocket_one["pocket_chi_k_flat"].view(R, 4)
    pocket_chi_k = rep_res(chi_k_1)

    center_before_1 = pocket_one["center_before"].view(1, -1)
    center_before = rep_res(center_before_1).to(pocket_one["center_before"].dtype)

    # masks & counts
    pocket_atom_mask = torch.cat(
        [torch.full((Np,), k, dtype=pocket_one["pocket_num_node"].dtype, device=device) for k in range(B)],
        dim=0,
    )
    pocket_residue_mask = torch.cat(
        [torch.full((R,), k, dtype=pocket_one["pocket_num_residue"].dtype, device=device) for k in range(B)],
        dim=0,
    )

    # pocket_atom_attr (like collate_fn step 6)
    pocket_atom_attr = torch.cat(
        [
            pocket_atom_type.unsqueeze(1).to(pocket_esm_atom.dtype),
            pocket_atom2res_type.unsqueeze(1).to(pocket_esm_atom.dtype),
            pocket_esm_atom,
        ],
        dim=1,
    )

    # ---------- build rec ----------
    rec = {
        "rec_node": {"T": pocket_atom_attr},
        "rec_coord": {"T": apo_pocket_coords},
        "mask": {
            "rec_node": pocket_atom_mask,
            "rec_residue": pocket_residue_mask,
            "rec_chi": pocket_chi_mask,
        },
        "num_residue": pocket_num_residue,
        # "num_node": pocket_num_node,
        "atom_type": pocket_atom_type,
        "atom2residue": pocket_atom2residue,
        "residue_type": pocket_residue_type,
        "atom14index": pocket_atom14index,
        'node_size': pocket_num_node,
        "rec_chi_real": {"T": pocket_apo_chis},
        "chi_k": pocket_chi_k.view(-1),
        "center_before": center_before,
    }

    CA_T = apo_backbone_coords[:, 1, :]  # [B*R,3]
    backbone_w_rel = so3_log_map(backbone_R_rel)  # [B*R,3]

    rec["rec_backbone_rotation"] = {"T": apo_backbone_frame}
    rec["rec_backbone_translation"] = {"T": CA_T}
    rec["rec_backbone_rotation_delta"] = {
        # "0": backbone_w_rel,
        "T": torch.zeros_like(backbone_w_rel)
    }
    rec["rec_backbone_translation_delta"] = {
        # "0": backbone_t_rel,
        "T": torch.zeros_like(backbone_t_rel)
    }

    chi_delta = torch.zeros_like(pocket_apo_chis)
    chi_delta = chi_delta.masked_fill(~pocket_chi_mask, 0.0)
    rec["rec_chi_delta"] = {
        "T": torch.zeros_like(chi_delta)
    }

    return rec


def sample_lig_from_gaussian(
        node_num,
        node_dim,
        halfedge_dim,
        device="cpu",
        coord_std=1.0, node_std=1.0, halfedge_std=1.0
):
    node_num = [int(n) for n in node_num]
    halfedge_num = [n * (n - 1) // 2 for n in node_num]
    ligand_atom_mask = torch.cat(
        [torch.full((n,), k, dtype=torch.int64, device=device) for k, n in enumerate(node_num)],
        dim=0,
    )  # (sumN,)
    ligand_halfedge_mask = torch.cat(
        [torch.full((e,), k, dtype=torch.int64, device=device) for k, e in enumerate(halfedge_num)],
        dim=0,
    )  # (sumE,)

    coords_list = []
    for n in node_num:
        x = torch.randn((n, 3), device=device, dtype=torch.float32) * coord_std
        x = x - x.mean(dim=0, keepdim=True)  # 每个样本单独去均值
        coords_list.append(x)
    lig_coords = torch.cat(coords_list, dim=0)  # (sumN, 3)

    lig_node = torch.randn((sum(node_num), node_dim), device=device, dtype=torch.float32) * node_std
    lig_halfedge = torch.randn((sum(halfedge_num), halfedge_dim), device=device, dtype=torch.float32) * halfedge_std

    offsets = torch.tensor([0] + list(torch.cumsum(torch.tensor(node_num[:-1]), dim=0).tolist()),
                           device=device, dtype=torch.int64)
    he_list = []
    for k, n in enumerate(node_num):
        idx = _complete_graph_halfedge_index(n, device=device, dtype=torch.int64)  # (2, E_k)
        he_list.append(idx + offsets[k])
    halfedge_index = torch.cat(he_list, dim=1)  # (2, sumE)

    lig = {
        "mask": {
            "lig_coord": ligand_atom_mask,  # (sumN,)
            "lig_node": ligand_atom_mask,  # (sumN,)
            'lig_translation': torch.arange(len(node_num)),
            "lig_halfedge": ligand_halfedge_mask,  # (sumE,)
            "lig_edge": torch.cat([ligand_halfedge_mask, ligand_halfedge_mask], dim=0),
        },
        "halfedge_index": halfedge_index,  # (2,sumE)
        "edge_index": torch.cat([halfedge_index, halfedge_index.flip(0)], dim=1),
        "node_size": torch.tensor(node_num, device=device, dtype=torch.int64),  # (B,)
        "halfedge_size": torch.tensor(halfedge_num, device=device, dtype=torch.int64),  # (B,)
    }
    lig_t = {
        "lig_coord": {"z_centered_t": lig_coords},  # (sumN,3)
        "lig_node": {"z_t": lig_node},  # (sumN,)
        "lig_halfedge": {"z_t": lig_halfedge},  # (sumE,)
    }
    return lig, lig_t



def _complete_graph_halfedge_index(n: int, device=None, dtype=torch.int64):
    row, col = torch.triu_indices(n, n, offset=1, device=device, dtype=dtype)
    return torch.stack([row, col], dim=0)  # (2, E)



def add_rdkit_mol_as_ligand(structure, rdkit_mol,
                            chain_id="L", resname="LIG",
                            resseq=1, icode=" "):
    model = structure[0]
    if chain_id in model:
        chain = model[chain_id]
    else:
        chain = Chain(chain_id)
        model.add(chain)

    het_id = ("H_" + resname, int(resseq), icode)
    if het_id in chain:
        chain.detach_child(het_id)

    res = Residue(het_id, resname, "H")
    conf = rdkit_mol.GetConformer()

    for i, a in enumerate(rdkit_mol.GetAtoms()):
        sym = a.GetSymbol()
        elem = sym.upper()  # -> "CL" (passes BioPython assert)
        p = conf.GetAtomPosition(i)
        coord = np.array([p.x, p.y, p.z], dtype=np.float32)

        atom_name = (sym + str(i + 1))[:4].rjust(4)
        bio_atom = Atom(
            name=atom_name,
            coord=coord,
            bfactor=0.0,
            occupancy=1.0,
            altloc=" ",
            fullname=atom_name,
            serial_number=i + 1,
            element=elem
        )
        res.add(bio_atom)

    chain.add(res)
    return structure


def remove_all_nonstandard_residues(structure):
    for model in structure:
        for chain in list(model):
            for res in list(chain):
                if not is_aa(res.get_resname(), standard=True):
                    chain.detach_child(res.id)
    return structure


def iter_pocket_atoms_in_parse_order(residues_iter, residue_list, res_atom_name_vocab):
    """
    Yield (atom_obj, rkey, atom_name) in EXACT same order as parse_pocket_atoms_from_struct_or_residues.
    """
    for res in residues_iter:
        resname = res.get_resname().strip()
        if resname not in residue_list:
            continue

        chain_id = res.get_parent().id
        resseq = res.id[1]
        icode = res.id[2] or ' '
        rkey = (chain_id, resseq, icode)

        for atom in res:  # BioPython atom iteration order
            an = atom.get_name().strip()
            if an not in res_atom_name_vocab:
                raise KeyError(f"Atom name '{an}' not in vocab")
            yield atom, rkey, an


def to_d(x, sigma, denoised, x_T, sigma_max, w=1.0, stochastic=False,
         wrapped=False, k=None, chi_mask=None):

    """Converts a denoiser output to a Karras ODE derivative."""
    if wrapped:
        assert k is not None
        delta_0 = modulo_with_wrapped_range(denoised - x, k)
        delta_T = modulo_with_wrapped_range(x_T - x, k)
        delta_0 = delta_0.masked_fill(~chi_mask, 0.0)
        delta_T = delta_T.masked_fill(~chi_mask, 0.0)
    else:
        delta_0 = (denoised - x)
        delta_T = (x_T - x)

    grad_pxtlx0 = delta_0 / append_dims(sigma ** 2, x.ndim)
    grad_pxTlxt = delta_T / (
            append_dims(torch.ones_like(sigma) * sigma_max ** 2, x.ndim)
            - append_dims(sigma ** 2, x.ndim)
    )

    gt2 = 2 * sigma
    gt2_b = append_dims(gt2, x.ndim)

    if stochastic:
        # predictor: s - w h
        d = - gt2_b * (grad_pxtlx0 - w * grad_pxTlxt)
        return d, gt2
    else:
        # corrector: 1/2 s - w h
        d = - gt2_b * (0.5 * grad_pxtlx0 - w * grad_pxTlxt)
        return d, None

def append_zero(x):
    return torch.cat([x, x.new_zeros([1])])


def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0, device="cpu"):
    """Constructs the noise schedule of Karras et al. (2022)."""
    ramp = torch.linspace(0, 1, n, device=sigma_min.device)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    # sigmas['t'] = torch.linspace(1, 0, n)
    return append_zero(sigmas)


def assert_mean_zero_with_mask(x, node_mask, eps=1e-10):
    largest_value = x.abs().max().item()
    error = scatter_add(x, node_mask, dim=0).abs().max().item()
    rel_error = error / (largest_value + eps)
    assert rel_error < 1e-2, f'Mean is not zero, relative_error {rel_error}'


def set_time_state_from_T(_lig: dict, _rec: dict):
    lig_t = {}
    rec_t = {}

    for key in ('lig_node', 'lig_halfedge', 'lig_coord', 'lig_translation'):
        if key!='lig_coord':
            lig_t[key] = {
                "t": _lig[key]['T'].detach().clone(),
            }
        else:
            lig_t[key] = {
                "t_centered": _lig[key]['T_centered'].detach().clone(),
            }

    for key in ("rec_chi_delta", "rec_backbone_rotation_delta", "rec_backbone_translation_delta"):
        rec_t[key] = dict(t=_rec[key]['T'].detach().clone())

    return lig_t, rec_t


def apply_dt_update(
        _lig_t: dict,
        _rec_t: dict,
        _lig: dict,
        d: dict,
        dt: torch.Tensor,
        gt2: dict | None = None,
        stochastic: bool = False,
        k: torch.Tensor = None,
        noise_keys=None,
):
    dt64 = dt.to(torch.float64)

    # ligand: node/edge/coord
    for key in ['lig_node', 'lig_halfedge', 'lig_coord', 'lig_translation']:
        x = _lig_t[key]['t'].to(torch.float64) if key!= 'lig_coord' \
            else _lig_t['lig_coord']['t_centered'].to(torch.float64)
        upd = x + d[key] * dt64

        use_noise = (
                stochastic and
                gt2 is not None and
                gt2.get(key, None) is not None and
                (noise_keys is None or key in noise_keys)
        )

        if use_noise:
            noise = torch.randn_like(x) * (dt64.abs().sqrt()) * gt2[key].sqrt()
            if key == 'lig_coord':
                noise = remove_mean_batch(noise, _lig['mask']['lig_node'])
            upd = upd + noise

        if key == 'lig_coord':
            upd = remove_mean_batch(upd, _lig['mask']['lig_node'])
            _lig_t['lig_coord']['t_centered'] = upd.to(_lig_t['lig_coord']['t_centered'].dtype)
        else:
            _lig_t[key]['t'] = upd.to(_lig_t[key]['t'].dtype)

    # pocket chi/coord
    for key in ["rec_chi_delta", "rec_backbone_rotation_delta", "rec_backbone_translation_delta"]:
        x = _rec_t[key]['t'].to(torch.float64)
        upd = x + d[key] * dt64

        use_noise = (
                stochastic and
                gt2 is not None and
                gt2.get(key, None) is not None and
                (noise_keys is None or key in noise_keys)
        )

        if use_noise:
            noise = torch.randn_like(x) * (dt64.abs().sqrt()) * gt2[key].sqrt()
            upd = upd + noise
        _rec_t[key]['t'] = upd.to(_rec_t[key]['t'].dtype)


    _rec_t["rec_chi_delta"]["t"] = modulo_with_wrapped_range(
        _rec_t["rec_chi_delta"]["t"],
        k
    )
    _rec_t["rec_backbone_rotation_delta"]["t"] = so3_log_map(
        so3_exp_map(
            _rec_t["rec_backbone_rotation_delta"]["t"].to(torch.float64)
        )
    ).to(_rec_t["rec_backbone_rotation_delta"]["t"].dtype)

    return _lig_t, _rec_t



def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(
            f"input has {x.ndim} dims but target_dims is {target_dims}, which is less"
        )
    return x[(...,) + (None,) * dims_to_append]



def tangent_component(v, u):
    return v - (v * u).sum(dim=-1, keepdim=True) * u


def remove_mean_batch(x, indices):
    mean = scatter_mean(x, indices, dim=0)
    x = x - mean[indices]
    return x


def get_timestep_embedding(embedding_type, dim):
    if embedding_type == 'sinusoidal':
        emb_func = functools.partial(sinusoidal_embedding, dim=dim)
    else:
        raise NotImplemented
    return emb_func



def sinusoidal_embedding(timestep, dim, max_positions=10000):
    """ from https://github.com/hojonathanho/diffusion/blob/master/diffusion_tf/nn.py   """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_positions) * torch.arange(start=0, end=half, dtype=timestep.dtype) / half
    ).to(device=timestep.device)
    args = timestep[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def normalize_emb(emb, dim):
    return F.normalize(emb, dim=dim, eps=1e-20)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def soft_clamp5(x):
    return x.div(5.).tanh_().mul(5.)


def soft_clamp7(x):
    return x.div(7.).tanh_().mul(7.)


def pairwise_relative_and_distance(
        x1: torch.Tensor,
        x2: torch.Tensor,
        edge_index: torch.Tensor,
        eps: float = 1e-8
):
    # edge_index: [2, E]
    src, tgt = edge_index  # (E,), (E,)
    rel_vec = x2[tgt] - x1[src]
    dist = torch.norm(rel_vec, dim=-1) + eps
    return rel_vec, dist


def apply_frames_to_coords(X_torsion, RT, tT, Rt, tt, atom2residue):
    a2r = atom2residue.long()
    R_rel = torch.einsum('rij,rjk->rik', RT.transpose(1, 2), Rt)  # [Nres,3,3]
    R_atoms = R_rel[a2r]  # [Natom,3,3]
    tT_atoms = tT[a2r]  # [Natom,3]
    tt_atoms = tt[a2r]  # [Natom,3]
    X_new = torch.einsum('bij,bj->bi', R_atoms, (X_torsion - tT_atoms)) + tt_atoms
    return X_new  # [Natom,3]

def coord2crossproduct(x, edge_index, norm_constant=1):
    row, col = edge_index
    cross = torch.cross(x[row], x[col], dim=1)
    norm = torch.linalg.norm(cross, dim=1, keepdim=True)
    cross = cross / (norm + norm_constant)
    return cross

def split_lig_coord(lig_coord_full, lig_batch):
    lig_translation = scatter_mean(lig_coord_full, lig_batch, dim=0)  # [B,3]
    lig_coord_centered = lig_coord_full - lig_translation[lig_batch]

    assert_mean_zero_with_mask(lig_coord_centered, lig_batch)

    return lig_coord_centered, lig_translation

def compose_lig_coord(lig_coord_centered, lig_translation, lig_batch):
    return lig_coord_centered + lig_translation[lig_batch]


def build_same_graph_lig2rec_pairs(lig, rec, cross_max_distance):
    lig_batch = lig["mask"]["lig_coord"]      # [N_lig]
    rec_batch = rec["mask"]["rec_node"]       # [N_rec]

    lig_coord = lig["lig_coord"]["0"]         # [N_lig, 3]
    rec_coord = rec["rec_coord"]["0"]         # [N_rec, 3]

    same_graph = lig_batch[:, None] == rec_batch[None, :]   # [N_lig, N_rec]

    dist_mat = torch.cdist(lig_coord, rec_coord)            # [N_lig, N_rec]
    valid = same_graph & (dist_mat <= cross_max_distance)

    lig_idx, rec_idx = torch.where(valid)
    return lig_idx, rec_idx


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def atom_decoder_from_encoder(atom_encoder):
    ids = [int(v) for v in atom_encoder.values()]

    if sorted(ids) != list(range(len(ids))):
        raise ValueError(
            "atom_encoder IDs must be unique and contiguous from 0: "
            f"{atom_encoder}"
        )

    decoder = [None] * len(ids)
    for symbol, index in atom_encoder.items():
        decoder[int(index)] = symbol

    return decoder

