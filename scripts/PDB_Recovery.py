#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-target protein-ligand reconstruction.

Reconstruct (denoise) a protein pocket + ligand from:
  - one apo protein PDB file
  - one reference ligand SDF file (must be in the SAME coordinate frame as the apo PDB)

Outputs (inside a fresh run directory under --outdir):
  ligands_sdf/<stem>_ligand_<i>.sdf
  pockets_pdb/<stem>_pocket_<i>.pdb
  holo_pdb/<stem>_holo_<i>.pdb            (predicted pocket + ligand)
  receptor_pdb/<stem>_receptor_<i>.pdb   (normalized apo framework + predicted pocket)
  holo_chain_pdb/...                     (optional, ligand trajectory w/ final pocket)
  run_manifest.json

"""

import argparse
import json
import math
import os
import sys
import warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
import torch
from Bio.PDB import PDBIO, PDBParser
from rdkit import Chem


SCRIPT_DIR = Path(__file__).resolve().parent
for candidate in (SCRIPT_DIR, SCRIPT_DIR.parent):
    if (candidate / "diffusion").is_dir() and (candidate / "utils").is_dir():
        sys.path.insert(0, str(candidate))
        break
else:
    sys.path.append(str(SCRIPT_DIR.parent))

from diffusion.lightning_bridge import LightningBridge
from utils.general_utils import (
    get_pocket_from_ligand,
    remove_all_nonstandard_residues,
    iter_pocket_atoms_in_parse_order,
    add_rdkit_mol_as_ligand,
)
from utils.protein_utils import residue_list, res_atom_name_vocab


STANDARD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
}

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([argparse.Namespace])

torch.set_float32_matmul_precision("high")


# ----------------------------------------------------------------------------
# Small IO helpers
# ----------------------------------------------------------------------------
def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save_json_atomic(data, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def relative_output_path(path: Path, run_dir: Path):
    return path.resolve().relative_to(run_dir.resolve()).as_posix()


def save_structure_pdb(structure, out_file):
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_file.with_name(f".{out_file.stem}.{uuid4().hex}.tmp.pdb")
    try:
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(temporary))
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"Failed to write PDB: {out_file}")
        os.replace(temporary, out_file)
    finally:
        if temporary.exists():
            temporary.unlink()
    return out_file


def save_single_ligand_sdf(ligand_obj, out_dir, stem, remove_hs=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{stem}.sdf"

    if not hasattr(ligand_obj, "rdkit_mol") or ligand_obj.rdkit_mol is None:
        raise ValueError(f"{stem}: ligand_obj has no rdkit_mol")

    mol = deepcopy(ligand_obj.rdkit_mol)
    if remove_hs:
        mol = Chem.RemoveHs(mol, sanitize=False)

    if mol.GetNumConformers() == 0:
        raise ValueError(f"{stem}: RDKit molecule has no conformer")
    if not np.isfinite(mol.GetConformer().GetPositions()).all():
        raise ValueError(f"{stem}: ligand coordinates are nonfinite")

    temporary = out_file.with_name(f".{out_file.stem}.{uuid4().hex}.tmp.sdf")
    errors = []
    try:
        for kekulize in (True, False):
            writer = None
            try:
                writer = Chem.SDWriter(str(temporary))
                writer.SetKekulize(kekulize)
                writer.write(mol)
                writer.close()
                writer = None
                if not temporary.exists() or temporary.stat().st_size == 0:
                    raise RuntimeError("Empty SDF output")
                check = Chem.SDMolSupplier(str(temporary), removeHs=False, sanitize=False)
                recovered = next((m for m in check if m is not None), None)
                if recovered is None or recovered.GetNumConformers() == 0:
                    raise RuntimeError("Written SDF cannot be read back")
                if recovered.GetNumAtoms() != mol.GetNumAtoms():
                    raise RuntimeError("Written SDF atom count changed")
                del check
                os.replace(temporary, out_file)
                return out_file
            except Exception as exc:
                errors.append(f"kekulize={kekulize}: {exc!r}")
            finally:
                if writer is not None:
                    writer.close()
        raise RuntimeError(f"{stem}: failed to write SDF; " + "; ".join(errors))
    finally:
        if temporary.exists():
            temporary.unlink()


# ----------------------------------------------------------------------------
# PDB normalization
# ----------------------------------------------------------------------------
def _is_h_atom(atom):
    element = (getattr(atom, "element", "") or "").strip().upper()
    if element:
        return element in {"H", "D"}
    name = atom.get_name().strip().upper().lstrip("0123456789")
    return name.startswith(("H", "D"))


def normalize_recovery_structure(structure):
    result = deepcopy(structure)
    models = list(result)
    if not models:
        raise ValueError("PDB contains no models")
    if models[0].id != 0:
        raise ValueError("Expected first Bio.PDB model ID to be 0")

    if len(models) > 1:
        warnings.warn(f"Input contains {len(models)} models; only the first is used.", RuntimeWarning)
        for model in models[1:]:
            result.detach_child(model.id)

    from collections import defaultdict

    for chain in result[0]:
        for residue in chain:
            if residue.is_disordered() == 2:
                raise ValueError(
                    "Disordered residue identity must be resolved before recovery: "
                    f"chain={chain.id!r}, residue={residue.id!r}"
                )

            disordered_atoms = [atom for atom in residue if atom.is_disordered() == 2]
            chosen = None
            if disordered_atoms:
                scores = defaultdict(float)
                for atom in disordered_atoms:
                    for altloc, child in atom.child_dict.items():
                        occ = child.get_occupancy()
                        occ = 0.0 if occ is None else float(occ)
                        if not math.isfinite(occ):
                            raise ValueError(f"Nonfinite occupancy at {chain.id}:{residue.id}")
                        scores[altloc] += occ
                chosen = sorted(
                    scores,
                    key=lambda a: (-scores[a], a not in (" ", "A"), a),
                )[0]

            for atom in list(residue):
                if atom.is_disordered() == 2:
                    if chosen in atom.child_dict:
                        selected = deepcopy(atom.child_dict[chosen])
                    elif " " in atom.child_dict:
                        selected = deepcopy(atom.child_dict[" "])
                    else:
                        raise ValueError(
                            f"No consistent altloc {chosen!r}: "
                            f"chain={chain.id!r}, residue={residue.id!r}, atom={atom.name!r}"
                        )
                    selected.detach_parent()
                    selected.set_altloc(" ")
                    selected.disordered_flag = 0
                    residue.detach_child(atom.id)
                    residue.add(selected)
                else:
                    altloc = atom.get_altloc()
                    if chosen is not None and altloc not in (" ", chosen):
                        raise ValueError(
                            f"Inconsistent fixed altloc {altloc!r}: "
                            f"chain={chain.id!r}, residue={residue.id!r}, atom={atom.name!r}"
                        )
                    atom.set_altloc(" ")
                current = residue[atom.id]
                if not np.isfinite(np.asarray(current.coord)).all():
                    raise ValueError(f"Nonfinite coordinate at {chain.id}:{residue.id}/{current.name}")
    return result


def remove_hydrogens_from_structure(structure):
    result = deepcopy(structure)
    for model in result:
        for chain in list(model):
            for residue in list(chain):
                for atom in list(residue):
                    if _is_h_atom(atom):
                        residue.detach_child(atom.id)
                if not len(residue):
                    chain.detach_child(residue.id)
            if not len(chain):
                model.detach_child(chain.id)
    return result


def keep_only_residues(structure, residue_locs):
    result = deepcopy(structure)
    keep = set(residue_locs)
    for model in result:
        for chain in list(model):
            for residue in list(chain):
                if (chain.id, residue.id) not in keep:
                    chain.detach_child(residue.id)
            if not len(chain):
                model.detach_child(chain.id)
    return result


def serialize_pocket_residue_ids(residue_locs):
    result = []
    seen = set()
    for chain_id, residue_id in residue_locs:
        hetero, number, insertion = residue_id
        if str(hetero).strip():
            raise ValueError(f"Nonstandard/hetero pocket residue: {chain_id}, {residue_id}")
        key = (str(chain_id) or " ", int(number), str(insertion).strip())
        if key in seen:
            raise ValueError(f"Duplicate pocket residue ID: {key}")
        seen.add(key)
        result.append(list(key))
    if not result:
        raise ValueError("Empty pocket")
    return result


def structure_residue_ids(structure):
    return {
        (str(r.get_parent().id), int(r.id[1]), r.id[2].strip())
        for r in structure[0].get_residues()
    }


def remove_hydrogens_from_mol(mol):
    if mol is None:
        raise ValueError("Reference ligand could not be loaded")
    result = Chem.RemoveHs(mol, sanitize=True)
    if result.GetNumConformers() == 0:
        raise ValueError("Ligand has no conformer after removing hydrogens")
    if not np.isfinite(result.GetConformer().GetPositions()).all():
        raise ValueError("Reference ligand contains nonfinite coordinates")
    return result


def select_explicit_residues(structure, entries):
    """Accept ["A:12", ...] or [["A",12,""], ...]."""
    result = []
    for entry in entries:
        if isinstance(entry, (list, tuple)) and len(entry) == 3:
            chain, number, insertion = entry
            chain = str(chain) or " "
            residue_id = (" ", int(number), str(insertion).strip() or " ")
        elif isinstance(entry, str):
            chain, number = entry.split(":", 1)
            chain = chain or " "
            residue_id = (" ", int(number), " ")
        else:
            raise ValueError(f"Unsupported residue selection: {entry!r}")
        result.append(structure[0][chain][residue_id])
    return result


def choose_ligand_chain_id(structure):
    existing = {chain.id for chain in structure[0]}
    candidates = "LABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    for chain_id in dict.fromkeys(candidates):
        if chain_id not in existing:
            return chain_id
    raise ValueError("No unused single-character chain ID for ligand")


def strip_ligand_to_latent_branch(lig):
    return {
        "lig_coord": {"z_centered": lig["lig_coord"]["z_centered"]},
        "mask": {
            key: lig["mask"][key]
            for key in ("lig_coord", "lig_node", "lig_translation", "lig_halfedge", "lig_edge")
        },
        "halfedge_index": lig["halfedge_index"],
        "edge_index": lig["edge_index"],
        "node_size": lig["node_size"],
        "halfedge_size": lig["halfedge_size"],
        "lig_node": {"z": lig["lig_node"]["z"]},
        "lig_halfedge": {"z": lig["lig_halfedge"]["z"]},
    }


def update_ligand_to_phys(mol_obj, center_before):
    result = deepcopy(mol_obj)
    center = center_before.to(result.positions.device, result.positions.dtype)
    positions = result.positions + center.view(1, 3)
    if not torch.isfinite(positions).all().item():
        raise ValueError("Predicted ligand contains nonfinite coordinates")
    result.positions = positions

    rdkit_mol = deepcopy(result.rdkit_mol)
    if rdkit_mol is None or rdkit_mol.GetNumConformers() == 0:
        raise ValueError("Predicted ligand has no RDKit conformer")
    if rdkit_mol.GetNumAtoms() != positions.shape[0]:
        raise ValueError(
            "Final ligand atom count != positions count: "
            f"{rdkit_mol.GetNumAtoms()} vs {positions.shape[0]}"
        )
    conf = rdkit_mol.GetConformer()
    coords = positions.detach().cpu().numpy()
    for i, coord in enumerate(coords):
        conf.SetAtomPosition(i, tuple(map(float, coord)))
    result.rdkit_mol = rdkit_mol
    return result


def build_structures_for_one_sample(pdb_struct, residue_locs, pocket_residue_ids,
                                    center_before, rec_coord_t, atom_type_t,
                                    ligand_obj, ligand_chain_list=None,
                                    target_name="target"):
    rec_phys = rec_coord_t + center_before.view(1, 3).to(rec_coord_t.device, rec_coord_t.dtype)
    if not torch.isfinite(rec_phys).all().item():
        raise ValueError(f"{target_name}: nonfinite receptor coordinates")

    ligand_phys = update_ligand_to_phys(ligand_obj, center_before)

    base_template = remove_all_nonstandard_residues(deepcopy(pdb_struct))
    pocket_struct = keep_only_residues(base_template, residue_locs)

    expected_ids = {tuple(v) for v in pocket_residue_ids}
    if structure_residue_ids(pocket_struct) != expected_ids:
        raise ValueError(f"{target_name}: pocket template IDs differ from fixed IDs")

    pocket_residues = [pocket_struct[0][chain_id][residue_id] for chain_id, residue_id in residue_locs]
    pocket_atoms = list(iter_pocket_atoms_in_parse_order(
        pocket_residues, residue_list=residue_list, res_atom_name_vocab=res_atom_name_vocab,
    ))

    if len(pocket_atoms) != rec_phys.shape[0]:
        raise ValueError(
            f"{target_name}: pocket atom mismatch: {len(pocket_atoms)} vs {rec_phys.shape[0]}"
        )
    if atom_type_t.shape[0] != len(pocket_atoms):
        raise ValueError("Pocket atom-type tensor size mismatch")

    rec_numpy = rec_phys.detach().cpu().numpy()
    for i, atom_info in enumerate(pocket_atoms):
        expected_type = int(atom_type_t[i].item())
        actual_type = int(res_atom_name_vocab[atom_info[2]])
        if actual_type != expected_type:
            raise ValueError(
                f"{target_name}: pocket atom type mismatch at atom {i}: {actual_type} vs {expected_type}"
            )
        atom_info[0].set_coord(rec_numpy[i].copy())

    # Full receptor = exact apo framework with ONLY pocket coordinates replaced.
    full_receptor = deepcopy(base_template)
    for chain_id, residue_id in residue_locs:
        source = pocket_struct[0][chain_id][residue_id]
        destination = full_receptor[0][chain_id][residue_id]
        if set(source.child_dict) != set(destination.child_dict):
            raise ValueError("Pocket/full-receptor atom set mismatch")
        for name, atom in source.child_dict.items():
            destination.child_dict[name].set_coord(atom.coord.copy())

    ligand_chain_id = choose_ligand_chain_id(pocket_struct)
    holo_struct = add_rdkit_mol_as_ligand(
        deepcopy(pocket_struct),
        deepcopy(ligand_phys.rdkit_mol),
        chain_id=ligand_chain_id,
        resname="LIG",
        resseq=1,
    )

    holo_chain_structs = None
    if ligand_chain_list is not None:
        holo_chain_structs = []
        for mol_t in ligand_chain_list:
            mol_t_phys = update_ligand_to_phys(mol_t, center_before)
            holo_t = add_rdkit_mol_as_ligand(
                deepcopy(pocket_struct),
                deepcopy(mol_t_phys.rdkit_mol),
                chain_id=ligand_chain_id,
                resname="LIG",
                resseq=1,
            )
            holo_chain_structs.append(holo_t)

    return ligand_phys, pocket_struct, holo_struct, holo_chain_structs, full_receptor


def load_model(args, device):
    print("Loading model...", flush=True)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hyperparameters = checkpoint.get("hyper_parameters", {})
    saved_args = LightningBridge._ns_get(hyperparameters, "args", hyperparameters)
    saved_args = LightningBridge._to_namespace(saved_args)
    dataset_infos = LightningBridge._ns_get(hyperparameters, "dataset_infos", None)

    saved_args.general.datadir = args.datadir

    model = LightningBridge(args=saved_args, dataset_infos=dataset_infos)
    state_dict = model._sanitize_state_dict_for_latent_stats(checkpoint["state_dict"])
    load_info = model.load_state_dict(state_dict, strict=False)

    print("missing keys:", load_info.missing_keys, flush=True)
    print("unexpected keys:", load_info.unexpected_keys, flush=True)

    model._load_latent_ema_from_checkpoint_dict(checkpoint)
    model = model.to(device)
    model.eval()
    model.requires_grad_(False)

    return model, {
        "missing_keys": list(load_info.missing_keys),
        "unexpected_keys": list(load_info.unexpected_keys),
    }


@torch.no_grad()
def reconstruct_one_target(model, args, device):
    target_name = Path(args.apo_pdb).stem
    n_samples = int(args.n_samples)
    if n_samples < 1:
        raise ValueError("--n_samples must be >= 1")

    # ---- 1) load + normalize the apo PDB ----
    raw = PDBParser(QUIET=True).get_structure(target_name, args.apo_pdb)
    normalized = normalize_recovery_structure(raw)
    pdb_struct = remove_hydrogens_from_structure(normalized)

    # ---- 2) define the pocket ----
    if args.pocket_ids is not None:
        residues = select_explicit_residues(pdb_struct, args.pocket_ids)
        pocket_source = "explicit_pocket_ids"
    else:
        kwargs = {}
        if args.dist_cutoff is not None:
            kwargs["dist_cutoff"] = args.dist_cutoff
        residues = list(get_pocket_from_ligand(pdb_struct[0], args.ligand_sdf, **kwargs))
        pocket_source = "get_pocket_from_ligand"

    for residue in residues:
        if residue.id[0] != " " or residue.resname.strip() not in STANDARD_RESIDUES:
            raise ValueError(
                f"{target_name}: unsupported pocket residue "
                f"{residue.get_parent().id}:{residue.id}, {residue.resname}"
            )

    residue_locs = [(r.get_parent().id, r.id) for r in residues]
    pocket_residue_ids = serialize_pocket_residue_ids(residue_locs)
    print(f"Pocket: {len(residue_locs)} residues ({pocket_source})", flush=True)

    pockets = model.prepare_pocket(pdb_struct, residues, repeats=n_samples)
    center = pockets["center_before"]
    if center.dim() == 1:
        center = center.unsqueeze(0).repeat(n_samples, 1)

    if center.shape != (n_samples, 3):
        raise ValueError(f"Unexpected pocket center shape: {tuple(center.shape)}")

    center_one = center[0]

    ref_mol = model._load_ref_ligand_rdkit_mol(args.ligand_sdf)
    ref_mol = remove_hydrogens_from_mol(ref_mol)
    true_lig_one = model._build_true_ligand_from_ref_mol(ref_mol, center_one)

    lig_one_latent, _ = model.diffusion.generate_end_point(
        true_lig_one,
        pockets,
        using_lig_node_edge_embedding_noise=False,
        encoder_sample=False,
        only_for_reconstruction=True,
    )
    lig_one_latent = strip_ligand_to_latent_branch(lig_one_latent)

    ligands = model._repeat_latent_ligands_with_noise(
        lig_one_latent,
        n_samples=n_samples,
        noise_std_node=args.noise_std_node,
        noise_std_halfedge=args.noise_std_halfedge,
        noise_std_coord=args.noise_std_coord,
    )

    keep_chain = n_samples if args.save_holo_chains else 0

    (
        sampled_ligands,
        sampled_pockets,
        _sampled_ligand_chains,
        sampled_ligand_chains_withoutpca,
        sampled_raw_chains,
    ) = model.sample_molecules_given_pocket(
        val_ligs=ligands,
        val_recs=pockets,
        n_chain_steps_in_one_molecule_to_save=(
            args.n_chain_steps_in_one_molecule_to_save
        ),
        save_holo_chains=args.save_holo_chains,
        n_samples_to_keep_chain=keep_chain,
        sampling_steps=args.complex_sampling_steps,
        churn_step_ratio=args.churn_step_ratio,
        rho=args.rho,
        guidance=args.guidance,
        use_2nd_order_correction=args.use_2nd_order_correction,
        deterministic_Heun=args.deterministic_Heun,
        return_raw_chains=True,
        return_all_steps=args.save_holo_chains,
    )

    rec_all = sampled_pockets["rec_coord"]["t"].view(n_samples, -1, 3)
    atom_type_all = pockets["atom_type"].view(n_samples, -1)

    rec_chain_all = None

    if args.save_holo_chains:
        if sampled_raw_chains is None or "rec_coord" not in sampled_raw_chains:
            raise RuntimeError("Missing receptor trajectory")

        if sampled_ligand_chains_withoutpca is None:
            raise RuntimeError("Missing ligand trajectory")

        rec_chain = sampled_raw_chains["rec_coord"]
        n_frames = args.complex_sampling_steps + 1
        n_rec = rec_all.shape[1]

        expected_shape = (n_frames, n_samples * n_rec, 3)
        if tuple(rec_chain.shape) != expected_shape:
            raise ValueError(
                f"Unexpected receptor trajectory shape: "
                f"{tuple(rec_chain.shape)}; expected {expected_shape}"
            )

        # [frame, sample, pocket_atom, xyz]
        rec_chain_all = rec_chain.reshape(n_frames, n_samples, n_rec, 3)

        if len(sampled_ligand_chains_withoutpca) != n_samples:
            raise ValueError("Ligand trajectory sample count mismatch")

        for b, frames in enumerate(sampled_ligand_chains_withoutpca):
            if len(frames) != n_frames:
                raise ValueError(
                    f"Sample {b}: got {len(frames)} ligand frames; "
                    f"expected {n_frames}"
                )

    results = []
    for b in range(n_samples):
        chain_list = None
        if (args.save_holo_chains
                and sampled_ligand_chains_withoutpca is not None
                and b < len(sampled_ligand_chains_withoutpca)):
            chain_list = sampled_ligand_chains_withoutpca[b]

        ligand, pocket, holo, _, full = build_structures_for_one_sample(
            pdb_struct=pdb_struct,
            residue_locs=residue_locs,
            pocket_residue_ids=pocket_residue_ids,
            center_before=center[b],
            rec_coord_t=rec_all[b],
            atom_type_t=atom_type_all[b],
            ligand_obj=sampled_ligands[b],
            ligand_chain_list=None,
            target_name=target_name,
        )

        chains = None
        if args.save_holo_chains:
            chains = []
            for frame_index, mol_t in enumerate(
                    sampled_ligand_chains_withoutpca[b]
            ):
                _, _, holo_t, _, _ = build_structures_for_one_sample(
                    pdb_struct=pdb_struct,
                    residue_locs=residue_locs,
                    pocket_residue_ids=pocket_residue_ids,
                    center_before=center[b],
                    rec_coord_t=rec_chain_all[frame_index, b],
                    atom_type_t=atom_type_all[b],
                    ligand_obj=mol_t,
                    ligand_chain_list=None,
                    target_name=f"{target_name}:frame_{frame_index}",
                )
                chains.append(holo_t)

        results.append({
            "target_name": target_name,
            "sample_index": b,
            "sample_id": f"{target_name}::sample_{b:04d}",
            "pocket_residue_ids": pocket_residue_ids,
            "pocket_definition_source": pocket_source,
            "ligand": ligand,
            "pocket_struct": pocket,
            "holo_struct": holo,
            "holo_chain_structs": chains,
            "full_receptor": full,
        })

    return results


# ----------------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--ckpt", type=str, required=True,
                        help="ApoMorph checkpoint (.ckpt)")
    parser.add_argument("--apo_pdb", type=str, required=True,
                        help="Apo protein PDB file")
    parser.add_argument("--ligand_sdf", type=str, required=True,
                        help="Reference ligand SDF (SAME frame as apo PDB)")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--datadir", type=str, default="./")

    # pocket definition (optional override)
    parser.add_argument("--pocket_ids", type=str, nargs="*", default=None,
                        help='Explicit pocket residues, e.g. "A:12" "A:13" ... '
                             'If omitted, pocket is derived from --ligand_sdf.')
    parser.add_argument("--dist_cutoff", type=float, default=None,
                        help="Distance cutoff for get_pocket_from_ligand (default: library default)")

    # sampling
    parser.add_argument("--n_samples", type=int, default=1,
                        help="Number of reconstructions to draw from the same encoded latent")
    parser.add_argument("--complex_sampling_steps", type=int, default=500)
    parser.add_argument("--rho", type=int, default=7)
    parser.add_argument("--churn_step_ratio", type=float, default=0.33)
    parser.add_argument("--guidance", type=float, default=0.5)
    parser.add_argument("--use_2nd_order_correction", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--deterministic_Heun", action=argparse.BooleanOptionalAction, default=True)

    # optional latent jitter when n_samples > 1
    parser.add_argument("--noise_std_node", type=float, default=0.0)
    parser.add_argument("--noise_std_halfedge", type=float, default=0.0)
    parser.add_argument("--noise_std_coord", type=float, default=0.0)

    # trajectory / chain dumps
    parser.add_argument("--n_samples_to_keep_chain", type=int, default=0)
    parser.add_argument("--n_chain_steps_in_one_molecule_to_save", type=int, default=5)
    parser.add_argument("--save_holo_chains", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--device", type=str, default="auto")

    args = parser.parse_args()

    args.ckpt = str(Path(args.ckpt).expanduser().resolve())
    args.apo_pdb = str(Path(args.apo_pdb).expanduser().resolve())
    args.ligand_sdf = str(Path(args.ligand_sdf).expanduser().resolve())
    args.outdir = args.outdir.expanduser().resolve()
    args.datadir = str(Path(args.datadir).expanduser().resolve())

    if not Path(args.ckpt).is_file():
        parser.error(f"Checkpoint not found: {args.ckpt}")
    if not Path(args.apo_pdb).is_file():
        parser.error(f"Apo PDB not found: {args.apo_pdb}")
    if not Path(args.ligand_sdf).is_file():
        parser.error(f"Ligand SDF not found: {args.ligand_sdf}")
    if not Path(args.datadir).is_dir():
        parser.error(f"Data directory not found: {args.datadir}")

    if args.complex_sampling_steps <= 0:
        parser.error("--complex_sampling_steps must be positive")
    if args.rho <= 0:
        parser.error("--rho must be positive")
    if not math.isfinite(args.churn_step_ratio) or args.churn_step_ratio < 0:
        parser.error("--churn_step_ratio must be finite and nonnegative")
    if not math.isfinite(args.guidance):
        parser.error("--guidance must be finite")
    if args.n_samples <= 0:
        parser.error("--n_samples must be positive")

    return args


def make_run_dir(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:8] + "_single_recovery"
    run_dir = outdir / name
    run_dir.mkdir(parents=False, exist_ok=False)
    dirs = {
        "out_lig": run_dir / "ligands_sdf",
        "out_pocket": run_dir / "pockets_pdb",
        "out_holo": run_dir / "holo_pdb",
        "out_chain": run_dir / "holo_chain_pdb",
        "out_full": run_dir / "receptor_pdb",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return run_dir, dirs


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}", flush=True)

    run_dir, dirs = make_run_dir(args.outdir)
    print(f"Run directory: {run_dir}", flush=True)

    manifest = {
        "schema_version": "single-1.0",
        "apo_pdb": args.apo_pdb,
        "ligand_sdf": args.ligand_sdf,
        "ckpt": args.ckpt,
        "datadir": args.datadir,
        "created_at": timestamp(),
        "device": str(device),
        "n_samples": args.n_samples,
        "configuration": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "samples": [],
    }

    model, load_audit = load_model(args, device)
    manifest["checkpoint_load_audit"] = load_audit

    results = reconstruct_one_target(model, args, device)
    target_name = results[0]["target_name"]

    for item in results:
        b = item["sample_index"]
        lig_file = save_single_ligand_sdf(item["ligand"], dirs["out_lig"], f"{target_name}_ligand_{b:03d}")
        pocket_file = save_structure_pdb(item["pocket_struct"],
                                         dirs["out_pocket"] / f"{target_name}_pocket_{b:03d}.pdb")
        holo_file = save_structure_pdb(item["holo_struct"],
                                       dirs["out_holo"] / f"{target_name}_holo_{b:03d}.pdb")
        receptor_file = save_structure_pdb(item["full_receptor"],
                                           dirs["out_full"] / f"{target_name}_receptor_{b:03d}.pdb")

        chain_files = []
        if item["holo_chain_structs"] is not None:
            for index, structure in enumerate(item["holo_chain_structs"]):
                chain_file = dirs["out_chain"] / f"{target_name}_holo_{b:03d}_chain_{index:03d}.pdb"
                save_structure_pdb(structure, chain_file)
                chain_files.append(relative_output_path(chain_file, run_dir))

        manifest["samples"].append({
            "sample_index": b,
            "sample_id": item["sample_id"],
            "pocket_residue_ids": item["pocket_residue_ids"],
            "pocket_definition_source": item["pocket_definition_source"],
            "coordinate_frame": "apo",
            "full_receptor_framework": "normalized_apo",
            "ligand_file": relative_output_path(lig_file, run_dir),
            "pocket_file": relative_output_path(pocket_file, run_dir),
            "holo_file": relative_output_path(holo_file, run_dir),
            "full_receptor_file": relative_output_path(receptor_file, run_dir),
            "holo_chain_files": chain_files,
            "holo_file_content": "predicted_pocket_plus_ligand",
            "holo_chain_content": "paired_ligand_and_pocket_sampling_states",
            "trajectory_progress": (
                "frame_index / complex_sampling_steps; "
                "0=initial, 1=final; sigma decreases nonlinearly"
            ),
        })
        print(f"[{target_name}] sample {b} saved", flush=True)

    manifest["completed_at"] = timestamp()
    save_json_atomic(manifest, run_dir / "run_manifest.json")

    print(f"\nAll done.\nResults: {run_dir}", flush=True)


if __name__ == "__main__":
    main()

