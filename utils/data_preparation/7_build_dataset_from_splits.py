#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import traceback
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import zarr
from zarr.codecs import Blosc
from tqdm import tqdm
from Bio.PDB import PDBParser

PROJECT_ROOT = Path(os.environ.get("APOMORPH_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(PROJECT_ROOT))

from utils.constants import dataset_params

from utils.ligand_utils import (
    load_ligand_from_sdf_noH, build_ligand_halfedges_full_upper,
bond2id, id2bond,
)
from utils.protein_utils import (
    residue_list,
    build_chi_period_table,
    chis_to_uv_np, compute_chis_for_pocket_numpy,
    extract_backbone_coords, compute_local_frame,
    relative_backbone_transform, so3_log_map, chis_rel_and_uv_np,
    compute_atom14index, build_atom14_targets_and_map,
    build_sidechain_heavy_targets,
)
from utils.esm_utils import ESMEmbedder, map_residue_embedding_to_atoms
from utils.general_utils import (
    parse_pocket_atoms_from_struct_or_residues,
    extract_sequence_from_struct
)


_ZARR_COMP = Blosc(cname='zstd', clevel=3, shuffle=1)


def _zarr_set_attr(attrs, key: str, value):
    def to_native(x):
        if x is None:
            raise TypeError(f"Attribute '{key}' cannot be None")

        if isinstance(x, (bool, int, float, str)):
            return x

        if isinstance(x, np.generic):
            if isinstance(x, np.bool_):
                return bool(x)
            if np.issubdtype(x.dtype, np.integer):
                return int(x)
            if np.issubdtype(x.dtype, np.floating):
                return float(x)

            return str(x)

        # torch Tensor
        if isinstance(x, torch.Tensor):
            if x.ndim == 0:
                return to_native(x.item())
            return [to_native(t) for t in x.reshape(-1).tolist()]

        if isinstance(x, (list, tuple)):
            return [to_native(t) for t in x]

        return str(x)

    attrs[key] = to_native(value)


def _to_np(x, dtype=None):
    if isinstance(x, np.ndarray):
        arr = x
    elif torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def _zarr_create_dataset(group,
                         name,
                         array,
                         dtype=None,
                         compressor=_ZARR_COMP,
                         chunks=None,
                         object_codec=None):
    if array is None:
        raise ValueError(f"Attempted to write None to zarr dataset '{group.path}/{name}'")

    arr = _to_np(array, dtype=dtype)

    if arr.shape == ():
        arr = arr.reshape(1, )

    kwargs = dict(
        compressor=compressor,
        shape=arr.shape,
        dtype=arr.dtype,
    )
    if chunks is not None:
        kwargs['chunks'] = chunks

    if isinstance(arr, np.ndarray) and (arr.dtype.kind in ('U', 'S')):
        arr_u = arr.astype('U')
        kwargs['shape'] = arr_u.shape
        kwargs['dtype'] = arr_u.dtype
        return group.create_dataset(
            name,
            data=arr_u,
            **kwargs,
        )

    if isinstance(arr, np.ndarray) and arr.dtype == np.object_:
        flat = arr.reshape(-1)
        if all(isinstance(x, str) for x in flat):
            arr_u = arr.astype('U')
            kwargs['shape'] = arr_u.shape
            kwargs['dtype'] = arr_u.dtype
            return group.create_dataset(
                name,
                data=arr_u,
                **kwargs,
            )
        raise TypeError(
            f"Object dtype not allowed in zarr dataset '{group.path}/{name}'"
        )

    return group.create_dataset(name, data=arr, **kwargs)


def dedup_samples_by_ligand_id(samples: List[dict]) -> Tuple[List[dict], pd.DataFrame]:
    kept_samples: List[dict] = []
    dup_records: List[dict] = []
    seen: Dict[str, int] = {}

    for idx, s in enumerate(samples):
        lid = str(s.get('ligand_id', ''))
        pid = str(s.get('protein_id', ''))
        if lid not in seen:
            seen[lid] = idx
            kept_samples.append(s)
        else:
            dup_records.append({
                'ligand_id': lid,
                'protein_id': pid,
                'orig_index': seen[lid],
                'dup_index': idx,
            })

    dup_df = pd.DataFrame(dup_records)
    return kept_samples, dup_df


def _format_reskey(k: Tuple[str, int, str]) -> str:
    chain_id, resseq, icode = k
    return f"{chain_id}:{resseq}{icode}"


def save_split_numpy(samples: List[dict], out_dir: Path, split_name: str, overwrite=True):
    out_dir = Path(out_dir)
    split_dir = out_dir / f"{split_name}_np"
    if overwrite and split_dir.exists():
        import shutil
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    index_records = []

    for idx, sample in enumerate(samples):
        pid = str(sample['protein_id'])
        lid = str(sample['ligand_id'])
        fname = f"sample_{idx:06d}.npz"
        fpath = split_dir / fname

        lig = sample['ligand']
        holo = sample['holo']
        apo = sample['apo']
        meta = sample['meta']

        np.savez_compressed(
            fpath,
            # ligand
            lig_coords=lig['lig_coords'],
            lig_atom_type=lig['lig_atom_type'],
            lig_edge_list=lig['lig_edge_list'],
            lig_bond_type=lig['lig_bond_type'],
            lig_num_node=np.int64(lig['lig_num_node']),
            lig_num_edge=np.int64(lig['lig_num_edge']),
            lig_halfedge_index=lig['lig_halfedge_index'],
            lig_halfedge_attr=lig['lig_halfedge_attr'],

            # holo
            holo_coords=holo['pocket_coords'],
            holo_atom_type=holo['pocket_atom_type'],
            holo_atom2res_type=holo['pocket_atom2res_type'],
            holo_atom2residue=holo['pocket_atom2residue'],
            holo_res_type=holo['pocket_res_type'],
            holo_chis=holo['chis'],
            holo_chi_mask=holo['chi_mask'],
            holo_chi_period=holo['chi_period'],
            holo_chi_k=holo['chi_k'],
            holo_chi_uv=holo['chi_uv'],
            holo_chi_flat_mask=holo['chi_flat_mask'],
            holo_chi_uv_flat=holo['chi_uv_flat'],
            holo_chi_angle_flat=holo['chi_angle_flat'],
            holo_chi_period_flat=holo['chi_period_flat'],
            holo_chi_k_flat=holo['chi_k_flat'],

            holo_chi_rel=holo['chi_rel'],
            holo_chi_rel_flat=holo['chi_rel_flat'],
            holo_chi_uv_rel=holo['chi_uv_rel'],
            holo_chi_uv_rel_flat=holo['chi_uv_rel_flat'],

            holo_atom14index=holo['atom14index'],
            holo_atom14_target_coords=holo['atom14_target_coords'],
            holo_atom14_mask=holo['atom14_mask'],
            holo_atom14_to_atom_index=holo['atom14_to_atom_index'],

            holo_sc_heavy_target_coords=holo['sc_heavy_target_coords'],
            holo_sc_heavy_mask=holo['sc_heavy_mask'],
            holo_sc_heavy_to_atom_index=holo['sc_heavy_to_atom_index'],

            holo_backbone_coords=holo['backbone_coords'],
            holo_backbone_mask=holo['backbone_mask'],
            holo_backbone_frame=holo['backbone_frame'],
            holo_backbone_R_rel=holo['backbone_R_rel'],
            holo_backbone_t_rel=holo['backbone_t_rel'],
            holo_backbone_w_rel=holo['backbone_w_rel'],

            holo_esm_atom=holo['esm_atom'],

            # apo
            apo_coords=apo['pocket_coords'],
            apo_chis=apo['chis'],
            apo_chi_uv=apo['chi_uv'],
            apo_chi_uv_flat=apo['chi_uv_flat'],
            apo_chi_angle_flat=apo['chi_angle_flat'],
            apo_backbone_coords=apo['backbone_coords'],
            apo_backbone_mask=apo['backbone_mask'],
            apo_backbone_frame=apo['backbone_frame'],

            # meta
            meta_holo_chain=np.array(meta['holo_chain'], dtype=object),
            meta_holo_residue_keys=np.array(
                [_format_reskey(k) for k in meta['holo_residue_keys']],
                dtype=object
            ),
            meta_holo_atom2res_keys=np.array(
                [_format_reskey(k) for k in meta['holo_atom2res_keys']],
                dtype=object
            ),
        )

        index_records.append({
            'idx': idx,
            'npz_file': fname,
            'protein_id': pid,
            'ligand_id': lid,
            'ligand_path': sample['meta']['ligand_path'],
            'holo_pocket_path': sample['meta']['holo_pocket_path'],
            'apo_pocket_path': sample['meta']['apo_pocket_path'],
        })

    df_index = pd.DataFrame(index_records)
    df_index.to_csv(split_dir / "index.csv", index=False)
    print(f"[Info] Saved {len(samples)} NumPy samples to {split_dir}")


def save_split_zarr(samples: List[dict], out_path: Path, split_name: str, overwrite=True,
                    esm_chunk_atoms: int = 512):
    out_path = Path(out_path)
    if overwrite and out_path.exists():
        if out_path.is_dir():
            import shutil
            shutil.rmtree(out_path)
        else:
            out_path.unlink()

    root = zarr.open_group(str(out_path), mode='w')

    _zarr_set_attr(root.attrs, 'split', str(split_name))
    _zarr_set_attr(root.attrs, 'num_samples', int(len(samples)))

    g_samples = root.create_group('samples')

    for sample in samples:
        pid = str(sample['protein_id'])
        lid = str(sample['ligand_id'])
        g = g_samples.create_group(lid)
        _zarr_set_attr(g.attrs, 'protein_id', pid)
        _zarr_set_attr(g.attrs, 'ligand_id', lid)

        # ---------------- Ligand ----------------
        gl = g.create_group('lig')
        lig = sample['ligand']
        _zarr_create_dataset(gl, 'coords', lig['lig_coords'], dtype=np.float32)
        _zarr_create_dataset(gl, 'atom_type', lig['lig_atom_type'], dtype=np.int64)
        _zarr_create_dataset(gl, 'edge_list', lig['lig_edge_list'], dtype=np.int64)
        _zarr_create_dataset(gl, 'bond_type', lig['lig_bond_type'], dtype=np.int64)
        _zarr_create_dataset(gl, 'num_node', np.array(lig['lig_num_node'], dtype=np.int64))
        _zarr_create_dataset(gl, 'num_edge', np.array(lig['lig_num_edge'], dtype=np.int64))
        _zarr_create_dataset(gl, 'halfedge_index', lig['lig_halfedge_index'], dtype=np.int64)
        _zarr_create_dataset(gl, 'halfedge_attr', lig['lig_halfedge_attr'], dtype=np.int64)
        _zarr_set_attr(gl.attrs, 'ligand_smiles', str(lig['ligand_smile']))

        # ---------------- Holo ----------------
        gh = g.create_group('holo')
        holo = sample['holo']
        _zarr_create_dataset(gh, 'coords', holo['pocket_coords'], dtype=np.float32)
        _zarr_create_dataset(gh, 'atom_type', holo['pocket_atom_type'], dtype=np.int64)
        _zarr_create_dataset(gh, 'atom2res_type', holo['pocket_atom2res_type'], dtype=np.int64)
        _zarr_create_dataset(gh, 'atom2residue', _to_np(holo['pocket_atom2residue'], dtype=np.int64))
        _zarr_create_dataset(gh, 'res_type', _to_np(holo['pocket_res_type'], dtype=np.int64))
        _zarr_create_dataset(gh, 'chis', _to_np(holo['chis'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_mask', _to_np(holo['chi_mask'], dtype=np.bool_))
        _zarr_create_dataset(gh, 'atom14index', holo['atom14index'], dtype=np.int64)
        _zarr_create_dataset(gh, 'atom14_target_coords', holo['atom14_target_coords'],
                             dtype=np.float32)
        _zarr_create_dataset(gh, 'atom14_mask', holo['atom14_mask'], dtype=np.bool_)
        _zarr_create_dataset(gh, 'atom14_to_atom_index', holo['atom14_to_atom_index'],
                             dtype=np.int64)

        _zarr_create_dataset(gh, 'chi_period', _to_np(holo['chi_period'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_k', _to_np(holo['chi_k'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_uv', _to_np(holo['chi_uv'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_flat_mask', _to_np(holo['chi_flat_mask'], dtype=np.bool_))
        _zarr_create_dataset(gh, 'chi_uv_flat', _to_np(holo['chi_uv_flat'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_angle_flat', _to_np(holo['chi_angle_flat'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_period_flat', _to_np(holo['chi_period_flat'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_k_flat', _to_np(holo['chi_k_flat'], dtype=np.float32))

        _zarr_create_dataset(gh, 'chi_rel', _to_np(holo['chi_rel'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_rel_flat', _to_np(holo['chi_rel_flat'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_uv_rel', _to_np(holo['chi_uv_rel'], dtype=np.float32))
        _zarr_create_dataset(gh, 'chi_uv_rel_flat', _to_np(holo['chi_uv_rel_flat'], dtype=np.float32))

        _zarr_create_dataset(gh, 'sc_heavy_target_coords',
                             _to_np(holo['sc_heavy_target_coords'], dtype=np.float32))
        _zarr_create_dataset(gh, 'sc_heavy_mask',
                             _to_np(holo['sc_heavy_mask'], dtype=np.bool_))
        _zarr_create_dataset(gh, 'sc_heavy_to_atom_index',
                             _to_np(holo['sc_heavy_to_atom_index'], dtype=np.int64))

        _zarr_create_dataset(gh, 'backbone_coords',
                             _to_np(holo['backbone_coords'], dtype=np.float32))
        _zarr_create_dataset(gh, 'backbone_mask',
                             _to_np(holo['backbone_mask'], dtype=np.bool_))
        _zarr_create_dataset(gh, 'backbone_frame',
                             _to_np(holo['backbone_frame'], dtype=np.float32))
        _zarr_create_dataset(gh, 'backbone_R_rel',
                             _to_np(holo['backbone_R_rel'], dtype=np.float32))
        _zarr_create_dataset(gh, 'backbone_t_rel',
                             _to_np(holo['backbone_t_rel'], dtype=np.float32))
        _zarr_create_dataset(gh, 'backbone_w_rel',
                             _to_np(holo['backbone_w_rel'], dtype=np.float32))

        if ('esm_atom' not in holo) or (holo['esm_atom'] is None):
            raise ValueError(f"[{pid}] holo['esm_atom'] is missing or None")
        esm = _to_np(holo['esm_atom'], dtype=np.float32)  # (N,1280)
        chunk0 = int(min(len(esm), max(1, esm_chunk_atoms)))
        _zarr_create_dataset(gh, 'esm_atom', esm, dtype=np.float32,
                             compressor=_ZARR_COMP, chunks=(chunk0, esm.shape[1]))

        # ---------------- Apo ----------------
        ga = g.create_group('apo')
        apo = sample['apo']
        _zarr_create_dataset(ga, 'coords', apo['pocket_coords'], dtype=np.float32)
        _zarr_create_dataset(ga, 'chis', _to_np(apo['chis'], dtype=np.float32))
        _zarr_create_dataset(ga, 'chi_uv', _to_np(apo['chi_uv'], dtype=np.float32))
        _zarr_create_dataset(ga, 'chi_uv_flat', _to_np(apo['chi_uv_flat'], dtype=np.float32))
        _zarr_create_dataset(ga, 'chi_angle_flat', _to_np(apo['chi_angle_flat'], dtype=np.float32))
        _zarr_create_dataset(ga, 'backbone_coords',
                             _to_np(apo['backbone_coords'], dtype=np.float32))
        _zarr_create_dataset(ga, 'backbone_mask',
                             _to_np(apo['backbone_mask'], dtype=np.bool_))
        _zarr_create_dataset(ga, 'backbone_frame',
                             _to_np(apo['backbone_frame'], dtype=np.float32))

        # ---------------- Meta ----------------
        gm = g.create_group('meta')
        _zarr_set_attr(gm.attrs, 'holo_chain', str(sample['meta']['holo_chain']))

        res_keys = np.array([_format_reskey(k) for k in sample['meta']['holo_residue_keys']],
                            dtype=object)
        atom2res_keys = np.array([_format_reskey(k) for k in sample['meta']['holo_atom2res_keys']],
                                 dtype=object)
        _zarr_create_dataset(gm, 'holo_residue_keys', res_keys)
        _zarr_create_dataset(gm, 'holo_atom2res_keys', atom2res_keys)

        _zarr_set_attr(gm.attrs, 'num_prot_atom', int(holo['pocket_coords'].shape[0]))
        _zarr_set_attr(gm.attrs, 'num_residue', int(holo['pocket_res_type'].shape[0]))
        _zarr_set_attr(gm.attrs, 'num_lig_atom', int(lig['lig_coords'].shape[0]))

    print(f"[Info] Saved {len(samples)} samples to {out_path} (Zarr)")


def _load_ligand_edges_for_stats(g_lig) -> dict:
    coords = g_lig['coords'][:].astype(np.float32)
    n_node = int(coords.shape[0])

    if 'halfedge_index' in g_lig and 'halfedge_attr' in g_lig:
        he_idx = g_lig['halfedge_index'][:].astype(np.int64)
        he_attr = g_lig['halfedge_attr'][:].astype(np.int64)
        return dict(mode='dense', pairs=he_idx, attr=he_attr, n_node=n_node)

    edge_list = g_lig['edge_list'][:].astype(np.int64)
    bond_type = g_lig['bond_type'][:].astype(np.int64)
    return dict(mode='sparse', edges_bidir=edge_list, bond_type=bond_type, n_node=n_node)


def _compute_valency_generic(n_node: int, edge_repr: dict) -> np.ndarray:
    deg = np.zeros((n_node,), dtype=np.int64)
    if edge_repr['mode'] == 'sparse':
        edge_list = edge_repr['edges_bidir']
        if edge_list.size == 0:
            return deg
        src = edge_list[:, 0]
        np.add.at(deg, src, 1)
        return deg
    else:
        pairs = edge_repr['pairs']      # (2, E_all)
        attr  = edge_repr['attr']       # (E_all,)
        if pairs.size == 0:
            return deg
        mask_bond = attr > 0
        pij = pairs[:, mask_bond]       # (2, E_bond)
        src = np.concatenate([pij[0], pij[1]], axis=0)
        np.add.at(deg, src, 1)
        return deg


def _bond_lengths_generic(coords: np.ndarray, edge_repr: dict) -> np.ndarray:
    if edge_repr['mode'] == 'sparse':
        edge_list = edge_repr['edges_bidir']
        if edge_list.size == 0:
            return np.empty((0,), dtype=np.float32)
        mask = edge_list[:, 0] < edge_list[:, 1]
        unique_edges = edge_list[mask]
        if unique_edges.size == 0:
            return np.empty((0,), dtype=np.float32)
        vec = coords[unique_edges[:, 0]] - coords[unique_edges[:, 1]]
        return np.linalg.norm(vec, axis=1).astype(np.float32)
    else:
        pairs = edge_repr['pairs']   # (2, E_all)
        attr  = edge_repr['attr']
        mask_bond = attr > 0
        if not np.any(mask_bond):
            return np.empty((0,), dtype=np.float32)
        ij = pairs[:, mask_bond].T   # (E_bond, 2)
        vec = coords[ij[:, 0]] - coords[ij[:, 1]]
        return np.linalg.norm(vec, axis=1).astype(np.float32)


def _angle_between(u: np.ndarray, v: np.ndarray, eps: float = 1e-8) -> float:
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu < eps or nv < eps:
        return np.nan
    cosang = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    return float(ang)


def _ligand_angles_generic(coords: np.ndarray, edge_repr: dict) -> np.ndarray:
    n = int(coords.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32)

    if edge_repr['mode'] == 'sparse':
        edge_list = edge_repr['edges_bidir']
        if edge_list.size == 0:
            return np.empty((0,), dtype=np.float32)
        adj = [[] for _ in range(n)]
        for i, j in edge_list:
            adj[int(j)].append(int(i))
    else:
        pairs = edge_repr['pairs']
        attr  = edge_repr['attr']
        mask_bond = attr > 0
        if not np.any(mask_bond):
            return np.empty((0,), dtype=np.float32)
        pij = pairs[:, mask_bond]  # (2, E_bond)
        adj = [[] for _ in range(n)]
        for a, b in pij.T:
            adj[int(a)].append(int(b))
            adj[int(b)].append(int(a))

    angles = []
    for j in range(n):
        neigh = adj[j]
        if len(neigh) < 2:
            continue
        pj = coords[j]
        for a in range(len(neigh)):
            i = neigh[a]
            vi = coords[i] - pj
            for b in range(a + 1, len(neigh)):
                k = neigh[b]
                vk = coords[k] - pj
                ang1 = _angle_between(vi, vk)
                if not np.isnan(ang1):
                    angles.append(ang1)
                ang2 = _angle_between(vk, vi)
                if not np.isnan(ang2):
                    angles.append(ang2)

    if len(angles) == 0:
        return np.empty((0,), dtype=np.float32)
    return np.asarray(angles, dtype=np.float32)


def _iter_samples_for_stats(zarr_path: Path):
    root = zarr.open(str(zarr_path), mode='r')
    if 'samples' not in root:
        raise ValueError(f"{zarr_path} has no 'samples' group.")
    g_samples = root['samples']
    for name in g_samples.group_keys():
        yield g_samples[name]


def compute_stats_for_split(zarr_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    split_name = zarr_path.stem

    pairs = []
    bond_len_all = []
    angle_all = []

    node_type_counter = Counter()
    bond_type_counter = Counter()
    none_bond_total = 0

    valency_dist = defaultdict(Counter)

    max_p, max_l = 0, 0
    num_samples = 0

    for g in _iter_samples_for_stats(zarr_path):
        num_samples += 1

        # pocket size
        n_pocket = int(g['holo']['coords'].shape[0])

        # ligand
        lig = g['lig']
        coords = lig['coords'][:].astype(np.float32)     # (N,3)
        atom_type = lig['atom_type'][:].astype(np.int64) # (N,)
        n_ligand = int(coords.shape[0])

        e = _load_ligand_edges_for_stats(lig)

        num_pairs_all = n_ligand * (n_ligand - 1) // 2
        if e['mode'] == 'dense':
            attr = e['attr']
            nb = int(np.sum(attr == 0))
            none_bonds = nb
            num_bonds_undirected = int(np.sum(attr > 0))
            for bt_id in attr[attr > 0].tolist():
                bond_type_counter[id2bond.get(int(bt_id), str(int(bt_id)))] += 1
        else:
            edge_list = e['edges_bidir']
            bond_type = e['bond_type']
            mask_uniq = edge_list[:, 0] < edge_list[:, 1]
            uniq_edges = edge_list[mask_uniq]
            uniq_btypes = bond_type[mask_uniq]
            num_bonds_undirected = int(uniq_edges.shape[0])
            none_bonds = num_pairs_all - num_bonds_undirected
            for bt in uniq_btypes.tolist():
                bond_type_counter[id2bond.get(int(bt), str(int(bt)))] += 1

        none_bond_total += none_bonds

        val = _compute_valency_generic(n_ligand, e)  # (N,)
        for a_idx, v in enumerate(val.tolist()):
            valency_dist[int(atom_type[a_idx])][int(v)] += 1

        d = _bond_lengths_generic(coords, e)
        if d.size > 0:
            bond_len_all.append(d)

        ang = _ligand_angles_generic(coords, e)
        if ang.size > 0:
            angle_all.append(ang)

        pairs.append((n_pocket, n_ligand))
        max_p = max(max_p, n_pocket)
        max_l = max(max_l, n_ligand)

        for t in atom_type.tolist():
            node_type_counter[int(t)] += 1

    H = np.zeros((max_p + 1, max_l + 1), dtype=np.int64)
    for p, l in pairs:
        H[p, l] += 1
    np.save(out_dir / f"{split_name}_ligand_pocket_node_size_distribution.npy", H)

    bond_lengths = (
        np.concatenate(bond_len_all, axis=0)
        if len(bond_len_all) else np.empty((0,), dtype=np.float32)
    )
    angles = (
        np.concatenate(angle_all, axis=0)
        if len(angle_all) else np.empty((0,), dtype=np.float32)
    )

    np.save(out_dir / f"{split_name}_ligand_bond_lengths.npy", bond_lengths)
    np.save(out_dir / f"{split_name}_ligand_angles.npy", angles)

    names_order = ["NONE", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
    assert bond2id["SINGLE"] == 1 and bond2id["DOUBLE"] == 2 \
           and bond2id["TRIPLE"] == 3 and bond2id["AROMATIC"] == 4

    edge_type_counts = np.zeros((5,), dtype=np.int64)
    edge_type_counts[0] = int(none_bond_total)
    edge_type_counts[1] = int(bond_type_counter.get("SINGLE", 0))
    edge_type_counts[2] = int(bond_type_counter.get("DOUBLE", 0))
    edge_type_counts[3] = int(bond_type_counter.get("TRIPLE", 0))
    edge_type_counts[4] = int(bond_type_counter.get("AROMATIC", 0))

    np.save(out_dir / f"{split_name}_ligand_edge_type_counts.npy", edge_type_counts)
    pd.DataFrame({
        "edge_type_id": [0, 1, 2, 3, 4],
        "edge_type_name": names_order,
        "count": edge_type_counts
    }).to_csv(out_dir / f"{split_name}_ligand_edge_type_counts.csv", index=False)

    if len(valency_dist) > 0:
        max_elem = max(valency_dist.keys())
        max_val = max((max(v.keys()) if len(v) else 0) for v in valency_dist.values())
        mat = np.zeros((max_elem + 1, max_val + 1), dtype=np.int64)
        rows = []
        for elem_idx, cnt in valency_dist.items():
            for val_k, c in cnt.items():
                mat[elem_idx, val_k] = c
                rows.append({"element_idx": elem_idx, "valency": val_k, "count": c})
        np.save(out_dir / f"{split_name}_ligand_atom_valency.npy", mat)
        pd.DataFrame(rows).sort_values(
            ["element_idx", "valency"]
        ).to_csv(out_dir / f"{split_name}_ligand_atom_valency.csv", index=False)
    else:
        np.save(out_dir / f"{split_name}_ligand_atom_valency.npy",
                np.zeros((0, 0), dtype=np.int64))
        pd.DataFrame(columns=["element_idx", "valency", "count"]).to_csv(
            out_dir / f"{split_name}_ligand_atom_valency.csv", index=False
        )

    assert len(node_type_counter) > 0
    max_idx = max(node_type_counter.keys())
    node_type_counts = np.zeros((max_idx + 1,), dtype=np.int64)
    for k, v in node_type_counter.items():
        node_type_counts[int(k)] = int(v)
    np.save(out_dir / f"{split_name}_ligand_node_type_counts.npy", node_type_counts)

    print(f"[Stats] {split_name}:")
    print(f"- samples={num_samples}, joint_hist_shape={H.shape}, nonzero_bins={(H > 0).sum()}")
    if H.sum() > 0:
        ps = np.argwhere(H > 0)
        print(f"- example bins (pocket,ligand)->count: "
              f"{[(int(p), int(l), int(H[p, l])) for p, l in ps[:5]]}")
    print(f"- bond_lengths: n={bond_lengths.size}, angles: n={angles.size}")
    print(f"- edge_types: {dict(bond_type_counter)}")


def compute_all_splits_stats(out_root: Path):
    stats_dir = out_root / "statistics"
    stats_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        zarr_path = out_root / f"{split}.zarr"
        if not zarr_path.exists():
            print(f"[Warn] missing {zarr_path}, skip")
            continue
        compute_stats_for_split(zarr_path, stats_dir)


def save_train_smiles(out_root: Path):
    train_zarr_path = out_root / "train.zarr"
    if not train_zarr_path.exists():
        print(f"[Warn] {train_zarr_path} not found, skip saving train SMILES.")
        return

    root = zarr.open(str(train_zarr_path), mode='r')

    if 'samples' not in root:
        raise ValueError(f"{train_zarr_path} has no 'samples' group.")

    g_samples = root['samples']
    smiles_list = []

    for name in g_samples.group_keys():
        g = g_samples[name]
        if 'lig' in g:
            smi = str(g['lig'].attrs.get('ligand_smiles', ''))
            if smi:
                smiles_list.append(smi)

    if not smiles_list:
        print("[Warn] No SMILES found in train.zarr, nothing saved.")
        return

    max_len = max(len(s) for s in smiles_list)
    smiles_arr = np.array(smiles_list, dtype=f'U{max_len}')

    out_path = out_root / "train_smiles.npy"
    np.save(str(out_path), smiles_arr)
    print(f"[Info] Saved {len(smiles_list)} training SMILES to {out_path}")


###############################################################################
# Ligand / Pocket / χ / Backbone / ESM
###############################################################################

def parse_pocket_atoms(pdb_path: str) -> Dict:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('S', pdb_path)

    pocket = parse_pocket_atoms_from_struct_or_residues(struct)

    return pocket


def extract_sequence_from_pdb(pdb_path: str) -> Tuple[str, List[Tuple[str, int, str]]]:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure('S', pdb_path)

    seqs, keys = extract_sequence_from_struct(struct)

    return seqs, keys


def build_sample(row: pd.Series, device: str,
                 datadir,
                 esm_embedder: ESMEmbedder,
                 atom_encoder: Dict[str, int]) -> Dict:
    datadir = Path(datadir)

    lig_rel = Path(row['ligand'])
    holo_rel = Path(row['holo_pocket10'])
    apo_rel = Path(row['apo_pocket10'])

    lig_path = (datadir / lig_rel).resolve()
    holo_path = (datadir / holo_rel).resolve()
    apo_path = (datadir / apo_rel).resolve()

    if not lig_path.is_file():
        raise FileNotFoundError(
            f"Ligand file not found: {lig_path} (from relative '{lig_rel}')"
        )
    if not holo_path.is_file():
        raise FileNotFoundError(
            f"Holo pocket file not found: {holo_path} (from relative '{holo_rel}')"
        )
    if not apo_path.is_file():
        raise FileNotFoundError(
            f"Apo pocket file not found: {apo_path} (from relative '{apo_rel}')"
        )

    # ------ Ligand ------
    lig = load_ligand_from_sdf_noH(lig_path, atom_encoder=atom_encoder)
    lig_halfedge_index, lig_halfedge_attr = build_ligand_halfedges_full_upper(
        lig['lig_edge_list'], lig['lig_bond_type'], lig['lig_num_node'])
    lig['lig_halfedge_index'] = lig_halfedge_index
    lig['lig_halfedge_attr'] = lig_halfedge_attr

    # ------ Pocket: holo / apo ------
    holo = parse_pocket_atoms(holo_path)
    apo = parse_pocket_atoms(apo_path)

    if len(holo['residue_keys']) != len(apo['residue_keys']):
        print("=== DEBUG residue mismatch ===")
        print("holo_path:", holo_path)
        print("apo_path :", apo_path)
        print("holo residue_keys:")
        for k, rt in zip(holo['residue_keys'], holo['residue_type']):
            print("  ", k, residue_list[int(rt)])
        print("apo residue_keys:")
        for k, rt in zip(apo['residue_keys'], apo['residue_type']):
            print("  ", k, residue_list[int(rt)])

        holo_set = set(holo['residue_keys'])
        apo_set = set(apo['residue_keys'])
        print("only in holo:", holo_set - apo_set)
        print("only in apo :", apo_set - holo_set)

        raise AssertionError("holo/apo residue count mismatch (debug printed above)")

    sc_coords, sc_mask, sc_to_atom = build_sidechain_heavy_targets(holo)
    holo['sc_heavy_target_coords'] = sc_coords
    holo['sc_heavy_mask'] = sc_mask
    holo['sc_heavy_to_atom_index'] = sc_to_atom

    assert len(holo['residue_keys']) == len(apo['residue_keys']), "holo/apo residue count mismatch"
    assert holo['residue_keys'] == apo['residue_keys'], "holo/apo residue_keys not aligned"
    assert np.array_equal(holo['pocket_atom_type'], apo['pocket_atom_type']), "holo/apo pocket_atom_type mismatch"
    assert np.array_equal(holo['pocket_atom2res_type'],
                          apo['pocket_atom2res_type']), "holo/apo pocket_atom2res_type mismatch"
    assert holo['atom2residue'].min() >= 0 and holo['atom2residue'].max() < len(holo['residue_keys'])
    assert apo['atom2residue'].min() >= 0 and apo['atom2residue'].max() < len(apo['residue_keys'])

    apo_backbone, apo_backbone_mask = extract_backbone_coords(apo)
    apo_backbone_frame = compute_local_frame(apo_backbone)

    holo_backbone, holo_backbone_mask = extract_backbone_coords(holo)
    holo_backbone_frame = compute_local_frame(holo_backbone)

    R_rel, t_rel = relative_backbone_transform(
        apo_backbone, holo_backbone,
        apo_backbone_frame, holo_backbone_frame
    )

    w_rel = so3_log_map(R_rel)  # (R,3), numpy float32

    holo_chi = compute_chis_for_pocket_numpy(holo)
    apo_chi = compute_chis_for_pocket_numpy(apo)

    R = holo['residue_type'].shape[0]
    chi_mask = holo_chi['chi_mask'].astype(bool)  # (R,4)
    assert chi_mask.shape == (R, 4)
    assert apo_chi['chi_mask'].shape == (R, 4)
    assert np.array_equal(chi_mask, apo_chi['chi_mask']), "holo/apo chi_mask not aligned"

    P_table = build_chi_period_table(holo['residue_type'])  # (R,4)
    k_table = (2.0 * np.pi) / np.clip(P_table, 1e-8, None)  # (R,4)
    P_flat = P_table.reshape(-1).astype(np.float32)
    k_flat = k_table.reshape(-1).astype(np.float32)

    holo_uv = chis_to_uv_np(holo_chi['chis'], k_table, chi_mask)  # (R,4,2)
    apo_uv = chis_to_uv_np(apo_chi['chis'], k_table, chi_mask)  # (R,4,2)

    holo_uv_flat = holo_uv.reshape(-1, 2).astype(np.float32)
    apo_uv_flat = apo_uv.reshape(-1, 2).astype(np.float32)
    chi_mask_flat = chi_mask.reshape(-1)

    holo_chi_flat = holo_chi['chis'].reshape(-1).astype(np.float32)
    apo_chi_flat = apo_chi['chis'].reshape(-1).astype(np.float32)

    chi_rel, chi_uv_rel = chis_rel_and_uv_np(
        holo_chis_np=holo_chi['chis'],
        apo_chis_np=apo_chi['chis'],
        k_table_np=k_table,
        chi_mask_np=chi_mask,
    )
    chi_rel_flat = chi_rel.reshape(-1).astype(np.float32)
    chi_uv_rel_flat = chi_uv_rel.reshape(-1, 2).astype(np.float32)

    holo.update(dict(
        chi_period=P_table.astype(np.float32),
        chi_k=k_table.astype(np.float32),
        chi_uv=holo_uv,  # (R,4,2)
        chi_flat_mask=chi_mask_flat,  # (R*4,)
        chi_uv_flat=holo_uv_flat,  # (R*4,2)
        chi_angle_flat=holo_chi_flat,  # (R*4,)

        chi_rel=chi_rel.astype(np.float32),  # (R,4)
        chi_rel_flat=chi_rel_flat,  # (R*4,)
        chi_uv_rel=chi_uv_rel.astype(np.float32),  # (R,4,2)
        chi_uv_rel_flat=chi_uv_rel_flat,  # (R*4,2)

        chi_period_flat=P_flat,
        chi_k_flat=k_flat,

        backbone_coords=holo_backbone,
        backbone_mask=holo_backbone_mask,
        backbone_frame=holo_backbone_frame,
        backbone_R_rel=R_rel,
        backbone_t_rel=t_rel,
        backbone_w_rel=w_rel,  # (R,3)
    ))
    apo.update(dict(
        chi_uv=apo_uv,
        chi_uv_flat=apo_uv_flat,
        chi_angle_flat=apo_chi_flat,
        backbone_coords=apo_backbone,
        backbone_mask=apo_backbone_mask,
        backbone_frame=apo_backbone_frame,
    ))

    # ------ ESM ------
    seq, residue_keys = extract_sequence_from_pdb(holo_path)
    if len(seq) == 0:
        raise ValueError("Empty sequence from holo_pocket")
    esm_res = esm_embedder.embed(seq)  # (L,1280)
    holo_esm_atom = map_residue_embedding_to_atoms(
        esm_res, residue_keys, holo['pocket_atom2res_keys']
    )

    lig_stem = lig_path.stem
    prot_from_lig = '_'.join(lig_stem.split('_')[:2])

    prot_from_row = '_'.join(str(row['protein_id']).split('_')[:2])

    assert prot_from_row == prot_from_lig, (
        f"Protein ID mismatch: from ligand '{lig_stem}' got '{prot_from_lig}', "
        f"but from row['protein_id'] got '{row['protein_id']}' (core '{prot_from_row}')"
    )

    atom14index = compute_atom14index(
        res_type=holo['residue_type'],
        atom_type=holo['pocket_atom_type'],
        atom2res=holo['atom2residue']
    )
    holo['atom14index'] = atom14index

    atom14_target, atom14_mask, atom14_to_atom = build_atom14_targets_and_map(holo)
    holo['atom14_target_coords'] = atom14_target
    holo['atom14_mask'] = atom14_mask
    holo['atom14_to_atom_index'] = atom14_to_atom

    sample = dict(
        protein_id=row['protein_id'],
        ligand_id=lig_stem,
        ligand=lig,
        holo=dict(
            pocket_coords=holo['pocket_coords'],
            pocket_atom_type=holo['pocket_atom_type'],
            pocket_atom2res_type=holo['pocket_atom2res_type'],
            pocket_atom2residue=holo['atom2residue'],
            pocket_res_type=holo['residue_type'],
            chis=holo_chi['chis'],
            chi_mask=holo_chi['chi_mask'],
            chi_period=holo['chi_period'],
            chi_k=holo['chi_k'],
            chi_uv=holo['chi_uv'],
            chi_flat_mask=holo['chi_flat_mask'],
            chi_uv_flat=holo['chi_uv_flat'],
            chi_angle_flat=holo['chi_angle_flat'],
            chi_period_flat=holo['chi_period_flat'],
            chi_k_flat=holo['chi_k_flat'],
            esm_atom=holo_esm_atom.astype(np.float32),
            atom14index=holo['atom14index'].astype(np.int64),
            atom14_target_coords=holo['atom14_target_coords'].astype(np.float32),
            atom14_mask=holo['atom14_mask'],
            atom14_to_atom_index=holo['atom14_to_atom_index'],
            sc_heavy_target_coords=holo['sc_heavy_target_coords'].astype(np.float32),
            sc_heavy_mask=holo['sc_heavy_mask'],
            sc_heavy_to_atom_index=holo['sc_heavy_to_atom_index'],
            backbone_coords=holo['backbone_coords'],
            backbone_mask=holo['backbone_mask'],
            backbone_frame=holo['backbone_frame'],
            backbone_R_rel=holo['backbone_R_rel'],
            backbone_t_rel=holo['backbone_t_rel'],
            backbone_w_rel=holo['backbone_w_rel'],

            chi_rel=holo['chi_rel'],
            chi_rel_flat=holo['chi_rel_flat'],
            chi_uv_rel=holo['chi_uv_rel'],
            chi_uv_rel_flat=holo['chi_uv_rel_flat'],


        ),
        apo=dict(
            pocket_coords=apo['pocket_coords'],
            chis=apo_chi['chis'],
            chi_uv=apo['chi_uv'],
            chi_uv_flat=apo['chi_uv_flat'],
            chi_angle_flat=apo['chi_angle_flat'],
            backbone_coords=apo['backbone_coords'],
            backbone_mask=apo['backbone_mask'],
            backbone_frame=apo['backbone_frame'],
        ),
        meta=dict(
            holo_residue_keys=holo['residue_keys'],
            holo_atom2res_keys=holo['pocket_atom2res_keys'],
            holo_chain=row.get('chain_id', ''),  # 虽然不再用 chain_id，但保留元信息
            ligand_path=row['ligand'],
            holo_pocket_path=row['holo_pocket10'],
            apo_pocket_path=row['apo_pocket10'],
        )
    )
    return sample


def process_by_split(df_split: pd.DataFrame,
                     args,
                     out_root: Path,
                     split_name: str,
                     device: str = 'cpu',
                     esm_model_name: str = 'esm2_t33_650M_UR50D',
                     esm_chunk_atoms: int = 512):
    esm_embedder = ESMEmbedder(device=device, model_name=esm_model_name)
    atom_encoder = dataset_params['crossdocked']['atom_encoder']

    # all_failed_rows = []

    sub = df_split.reset_index(drop=True)
    sp = split_name

    split_failed_rows: List[Dict[str, Any]] = []
    samples_ok = []
    print(f"Processing split={sp}, num_samples={len(sub)}")

    pbar = tqdm(sub.itertuples(index=False), total=len(sub), desc=f'build {sp}')
    err_count = 0
    for row in pbar:
        row = row._asdict() if hasattr(row, '_asdict') else row
        row = pd.Series(row)
        pid = row.get('protein_id', '?')
        try:
            sample = build_sample(row,
                                  datadir=args.datadir,
                                  device=device,
                                  esm_embedder=esm_embedder,
                                  atom_encoder=atom_encoder)
            samples_ok.append(sample)
        except Exception as e:
            err_count += 1
            pbar.set_postfix({'failed': err_count, 'last_err': type(e).__name__})
            print("\n[Error] build_sample failed")
            print(f"  protein_id: {pid}")
            print(f"  split     : {sp}")
            print(f"  ligand    : {row.get('ligand', '')}")
            print(f"  holo_pock.: {row.get('holo_pocket10', '')}")
            print(f"  apo_pocket: {row.get('apo_pocket10', '')}")
            print(f"  holo_chain: {row.get('holo_chain', '')}")
            print(f"  chain_id  : {row.get('chain_id', '')}")
            print(f"  error     : {repr(e)}")
            print("  traceback:")
            traceback.print_exc()

            split_failed_rows.append({
                'protein_id': pid,
                'split': sp,
                'ligand': row.get('ligand', ''),
                'holo_pocket': row.get('holo_pocket10', ''),
                'apo_pocket': row.get('apo_pocket10', ''),
                'holo_chain': row.get('holo_chain', ''),
                'chain_id': row.get('chain_id', ''),
                'error': str(e)
            })

    # 正常保存本 split 的成功样本
    if len(samples_ok) > 0:
        samples_ok, dup_df = dedup_samples_by_ligand_id(samples_ok)
        if not dup_df.empty:
            dup_csv = out_root / f'duplicates_{sp}.csv'
            dup_df.to_csv(dup_csv, index=False, encoding='utf-8')
            print(f"[Warning] Found {dup_df['ligand_id'].nunique()} ligand_id with duplicates "
                  f"(total duplicate rows={len(dup_df)}). Saved to {dup_csv}")

        # 1) Zarr 版
        out_zarr = out_root / f"{sp}.zarr"
        save_split_zarr(samples_ok, Path(out_zarr), split_name=sp,
                        overwrite=True, esm_chunk_atoms=esm_chunk_atoms)

        # 2) NumPy 版
        save_split_numpy(samples_ok, out_root, split_name=sp, overwrite=True)
    else:
        print(f"[Warning] No successful samples for split={sp}, skip saving.")

    if split_failed_rows:
        df_failed_sp = pd.DataFrame(split_failed_rows)
        out_csv_sp = out_root / f'failed_samples_{sp}.csv'
        df_failed_sp.to_csv(out_csv_sp, index=False, encoding='utf-8')
        print(f"[Warning] {len(split_failed_rows)} samples failed in split={sp}. Saved to {out_csv_sp}")
        # all_failed_rows.extend(split_failed_rows)
    else:
        print(f"[Info] All samples succeeded for split={sp}.")

    # 返回本 split 的失败行，由 main() 统一汇总
    return split_failed_rows



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', type=Path, required=True,
                        help='directory containing train_pairs.csv / val_pairs.csv / test_pairs.csv')
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--esm_model', type=str, default='esm2_t33_650M_UR50D')
    parser.add_argument('--esm_chunk_atoms', type=int, default=512,
                        help='esm_atom row-chunk size for Zarr')
    parser.add_argument('--random_seed', type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)

    datadir = Path(args.datadir)

    split_files = {
        'train': datadir / 'train_pairs.filtered_-5vina.csv',
        'val': datadir / 'val_pairs.filtered_-5vina.csv',
        'test': datadir / 'test_pairs.filtered_-5vina.csv',
    }

    split_dfs: Dict[str, pd.DataFrame] = {}
    for split_name, csv_path in split_files.items():
        if not csv_path.exists():
            raise FileNotFoundError(f"{split_name}_pairs file not found: {csv_path}")

        print(f"[Info] Reading {split_name} pairs from {csv_path}")
        if csv_path.suffix.lower() in ('.tsv', '.tab'):
            df_split = pd.read_csv(csv_path, sep="\t")
        else:
            df_split = pd.read_csv(csv_path)

        df_split['split'] = split_name

        needed_cols = ['protein_id', 'ligand',
                       'holo_pocket10', 'apo_pocket10',
                       'smiles']
        miss = [c for c in needed_cols if c not in df_split.columns]
        if miss:
            raise ValueError(f"[{split_name}] Missing required columns: {miss}")

        split_dfs[split_name] = df_split

    df_all = pd.concat(split_dfs.values(), ignore_index=True)

    if df_all['smiles'].isna().any():
        bad = df_all[df_all['smiles'].isna()]
        out_bad = out_root / "missing_smiles_rows.csv"
        bad.to_csv(out_bad, index=False)
        raise ValueError(
            f"Found {len(bad)} rows with missing SMILES. "
            f"Details saved to {out_bad}"
        )

    if (df_all['smiles'].astype(str).str.strip() == "").any():
        bad = df_all[df_all['smiles'].astype(str).str.strip() == ""]
        out_bad = out_root / "empty_smiles_rows.csv"
        bad.to_csv(out_bad, index=False)
        raise ValueError(
            f"Found {len(bad)} rows with empty SMILES strings. "
            f"Details saved to {out_bad}"
        )

    df_sm = df_all.copy()
    grp = df_sm.groupby('smiles')['split'].nunique()
    conflict_smiles = grp[grp > 1].index.tolist()

    if conflict_smiles:
        print(f"[Error] Detected {len(conflict_smiles)} SMILES appearing in multiple splits!")
        df_conf = df_sm[df_sm['smiles'].isin(conflict_smiles)].copy()
        out_conf = out_root / "smiles_conflict_across_splits.csv"
        df_conf.to_csv(out_conf, index=False)
        raise RuntimeError(
            f"SMILES mutual exclusivity violated across splits. "
            f"Details saved to {out_conf}"
        )
    else:
        print("[Info] SMILES are mutually exclusive across train/val/test (sanity check passed).")
    # =====================================================

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    all_failed_rows: List[Dict[str, Any]] = []

    for split_name in ['train', 'val', 'test']:
        df_split = split_dfs[split_name]

        split_failed_rows = process_by_split(
            df_split=df_split,
            args=args,
            out_root=out_root,
            split_name=split_name,
            device=device,
            esm_model_name=args.esm_model,
            esm_chunk_atoms=args.esm_chunk_atoms
        )
        all_failed_rows.extend(split_failed_rows)

    if all_failed_rows:
        df_failed_all = pd.DataFrame(all_failed_rows)
        out_csv_all = out_root / 'failed_samples_all.csv'
        df_failed_all.to_csv(out_csv_all, index=False, encoding='utf-8')
        print(f"[Summary] Total failed samples across all splits: {len(all_failed_rows)}. "
              f"Saved to {out_csv_all}")
    else:
        print("[Summary] No failed samples across all splits.")


    compute_all_splits_stats(out_root=out_root)

    save_train_smiles(out_root)

    print("Finished.")


if __name__ == '__main__':
    main()
