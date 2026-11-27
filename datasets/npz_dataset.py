import copy
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils.constants import INT_TYPE, FLOAT_TYPE, BOOL_TYPE
from utils.protein_utils import modulo_with_wrapped_range
from utils.so3 import so3_log_map


class NPZDataset(Dataset):

    def __init__(
        self,
        np_root: str | Path,
        split: str,               # 'train' / 'val' / 'test'

        scale_coord_std,
        torsion_in_uv_domain,

        pocket_motion_mode='full',
    ):
        self.np_root = Path(np_root)
        self.split = split
        self.torsion_in_uv_domain = torsion_in_uv_domain

        self.pocket_motion_mode = pocket_motion_mode

        self.scale_coord_std = torch.tensor(float(scale_coord_std), dtype=FLOAT_TYPE)

        split_dir = self.np_root / f"{split}_np"
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split dir not found: {split_dir}")

        index_path = split_dir / "index.csv"
        if not index_path.is_file():
            raise FileNotFoundError(f"index.csv not found in {split_dir}")

        df_index = pd.read_csv(index_path)

        # Only for debug
        df_index = df_index[:10]

        print(f"[Info] Indexing {split} npz samples from {split_dir} ...")

        self.sample_paths = []
        for _, row in df_index.iterrows():
            npz_file = row["npz_file"]
            npz_path = split_dir / npz_file
            if not npz_path.is_file():
                raise FileNotFoundError(f"npz file not found: {npz_path}")
            self.sample_paths.append((npz_path, row["ligand_id"]))

        print(f"[Info] Loaded {len(self.sample_paths)} {split} samples.")

    def __len__(self) -> int:
        return len(self.sample_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        npz_path, ligand_id = self.sample_paths[idx]

        with np.load(npz_path, allow_pickle=False) as arr:
            # ========= ligand =========
            lig_coords = torch.from_numpy(arr["lig_coords"]).to(FLOAT_TYPE)  # (N_l,3)
            lig_atom_type = torch.from_numpy(arr["lig_atom_type"]).to(INT_TYPE)
            lig_halfedge_index = torch.from_numpy(arr["lig_halfedge_index"]).to(INT_TYPE)  # (2,E)
            lig_halfedge_attr = torch.from_numpy(arr["lig_halfedge_attr"]).to(INT_TYPE)  # (E,)
            lig_num_node = lig_coords.shape[0]
            lig_num_halfedge = lig_halfedge_attr.shape[0]

            # ========= protein pocket: holo & apo (atom level) =========
            holo_coords = torch.from_numpy(arr["holo_coords"]).to(FLOAT_TYPE)  # (N_p,3)

            if self.pocket_motion_mode == 'fixed':
                apo_coords = torch.from_numpy(arr["holo_coords"]).to(FLOAT_TYPE)  # (N_p,3)
            else:
                apo_coords = torch.from_numpy(arr["apo_coords"]).to(FLOAT_TYPE)  # (N_p,3)

            pocket_atom_type = torch.from_numpy(arr["holo_atom_type"]).to(INT_TYPE)  # (N_p,)
            pocket_atom2res_type = torch.from_numpy(arr["holo_atom2res_type"]).to(INT_TYPE)  # (N_p,)
            pocket_atom2residue = torch.from_numpy(arr["holo_atom2residue"]).to(INT_TYPE)  # (N_p,)
            pocket_residue_type = torch.from_numpy(arr["holo_res_type"]).to(INT_TYPE)  # (R,)
            pocket_atom14index = torch.from_numpy(arr["holo_atom14index"]).to(INT_TYPE)  # (N_p,)

            pocket_num_node = holo_coords.shape[0]
            pocket_num_residue = pocket_residue_type.shape[0]

            pocket_esm_atom = torch.from_numpy(arr["holo_esm_atom"]).to(FLOAT_TYPE)  # (N_p,1280)

            if self.pocket_motion_mode == 'fixed':
                apo_backbone_coords = torch.from_numpy(arr["holo_backbone_coords"]).to(FLOAT_TYPE)  # (R,4,3)
                # apo_backbone_mask = torch.from_numpy(arr["holo_backbone_mask"]).to(BOOL_TYPE)  # (R,4)
                apo_backbone_frame = torch.from_numpy(arr["holo_backbone_frame"]).to(FLOAT_TYPE)  # (R,3,3)
                backbone_R_rel = torch.zeros_like(torch.from_numpy(arr["holo_backbone_R_rel"]).to(FLOAT_TYPE))  # (R,3,3)
                backbone_t_rel = torch.zeros_like(torch.from_numpy(arr["holo_backbone_t_rel"]).to(FLOAT_TYPE))  # (R,3)
            else:
                apo_backbone_coords = torch.from_numpy(arr["apo_backbone_coords"]).to(FLOAT_TYPE)  # (R,4,3)
                # apo_backbone_mask = torch.from_numpy(arr["apo_backbone_mask"]).to(BOOL_TYPE)  # (R,4)
                apo_backbone_frame = torch.from_numpy(arr["apo_backbone_frame"]).to(FLOAT_TYPE)  # (R,3,3)
                # np.matmul(holo_backbone_frame, np.transpose(apo_backbone_frame, (0, 2, 1)))
                backbone_R_rel = torch.from_numpy(arr["holo_backbone_R_rel"]).to(FLOAT_TYPE)  # (R,3,3)
                # holo_CA - apo_CA
                backbone_t_rel = torch.from_numpy(arr["holo_backbone_t_rel"]).to(FLOAT_TYPE)  # (R,3)

            # ========= chis =========
            holo_chis = torch.from_numpy(arr["holo_chis"]).to(FLOAT_TYPE)  # (R,4)

            if self.pocket_motion_mode == 'fixed':
                apo_chis = torch.from_numpy(arr["holo_chis"]).to(FLOAT_TYPE)  # (R,4)
            else:
                apo_chis = torch.from_numpy(arr["apo_chis"]).to(FLOAT_TYPE)  # (R,4)

            holo_chi_mask = torch.from_numpy(arr["holo_chi_mask"]).to(BOOL_TYPE)  # (R,4)

            if "holo_chi_period" in arr and "holo_chi_k_flat" in arr:
                pocket_chi_period = torch.from_numpy(
                    arr["holo_chi_period"]
                ).to(FLOAT_TYPE)  # (R,4)
                pocket_chi_k_flat = torch.from_numpy(
                    arr["holo_chi_k_flat"]
                ).to(FLOAT_TYPE)  # (R*4,)
            else:
                pocket_chi_period = None
                pocket_chi_k_flat = None

        sample: Dict[str, Any] = {
            "name": ligand_id,

            # ligand
            "ligand_coords": lig_coords,
            "ligand_atom_type": lig_atom_type,
            "ligand_halfedge_index": lig_halfedge_index,
            "ligand_halfedge_attr": lig_halfedge_attr,
            "ligand_num_node": torch.tensor(lig_num_node, dtype=INT_TYPE),
            "ligand_num_halfedge": torch.tensor(lig_num_halfedge, dtype=INT_TYPE),

            # pocket atom-level
            "holo_pocket_coords": holo_coords,
            "apo_pocket_coords": apo_coords,
            "pocket_atom_type": pocket_atom_type,
            "pocket_atom2res_type": pocket_atom2res_type,
            "pocket_atom2residue": pocket_atom2residue,
            "pocket_residue_type": pocket_residue_type,
            "pocket_atom14index": pocket_atom14index,
            "pocket_num_node": torch.tensor(pocket_num_node, dtype=INT_TYPE),
            "pocket_num_residue": torch.tensor(pocket_num_residue, dtype=INT_TYPE),

            "pocket_esm_atom": pocket_esm_atom,

            # backbone residue-level
            # "holo_backbone_coords": holo_backbone_coords,
            # "holo_backbone_mask": holo_backbone_mask,
            # "holo_backbone_frame": holo_backbone_frame,
            "apo_backbone_coords": apo_backbone_coords,
            # "apo_backbone_mask": apo_backbone_mask,
            "apo_backbone_frame": apo_backbone_frame,

            "backbone_R_rel": backbone_R_rel,
            "backbone_t_rel": backbone_t_rel,

            # chis
            "pocket_holo_chis": holo_chis,
            "pocket_apo_chis": apo_chis,
            "pocket_chi_mask": holo_chi_mask,
        }

        if pocket_chi_period is not None:
            sample["pocket_chi_period"] = pocket_chi_period  # (R,4)
            sample["pocket_chi_k_flat"] = pocket_chi_k_flat  # (R*4,)

        _center = sample["apo_pocket_coords"].mean(dim=0, keepdim=True)  # (1,3)
        for k in ["ligand_coords",
                  "holo_pocket_coords", "apo_pocket_coords",
                  "apo_backbone_coords"
                  ]:
            sample[k] = sample[k] - _center

        sample["apo_center"] = _center.squeeze(0)  # (3,)

        c = self.scale_coord_std
        for k in ["ligand_coords",
                  "holo_pocket_coords", "apo_pocket_coords",
                  "apo_backbone_coords"
                  ]:
            sample[k] = sample[k] / c

        sample["backbone_t_rel"] = sample["backbone_t_rel"] / c

        sample["data_index"] = torch.tensor([idx], dtype=INT_TYPE)

        assert (sample["apo_pocket_coords"].mean(dim=0).abs() < 1e-3).all()

        sample["pocket_holo_chis"] = sample["pocket_holo_chis"].masked_fill(
            ~sample["pocket_chi_mask"], 0.0
        )
        sample["pocket_apo_chis"] = sample["pocket_apo_chis"].masked_fill(
            ~sample["pocket_chi_mask"], 0.0
        )

        return sample

    @staticmethod
    def get_ligand_and_pocket(data):
        mask_lig = data['ligand_atom_mask']

        lig = {
            'lig_coord': {
                '0': data['ligand_coords'],
            },
            'lig_node_real': {
                '0':
                    data['ligand_atom_type'],
            },
            'lig_halfedge_real': {
                '0':
                    data['ligand_halfedge_attr'],
            },
            'mask': {
                'lig_coord': mask_lig,
                'lig_translation': torch.arange(len(data['ligand_num_node'])),
                'lig_node': mask_lig,
                'lig_halfedge': data['ligand_halfedge_mask'],
            },
            'halfedge_index': data['ligand_halfedge_index'],
            'node_size': data['ligand_num_node'],
            'halfedge_size': data['ligand_num_halfedge'],
        }

        # ---------- Protein pocket: atom-level ----------
        rec = {
            'rec_node': {
                'T': data['pocket_atom_attr'],
            },

            'rec_coord': {
                '0': data['holo_pocket_coords'],
                'T': data['apo_pocket_coords'],

            },

            'mask': {
                'rec_node': data['pocket_atom_mask'],
                'rec_residue': data['pocket_residue_mask'],
                'rec_chi': data["pocket_chi_mask"]
            },
            'num_residue': data['pocket_num_residue'],
            'atom_type': data['pocket_atom_type'],
            'atom2residue': data['pocket_atom2residue'],
            'residue_type': data['pocket_residue_type'],
            'atom14index': data['pocket_atom14index'],
            'node_size': data['pocket_num_node'],
        }

        backbone_R_apo = data["apo_backbone_frame"]  # [R,3,3]
        backbone_R_rel = data["backbone_R_rel"]  # [R,3,3]
        backbone_t_rel = data["backbone_t_rel"]  # [R,3]

        rec["rec_backbone_rotation"] = {
            "T": backbone_R_apo,
        }

        apo_backbone_coords = data["apo_backbone_coords"]  # [R,4,3]
        CA_T = apo_backbone_coords[:, 1, :]
        rec["rec_backbone_translation"] = {
            "T": CA_T,
        }

        backbone_w_rel = so3_log_map(backbone_R_rel.to(torch.float64)).to(backbone_R_rel.dtype)  # [R,3]

        rec["rec_backbone_rotation_delta"] = {
            "0": backbone_w_rel,
            "T": torch.zeros_like(backbone_w_rel),
        }
        rec["rec_backbone_translation_delta"] = {
            "0": backbone_t_rel,
            "T": torch.zeros_like(backbone_t_rel)
        }

        # ----------  Torsion DOF ----------
        chi_apo = data["pocket_apo_chis"]  # [R,4]
        chi_holo = data["pocket_holo_chis"]  # [R,4]

        chi_k_flat = data["pocket_chi_k_flat"]  # [R*4]
        chi_k = chi_k_flat.view(-1, 4)

        chi_delta = modulo_with_wrapped_range(chi_holo - chi_apo, chi_k)  # [R,4]

        rec["chi_k"] = chi_k_flat

        rec["rec_chi_delta"] = {
            "0": chi_delta,
            "T": torch.zeros_like(chi_delta),
        }

        rec["rec_chi_real"] = {
            "0": chi_holo,
            "T": chi_apo,
        }
        return lig, rec

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        B = len(batch)

        def cat_key(key: str, dim: int = 0):
            if key not in batch[0]:
                return
            vals = [x[key] for x in batch]
            if isinstance(vals[0], torch.Tensor):
                out[key] = torch.cat(vals, dim=dim)
            else:
                out[key] = vals

        lig_counts = [int(x["ligand_num_node"]) for x in batch]
        pocket_atom_counts = [int(x["pocket_num_node"]) for x in batch]
        pocket_res_counts = [int(x["pocket_num_residue"]) for x in batch]

        lig_offsets = torch.tensor([0] + list(np.cumsum(lig_counts)[:-1]), dtype=INT_TYPE)
        pocket_atom_offsets = torch.tensor(
            [0] + list(np.cumsum(pocket_atom_counts)[:-1]), dtype=INT_TYPE
        )
        pocket_res_offsets = torch.tensor(
            [0] + list(np.cumsum(pocket_res_counts)[:-1]), dtype=INT_TYPE
        )

        for key in [
            "name",
            "ligand_coords", "ligand_atom_type",
            "holo_pocket_coords", "apo_pocket_coords",
            "pocket_atom_type", "pocket_atom2res_type", "pocket_atom2residue",
            "pocket_residue_type", "pocket_atom14index",
            "pocket_esm_atom",
            "pocket_holo_chis", "pocket_apo_chis", "pocket_chi_mask",
            # "holo_backbone_coords",
            # "holo_backbone_mask", "holo_backbone_frame",
            "apo_backbone_coords",
            # "apo_backbone_mask",
            "apo_backbone_frame",
            "backbone_R_rel", "backbone_t_rel",
            "apo_center",
            "data_index",
            "pocket_chi_k_flat"

        ]:
            cat_key(key, dim=0)

        for key in ['ligand_num_node', 'ligand_num_halfedge',
                    'pocket_num_node', 'pocket_num_residue']:
            if key in batch[0]:
                out[key] = torch.tensor([int(x[key]) for x in batch])

        he_indices = [x["ligand_halfedge_index"] for x in batch]  # [2,E_i]
        he_attrs = [x["ligand_halfedge_attr"] for x in batch]     # [E_i]
        he_list = []
        he_masks = []
        for k, (idx2, attr2, n) in enumerate(zip(he_indices, he_attrs, lig_counts)):
            off = lig_offsets[k]
            he_list.append(idx2 + off)  # shift node indices
            he_masks.append(torch.full((attr2.shape[0],), k, dtype=INT_TYPE))
        out["ligand_halfedge_index"] = torch.cat(he_list, dim=1)
        out["ligand_halfedge_attr"] = torch.cat(he_attrs, dim=0)
        out["ligand_halfedge_mask"] = torch.cat(he_masks, dim=0)

        out["ligand_atom_mask"] = torch.cat(
            [torch.full((n,), k, dtype=INT_TYPE) for k, n in enumerate(lig_counts)],
            dim=0,
        )
        out["pocket_atom_mask"] = torch.cat(
            [torch.full((n,), k, dtype=INT_TYPE) for k, n in enumerate(pocket_atom_counts)],
            dim=0,
        )
        out["pocket_residue_mask"] = torch.cat(
            [torch.full((n,), k, dtype=INT_TYPE) for k, n in enumerate(pocket_res_counts)],
            dim=0,
        )

        atom2res_local = out["pocket_atom2residue"]
        atom2res_global = torch.zeros_like(atom2res_local)
        for k in range(B):
            a0 = pocket_atom_offsets[k].item()
            a1 = a0 + pocket_atom_counts[k]
            r_off = pocket_res_offsets[k].item()
            atom2res_global[a0:a1] = atom2res_local[a0:a1] + r_off
        out["pocket_atom2residue"] = atom2res_global

        out["pocket_atom_attr"] = torch.cat(
            [
                out["pocket_atom_type"].unsqueeze(1).to(FLOAT_TYPE),
                out["pocket_atom2res_type"].unsqueeze(1).to(FLOAT_TYPE),
                out["pocket_esm_atom"],
            ],
            dim=1,
        )

        lig, rec = NPZDataset.get_ligand_and_pocket(out)

        return (lig, rec)
