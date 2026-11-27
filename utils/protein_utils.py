import torch
import numpy as np
import math
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple
import MDAnalysis as mda
from typing import Iterable, List, Tuple, Dict, Set, Optional
from MDAnalysis.lib.distances import distance_array


AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY",
    "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL",
}

# 3-letter → 1-letter
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def is_standard_aa(res) -> bool:
    return res.resname.strip().upper() in AA3




res_atom_name_vocab = {
    "C": 0, "CA": 1, "CB": 2, "CD": 3, "CD1": 4, "CD2": 5, "CE": 6, "CE1": 7, "CE2": 8,
    "CE3": 9, "CG": 10, "CG1": 11, "CG2": 12, "CH2": 13, "CZ": 14, "CZ2": 15, "CZ3": 16,
    "N": 17, "ND1": 18, "ND2": 19, "NE": 20, "NE1": 21, "NE2": 22, "NH1": 23, "NH2": 24,
    "NZ": 25, "O": 26, "OD1": 27, "OD2": 28, "OE1": 29, "OE2": 30, "OG": 31, "OG1": 32,
    "OH": 33, "OXT": 34, "SD": 35, "SG": 36
}

residue_list = [
    "GLY", "ALA", "SER", "PRO", "VAL", "THR", "CYS", "ILE", "LEU", "ASN",
    "ASP", "GLN", "LYS", "GLU", "MET", "HIS", "PHE", "ARG", "TYR", "TRP"
]

residue_vocab = {res: i for i, res in enumerate(residue_list)}

restype_name_to_atom14_names = {
    "ALA": ["N", "CA", "C", "O", "CB", "", "", "", "", "", "", "", "", ""],
    "ARG": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "", "", ""],
    "ASN": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", "", "", "", "", "", ""],
    "ASP": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2", "", "", "", "", "", ""],
    "CYS": ["N", "CA", "C", "O", "CB", "SG", "", "", "", "", "", "", "", ""],
    "GLN": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2", "", "", "", "", ""],
    "GLU": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", "", "", "", "", ""],
    "GLY": ["N", "CA", "C", "O", "", "", "", "", "", "", "", "", "", ""],
    "HIS": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2", "", "", "", ""],
    "ILE": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1", "", "", "", "", "", ""],
    "LEU": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "", "", "", "", "", ""],
    "LYS": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ", "", "", "", "", ""],
    "MET": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE", "", "", "", "", "", ""],
    "PHE": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "", "", ""],
    "PRO": ["N", "CA", "C", "O", "CB", "CG", "CD", "", "", "", "", "", "", ""],
    "SER": ["N", "CA", "C", "O", "CB", "OG", "", "", "", "", "", "", "", ""],
    "THR": ["N", "CA", "C", "O", "CB", "OG1", "CG2", "", "", "", "", "", "", ""],
    "TRP": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "", ""],
    "VAL": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "", "", "", "", "", "", ""],
    # "UNK": ["", "", "", "", "", "", "", "", "", "", "", "", "", ""],
}

chi_angles_atoms = {
    'ALA': [],
    # Chi5 in arginine is always 0 +- 5 degrees, so ignore it.
    'ARG': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD'],
            ['CB', 'CG', 'CD', 'NE'], ['CG', 'CD', 'NE', 'CZ']],
    'ASN': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'OD1']],
    'ASP': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'OD1']],
    'CYS': [['N', 'CA', 'CB', 'SG']],
    'GLN': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD'],
            ['CB', 'CG', 'CD', 'OE1']],
    'GLU': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD'],
            ['CB', 'CG', 'CD', 'OE1']],
    'GLY': [],
    'HIS': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'ND1']],
    'ILE': [['N', 'CA', 'CB', 'CG1'], ['CA', 'CB', 'CG1', 'CD1']],
    'LEU': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD1']],
    'LYS': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD'],
            ['CB', 'CG', 'CD', 'CE'], ['CG', 'CD', 'CE', 'NZ']],
    'MET': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'SD'],
            ['CB', 'CG', 'SD', 'CE']],
    'PHE': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD1']],
    'PRO': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD']],
    'SER': [['N', 'CA', 'CB', 'OG']],
    'THR': [['N', 'CA', 'CB', 'OG1']],
    'TRP': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD1']],
    'TYR': [['N', 'CA', 'CB', 'CG'], ['CA', 'CB', 'CG', 'CD1']],
    'VAL': [['N', 'CA', 'CB', 'CG1']],
}


BACKBONE_NAMES = {"N", "CA", "C", "O", "OXT"}
standard_res_bond_pairs = {
    'GENERIC_BACKBONE': [
        ('N', 'CA'),
        ('CA', 'C'),
        ('C', 'O'),
        ('C', 'OXT'),
    ],
    'ALA': [('CA', 'CB')],
    'ARG': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'), ('CD', 'NE'), ('NE', 'CZ'), ('CZ', 'NH1'), ('CZ', 'NH2')],
    'ASN': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'OD1'), ('CG', 'ND2')],
    'ASP': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'OD1'), ('CG', 'OD2')],
    'CYS': [('CA', 'CB'), ('CB', 'SG')],
    'GLN': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'), ('CD', 'OE1'), ('CD', 'NE2')],
    'GLU': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'), ('CD', 'OE1'), ('CD', 'OE2')],
    'GLY': [],
    'HIS': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'ND1'), ('CG', 'CD2'), ('ND1', 'CE1'), ('CD2', 'NE2'), ('CE1', 'NE2')],
    'ILE': [('CA', 'CB'), ('CB', 'CG1'), ('CB', 'CG2'), ('CG1', 'CD1')],
    'LEU': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'), ('CG', 'CD2')],
    'LYS': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'), ('CD', 'CE'), ('CE', 'NZ')],
    'MET': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'SD'), ('SD', 'CE')],
    'PHE': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'), ('CG', 'CD2'), ('CD1', 'CE1'), ('CD2', 'CE2'), ('CE1', 'CZ'),
            ('CE2', 'CZ')],
    'PRO': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD'), ('CD', 'N')],
    'SER': [('CA', 'CB'), ('CB', 'OG')],
    'THR': [('CA', 'CB'), ('CB', 'OG1'), ('CB', 'CG2')],
    'TRP': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'), ('CG', 'CD2'), ('CD1', 'NE1'), ('CD2', 'CE2'), ('CE2', 'NE1'),
            ('CD2', 'CE3'), ('CE2', 'CZ2'), ('CE3', 'CZ3'), ('CZ2', 'CH2'), ('CZ3', 'CH2')],
    'TYR': [('CA', 'CB'), ('CB', 'CG'), ('CG', 'CD1'), ('CG', 'CD2'), ('CD1', 'CE1'), ('CD2', 'CE2'), ('CE1', 'CZ'),
            ('CE2', 'CZ'), ('CZ', 'OH')],
    'VAL': [('CA', 'CB'), ('CB', 'CG1'), ('CB', 'CG2')],
}

restype_atom14_index_map = -torch.ones((len(residue_list), 37),
                                       dtype=torch.long
                                       )
for i_resi, resi_name3 in enumerate(residue_list):
    for value, name in enumerate(restype_name_to_atom14_names[resi_name3]):
        if name in res_atom_name_vocab:
            restype_atom14_index_map[i_resi][res_atom_name_vocab[name]] = value

chi_atom37_index_map = -torch.ones((len(residue_list), 4, 4),
                                   dtype=torch.long
                                   )
chi_atom14_index_map = -torch.ones((len(residue_list), 4, 4),
                                   dtype=torch.long
                                   )
for i_resi, resi_name3 in enumerate(residue_list):
    chi_angles_atoms_i = chi_angles_atoms[resi_name3]
    for j_chi, atoms in enumerate(chi_angles_atoms_i):
        for k_atom, atom in enumerate(atoms):
            chi_atom37_index_map[i_resi][j_chi][k_atom] = res_atom_name_vocab[atom]
            chi_atom14_index_map[i_resi][j_chi][k_atom] = restype_atom14_index_map[i_resi][res_atom_name_vocab[atom]]

# Angle Symmetry, same with alphafold
chi_pi_periodic_dict = {
    "ALA": [False, False, False, False],
    "ARG": [False, False, False, False],
    "ASN": [False, False, False, False],
    "ASP": [False, True, False, False],  # χ2
    "CYS": [False, False, False, False],
    "GLN": [False, False, False, False],
    "GLU": [False, False, True, False],  # χ3
    "GLY": [False, False, False, False],
    "HIS": [False, False, False, False],
    "ILE": [False, False, False, False],
    "LEU": [False, False, False, False],
    "LYS": [False, False, False, False],
    "MET": [False, False, False, False],
    "PHE": [False, True, False, False],  # χ2
    "PRO": [False, False, False, False],
    "SER": [False, False, False, False],
    "THR": [False, False, False, False],
    "TRP": [False, False, False, False],
    "TYR": [False, True, False, False],  # χ2
    "VAL": [False, False, False, False],
}

chi_pi_periodic = [chi_pi_periodic_dict[res_name] for res_name in residue_list]


def get_atom14_position(residue_type, atom2residue, atom_name, num_residue, node_position):
    """
    Get the position of 14 atoms for each residue
    Args:
        protein: Protein object
        node_position: (num_atom, 3)

    Returns:
        node_position14: (num_residue, 14, 3)
        mask14: (num_atom,) indicate whether the atom is in the 14 atoms
    """
    atom14index = restype_atom14_index_map.to(node_position.device)[
        residue_type[atom2residue], atom_name
    ]  # (num_atom, )
    node_position14 = torch.zeros((num_residue.sum(), 14, 3), dtype=node_position.dtype, device=node_position.device)
    mask14 = (atom14index != -1)  # (num_atom, )
    node_position14[atom2residue[mask14], atom14index[mask14], :] = node_position[mask14]
    return node_position14, mask14


def set_chis(
        num_residue: torch.Tensor | int,
        atom_name: torch.Tensor,  # (N_atom,) long [0..36]
        atom2residue: torch.Tensor,  # (N_atom,) long [0..R)
        residue_type: torch.Tensor,  # (R,) long   [0..19]
        atom14index: torch.Tensor,  # (N_atom,) long (0..13 or -1)
        node_position: torch.Tensor,  # (N_atom,3) float
        cur_chis: torch.Tensor,  # (R,4) float,
        chis: torch.Tensor,  # (R,4) float,
        k: torch.Tensor,
) -> torch.Tensor:

    assert chis.shape[0] == num_residue.sum(), f"chis first dim {chis.shape[0]} != total residues {num_residue.sum()}"
    assert chis.shape[1] == 4, "chis second dim must be 4"

    mask_valid = (~torch.isnan(chis)) & (~torch.isnan(cur_chis))
    chis_safe = torch.where(mask_valid, chis, torch.zeros_like(chis))
    cur_chis_safe = torch.where(mask_valid, cur_chis, torch.zeros_like(cur_chis))

    target_kchi = chis_safe * k
    current_kchi = cur_chis_safe * k

    delta_k = torch.atan2(
        torch.sin(target_kchi - current_kchi),
        torch.cos(target_kchi - current_kchi)
    )  # (-π,π]

    delta = delta_k / k  # (R,4)

    delta = torch.where(mask_valid, delta, torch.zeros_like(delta))

    node_position_new = rotate_side_chain(
        num_residue=num_residue,
        atom_name=atom_name,
        atom2residue=atom2residue,
        residue_type=residue_type,
        atom14index=atom14index,
        node_position=node_position,
        rotate_angles=delta
    )

    return node_position_new


# @torch.no_grad()
def rotate_side_chain(
        num_residue: torch.Tensor,
        atom_name: torch.Tensor,  # (N_atom,)
        atom2residue: torch.Tensor,  # (N_atom,) in [0, R)
        residue_type: torch.Tensor,  # (R,)
        atom14index: torch.Tensor,  # (N_atom,) in {-1,0..13}
        node_position: torch.Tensor,  # (N_atom,3)
        rotate_angles: torch.Tensor  # (R,4)
) -> torch.Tensor:

    assert rotate_angles.shape[0] == num_residue.sum()
    assert rotate_angles.shape[1] == 4

    node_position14, mask14 = get_atom14_position(
        residue_type=residue_type,
        atom2residue=atom2residue,
        atom_name=atom_name,
        num_residue=num_residue,
        node_position=node_position
    )

    chi_atom14_index_full = chi_atom14_index_map.to(node_position.device)[residue_type]  # (R,4,4)
    chi_atom14_mask = (chi_atom14_index_full != -1)
    safe_chi_idx = torch.where(chi_atom14_mask,
                               chi_atom14_index_full,
                               torch.zeros_like(chi_atom14_index_full)
                               )

    R = residue_type.shape[0]
    cur_pos14 = node_position14

    for i in range(4):
        atom_1, atom_2, atom_3, atom_4 = safe_chi_idx[:, i, :].unbind(-1)  # shape: (R,)
        chi_defined_for_res = chi_atom14_mask[:, i, :].all(dim=-1, keepdim=True)  # (R,1)

        rotate_angle = rotate_angles[:, i].view(R, 1, 1)  # (R,1,1)

        atom_2_pos = torch.gather(cur_pos14, dim=1, index=atom_2[:, None, None].expand(-1, 1, 3))
        atom_3_pos = torch.gather(cur_pos14, dim=1, index=atom_3[:, None, None].expand(-1, 1, 3))

        axis = atom_3_pos - atom_2_pos  # (R,1,3)
        axis_norm = axis.norm(dim=-1, keepdim=True) + 1e-10
        axis_unit = axis / axis_norm  # (R,1,3)

        rel = cur_pos14 - atom_2_pos  # (R,14,3)

        par = (rel * axis_unit).sum(dim=-1, keepdim=True) * axis_unit  # (R,14,3)
        perp = rel - par  # (R,14,3)
        perp_norm = perp.norm(dim=-1, keepdim=True) + 1e-10
        perp_unit = perp / perp_norm  # (R,14,3)

        normal_vec = torch.cross(axis_unit.expand_as(perp_unit), perp_unit, dim=-1)  # (R,14,3)

        cos_t = torch.cos(rotate_angle)  # (R,1,1)
        sin_t = torch.sin(rotate_angle)  # (R,1,1)
        transformed = perp * cos_t + normal_vec * (perp_norm * sin_t) + par + atom_2_pos  # (R,14,3)
        assert not transformed.isnan().any(), "transformed contains NaN"

        atom_ids = torch.arange(14, device=node_position.device)[None, :]  # (1,14)
        atom_mask = (atom_ids >= atom_4[:, None])  # (R,14)

        mask_full = (atom_mask & chi_defined_for_res).unsqueeze(-1)  # (R,14,1)

        cur_pos14 = torch.where(mask_full.expand_as(cur_pos14), transformed, cur_pos14)

    node_position_out = node_position.clone()

    sel_res_idx = atom2residue[mask14]  # (N_sel,)
    sel_a14_idx = atom14index[mask14]  # (N_sel,)
    sel_pos = cur_pos14[sel_res_idx, sel_a14_idx, :]  # (N_sel, 3)

    node_position_out[mask14] = sel_pos

    return node_position_out


def rotate_side_chain_original(num_residue: torch.Tensor,
                               atom_name: torch.Tensor,  # (N_atom,)
                               atom2residue: torch.Tensor,  # (N_atom,) in [0, R)
                               residue_type: torch.Tensor,  # (R,)
                               atom14index: torch.Tensor,  # (N_atom,) in {-1,0..13}
                               node_position: torch.Tensor,  # (N_atom,3)
                               rotate_angles: torch.Tensor  # (R,4)
                               ) -> torch.Tensor:
    assert rotate_angles.shape[0] == num_residue.sum()
    assert rotate_angles.shape[1] == 4

    node_position14, mask14 = get_atom14_position(residue_type,
                                                  atom2residue,
                                                  atom_name,
                                                  num_residue,
                                                  node_position)  # (num_residue, 14, 3)

    chi_atom14_index = chi_atom14_index_map.to(node_position.device)[residue_type].clone()  # (num_residue, 4, 4) 0~13
    chi_atom14_mask = (chi_atom14_index != -1)
    chi_atom14_index[~chi_atom14_mask] = 0
    # safe_chi_idx = torch.where(chi_atom14_mask, chi_atom14_index, torch.zeros_like(chi_atom14_index))
    for i in range(4):
        atom_1, atom_2, atom_3, atom_4 = chi_atom14_index[:, i, :].unbind(-1)  # (num_residue, )
        atom_2_position = torch.gather(node_position14, dim=1,
                                       index=atom_2[:, None, None].expand(-1, -1, 3))  # (num_residue, 1, 3)
        atom_3_position = torch.gather(node_position14, dim=1,
                                       index=atom_3[:, None, None].expand(-1, -1, 3))  # (num_residue, 1, 3)
        axis = atom_3_position - atom_2_position
        axis_normalize = axis / (axis.norm(dim=-1, keepdim=True) + 1e-10)
        rotate_angle = rotate_angles[:, i, None, None]

        # Rotate all subsequent atoms by the rotation angle
        rotate_atoms_position = node_position14 - atom_2_position  # (num_residue, 14, 3)
        parallel_component = (rotate_atoms_position * axis_normalize).sum(dim=-1, keepdim=True) \
                             * axis_normalize
        perpendicular_component = rotate_atoms_position - parallel_component
        perpendicular_component_norm = perpendicular_component.norm(dim=-1, keepdim=True) + 1e-10
        perpendicular_component_normalize = perpendicular_component / perpendicular_component_norm
        normal_vector = torch.cross(axis_normalize.expand(-1, 14, -1), perpendicular_component_normalize, dim=-1)
        transformed_atoms_position = perpendicular_component * rotate_angle.cos() + \
                                     normal_vector * perpendicular_component_norm * rotate_angle.sin() + \
                                     parallel_component + atom_2_position  # (num_residue, 14, 3)
        assert not transformed_atoms_position.isnan().any()
        chi_mask = chi_atom14_mask[:, i, :].all(dim=-1, keepdim=True)  # (num_residue, 1)
        atom_mask = torch.arange(14, device=node_position.device)[None, :] >= atom_4[:, None]  # (num_residue, 14)
        mask = (atom_mask & chi_mask).unsqueeze(-1).expand_as(node_position14)
        node_position14[mask] = transformed_atoms_position[mask]

    node_position[mask14] = node_position14[atom2residue[mask14], atom14index[mask14]]

    return node_position


def get_chis(
        num_residue: int,
        atom_name: torch.Tensor,
        atom2residue: torch.Tensor,
        residue_type: torch.Tensor,
        chi_mask: torch.Tensor,
        node_position: torch.Tensor
) -> torch.Tensor:
    R = int(residue_type.shape[0])
    assert R == int(num_residue), "num_residue and residue_type.shape[0] are not same"

    chi_atom_pos = get_chi_atom_position(
        num_residue=R,
        atom_name=atom_name,
        atom2residue=atom2residue,
        residue_type=residue_type,
        node_position=node_position
    )  # (R, 4, 4, 3)

    p0, p1, p2, p3 = [chi_atom_pos[:, :, i, :] for i in range(4)]
    chis = get_dihedral(p0, p1, p2, p3)  # (R, 4)

    if chi_mask is not None:
        assert chi_mask.shape == chis.shape and chi_mask.dtype == torch.bool
        chis = chis.clone()
        chis[~chi_mask] = float('nan')

    return chis


def get_chi_atom_position(
        num_residue: int,
        atom_name: torch.Tensor,
        atom2residue: torch.Tensor,
        residue_type: torch.Tensor,
        node_position: torch.Tensor,
) -> torch.Tensor:
    device = node_position.device
    node_position37 = get_atom37_position(
        num_residue=num_residue,
        atom2residue=atom2residue,
        atom_name=atom_name,
        node_position=node_position,
        device=device,
        return_nan=True
    )  # (R, 37, 3)

    chi_idx = chi_atom37_index_map.to(device)[residue_type.to(device)].clone()  # (R, 4, 4),
    chi_mask_missing = chi_idx.eq(-1)
    chi_idx_masked = chi_idx.masked_fill(chi_mask_missing, 0)

    chi_idx_flat = chi_idx_masked.view(num_residue, -1)  # (R, 16)

    gathered = torch.gather(
        node_position37, dim=1,
        index=chi_idx_flat[:, :, None].expand(-1, -1, 3)
    )  # (R, 16, 3)

    chi_atom_position = gathered.view(num_residue, 4, 4, 3)

    chi_atom_position[chi_mask_missing] = float('nan')
    return chi_atom_position


def get_dihedral(p0, p1, p2, p3):

    assert p0.shape[-1] == p1.shape[-1] == p2.shape[-1] == p3.shape[-1] == 3

    # dx
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2

    # normals
    n012 = torch.linalg.cross(b0, b1, dim=-1)
    n123 = torch.linalg.cross(b1, b2, dim=-1)

    denom1 = torch.linalg.norm(n012, dim=-1) * torch.linalg.norm(n123, dim=-1) + 1e-10
    denom2 = denom1 * (torch.linalg.norm(b1, dim=-1) + 1e-10)

    # dihedral
    cos_theta = (n012 * n123).sum(dim=-1) / denom1
    sin_theta = (torch.linalg.cross(n012, n123, dim=-1) * b1).sum(dim=-1) / denom2

    theta = torch.atan2(sin_theta, cos_theta)
    return theta


def get_atom37_position(
        num_residue: int,
        atom2residue: torch.Tensor,
        atom_name: torch.Tensor,
        node_position: torch.Tensor,
        device=None,
        return_nan: bool = True,
) -> torch.Tensor:

    if device is None:
        device = node_position.device

    assert node_position.ndim == 2 and node_position.shape[-1] == 3, "node_position must be (N,3)"
    assert atom2residue.shape[0] == atom_name.shape[0] == node_position.shape[0], \
        "atom2residue, atom_name, node_position must have same first dim"
    assert atom2residue.dtype == torch.long and atom_name.dtype == torch.long

    if return_nan:
        node_position37 = torch.full(
            (num_residue, 37, 3),
            fill_value=float('nan'),
            dtype=node_position.dtype,
            device=device,
        )
    else:
        node_position37 = torch.zeros((num_residue, 37, 3), dtype=node_position.dtype, device=device)

    node_position37[atom2residue.to(device), atom_name.to(device), :] = node_position.to(device)
    return node_position37


def compute_atom14index(res_type: np.ndarray, atom_type: np.ndarray, atom2res: np.ndarray) -> np.ndarray:
    res_type_t = torch.as_tensor(res_type, dtype=torch.long)
    atom_type_t = torch.as_tensor(atom_type, dtype=torch.long)
    atom2res_t = torch.as_tensor(atom2res, dtype=torch.long)
    mapping = restype_atom14_index_map[res_type_t]  # (R,37)
    assert atom_type_t.max().item() < mapping.shape[1]
    atom14index = mapping[atom2res_t, atom_type_t].to(torch.long)
    return atom14index.cpu().numpy().astype(np.int64)


def build_atom14_targets_and_map(holo):
    coords = holo['pocket_coords']
    atom2res = holo['atom2residue']
    atom14index = holo['atom14index']
    R = holo['residue_type'].shape[0]

    target = np.zeros((R, 14, 3), dtype=np.float32)
    mask = np.zeros((R, 14), dtype=bool)
    a14_to_atom = -np.ones((R, 14), dtype=np.int64)

    for a in range(coords.shape[0]):
        ridx = int(atom2res[a])
        k14 = int(atom14index[a])
        if k14 >= 0:
            target[ridx, k14] = coords[a]
            mask[ridx, k14] = True
            a14_to_atom[ridx, k14] = a
    return target, mask, a14_to_atom


def build_sidechain_heavy_targets(holo: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = holo['pocket_coords']
    atom_type = holo['pocket_atom_type']
    atom2res = holo['atom2residue']
    res_types = holo['residue_type']
    inv_atom_name = {v: k for k, v in res_atom_name_vocab.items()}
    atom_names = np.array([inv_atom_name[int(t)] for t in atom_type], dtype=object)

    backbone = set(['N', 'CA', 'C', 'O'])
    R = res_types.shape[0]
    per_res_lists: list[list[int]] = [[] for _ in range(R)]
    for a in range(len(atom_names)):
        ridx = int(atom2res[a])
        an = str(atom_names[a]).upper()
        if an not in backbone:
            per_res_lists[ridx].append(a)

    M_max = max((len(lst) for lst in per_res_lists), default=0)
    if M_max == 0:
        return (np.zeros((R, 0, 3), np.float32),
                np.zeros((R, 0), bool),
                -np.ones((R, 0), np.int64))

    targets = np.zeros((R, M_max, 3), dtype=np.float32)
    masks = np.zeros((R, M_max), dtype=bool)
    to_atom = -np.ones((R, M_max), np.int64)

    for r in range(R):
        lst = per_res_lists[r]
        for m, aidx in enumerate(lst):
            if m >= M_max:
                break
            targets[r, m] = coords[aidx]
            masks[r, m] = True
            to_atom[r, m] = aidx

    return targets, masks, to_atom


def angle_to_uv(chi, k):
    # chi: [...], radians; k: [...] broadcastable
    return torch.stack([torch.cos(k * chi), torch.sin(k * chi)], dim=-1)


def uv_to_angle(uv, k, wrap=True):
    # uv: [..., 2]; k: [...] broadcastable
    x, y = uv.unbind(dim=-1)
    theta_k = torch.atan2(y, x)  # (-pi, pi]
    chi = theta_k / k
    if wrap:
        chi = modulo_with_wrapped_range(chi, k)
        # chi = (chi + math.pi) % (2 * math.pi) - math.pi

    return chi


def normalize_uv(uv, eps=1e-8):
    norm = torch.clamp(uv.norm(dim=-1, keepdim=True), min=eps)
    return uv / norm


def chis_to_uv_np(chis_np: np.ndarray, k_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
    chi_t = torch.from_numpy(chis_np)  # (R,4)
    k_t = torch.from_numpy(k_np)  # (R,4)
    uv_t = angle_to_uv(chi_t, k_t)  # (R,4,2)
    m = torch.from_numpy(mask_np).unsqueeze(-1)  # (R,4,1)
    uv_t = torch.where(m, uv_t, torch.zeros_like(uv_t))
    return uv_t.numpy().astype(np.float32)


def period_to_k(P):
    # P -> k = 2pi / P
    return (2.0 * math.pi) / P


def build_chi_period_table(residue_type: np.ndarray) -> np.ndarray:

    R = residue_type.shape[0]
    P = np.zeros((R, 4), dtype=np.float32)
    for r in range(R):
        res_idx = int(residue_type[r])
        flags = chi_pi_periodic[res_idx]  # [4] bool
        for j in range(4):
            if flags[j]:
                P[r, j] = np.pi
            else:
                P[r, j] = 2.0 * np.pi
    return P


def modulo_with_wrapped_range(delta, k):

    scaled = k * delta
    wrapped_scaled = torch.atan2(torch.sin(scaled), torch.cos(scaled))

    return wrapped_scaled / k


def compute_chis_for_pocket_numpy(pocket: Dict) -> Dict:
    atom_name = torch.as_tensor(pocket['pocket_atom_type'], dtype=torch.long)
    atom2residue = torch.as_tensor(pocket['atom2residue'], dtype=torch.long)
    residue_type = torch.as_tensor(pocket['residue_type'], dtype=torch.long)
    node_position = torch.as_tensor(pocket['pocket_coords'], dtype=torch.float32)
    chi_mask = torch.as_tensor(pocket['chi_mask'], dtype=torch.bool)
    num_residue = int(pocket['num_residue'])

    chis = get_chis(
        num_residue=num_residue,
        atom_name=atom_name,
        atom2residue=atom2residue,
        residue_type=residue_type,
        chi_mask=chi_mask,
        node_position=node_position
    )

    return {
        'chis': chis.detach().cpu().numpy().astype(np.float32),
        'chi_mask': chi_mask.detach().cpu().numpy().astype(bool)
    }


def extract_backbone_coords(pocket_dict: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    coords = pocket_dict['pocket_coords']  # (N,3)
    atom_type = pocket_dict['pocket_atom_type']  # (N,)
    atom2res = pocket_dict['atom2residue']  # (N,)
    res_types = pocket_dict['residue_type']  # (R,)

    inv_atom_name = {v: k for k, v in res_atom_name_vocab.items()}
    atom_names = np.array([inv_atom_name[int(t)] for t in atom_type], dtype=object)

    R = res_types.shape[0]
    backbone = np.zeros((R, 4, 3), dtype=np.float32)
    mask = np.zeros((R, 4), dtype=bool)

    name_map = {'N': 0, 'CA': 1, 'C': 2, 'O': 3}

    for a_idx, an in enumerate(atom_names):
        ridx = int(atom2res[a_idx])
        name = str(an).upper()
        if name in name_map:
            k = name_map[name]
            backbone[ridx, k, :] = coords[a_idx]
            mask[ridx, k] = True

    return backbone, mask


def compute_local_frame(backbone_coords: np.ndarray) -> np.ndarray:
    N = backbone_coords[:, 0, :]
    CA = backbone_coords[:, 1, :]
    C = backbone_coords[:, 2, :]

    v1 = C - CA
    v1 = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-8)
    v2 = N - CA
    v2 = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-8)
    v3 = np.cross(v1, v2)
    v3 = v3 / (np.linalg.norm(v3, axis=-1, keepdims=True) + 1e-8)
    v2 = np.cross(v3, v1)
    v2 = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-8)
    R = np.stack([v1, v2, v3], axis=-1).astype(np.float32)  # (R,3,3)
    return R


def relative_backbone_transform(apo_bb: np.ndarray,
                                holo_bb: np.ndarray,
                                apo_frame: np.ndarray,
                                holo_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    apo_CA = apo_bb[:, 1, :]  # (R,3)
    holo_CA = holo_bb[:, 1, :]  # (R,3)

    R_apo = apo_frame  # (R,3,3)
    R_holo = holo_frame  # (R,3,3)

    R_rel = np.matmul(R_holo, np.transpose(R_apo, (0, 2, 1)))  # (R,3,3)
    t_rel = holo_CA - apo_CA  # (R,3)

    return R_rel.astype(np.float32), t_rel.astype(np.float32)


def build_is_backbone_14_table():

    is_bb = torch.zeros((len(residue_list), 14), dtype=torch.bool)
    for r, res3 in enumerate(residue_list):
        names14 = restype_name_to_atom14_names[res3]
        for a14, name in enumerate(names14):
            if name != "" and name in BACKBONE_NAMES:
                is_bb[r, a14] = True
    return is_bb


def so3_log_map(R: np.ndarray, eps: float = 1e-6) -> np.ndarray:

    assert R.ndim == 3 and R.shape[1:] == (3, 3), f"R must be (N,3,3), got {R.shape}"
    # trace(R) = 1 + 2 cos(theta)
    tr = np.trace(R, axis1=-2, axis2=-1)  # (N,)
    cos_theta = (tr - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)  # (N,)

    skew = (R - np.transpose(R, (0, 2, 1))) / 2.0  # (N,3,3)
    vx = skew[:, 2, 1]
    vy = skew[:, 0, 2]
    vz = skew[:, 1, 0]
    v = np.stack([vx, vy, vz], axis=-1)  # (N,3)

    sin_theta = np.sin(theta)
    w = np.zeros_like(v, dtype=np.float32)

    large = np.abs(sin_theta) > eps
    if np.any(large):
        scale = theta[large] / (sin_theta[large] + eps)  # (M,)
        w[large] = (v[large] * scale[:, None]).astype(np.float32)

    small = ~large
    if np.any(small):
        w[small] = v[small].astype(np.float32)

    return w.astype(np.float32)


def chis_rel_and_uv_np(
        holo_chis_np: np.ndarray,  # (R,4)
        apo_chis_np: np.ndarray,  # (R,4)
        k_table_np: np.ndarray,  # (R,4)
        chi_mask_np: np.ndarray,  # (R,4) bool
) -> tuple[np.ndarray, np.ndarray]:

    holo_t = torch.from_numpy(holo_chis_np)  # (R,4)
    apo_t = torch.from_numpy(apo_chis_np)  # (R,4)
    k_t = torch.from_numpy(k_table_np)  # (R,4)
    mask_t = torch.from_numpy(chi_mask_np).bool()

    delta = holo_t - apo_t
    delta = modulo_with_wrapped_range(delta, k_t)  # (R,4)

    delta = torch.where(mask_t, delta, torch.zeros_like(delta))

    uv_rel_t = angle_to_uv(delta, k_t)  # (R,4,2)
    uv_rel_t = torch.where(mask_t.unsqueeze(-1), uv_rel_t, torch.zeros_like(uv_rel_t))

    return (
        delta.numpy().astype(np.float32),
        uv_rel_t.numpy().astype(np.float32),
    )


def chain_of_res(res) -> str:
    try:
        chain = res.atoms[0].chainID
    except Exception:
        chain = ""
    return str(chain).strip()


def residue_key(res) -> Tuple[str, int, str]:

    chain = chain_of_res(res)
    resid = int(res.resid)
    icode = getattr(res, "icode", "")
    icode = "" if icode is None else str(icode).strip()
    return (chain, resid, icode)


def residue_heavy_positions(res) -> np.ndarray:

    heavy = [a for a in res.atoms if a.element.upper() != "H"]
    if not heavy:
        return np.zeros((0, 3), dtype=np.float32)
    return np.array([a.position for a in heavy], dtype=np.float32)


def select_pocket_residue_keys_naive_all(
    holo_u: mda.Universe,
    ligand_coords_heavy: np.ndarray,
    r: float,
) -> Set[Tuple[str, int, str]]:

    keys: Set[Tuple[str, int, str]] = set()
    for res in holo_u.residues:
        if not is_standard_aa(res):
            continue
        prot_coords = residue_heavy_positions(res)
        if prot_coords.size == 0:
            continue
        dmin = np.min(distance_array(prot_coords, ligand_coords_heavy))
        if dmin <= r:
            keys.add(residue_key(res))
    return keys


def bio_residue_key(res):

    chain = str(res.get_parent().id).strip()
    resid = int(res.id[1])
    icode = res.id[2]
    icode = "" if icode is None else str(icode).strip()
    if icode == " ":
        icode = ""
    return (chain, resid, icode)


def stable_residue_order(
    keys: Iterable[Tuple[str, int, str]]
) -> List[Tuple[str, int, str]]:
    return sorted(keys, key=lambda x: (x[0], x[1], x[2]))


def canonicalize_biopython_residues(biopython_structure, biopython_residues):

    if biopython_residues is None:
        raise ValueError("biopython_residues is None")

    if not isinstance(biopython_residues, (list, tuple)):
        biopython_residues = list(biopython_residues)

    if len(biopython_residues) == 0:
        raise ValueError("Empty pocket residues")

    model = biopython_structure[0] if getattr(biopython_structure, "level", None) == "S" else biopython_structure
    bio_lut = {bio_residue_key(res): res for res in model.get_residues()}

    keys = {bio_residue_key(res) for res in biopython_residues}
    ordered_keys = stable_residue_order(keys)

    residues = []
    for k in ordered_keys:
        if k not in bio_lut:
            raise KeyError(f"Residue key {k} not found in current Bio.PDB structure")
        residues.append(bio_lut[k])

    if len(residues) == 0:
        raise ValueError("No valid pocket residues after canonicalization")

    return residues


def map_biopython_residues_to_structure(biopython_structure, biopython_residues):

    residues = canonicalize_biopython_residues(
        biopython_structure=biopython_structure,
        biopython_residues=biopython_residues,
    )

    model = biopython_structure[0] if getattr(biopython_structure, "level", None) == "S" else biopython_structure
    lut = {bio_residue_key(res): res for res in model.get_residues()}

    out = []
    for res in residues:
        k = bio_residue_key(res)
        if k not in lut:
            raise KeyError(f"Residue key {k} not found in target Bio.PDB structure")
        out.append(lut[k])
    return out
