# Based on torchdrug
# https://github.com/DeepGraphLearning/torchdrug

from rdkit import Chem
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures
import torch
import warnings
import numpy as np
import os
from scipy.ndimage import gaussian_filter
from collections import Counter
import math
import pickle
import hdbscan
from collections import defaultdict
from typing import List, Dict, Any, Tuple
from pathlib import Path


# Constant parameters
bond2id = {"NONE": 0, "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3, "AROMATIC": 4}
id2bond = {v: k for k, v in bond2id.items()}


ATOM_VALENCY = {6:4, 7:3, 8:2, 9:1, 15:3, 16:2, 17:1}   # C/N/O/F/P/S/Cl
bond_dict = [None, Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE,
             Chem.rdchem.BondType.AROMATIC]


def build_ligand_halfedges_full_upper(edge_list: np.ndarray,
                                      bond_type: np.ndarray,
                                      n_node: int) -> tuple[np.ndarray, np.ndarray]:
    i = edge_list[:, 0]
    j = edge_list[:, 1]
    ii = np.minimum(i, j)
    jj = np.maximum(i, j)
    mask = ii < jj
    pairs = np.stack([ii[mask], jj[mask]], axis=1)  # (M,2), i<j
    attr = bond_type[mask]  # (M,)

    uniq_pairs, first_idx = np.unique(pairs, axis=0, return_index=True)
    uniq_attr = attr[first_idx]

    rows = []
    cols = []
    for a in range(n_node - 1):
        b = np.arange(a + 1, n_node, dtype=np.int64)
        rows.append(np.full_like(b, a))
        cols.append(b)
    all_i = np.concatenate(rows, axis=0)
    all_j = np.concatenate(cols, axis=0)
    E_all = all_i.shape[0]

    key_all = (all_i.astype(np.int64) * n_node + all_j.astype(np.int64))
    key_known = (uniq_pairs[:, 0].astype(np.int64) * n_node + uniq_pairs[:, 1].astype(np.int64))

    mapping = {int(k): int(a) for k, a in zip(key_known.tolist(), uniq_attr.tolist())}
    halfedge_attr = np.fromiter((mapping.get(int(k), 0) for k in key_all),
                                dtype=np.int64, count=E_all)

    halfedge_index = np.stack([all_i, all_j], axis=0).astype(np.int64)
    return halfedge_index, halfedge_attr


def load_ligand_from_sdf_noH(sdf_path: str, atom_encoder: Dict[str, int]) -> dict:
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"Failed to parse SDF: {sdf_path}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"SDF has no conformer (no coordinates): {sdf_path}")

    conf = mol.GetConformer()
    idx_map = []
    kept_idx = []
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        if sym == 'H':
            idx_map.append(-1)
            continue
        key = sym[0].upper() + sym[1:].lower()
        if key not in atom_encoder:
            raise KeyError(f"Atom element '{key}' not in vocab (file: {sdf_path})")
        idx_map.append(len(kept_idx))
        kept_idx.append(i)

    kept_idx = np.array(kept_idx, dtype=np.int64)
    if kept_idx.size == 0:
        raise ValueError(f"No non-hydrogen atoms after filtering: {sdf_path}")

    coords = np.array([list(conf.GetAtomPosition(int(i))) for i in kept_idx], dtype=np.float32)

    atom_types = []
    for i in kept_idx:
        sym = mol.GetAtomWithIdx(int(i)).GetSymbol()
        key = sym[0].upper() + sym[1:].lower()
        atom_types.append(atom_encoder[key])

    mol_for_bonds = Chem.Mol(mol)
    Chem.SanitizeMol(mol_for_bonds)
    ei, ej, bt = [], [], []
    for b in mol_for_bonds.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        ii = idx_map[i]
        jj = idx_map[j]
        if ii < 0 or jj < 0:
            continue
        order = b.GetBondType()
        if order == Chem.rdchem.BondType.SINGLE:
            v = bond2id["SINGLE"]
        elif order == Chem.rdchem.BondType.DOUBLE:
            v = bond2id["DOUBLE"]
        elif order == Chem.rdchem.BondType.TRIPLE:
            v = bond2id["TRIPLE"]
        elif order == Chem.rdchem.BondType.AROMATIC:
            v = bond2id["AROMATIC"]
        else:
            ai = mol.GetAtomWithIdx(i)
            aj = mol.GetAtomWithIdx(j)
            raise ValueError(
                f"Unsupported bond type in molecule [{sdf_path}]: {order} "
                f"between atoms {i}({ai.GetSymbol()}) - {j}({aj.GetSymbol()})."
            )
        ei += [ii, jj]
        ej += [jj, ii]
        bt += [v, v]

    if len(ei) == 0:
        num_noH = sum(a.GetSymbol() != 'H' for a in mol.GetAtoms())
        raise ValueError(f"No ligand bonds after H-filtering [file: {sdf_path}], num_atoms(noH)={num_noH}")

    edge_list = np.stack([np.array(ei), np.array(ej)], axis=1).astype(np.int64)
    bond_types = np.asarray(bt, dtype=np.int64)

    mol_noH = Chem.RemoveHs(mol, implicitOnly=False)
    smiles = Chem.MolToSmiles(mol_noH, canonical=True)

    return dict(
        lig_coords=coords,
        lig_atom_type=np.array(atom_types, dtype=np.int64),
        lig_num_node=int(coords.shape[0]),
        lig_edge_list=edge_list,
        lig_num_edge=int(edge_list.shape[0]),
        lig_bond_type=bond_types,
        ligand_smile=smiles
    )


def load_ref_ligand_rdkit_mol(ref_ligand: str):
    assert str(ref_ligand).lower().endswith(".sdf")
    mol = Chem.SDMolSupplier(str(ref_ligand), removeHs=True, sanitize=True)[0]
    if mol is None:
        raise ValueError(f"Failed to load ligand from SDF: {ref_ligand}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"Ligand has no conformer: {ref_ligand}")
    return mol


def onehot(x, vocab, allow_unknown=False):
    if x in vocab:
        if isinstance(vocab, dict):
            index = vocab[x]
        else:
            index = vocab.index(x)
    else:
        index = -1
    if allow_unknown:
        feature = [0] * (len(vocab) + 1)
        if index == -1:
            warnings.warn("Unknown value '%s'" % x)
        feature[index] = 1
    else:
        feature = [0] * len(vocab)
        if index == -1:
            raise ValueError("Unknown value '%s'. Available vocabulary is '%s'" % (x, vocab))
        feature[index] = 1

    return feature


def atom_residue_symbol(atom, atom_enc, residue_enc):
    """Residue symbol as atom feature. Only support atoms in a protein.

    Features:
        GetSymbol(): one-hot embedding for the atomic symbol
        GetResidueName(): one-hot embedding for the residue symbol
    """
    residue = atom.GetPDBResidueInfo()
    return onehot(atom.GetSymbol(), atom_enc, allow_unknown=False) + \
           onehot(residue.GetResidueName() if residue else -1, residue_enc, allow_unknown=False)


def safe_index(l, e):
    """ Return index of element e in list l. If e is not present, return the last index """
    try:
        return l.index(e)
    except:
        return len(l) - 1


def write_xyz_file(coords, atom_types, filename):
    out = f"{len(coords)}\n\n"
    assert len(coords) == len(atom_types)
    for i in range(len(coords)):
        out += f"{atom_types[i]} {coords[i, 0]:.3f} {coords[i, 1]:.3f} {coords[i, 2]:.3f}\n"
    with open(filename, 'w') as f:
        f.write(out)

def parse_sdf_file(path):
    # read mol
    if path.endswith('.sdf'):
        rdmol = Chem.MolFromMolFile(path, sanitize=False)
    elif path.endswith('.mol2'):
        rdmol = Chem.MolFromMol2File(path, sanitize=False)
    else:
        raise ValueError
    Chem.SanitizeMol(rdmol)
    rdmol = Chem.RemoveHs(rdmol)

    pos = np.array(rdmol.GetConformers()[0].GetPositions(), dtype=np.float32)

    data = {
        'smiles': Chem.MolToSmiles(rdmol),
        'pos': pos,
    }
    return data


def node_counts(lig_atom_mask, pocket_atom_mask, smooth_sigma=None):
    # Joint distribution of ligand's and pocket's number of nodes
    print("Computing node counts...")
    idx_lig, n_nodes_lig = np.unique(lig_atom_mask, return_counts=True)

    if pocket_atom_mask is not None:
        idx_pocket, n_nodes_pocket = np.unique(pocket_atom_mask, return_counts=True)
        assert np.all(idx_lig == idx_pocket)

        node_joint_histogram = np.zeros((np.max(n_nodes_lig) + 1,
                                         np.max(n_nodes_pocket) + 1))

        for nlig, npocket in zip(n_nodes_lig, n_nodes_pocket):
            node_joint_histogram[nlig, npocket] += 1

        print(f'Original histogram: {np.count_nonzero(node_joint_histogram)}/'
              f'{node_joint_histogram.shape[0] * node_joint_histogram.shape[1]} bins filled')

        # Smooth the histogram
        if smooth_sigma is not None:
            filtered_histogram = gaussian_filter(
                node_joint_histogram, sigma=smooth_sigma, order=0, mode='constant',
                cval=0.0, truncate=4.0)

            print(f'Smoothed histogram: {np.count_nonzero(filtered_histogram)}/'
                  f'{filtered_histogram.shape[0] * filtered_histogram.shape[1]} bins filled')

            node_joint_histogram = filtered_histogram

        # Compute only pocket node counts
        all_pocket_node_counts = Counter()
        for i in range(idx_pocket.size):
            num_nodes = n_nodes_pocket[i]
            all_pocket_node_counts[num_nodes] += 1
    else:
        node_joint_histogram = None
        all_pocket_node_counts = None

    # Compute only ligand node counts
    all_ligand_node_counts = Counter()
    for i in range(idx_lig.size):
        num_nodes = n_nodes_lig[i]
        all_ligand_node_counts[num_nodes] += 1

    return node_joint_histogram, all_ligand_node_counts, all_pocket_node_counts


def ligand_node_edge_type_counts(lig_atom_mask, lig_atom_feature, lig_bond_type, lig_edge_mask, atom_dict):
    print("Computing ligand node and edge type counts...")
    # Node type
    atom_decoder = list(atom_dict.keys())
    atom_types_counts = {k: 0 for k in atom_dict.keys()}
    for a in [atom_decoder[x] for x in lig_atom_feature.argmax(1)]:
        atom_types_counts[a] += 1

    for key in atom_types_counts.keys():
        atom_types_counts[key] = atom_types_counts[key] / lig_atom_feature.shape[0]

    # Edge type. Need to complete the whole graph of ligand. Besides, use the undirected graph
    node_numbers = np.unique(lig_atom_mask, return_counts=True)[1]
    edge_sections = np.where(np.diff(lig_edge_mask))[0] + 1
    lig_bond_type_list = [torch.from_numpy(x) for x in np.split(lig_bond_type, edge_sections)]

    assert len(lig_bond_type_list) == len(node_numbers)

    total_edge_numbers = 0
    for i in range(len(node_numbers)):
        total_edge_numbers += node_numbers[i] * node_numbers[i] - node_numbers[i]

    bond_decoder = ['NONE'] + list(bond2id.keys())
    bond_types_counts = {'NONE': 0}
    bond_types_counts.update({k: 0 for k in bond2id.keys()})
    for a in [bond_decoder[x] for x in lig_bond_type]:
        bond_types_counts[a] += 1

    # Fill the none-bonded edge using none-type
    bond_types_counts["NONE"] = int(total_edge_numbers) - len(lig_bond_type)

    for key in bond_types_counts.keys():
        bond_types_counts[key] = bond_types_counts[key] / int(total_edge_numbers)

    return atom_types_counts, bond_types_counts


def valency_count(num_node, atom_feature, num_edge, edge_list, atom_encoder):
    atom_decoder = {v: k for k, v in atom_encoder.items()}
    print("Computing valency counts...")
    valencies = {atom_type: Counter() for atom_type in atom_encoder.keys()}

    offsets_edge = (num_edge.cumsum(0) - num_edge)[1:]
    edge_lists = np.split(edge_list, offsets_edge)

    offsets_node = (num_node.cumsum(0) - num_node)[1:]
    atom_features = np.split(atom_feature, offsets_node)

    for i in range(len(num_node)):
        edge_list_tmp = edge_lists[i]
        edge_attr = edge_list_tmp[:, 2]
        edge_attr[edge_attr == 4] = 1.5
        bond_orders = edge_attr

        atom_feature_tmp = np.argmax(atom_features[i], axis=1)

        for a in range(num_node[i]):
            edges = bond_orders[edge_list_tmp[:, 0] == a]
            valency = edges.sum()
            valencies[atom_decoder[atom_feature_tmp[a].item()]][valency.item()] += 1

    # Normalizing the valency counts
    for atom_type in valencies.keys():
        s = sum(valencies[atom_type].values())
        for valency, count in valencies[atom_type].items():
            valencies[atom_type][valency] = count / s
    return valencies


def bond_lengths_counts(num_nodes, coords, num_edges, edge_lists, num_bond_types=5, ligand_num_confs=None):
    """ Compute the bond lenghts separetely for each bond type. """
    print("Computing bond lengths...")
    all_bond_lenghts = {1: Counter(), 2: Counter(), 3: Counter(), 4: Counter()}

    offsets_edge = (num_edges.cumsum(0) - num_edges)[1:]
    edge_lists = np.split(edge_lists, offsets_edge)

    if ligand_num_confs is not None:
        offsets_node = ((num_nodes*ligand_num_confs).cumsum(0) - (num_nodes*ligand_num_confs))[1:]
        coords_list = np.split(coords, offsets_node)
        for i in range(len(coords_list)):
            coords_list[i] = coords_list[i][:num_nodes[i], :]
    else:
        offsets_node = (num_nodes.cumsum(0) - num_nodes)[1:]
        coords_list = np.split(coords, offsets_node)

    for i in range(num_nodes.size):
        coords_tmp = torch.from_numpy(coords_list[i])
        edge_list_tmp = edge_lists[i]
        edge_index_tmp = edge_list_tmp[:, :2].T
        edge_attr = edge_list_tmp[:, 2]
        cdists = torch.cdist(coords_tmp.unsqueeze(0), coords_tmp.unsqueeze(0)).squeeze(0)
        bond_distances = cdists[edge_index_tmp[0], edge_index_tmp[1]]
        for bond_type in range(1, num_bond_types):
            bond_type_mask = edge_attr == bond_type
            distances_to_consider = bond_distances[bond_type_mask]
            distances_to_consider = torch.round(distances_to_consider, decimals=2)
            for d in distances_to_consider:
                all_bond_lenghts[bond_type][d.item()] += 1

    # Normalizing the bond lenghts
    for bond_type in range(1, num_bond_types):
        s = sum(all_bond_lenghts[bond_type].values())
        for d, count in all_bond_lenghts[bond_type].items():
            all_bond_lenghts[bond_type][d] = count / s
    return all_bond_lenghts


def bond_angles(num_nodes, atom_feature, coords, num_edges, edge_lists, atom_encoder, ligand_num_confs=None):
    atom_decoder = {v: k for k, v in atom_encoder.items()}
    print("Computing bond angles...")
    all_bond_angles = np.zeros((len(atom_encoder.keys()), 180 * 10 + 1))

    offsets_edge = (num_edges.cumsum(0) - num_edges)[1:]
    edge_lists = np.split(edge_lists, offsets_edge)

    if ligand_num_confs is not None:
        offsets_node = ((num_nodes*ligand_num_confs).cumsum(0) - (num_nodes*ligand_num_confs))[1:]
        coords_list = np.split(coords, offsets_node)
        for i in range(len(coords_list)):
            coords_list[i] = coords_list[i][:num_nodes[i], :]

        offsets_node = (num_nodes.cumsum(0) - num_nodes)[1:]
        atom_features = np.split(atom_feature, offsets_node)
        for i in range(len(atom_features)):
            atom_features[i] = atom_features[i][:num_nodes[i], :]
    else:
        offsets_node = (num_nodes.cumsum(0) - num_nodes)[1:]
        coords_list = np.split(coords, offsets_node)
        atom_features = np.split(atom_feature, offsets_node)

    for l in range(num_nodes.size):
        coords_tmp = torch.from_numpy(coords_list[l])
        edge_list_tmp = edge_lists[l]
        edge_index_tmp = edge_list_tmp[:, :2].T
        atom_feature_tmp = np.argmax(atom_features[l], axis=1)

        assert not torch.isnan(coords_tmp).any()
        for i in range(num_nodes[l]):
            neighbors = edge_index_tmp[1][edge_index_tmp[0] == i]
            for j in neighbors:
                for k in neighbors:
                    if j == k:
                        continue
                    assert i != j and i != k and j != k, "i, j, k: {}, {}, {}".format(i, j, k)
                    a = coords_tmp[j] - coords_tmp[i]
                    b = coords_tmp[k] - coords_tmp[i]

                    # print(a, b, torch.norm(a) * torch.norm(b))
                    angle = torch.acos(torch.dot(a, b) / (torch.norm(a) * torch.norm(b) + 1e-6))
                    angle = angle * 180 / math.pi

                    bin = int(torch.round(angle, decimals=1) * 10)
                    all_bond_angles[atom_feature_tmp[i].item(), bin] += 1

    # Normalizing the angles
    s = all_bond_angles.sum(axis=1, keepdims=True)
    s[s == 0] = 1
    all_bond_angles = all_bond_angles / s
    print("Done.")
    return all_bond_angles


def compute_all_statistics(data_list, atom_encoder, only_ligand=False):
    # Joint histogram of number of ligand and pocket nodes
    if only_ligand:
        ligand_pocket_node_joint_histogram, num_ligand_nodes, num_pocket_nodes = \
            node_counts(data_list['ligand_atom_mask'], pocket_atom_mask=None)
    else:
        ligand_pocket_node_joint_histogram, num_ligand_nodes, num_pocket_nodes = \
            node_counts(data_list['ligand_atom_mask'], data_list['pocket_atom_mask'])

    ligand_atom_types_counts, ligand_bond_types_counts = ligand_node_edge_type_counts(data_list['ligand_atom_mask'],
                                                                                      data_list['ligand_atom_feature'],
                                                                                      data_list['ligand_bond_type'],
                                                                                      data_list['ligand_edge_mask'],
                                                                                      atom_encoder)
    ligand_atom_valency = valency_count(data_list['ligand_num_node'], data_list['ligand_atom_feature'],
                                        data_list['ligand_num_edge'], data_list['ligand_edge_list'],
                                        atom_encoder)

    if 'ligand_num_confs' in data_list.keys():
        ligand_bond_lengths = bond_lengths_counts(data_list['ligand_num_node'], data_list['ligand_coords'],
                                                  data_list['ligand_num_edge'], data_list['ligand_edge_list'],
                                                  ligand_num_confs=data_list['ligand_num_confs'])
        ligand_angles = bond_angles(data_list['ligand_num_node'], data_list['ligand_atom_feature'],
                                    data_list['ligand_coords'],
                                    data_list['ligand_num_edge'], data_list['ligand_edge_list'], atom_encoder,
                                    ligand_num_confs=data_list['ligand_num_confs'])
    else:
        ligand_bond_lengths = bond_lengths_counts(data_list['ligand_num_node'], data_list['ligand_coords'],
                                                  data_list['ligand_num_edge'], data_list['ligand_edge_list'],
                                                  ligand_num_confs=None)
        ligand_angles = bond_angles(data_list['ligand_num_node'], data_list['ligand_atom_feature'],
                                    data_list['ligand_coords'],
                                    data_list['ligand_num_edge'], data_list['ligand_edge_list'], atom_encoder,
                                    ligand_num_confs=None)
    return ligand_pocket_node_joint_histogram, num_ligand_nodes, num_pocket_nodes, ligand_atom_types_counts, \
           ligand_bond_types_counts, ligand_atom_valency, ligand_bond_lengths, ligand_angles


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_counter(path):
    with open(path) as f:
        lines = [line.strip().split() for line in f]
        return Counter({int(line[0]): int(line[1]) for line in lines[0:]})


class Statistics:
    def __init__(self, num_nodes, atom_types, bond_types, valencies, bond_lengths, bond_angles):
        self.num_nodes = num_nodes
        print("NUM NODES IN STATISTICS", num_nodes)
        self.atom_types = atom_types
        self.bond_types = bond_types
        self.valencies = valencies
        self.bond_lengths = bond_lengths
        self.bond_angles = bond_angles


def parse_conf_list(conf_list, smiles=None, pharmacophore=False):
    # data_list = [parse_drug3d_mol(conf) for conf in conf_list]

    element = []
    bond_index = []
    bond_type = []
    pos_all_confs = []
    pharmacophore_coords_all_confs = []
    pharmacophore_onehots_all_confs = []
    i_conf_list = []
    pharmacophore_counts_all_confs = []
    num_atoms = 0
    num_bonds = 0  # NOTE: the num of bonds is not symtric
    for i_conf, conf in enumerate(conf_list):
        data = parse_drug3d_mol(conf, smiles=smiles, pharmacophore=pharmacophore)
        if data is None:
            continue
        # check element
        if len(element) == 0:
            element = data['element']
            num_atoms = data['num_atoms']
        else:
            if data['num_atoms'] != num_atoms:
                print('Skipping conformer with different number of atoms')
                continue
            if not np.all(element == data['element']):
                print('Skipping conformer with different element order')
                continue
        # check bond
        if len(bond_index) == 0:
            bond_index = data['bond_index']
            bond_type = data['bond_type']
            num_bonds = data['num_bonds']
        else:
            if data['num_bonds'] != num_bonds:
                print('Skipping conformer with different number of bonds')
                continue
            if not np.all(bond_index == data['bond_index']):
                print('Skipping conformer with different bond index')
                continue
            if not np.all(bond_type == data['bond_type']):
                print('Skipping conformer with different bond type')
                continue
        pos_all_confs.append(data['pos'])
        if pharmacophore:
            pharmacophore_coords_all_confs.append(data['pharmacophore_coords'])
            pharmacophore_onehots_all_confs.append(data['pharmacophore_onehots'])
        i_conf_list.append(i_conf)
        pharmacophore_counts_all_confs.append(data['pharmacophore_counts'])

    return {
        'element': np.array(element),
        'bond_index': np.array(bond_index),
        'bond_type': np.array(bond_type),
        'pos_all_confs': np.array(pos_all_confs, dtype=np.float32),
        'num_atoms': num_atoms,
        'num_bonds': num_bonds,
        'i_conf_list': i_conf_list,
        'num_confs': len(i_conf_list),
        'pharmacophore_coords_all_confs': np.array(pharmacophore_coords_all_confs, dtype=np.float32) if pharmacophore else None,
        'pharmacophore_onehots_all_confs': np.array(pharmacophore_onehots_all_confs) if pharmacophore else None,
        'pharmacophore_counts_all_confs': np.vstack(pharmacophore_counts_all_confs) if pharmacophore else None,
    }


def extract_drug3d_pharmacohore(mol, num_atoms, conf):
    # atom_index_list = []
    pharmacophore_all = []

    fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
    feats = factory.GetFeaturesForMol(mol)
    for f in feats:
        phar = f.GetFamily()
        atom_index = f.GetAtomIds()
        atom_index = tuple(sorted(atom_index))
        # atom_type = f.GetType()

        phar_index = pharmacophore_mapping.setdefault(phar, 7)
        pharmacophore_ = [phar_index, atom_index]  # some pharmacophore feature
        pharmacophore_all.append(pharmacophore_)  # all pharmacophore features within a molecule
        # atom_index_list.append(atom_index)  # atom indices of one pharmacophore feature


    pharmacophore_all = [item for item in pharmacophore_all if item[0] != 7]

    zero_set = set(elem[1] for elem in pharmacophore_all if elem[0] == 1)
    filtered_pharmacophore_all = []
    for elem in pharmacophore_all:
        if not (elem[0] == 6 and elem[1] in zero_set):
            filtered_pharmacophore_all.append(elem)

    atom2groups = defaultdict(list)
    for group_idx, (cat, atom_tuple) in enumerate(filtered_pharmacophore_all):
        group_len = len(atom_tuple)
        for idx in atom_tuple:
            atom2groups[idx].append((group_idx, cat, group_len))


    atom2assign = dict()
    for atom, groupinfo in atom2groups.items():
        maxlen = max(g[2] for g in groupinfo)
        cands = [g for g in groupinfo if g[2] == maxlen]
        if len(cands) == 1:
            best = cands[0]
        else:

            catids = [c[1] for c in cands]
            if 1 in catids and 6 in catids:
                best = [c for c in cands if c[1] == 1][0]
            else:

                best = min(cands, key=lambda x: x[1])
        atom2assign[atom] = best[0]


    result_pharmacophore_all = []
    for group_idx, (cat, atom_tuple) in enumerate(filtered_pharmacophore_all):
        new_atoms = tuple(idx for idx in atom_tuple if atom2assign.get(idx, -1) == group_idx)
        if new_atoms:
            result_pharmacophore_all.append([cat, new_atoms])


    used_atom_indices = []
    for cat, atom_tuple in result_pharmacophore_all:
        used_atom_indices.extend(atom_tuple)

    assert len(used_atom_indices) == len(set(used_atom_indices)), f'Atom has two pharmacophores.'

    not_seen_atoms = [idx for idx in range(num_atoms) if idx not in used_atom_indices]
    if len(not_seen_atoms) == 1:
        result_not_seen_atoms = [[7, (not_seen_atoms[0],)]]
        pharmacophore_all = result_pharmacophore_all + result_not_seen_atoms
    elif len(not_seen_atoms) >= 2:

        coords_not_seen_atoms = np.array([conf.GetAtomPosition(i) for i in not_seen_atoms])
        clusterer = hdbscan.HDBSCAN(min_cluster_size=2, min_samples=1)
        labels = clusterer.fit_predict(coords_not_seen_atoms)

        clusters = defaultdict(list)
        for idx, label in zip(not_seen_atoms, labels):
            if label == -1:
                continue
            clusters[label].append(idx)

        result_not_seen_atoms = [[7, (idx,)] for idx, label in zip(not_seen_atoms, labels) if label == -1] + \
                                [[7, tuple(group)] for group in clusters.values()]
        pharmacophore_all = result_pharmacophore_all + result_not_seen_atoms
    else:
        pharmacophore_all = result_pharmacophore_all

    return pharmacophore_all


def parse_drug3d_mol(mol, smiles=None, pharmacophore=False):
    if smiles is not None:  # check smiles

        if Chem.MolToSmiles(Chem.MolFromSmiles(smiles),
                            isomericSmiles=True) != Chem.MolToSmiles(mol, isomericSmiles=True):
            return None
    num_atoms = mol.GetNumAtoms()
    num_bonds = mol.GetNumBonds()
    conf = mol.GetConformer()
    ele_list = []
    pos_list = []
    atomindex_list = []
    for i, atom in enumerate(mol.GetAtoms()):
        pos = conf.GetAtomPosition(i)
        ele = atom.GetAtomicNum()
        pos_list.append(list(pos))
        ele_list.append(ele)

        aindex = atom.GetIdx()
        atomindex_list.append(aindex)

    row, col = [], []
    bond_type = []
    for bond in mol.GetBonds():
        b_type = int(bond.GetBondType())
        assert b_type in [1, 2, 3, 12], 'Bond can only be 1,2,3,12 bond'
        b_type = b_type if b_type != 12 else 4
        b_index = [
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx()
        ]
        bond_type += 2 * [b_type]
        row += [b_index[0], b_index[1]]
        col += [b_index[1], b_index[0]]

    bond_type = np.array(bond_type, dtype=np.longlong)
    bond_index = np.array([row, col], dtype=np.longlong)

    perm = (bond_index[0] * num_atoms + bond_index[1]).argsort()
    bond_index = bond_index[:, perm]
    bond_type = bond_type[perm]

    if pharmacophore:
        pharmacophore_all = extract_drug3d_pharmacohore(mol, num_atoms, conf)

        assert len(sum([list(group[1]) for group in pharmacophore_all], [])) == num_atoms and len(
            set(sum([list(group[1]) for group in pharmacophore_all], []))) == num_atoms, f'Pharmacophore wrong.'

        pharmacophore_onehots = np.zeros((num_atoms, 8), dtype=int)
        pharmacophore_coords = np.zeros((num_atoms, 3))
        for group in pharmacophore_all:
            prop, idxs = group
            # if prop == 1 and len(idxs) < 3:
            #     print("Stop here for debug!")
            idxs = list(idxs)
            center = np.array(pos_list, dtype=np.float32)[idxs].mean(axis=0)
            for i in idxs:
                pharmacophore_onehots[i, prop] = 1
                if len(idxs) == 1:
                    pharmacophore_coords[i] = center
                else:
                    pharmacophore_coords[i] = center + np.random.normal(0, 0.05, size=3)

        pharmacophore_counts = [[item[0], len(item[1])] for item in pharmacophore_all]


    data = {
        'element': np.array(ele_list, dtype=np.int64),
        'pos': np.array(pos_list, dtype=np.float32),
        'bond_index': np.array(bond_index, dtype=np.int64),
        'bond_type': np.array(bond_type, dtype=np.int64),
        'num_atoms': num_atoms,
        'num_bonds': num_bonds,
        'pharmacophore_onehots': pharmacophore_onehots if pharmacophore else None,
        'pharmacophore_coords': pharmacophore_coords if pharmacophore else None,
        'pharmacophore_counts': np.array(pharmacophore_counts) if pharmacophore else None,
    }
    return data



def read_ligand_coords_heavy_only(sdf_path: Path) -> np.ndarray:

    if not sdf_path.exists():
        raise FileNotFoundError(f"SDF not found: {sdf_path}")
    suppl = Chem.SDMolSupplier(
        str(sdf_path),
        sanitize=False,
        removeHs=False
    )
    if suppl is None or len(suppl) == 0 or suppl[0] is None:
        raise ValueError(f"Failed to read SDF: {sdf_path}")
    mols = [mol for mol in suppl if mol is not None]
    if not mols:
        raise ValueError(f"No valid molecule found in: {sdf_path}")
    mol = mols[0]
    conf = mol.GetConformer()
    coords = []
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol().upper()
        if sym == "H":
            continue
        pos = conf.GetAtomPosition(i)
        coords.append([pos.x, pos.y, pos.z])
    if len(coords) == 0:
        raise ValueError(f"No heavy atoms found in ligand SDF: {sdf_path}")
    return np.array(coords, dtype=np.float32)


