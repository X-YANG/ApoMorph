from copy import deepcopy
import torch
import torch.nn as nn
from torch.nn import functional as F
# import wandb
from torch import Tensor
from torchmetrics import MeanMetric, MaxMetric
from collections import Counter
from rdkit import Chem
import os
import numpy as np
from pathlib import Path
import math
import torch.distributed as dist

from utils.ligand_utils import Statistics, load_pickle, load_counter
from metrics.metrics_utils import NoSyncMetric as Metric, NoSyncMetricCollection as MetricCollection
# from utils.constants import FLOAT_TYPE


class CEPerClass(Metric):
    full_state_update = True

    def __init__(self, class_id):
        super().__init__()
        self.class_id = class_id
        self.add_state('total_ce', default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state('total_samples', default=torch.tensor(0.), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor, num_classes) -> None:
        loss = F.cross_entropy(preds, target, reduction='none')
        mask = (target == self.class_id)
        output = loss[mask].sum().item()

        self.total_ce += output
        self.total_samples += loss[mask].numel()

    def compute(self):
        return self.total_ce / self.total_samples


class DummyCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class CarbonCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class NitroCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class OxyCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class FluorCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class BoronCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class BrCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class ClCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class IodineCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class PhosphorusCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class SulfurCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class SingleCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class DoubleCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class TripleCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class AromaticCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class NoBondCE(CEPerClass):
    def __init__(self, i):
        super().__init__(i)


class AtomMetricsCE(MetricCollection):
    def __init__(self, dataset_infos):
        atom_encoder = deepcopy(dataset_infos['atom_encoder'])

        atom_decoder = list(atom_encoder.keys())

        class_dict = {
            'C': CarbonCE, 'N': NitroCE, 'O': OxyCE, 'F': FluorCE,
            'P': PhosphorusCE, 'S': SulfurCE, 'Cl': ClCE,
        }

        metrics_list = []
        for i, atom_type in enumerate(atom_decoder):
            metrics_list.append(class_dict[atom_type](i))

        super().__init__(metrics_list)


class BondMetricsCE(MetricCollection):
    def __init__(self):
        ce_no_bond = NoBondCE(0)
        ce_SI = SingleCE(1)
        ce_DO = DoubleCE(2)
        ce_TR = TripleCE(3)
        ce_AR = AromaticCE(4)

        super().__init__([ce_no_bond, ce_SI, ce_DO, ce_TR, ce_AR])


class TrainMolecularMetrics(nn.Module):
    def __init__(self, dataset_infos):
        super().__init__()
        self.node_names = list(dataset_infos["atom_encoder"].keys())
        self.edge_names = ["NoBond", "Single", "Double", "Triple", "Aromatic"]
        self.num_node_types = len(self.node_names)
        self.num_edge_types = len(self.edge_names)
        self.reset()

    def reset(self):
        self.node_ce_sum = torch.zeros(self.num_node_types, dtype=torch.float64)
        self.node_ce_count = torch.zeros(self.num_node_types, dtype=torch.float64)
        self.edge_ce_sum = torch.zeros(self.num_edge_types, dtype=torch.float64)
        self.edge_ce_count = torch.zeros(self.num_edge_types, dtype=torch.float64)

    def _reduce_vec(self, x: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            backend = dist.get_backend()
            if backend == "nccl" and torch.cuda.is_available():
                device = torch.device("cuda", torch.cuda.current_device())
            else:
                device = torch.device("cpu")
            y = x.to(device=device)
            dist.all_reduce(y, op=dist.ReduceOp.SUM)
            return y.cpu()
        return x

    @staticmethod
    def _per_class_ce(pred, target, num_classes):
        ce = F.cross_entropy(pred, target, reduction="none")
        ce_sum = torch.zeros(num_classes, dtype=torch.float64)
        ce_count = torch.zeros(num_classes, dtype=torch.float64)

        for cid in range(num_classes):
            m = (target == cid)
            if m.any():
                ce_sum[cid] = ce[m].sum().double().cpu()
                ce_count[cid] = float(m.sum().item())

        return ce_sum, ce_count

    def forward(
            self,
            pred,
            true,

            log: bool,
    ):
        node_sum, node_count = self._per_class_ce(
            pred["lig_node_real"],
            true["lig_node_real"],
            self.num_node_types,
        )
        edge_sum, edge_count = self._per_class_ce(
            pred["lig_halfedge_real"],
            true["lig_halfedge_real"],
            self.num_edge_types,
        )

        self.node_ce_sum += node_sum
        self.node_ce_count += node_count
        self.edge_ce_sum += edge_sum
        self.edge_ce_count += edge_count

        if not log:
            return None

        node_sum_g = self._reduce_vec(node_sum)
        node_count_g = self._reduce_vec(node_count)
        edge_sum_g = self._reduce_vec(edge_sum)
        edge_count_g = self._reduce_vec(edge_count)

        to_log = {}
        for i, name in enumerate(self.node_names):
            if node_count_g[i] > 0:
                to_log[f"train_class_loss_step/node_{name}"] = float(node_sum_g[i] / node_count_g[i])

        for i, name in enumerate(self.edge_names):
            if edge_count_g[i] > 0:
                to_log[f"train_class_loss_step/edge_{name}"] = float(edge_sum_g[i] / edge_count_g[i])

        return to_log

    def log_epoch_metrics(self, current_epoch, local_rank, is_global_zero):
        node_sum = self._reduce_vec(self.node_ce_sum)
        node_count = self._reduce_vec(self.node_ce_count)
        edge_sum = self._reduce_vec(self.edge_ce_sum)
        edge_count = self._reduce_vec(self.edge_ce_count)

        to_log = {}

        node_print = {}
        for i, name in enumerate(self.node_names):
            if node_count[i] > 0:
                val = float(node_sum[i] / node_count[i])
                to_log[f"train_class_loss_epoch/node_{name}"] = val
                node_print[name] = round(val, 3)

        edge_print = {}
        for i, name in enumerate(self.edge_names):
            if edge_count[i] > 0:
                val = float(edge_sum[i] / edge_count[i])
                to_log[f"train_class_loss_epoch/edge_{name}"] = val
                edge_print[name] = round(val, 3)

        if is_global_zero:
            print(f"Epoch {current_epoch}: {node_print} -- {edge_print}")

        return to_log


class SamplingMetrics(nn.Module):
    def __init__(self, stat_path, dataset_infos, test):
        super().__init__()
        self.dataset_infos = dataset_infos
        self.atom_decoder = list(dataset_infos['atom_encoder'].keys())
        self.test = test

        self.train_smiles = load_pickle(
            os.path.join(os.path.dirname(stat_path), 'train_smiles.pickle')) if self.test else []

        self.datakey = 'test' if self.test else 'val'

        self.atom_stable = MeanMetric()
        self.mol_stable = MeanMetric()

        self.train_smiles = set(self.train_smiles)
        self.validity_metric = MeanMetric()
        self.uniqueness = MeanMetric()
        self.novelty = MeanMetric()
        self.mean_components = MeanMetric()
        self.max_components = MaxMetric()
        self.num_nodes_w1 = MeanMetric()
        self.atom_types_tv = MeanMetric()
        self.edge_types_tv = MeanMetric()
        self.valency_w1 = MeanMetric()
        self.bond_lengths_w1 = MeanMetric()
        self.angles_w1 = MeanMetric()

        self.ligand_statistics = Statistics(num_nodes=load_counter(Path(stat_path, self.statistics_paths[0])),
                                            atom_types=torch.tensor([val for _, val in load_pickle(
                                                Path(stat_path, self.statistics_paths[1])).items()]).float(),
                                            bond_types=torch.tensor([val for _, val in load_pickle(
                                                Path(stat_path, self.statistics_paths[2])).items()]).float(),
                                            valencies=load_pickle(Path(stat_path, self.statistics_paths[3])),
                                            bond_lengths=load_pickle(Path(stat_path, self.statistics_paths[4])),
                                            bond_angles=torch.from_numpy(
                                                np.load(Path(stat_path, self.statistics_paths[5]))).float())

    @property
    def statistics_paths(self):
        return [f'{self.datakey}_only_ligand_node_size_counts.txt',
                f'{self.datakey}_ligand_node_type_counts.pickle',
                f'{self.datakey}_ligand_edge_type_counts.pickle',
                f'{self.datakey}_ligand_atom_valency.pickle',
                f'{self.datakey}_ligand_bond_lengths.pickle',
                f'{self.datakey}_ligand_angles.npy']

    def reset(self):
        for metric in [self.atom_stable, self.mol_stable, self.validity_metric, self.uniqueness,
                       self.novelty, self.mean_components, self.max_components, self.num_nodes_w1,
                       self.atom_types_tv, self.edge_types_tv, self.valency_w1,
                       self.bond_lengths_w1, self.angles_w1]:
            metric.reset()

    def compute_validity(self, generated):
        """ generated: list of couples (positions, atom_types)"""
        valid = []
        num_components = []
        all_smiles = []
        error_message = Counter()
        for mol in generated:
            rdmol = mol.rdkit_mol
            if rdmol is not None:
                try:
                    mol_frags = Chem.rdmolops.GetMolFrags(rdmol, asMols=True, sanitizeFrags=False)
                    num_components.append(len(mol_frags))
                    if len(mol_frags) > 1:
                        error_message[4] += 1
                    largest_mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
                    Chem.SanitizeMol(largest_mol)
                    smiles = Chem.MolToSmiles(largest_mol)
                    valid.append(smiles)
                    all_smiles.append(smiles)
                    error_message[-1] += 1
                except Chem.rdchem.AtomValenceException:
                    error_message[1] += 1
                    # print("Valence error in GetmolFrags")
                except Chem.rdchem.KekulizeException:
                    error_message[2] += 1
                    # print("Can't kekulize molecule")
                except Chem.rdchem.AtomKekulizeException or ValueError:
                    error_message[3] += 1
        print(f"Error messages: AtomValence {error_message[1]}, Kekulize {error_message[2]}, other {error_message[3]}, "
              f" -- No error {error_message[-1]}")
        self.validity_metric.update(value=len(valid) / len(generated), weight=len(generated))
        num_components = torch.tensor(num_components, device=self.mean_components.device)
        self.mean_components.update(num_components)
        self.max_components.update(num_components)
        not_connected = 100.0 * error_message[4] / len(generated)
        connected_components = 100.0 - not_connected
        return valid, connected_components, all_smiles, error_message

    def evaluate(self, generated, is_global_zero):
        """ generated: list of pairs (positions: n x 3, atom_types: n [int])
            the positions and atom types should already be masked. """
        # Validity
        valid, connected_components, all_smiles, error_message = self.compute_validity(generated)

        validity = self.validity_metric.compute()
        uniqueness, novelty = 0, 0
        mean_components = self.mean_components.compute()
        max_components = self.max_components.compute()

        # Uniqueness
        if len(valid) > 0:
            unique = list(set(valid))
            self.uniqueness.update(value=len(unique) / len(valid), weight=len(valid))
            uniqueness = self.uniqueness.compute()

            if self.train_smiles is not None:
                novel = []
                for smiles in unique:
                    if smiles not in self.train_smiles:
                        novel.append(smiles)
                self.novelty.update(value=len(novel) / len(unique), weight=len(unique))
            novelty = self.novelty.compute()

        num_molecules = int(self.validity_metric.weight.item())
        print(f"Validity over {num_molecules} molecules:"
              f" {validity * 100 :.2f}%")
        print(f"Number of connected components of {num_molecules} molecules: "
              f"mean:{mean_components:.2f} max:{max_components:.2f}")
        print(f"Connected components of {num_molecules} molecules: "
              f"{connected_components:.2f}")
        print(f"Uniqueness: {uniqueness * 100 :.2f}% WARNING: do not trust this metric on multi-gpu")
        print(f"Novelty: {novelty * 100 :.2f}%")

        return all_smiles

    def __call__(self, molecules: list, name, current_epoch, local_rank, dir, is_global_zero):
        # Validity, uniqueness, novelty
        all_generated_smiles = self.evaluate(molecules, is_global_zero)

        # Save in any case in the graphs folder
        if local_rank == 0:
            os.makedirs(os.path.join(dir, 'graphs'), exist_ok=True)
            textfile = open(os.path.join(dir, f'graphs/valid_unique_molecules_e{current_epoch}_GR{local_rank}.txt'), "w")
            textfile.writelines(line+"\n" for line in all_generated_smiles)
            textfile.close()

        # Compute statistics
        self.num_nodes_w1(number_nodes_distance(molecules, self.ligand_statistics.num_nodes))

        atom_types_tv, atom_tv_per_class = atom_types_distance(molecules, self.ligand_statistics.atom_types,
                                                               save_histogram=self.test)
        self.atom_types_tv(atom_types_tv)

        edge_types_tv, bond_tv_per_class, sparsity_level = bond_types_distance(molecules,
                                                                               self.ligand_statistics.bond_types,
                                                                               save_histogram=self.test)
        print(f"Sparsity level on local rank {local_rank}: {int(100 * sparsity_level)} %")
        self.edge_types_tv(edge_types_tv)

        valency_w1, valency_w1_per_class = valency_distance(molecules, self.ligand_statistics.valencies,
                                                            self.ligand_statistics.atom_types,
                                                            self.dataset_infos['atom_encoder'])
        self.valency_w1(valency_w1)

        bond_lengths_w1, bond_lengths_w1_per_type = bond_length_distance(molecules, self.ligand_statistics.bond_lengths,
                                                                         self.ligand_statistics.bond_types)
        self.bond_lengths_w1(bond_lengths_w1)

        if sparsity_level < 0.7:
            if local_rank == 0:
                print(f"Too many edges, skipping angle distance computation.")
            angles_w1 = 0
            angles_w1_per_type = [-1] * len(self.dataset_infos['atom_encoder'])
        else:
            angles_w1, angles_w1_per_type = angle_distance(molecules, self.ligand_statistics.bond_angles,
                                                           self.ligand_statistics.atom_types,
                                                           self.ligand_statistics.valencies,
                                                           atom_decoder=list(self.dataset_infos['atom_encoder'].keys()),
                                                           save_histogram=self.test)
        self.angles_w1(angles_w1)

        to_log = {'sampling/NumNodesW1': self.num_nodes_w1.compute(),
                  'sampling/AtomTypesTV': self.atom_types_tv.compute(),
                  'sampling/EdgeTypesTV': self.edge_types_tv.compute(),
                  'sampling/ValencyW1': self.valency_w1.compute(),
                  'sampling/BondLengthsW1': self.bond_lengths_w1.compute(),
                  'sampling/AnglesW1': self.angles_w1.compute()}
        if local_rank == 0:
            print(f"Sampling metrics", {key: round(val.item(), 3) for key, val in to_log.items()})

        for i, atom_type in enumerate(list(self.dataset_infos['atom_encoder'].keys())):
            to_log[f'sampling_per_class/{atom_type}_TV'] = atom_tv_per_class[i].item()
            to_log[f'sampling_per_class/{atom_type}_ValencyW1'] = valency_w1_per_class[i].item()
            to_log[f'sampling_per_class/{atom_type}_BondAnglesW1'] = angles_w1_per_type[i].item()\
                if angles_w1_per_type[i] != -1 else -1

        for j, bond_type in enumerate(['No bond', 'Single', 'Double', 'Triple', 'Aromatic']):
            to_log[f'sampling_per_class/{bond_type}_TV'] = bond_tv_per_class[j].item()
            if j > 0:
                to_log[f'sampling_per_class/{bond_type}_BondLengthsW1'] = bond_lengths_w1_per_type[j - 1].item()

        if local_rank == 0:
            print(f"Sampling metrics done.")
        self.reset()


def number_nodes_distance(molecules, dataset_counts):
    max_number_nodes = max(dataset_counts.keys())
    reference_n = torch.zeros(max_number_nodes + 1)
    for n, count in dataset_counts.items():
        reference_n[n] = count

    c = Counter()
    for molecule in molecules:
        c[molecule.num_nodes] += 1

    generated_n = counter_to_tensor(c)
    return wasserstein1d(generated_n, reference_n)


def atom_types_distance(molecules, target, save_histogram=False):
    generated_distribution = torch.zeros_like(target)
    for molecule in molecules:
        for atom_type in molecule.atom_types:
            generated_distribution[atom_type] += 1
    if save_histogram:
        np.save('generated_atom_types.npy', generated_distribution.cpu().numpy())
    return total_variation1d(generated_distribution, target)


def bond_types_distance(molecules, target, save_histogram=False):
    device = molecules[0].bond_types.device
    generated_distribution = torch.zeros_like(target).to(device)
    for molecule in molecules:
        bond_types = molecule.bond_types
        mask = torch.ones_like(bond_types)
        mask = torch.triu(mask, diagonal=1).bool()
        bond_types = bond_types[mask]
        unique_edge_types, counts = torch.unique(bond_types, return_counts=True)
        for type, count in zip(unique_edge_types, counts):
            generated_distribution[type] += count
    if save_histogram:
        np.save('generated_bond_types.npy', generated_distribution.cpu().numpy())
    sparsity_level = generated_distribution[0] / torch.sum(generated_distribution)
    tv, tv_per_class = total_variation1d(generated_distribution, target.to(device))
    return tv, tv_per_class, sparsity_level


def valency_distance(molecules, target_valencies, atom_types_probabilities, atom_encoder):
    # Build a dict for the generated molecules that is similar to the target one
    num_atom_types = len(atom_types_probabilities)
    generated_valencies = {i: Counter() for i in range(num_atom_types)}
    for molecule in molecules:
        edge_types = molecule.bond_types
        edge_types[edge_types == 4] = 1.5
        valencies = torch.sum(edge_types, dim=0)
        for atom, val in zip(molecule.atom_types, valencies):
            generated_valencies[atom.item()][val.item()] += 1

    # Convert the valencies to a tensor of shape (num_atom_types, max_valency)
    max_valency_target = max(max(vals.keys()) if len(vals) > 0 else -1 for vals in target_valencies.values())
    max_valency_generated = max(max(vals.keys()) if len(vals) > 0 else -1 for vals in generated_valencies.values())
    max_valency = max(max_valency_target, max_valency_generated)

    valencies_target_tensor = torch.zeros(num_atom_types, max_valency + 1)
    for atom_type, valencies in target_valencies.items():
        for valency, count in valencies.items():
            valencies_target_tensor[atom_encoder[atom_type], valency] = count

    valencies_generated_tensor = torch.zeros(num_atom_types, max_valency + 1)
    for atom_type, valencies in generated_valencies.items():
        for valency, count in valencies.items():
            valencies_generated_tensor[atom_type, valency] = count

    # Normalize the distributions
    s1 = torch.sum(valencies_target_tensor, dim=1, keepdim=True)
    s1[s1 == 0] = 1
    valencies_target_tensor = valencies_target_tensor / s1

    s2 = torch.sum(valencies_generated_tensor, dim=1, keepdim=True)
    s2[s2 == 0] = 1
    valencies_generated_tensor = valencies_generated_tensor / s2

    cs_target = torch.cumsum(valencies_target_tensor, dim=1)
    cs_generated = torch.cumsum(valencies_generated_tensor, dim=1)

    w1_per_class = torch.sum(torch.abs(cs_target - cs_generated), dim=1)

    total_w1 = torch.sum(w1_per_class * atom_types_probabilities).item()
    return total_w1, w1_per_class


def bond_length_distance(molecules, target, bond_types_probabilities):
    generated_bond_lenghts = {1: Counter(), 2: Counter(), 3: Counter(), 4: Counter()}
    for molecule in molecules:
        cdists = torch.cdist(molecule.positions.unsqueeze(0),
                             molecule.positions.unsqueeze(0)).squeeze(0)
        for bond_type in range(1, 5):
            edges = torch.nonzero(molecule.bond_types == bond_type)
            bond_distances = cdists[edges[:, 0], edges[:, 1]]
            distances_to_consider = torch.round(bond_distances, decimals=2)
            for d in distances_to_consider:
                generated_bond_lenghts[bond_type][d.item()] += 1

    # Normalizing the bond lenghts
    for bond_type in range(1, 5):
        s = sum(generated_bond_lenghts[bond_type].values())
        if s == 0:
            s = 1
        for d, count in generated_bond_lenghts[bond_type].items():
            generated_bond_lenghts[bond_type][d] = count / s

    # Convert both dictionaries to tensors
    min_generated_length = min(min(d.keys()) if len(d) > 0 else 1e4 for d in generated_bond_lenghts.values())
    min_target_length = min(min(d.keys()) if len(d) > 0 else 1e4 for d in target.values())
    min_length = min(min_generated_length, min_target_length)

    max_generated_length = max(max(bl.keys()) if len(bl) > 0 else -1 for bl in generated_bond_lenghts.values())
    max_target_length = max(max(bl.keys()) if len(bl) > 0 else -1 for bl in target.values())
    max_length = max(max_generated_length, max_target_length)

    num_bins = int((max_length - min_length) * 100) + 1
    generated_bond_lengths = torch.zeros(4, num_bins)
    target_bond_lengths = torch.zeros(4, num_bins)

    for bond_type in range(1, 5):
        for d, count in generated_bond_lenghts[bond_type].items():
            bin = int((d - min_length) * 100)
            generated_bond_lengths[bond_type - 1, bin] = count
        for d, count in target[bond_type].items():
            bin = int((d - min_length) * 100)
            target_bond_lengths[bond_type - 1, bin] = count

    cs_generated = torch.cumsum(generated_bond_lengths, dim=1)
    cs_target = torch.cumsum(target_bond_lengths, dim=1)

    w1_per_class = torch.sum(torch.abs(cs_generated - cs_target), dim=1) / 100    # 100 because of bin size
    weighted = w1_per_class * bond_types_probabilities[1:]
    return torch.sum(weighted).item(), w1_per_class


def angle_distance(molecules, target_angles, atom_types_probabilities, valencies, atom_decoder, save_histogram: bool):
    num_atom_types = len(atom_types_probabilities)
    generated_angles = torch.zeros(num_atom_types, 180 * 10 + 1)
    for molecule in molecules:
        adj = molecule.bond_types
        pos = molecule.positions
        for atom in range(adj.shape[0]):
            p_a = pos[atom]
            neighbors = torch.nonzero(adj[atom]).squeeze(1)
            for i in range(len(neighbors)):
                p_i = pos[neighbors[i]]
                for j in range(i + 1, len(neighbors)):
                    p_j = pos[neighbors[j]]
                    v1 = p_i - p_a
                    v2 = p_j - p_a
                    assert not torch.isnan(v1).any()
                    assert not torch.isnan(v2).any()
                    prod = torch.dot(v1 / (torch.norm(v1) + 1e-6), v2 / (torch.norm(v2) + 1e-6))
                    if prod > 1:
                        print(f"Invalid angle {i} {j} -- {prod} -- {v1 / (torch.norm(v1) + 1e-6)} --"
                              f" {v2 / (torch.norm(v2) + 1e-6)}")
                    prod.clamp(min=0, max=1)
                    angle = torch.acos(prod)
                    if torch.isnan(angle).any():
                        print(f"Nan obtained in angle {i} {j} -- {prod} -- {v1 / (torch.norm(v1) + 1e-6)} --"
                              f" {v2 / (torch.norm(v2) + 1e-6)}")
                    else:
                        bin = int(torch.round(angle * 180 / math.pi, decimals=1).item() * 10)
                        generated_angles[molecule.atom_types[atom], bin] += 1

    s = torch.sum(generated_angles, dim=1, keepdim=True)
    s[s == 0] = 1
    generated_angles = generated_angles / s
    if save_histogram:
        np.save('generated_angles_historgram.npy', generated_angles.numpy())

    if type(target_angles) in [np.array, np.ndarray]:
        target_angles = torch.from_numpy(target_angles).float()

    cs_generated = torch.cumsum(generated_angles, dim=1)
    cs_target = torch.cumsum(target_angles, dim=1)

    w1_per_type = torch.sum(torch.abs(cs_generated - cs_target), dim=1) / 10

    # The atoms that have a valency less than 2 should not matter
    valency_weight = torch.zeros(len(w1_per_type), device=w1_per_type.device)
    for i in range(len(w1_per_type)):
        valency_weight[i] = 1 - valencies[atom_decoder[i]][0] - valencies[atom_decoder[i]][1]

    weighted = w1_per_type * atom_types_probabilities * valency_weight
    return (torch.sum(weighted) / (torch.sum(atom_types_probabilities * valency_weight) + 1e-5)).item(), w1_per_type


def counter_to_tensor(c: Counter):
    max_key = max(c.keys())
    assert type(max_key) == int
    arr = torch.zeros(max_key + 1, dtype=torch.float)
    for k, v in c.items():
        arr[k] = v
    arr / torch.sum(arr)
    return arr


def wasserstein1d(preds, target, step_size=1):
    """ preds and target are 1d tensors. They contain histograms for bins that are regularly spaced """
    target = normalize(target) / step_size
    preds = normalize(preds) / step_size
    max_len = max(len(preds), len(target))
    preds = F.pad(preds, (0, max_len - len(preds)))
    target = F.pad(target, (0, max_len - len(target)))

    cs_target = torch.cumsum(target, dim=0)
    cs_preds = torch.cumsum(preds, dim=0)
    return torch.sum(torch.abs(cs_preds - cs_target)).item()


def total_variation1d(preds, target):
    assert target.dim() == 1 and preds.shape == target.shape, f"preds: {preds.shape}, target: {target.shape}"
    target = normalize(target)
    preds = normalize(preds)
    return torch.sum(torch.abs(preds - target)).item(), torch.abs(preds - target)


def normalize(tensor):
    s = tensor.sum()
    assert s > 0
    return tensor / s


class ValPerClassMolecularMetrics(nn.Module):
    def __init__(self, dataset_infos):
        super().__init__()
        self.node_names = list(dataset_infos["atom_encoder"].keys())
        self.edge_names = ["NoBond", "Single", "Double", "Triple", "Aromatic"]
        self.num_node_types = len(self.node_names)
        self.num_edge_types = len(self.edge_names)
        self.reset()

    def reset(self):
        self.node_ce_sum = torch.zeros(self.num_node_types, dtype=torch.float64)
        self.node_ce_count = torch.zeros(self.num_node_types, dtype=torch.float64)
        self.edge_ce_sum = torch.zeros(self.num_edge_types, dtype=torch.float64)
        self.edge_ce_count = torch.zeros(self.num_edge_types, dtype=torch.float64)

    def _reduce_vec(self, x: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            backend = dist.get_backend()
            if backend == "nccl" and torch.cuda.is_available():
                device = torch.device("cuda", torch.cuda.current_device())
            else:
                device = torch.device("cpu")
            y = x.to(device=device)
            dist.all_reduce(y, op=dist.ReduceOp.SUM)
            return y.cpu()
        return x

    @staticmethod
    def _per_class_ce(pred, target, num_classes):
        ce = F.cross_entropy(pred, target, reduction="none")
        ce_sum = torch.zeros(num_classes, dtype=torch.float64)
        ce_count = torch.zeros(num_classes, dtype=torch.float64)
        for cid in range(num_classes):
            m = (target == cid)
            if m.any():
                ce_sum[cid] = ce[m].sum().double().cpu()
                ce_count[cid] = float(m.sum().item())
        return ce_sum, ce_count

    def update(self, pred, true):
        node_sum, node_count = self._per_class_ce(
            pred["lig_node_real"],
            true["lig_node_real"],
            self.num_node_types,
        )
        edge_sum, edge_count = self._per_class_ce(
            pred["lig_halfedge_real"],
            true["lig_halfedge_real"],
            self.num_edge_types,
        )

        self.node_ce_sum += node_sum
        self.node_ce_count += node_count
        self.edge_ce_sum += edge_sum
        self.edge_ce_count += edge_count

    def compute(self):
        node_sum = self._reduce_vec(self.node_ce_sum)
        node_count = self._reduce_vec(self.node_ce_count)
        edge_sum = self._reduce_vec(self.edge_ce_sum)
        edge_count = self._reduce_vec(self.edge_ce_count)

        node_vals = []
        for i in range(self.num_node_types):
            node_vals.append(float(node_sum[i] / node_count[i]) if node_count[i] > 0 else -1.0)

        edge_vals = []
        for i in range(self.num_edge_types):
            edge_vals.append(float(edge_sum[i] / edge_count[i]) if edge_count[i] > 0 else -1.0)

        return {
            "node": node_vals,
            "edge": edge_vals,
        }

