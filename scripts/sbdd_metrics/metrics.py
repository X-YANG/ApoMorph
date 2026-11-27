"""
from https://github.com/LPDI-EPFL/DrugFlow
"""
import multiprocessing
import subprocess
import tempfile
from abc import abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Union, Dict, Collection, Set, Optional
import signal
import numpy as np
import pandas as pd
from unittest.mock import patch
from scipy.spatial.distance import jensenshannon
from fcd import get_fcd
from posebusters import PoseBusters
from posebusters.modules.distance_geometry import _get_bond_atom_indices, _get_angle_atom_indices
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, KekulizeException, AtomKekulizeException
from rdkit.Chem.rdForceFieldHelpers import UFFGetMoleculeForceField
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm
from useful_rdkit_utils import REOS, RingSystemLookup, get_min_ring_frequency, RingSystemFinder

from itertools import combinations
from collections import defaultdict

from rdkit import DataStructs
from rdkit.Chem import rdMolDescriptors, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

from .interactions import INTERACTION_LIST, prepare_ligand, read_protein, profile_detailed
from .sascorer import calculateScore


def timeout_handler(signum, frame):
    raise TimeoutError('Timeout')


BOND_SYMBOLS = {
    Chem.rdchem.BondType.SINGLE: '-',
    Chem.rdchem.BondType.DOUBLE: '=',
    Chem.rdchem.BondType.TRIPLE: '#',
    Chem.rdchem.BondType.AROMATIC: ':',
}

FIXED_BOND_PATTERNS = [
    'C-C',
    'C=C',
    'C#C',
    'C-N',
    'C=N',
    'C-O',
    'C=O',
    'C-S',
    'C-F',
]

FIXED_ANGLE_PATTERNS = [
    'C-C-C',
    'C-C-N',
    'C-C-O',
    'N-C-N',
    'N-C-O',
    'O-C-O',
    'C-N-C',
    'C-C=O',
]


def safe_canonicalize_smiles(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def mol_from_smiles_safe(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        return mol
    except Exception:
        return None


def is_nan(value):
    return value is None or pd.isna(value) or np.isnan(value)


def safe_run(func, timeout, **kwargs):
    def _run(f, q, **kwargs):
        r = f(**kwargs)
        q.put(r)

    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=_run, kwargs={'f': func, 'q': queue, **kwargs})
    process.start()
    process.join(timeout)
    if process.is_alive():
        print(f"Function {func} didn't finish in {timeout} seconds. Terminating it.")
        process.terminate()
        process.join()
        return None
    elif not queue.empty():
        return queue.get()
    return None


class AbstractEvaluator:
    ID = None

    def __call__(self, molecule: Union[str, Path, Chem.Mol], protein: Union[str, Path] = None,
                 timeout=7000):
        """
        Args:
            molecule (Union[str, Path, Chem.Mol]): input molecule
            protein (str): target protein

        Returns:
            metrics (dict): dictionary of metrics
        """
        RDLogger.DisableLog('rdApp.*')
        self.check_format(molecule, protein)

        # timeout handler
        signal.signal(signal.SIGALRM, timeout_handler)
        try:
            signal.alarm(timeout)
            results = self.evaluate(molecule, protein)
        except TimeoutError:
            print(f'Error when evaluating [{self.ID}]: Timeout after {timeout} seconds')
            signal.alarm(0)
            return {}
        except Exception as e:
            print(f'Error when evaluating [{self.ID}]: {e}')
            signal.alarm(0)
            return {}
        finally:
            signal.alarm(0)
        return self.add_id(results)

    def add_id(self, results):
        if self.ID is not None:
            return {f'{self.ID}.{key}': value for key, value in results.items()}
        else:
            return results

    @abstractmethod
    def evaluate(self, molecule: Union[str, Path, Chem.Mol], protein: Union[str, Path]) -> Dict[
        str, Union[int, float, str]]:
        raise NotImplementedError

    @staticmethod
    def check_format(molecule, protein):
        assert isinstance(molecule, (str, Path, Chem.Mol)), 'Supported molecule types: str, Path, Chem.Mol'
        assert protein is None or isinstance(protein, (str, Path)), 'Supported protein types: str'
        if isinstance(molecule, (str, Path)):
            supp = Chem.SDMolSupplier(str(molecule), sanitize=False)
            assert len(supp) == 1, 'Only one molecule per file is supported'

    @staticmethod
    def load_molecule(molecule):
        if isinstance(molecule, (str, Path)):
            return Chem.SDMolSupplier(str(molecule), sanitize=False)[0]
        return Chem.Mol(molecule)  # create copy to avoid overriding properties of the input molecule

    @staticmethod
    def save_molecule(molecule, sdf_path):
        if isinstance(molecule, (str, Path)):
            return molecule

        with Chem.SDWriter(str(sdf_path)) as w:
            try:
                w.write(molecule)
            except (RuntimeError, ValueError) as e:
                if isinstance(e, (KekulizeException, AtomKekulizeException)):
                    w.SetKekulize(False)
                    w.write(molecule)
                    w.SetKekulize(True)
                else:
                    w.write(Chem.Mol())
                    print('[AbstractEvaluator] Error when saving the molecule')

        return sdf_path

    @property
    def dtypes(self):
        return self.add_id(self._dtypes)

    @property
    @abstractmethod
    def _dtypes(self):
        raise NotImplementedError


class FixedGeometryEvaluator(AbstractEvaluator):
    ID = 'geometry_fixed'

    def __init__(self, bond_patterns=None, angle_patterns=None):
        self.bond_patterns = bond_patterns or FIXED_BOND_PATTERNS
        self.angle_patterns = angle_patterns or FIXED_ANGLE_PATTERNS

    def evaluate(self, molecule, protein=None):
        mol = self.load_molecule(molecule)
        out = {}

        try:
            data = GeometryEvaluator.get_distances_and_angles(mol)
        except Exception:
            data = {}

        for pattern in self.bond_patterns:
            values = list(data.get(pattern, []))
            out[f'bond.{pattern}'] = values
            out[f'bond.{pattern}.count'] = len(values)

        for pattern in self.angle_patterns:
            values = list(data.get(pattern, []))
            out[f'angle.{pattern}'] = values
            out[f'angle.{pattern}.count'] = len(values)

        return out

    @property
    def _dtypes(self):
        dtypes = {}
        for pattern in self.bond_patterns:
            dtypes[f'bond.{pattern}'] = list
            dtypes[f'bond.{pattern}.count'] = int
        for pattern in self.angle_patterns:
            dtypes[f'angle.{pattern}'] = list
            dtypes[f'angle.{pattern}.count'] = int
        return dtypes


class RingComplexityEvaluator(AbstractEvaluator):
    ID = 'ring_complexity'

    def evaluate(self, molecule, protein=None):
        mol = self.load_molecule(molecule)

        default = {
            'n_rings': 0,
            'has_small_strained_ring': False,
            'has_medium_ring': False,
            'has_macrocycle': False,
            'has_simple_fused_bicyclic': False,
            'has_spiro': False,
            'has_bridged': False,
            'has_complex_polycyclic': False,
            'n_bridgehead_atoms': 0,
            'n_spiro_atoms': 0,
        }

        try:
            Chem.SanitizeMol(mol)
            Chem.GetSymmSSSR(mol)
        except Exception:
            return default

        rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
        ring_sizes = [len(r) for r in rings]

        fused_pairs = 0
        spiro_pairs = 0
        for i, j in combinations(range(len(rings)), 2):
            overlap = len(rings[i] & rings[j])
            if overlap >= 2:
                fused_pairs += 1
            elif overlap == 1:
                spiro_pairs += 1

        n_bridgehead_atoms = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        n_spiro_atoms = rdMolDescriptors.CalcNumSpiroAtoms(mol)

        return {
            'n_rings': len(rings),
            'has_small_strained_ring': any(s in (3, 4) for s in ring_sizes),
            'has_medium_ring': any(8 <= s <= 11 for s in ring_sizes),
            'has_macrocycle': any(s >= 12 for s in ring_sizes),
            'has_simple_fused_bicyclic': (len(rings) == 2 and fused_pairs >= 1),
            'has_spiro': (n_spiro_atoms > 0 or spiro_pairs > 0),
            'has_bridged': (n_bridgehead_atoms > 0),
            'has_complex_polycyclic': (
                        len(rings) >= 3 and (fused_pairs > 1 or n_bridgehead_atoms > 0 or n_spiro_atoms > 0)),
            'n_bridgehead_atoms': n_bridgehead_atoms,
            'n_spiro_atoms': n_spiro_atoms,
        }

    @property
    def _dtypes(self):
        return {
            'n_rings': int,
            'has_small_strained_ring': bool,
            'has_medium_ring': bool,
            'has_macrocycle': bool,
            'has_simple_fused_bicyclic': bool,
            'has_spiro': bool,
            'has_bridged': bool,
            'has_complex_polycyclic': bool,
            'n_bridgehead_atoms': int,
            'n_spiro_atoms': int,
        }


class StrainEnergyEvaluator(AbstractEvaluator):
    ID = 'strain'

    def evaluate(self, molecule, protein=None):
        mol = self.load_molecule(molecule)
        try:
            return self.get_strain_energy(mol)
        except Exception:
            return {
                'raw_energy': None,
                'minimized_energy': None,
                'strain_energy': None,
                'strain_energy_method': None,
            }

    @staticmethod
    def get_strain_energy(mol, conf_id=-1):
        work = Chem.Mol(mol)
        work.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(work)

        work = Chem.AddHs(work, addCoords=True)
        work.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(work)
        Chem.SanitizeMol(work)

        try:
            props = AllChem.MMFFGetMoleculeProperties(work)
        except Exception:
            props = None

        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(work, props, confId=conf_id)
            method = 'MMFF'
        else:
            ff = AllChem.UFFGetMoleculeForceField(work, confId=conf_id)
            method = 'UFF'

        if ff is None:
            raise ValueError('force field initialization failed')

        raw_energy = ff.CalcEnergy()
        ff.Minimize(maxIts=1000)
        minimized_energy = ff.CalcEnergy()

        return {
            'raw_energy': float(raw_energy),
            'minimized_energy': float(minimized_energy),
            'strain_energy': float(raw_energy - minimized_energy),
            'strain_energy_method': method,
        }

    @property
    def _dtypes(self):
        return {
            'raw_energy': float,
            'minimized_energy': float,
            'strain_energy': float,
            'strain_energy_method': str,
        }


class RepresentationEvaluator(AbstractEvaluator):
    ID = 'representation'

    def evaluate(self, molecule, protein=None):
        molecule = self.load_molecule(molecule)
        try:
            smiles = Chem.MolToSmiles(molecule)
        except:
            smiles = None

        return {'smiles': smiles}

    @property
    def _dtypes(self):
        return {'smiles': str}


class MolPropertyEvaluator(AbstractEvaluator):
    ID = 'mol_props'

    def evaluate(self, molecule, protein=None):
        molecule = self.load_molecule(molecule)
        return {k: v for k, v in molecule.GetPropsAsDict().items() if isinstance(v, float)}

    @property
    def _dtypes(self):
        return {'*': float}


class PoseBustersEvaluator(AbstractEvaluator):
    ID = 'posebusters'

    def __init__(self, pb_conf: str = 'dock'):
        self.posebusters = PoseBusters(config=pb_conf)

    @patch('rdkit.RDLogger.EnableLog', lambda x: None)
    @patch('rdkit.RDLogger.DisableLog', lambda x: None)
    def evaluate(self, molecule, protein=None):
        result = safe_run(self.posebusters.bust, timeout=7000, mol_pred=molecule, mol_cond=protein)
        if result is None:
            return dict()

        with pd.option_context("future.no_silent_downcasting", True):
            result = dict(result.fillna(False).iloc[0])
        result['all'] = all([bool(value) if not is_nan(value) else False for value in result.values()])
        return result

    @property
    def _dtypes(self):
        return {'*': bool}


class GeometryEvaluator(AbstractEvaluator):
    ID = 'geometry'

    def evaluate(self, molecule, protein=None):
        mol = self.load_molecule(molecule)
        data = self.get_distances_and_angles(mol)
        return data

    @staticmethod
    def angle_repr(mol, triplet):
        i = mol.GetAtomWithIdx(triplet[0]).GetSymbol()
        j = mol.GetAtomWithIdx(triplet[1]).GetSymbol()
        k = mol.GetAtomWithIdx(triplet[2]).GetSymbol()
        ij = BOND_SYMBOLS[mol.GetBondBetweenAtoms(triplet[0], triplet[1]).GetBondType()]
        jk = BOND_SYMBOLS[mol.GetBondBetweenAtoms(triplet[1], triplet[2]).GetBondType()]

        # Unified (sorted) representation
        if i < k:
            return f'{i}{ij}{j}{jk}{k}'
        elif i > j:
            return f'{k}{jk}{j}{ij}{i}'
        elif ij <= jk:
            return f'{i}{ij}{j}{jk}{k}'
        else:
            return f'{k}{jk}{j}{ij}{i}'

    @staticmethod
    def bond_repr(mol, pair):
        i = mol.GetAtomWithIdx(pair[0]).GetSymbol()
        j = mol.GetAtomWithIdx(pair[1]).GetSymbol()
        ij = BOND_SYMBOLS[mol.GetBondBetweenAtoms(pair[0], pair[1]).GetBondType()]
        # Unified (sorted) representation
        return f'{i}{ij}{j}' if i <= j else f'{j}{ij}{i}'

    @staticmethod
    def get_bond_distances(mol, bonds):
        i, j = np.array(bonds).T
        x = mol.GetConformer().GetPositions()
        xi = x[i]
        xj = x[j]
        bond_distances = np.linalg.norm(xi - xj, axis=1)
        return bond_distances

    @staticmethod
    def get_angle_values(mol, triplets):
        i, j, k = np.array(triplets).T
        x = mol.GetConformer().GetPositions()
        xi = x[i]
        xj = x[j]
        xk = x[k]
        vji = xi - xj
        vjk = xk - xj
        angles = np.arccos((vji * vjk).sum(axis=1) / (np.linalg.norm(vji, axis=1) * np.linalg.norm(vjk, axis=1)))
        return np.degrees(angles)

    @staticmethod
    def get_distances_and_angles(mol):
        data = defaultdict(list)
        bonds = _get_bond_atom_indices(mol)
        distances = GeometryEvaluator.get_bond_distances(mol, bonds)
        for b, d in zip(bonds, distances):
            data[GeometryEvaluator.bond_repr(mol, b)].append(d)

        triplets = _get_angle_atom_indices(bonds)
        angles = GeometryEvaluator.get_angle_values(mol, triplets)
        for t, a in zip(triplets, angles):
            data[GeometryEvaluator.angle_repr(mol, t)].append(a)

        return data

    @property
    def _dtypes(self):
        return {'*': list}


class EnergyEvaluator(AbstractEvaluator):
    ID = 'energy'

    def evaluate(self, molecule, protein=None):
        molecule = self.load_molecule(molecule)
        try:
            energy = self.get_energy(molecule)
        except:
            energy = None
        return {'energy': energy}

    @staticmethod
    def get_energy(mol, conf_id=-1):
        mol = Chem.AddHs(mol, addCoords=True)
        uff = UFFGetMoleculeForceField(mol, confId=conf_id)
        e_uff = uff.CalcEnergy()
        return e_uff

    @property
    def _dtypes(self):
        return {'energy': float}


class InteractionsEvaluator(AbstractEvaluator):
    ID = 'interactions'

    def __init__(self, reduce='./reduce'):
        self.reduce = reduce

    @property
    def default_profile(self):
        return {i: 0 for i in INTERACTION_LIST}

    def evaluate(self, molecule, protein=None):
        molecule = self.load_molecule(molecule)
        profile = self.default_profile
        try:
            ligand_plf = prepare_ligand(molecule)
            protein_plf = read_protein(str(protein), reduce_exec=self.reduce)
            interactions = profile_detailed(ligand_plf, protein_plf)
            if not interactions.empty:
                profile.update(dict(interactions.interaction.value_counts()))
        except Exception:
            pass
        return profile

    @property
    def _dtypes(self):
        return {'*': int}


class GninaEvalulator(AbstractEvaluator):
    ID = 'gnina'

    def __init__(self, gnina):
        self.gnina = gnina

    def evaluate(self, molecule, protein=None):
        with tempfile.TemporaryDirectory() as tmpdir:
            molecule = self.save_molecule(molecule, sdf_path=Path(tmpdir, 'molecule.sdf'))
            n_atoms = self.load_molecule(molecule).GetNumAtoms()

            score_only_cmd = (
                f'{self.gnina} -r {str(protein)} -l {str(molecule)} '
                f'--score_only --seed 42 --no_gpu'
            )
            minimize_cmd = (
                f'{self.gnina} -r {str(protein)} -l {str(molecule)} '
                f'--minimize --seed 42 --no_gpu'
            )

            score_only_result = subprocess.run(
                score_only_cmd, shell=True, capture_output=True, text=True, timeout=7000
            )
            minimize_result = subprocess.run(
                minimize_cmd, shell=True, capture_output=True, text=True, timeout=7000
            )

        raw_scores = self.read_gnina_results(score_only_result, prefix='raw_pose')
        minimized_scores = self.read_gnina_results(minimize_result, prefix='minimized')

        res = {}
        res.update(raw_scores)
        res.update(minimized_scores)

        # ligand efficiency
        if n_atoms > 0:
            if res.get('raw_pose_vina_score') is not None:
                res['raw_pose_vina_efficiency'] = res['raw_pose_vina_score'] / n_atoms
            else:
                res['raw_pose_vina_efficiency'] = None

            if res.get('raw_pose_gnina_score') is not None:
                res['raw_pose_gnina_efficiency'] = res['raw_pose_gnina_score'] / n_atoms
            else:
                res['raw_pose_gnina_efficiency'] = None

            if res.get('minimized_vina_score') is not None:
                res['minimized_vina_efficiency'] = res['minimized_vina_score'] / n_atoms
            else:
                res['minimized_vina_efficiency'] = None

            if res.get('minimized_gnina_score') is not None:
                res['minimized_gnina_efficiency'] = res['minimized_gnina_score'] / n_atoms
            else:
                res['minimized_gnina_efficiency'] = None
        else:
            res['raw_pose_vina_efficiency'] = None
            res['raw_pose_gnina_efficiency'] = None
            res['minimized_vina_efficiency'] = None
            res['minimized_gnina_efficiency'] = None

        return res

    @staticmethod
    def read_gnina_results(gnina_result, prefix='gnina'):
        res = {
            f'{prefix}_vina_score': None,
            f'{prefix}_gnina_score': None,
            f'{prefix}_cnn_score': None,
            f'{prefix}_rmsd': None,
        }

        if gnina_result.returncode != 0:
            print(gnina_result.stderr)
            return res

        for line in gnina_result.stdout.splitlines():
            parts = line.split()
            if not parts:
                continue

            if line.startswith('Affinity'):
                res[f'{prefix}_vina_score'] = float(parts[1])
            elif line.startswith('CNNaffinity'):
                res[f'{prefix}_gnina_score'] = float(parts[1])
            elif line.startswith('CNNscore'):
                res[f'{prefix}_cnn_score'] = float(parts[1])
            elif line.startswith('RMSD'):
                res[f'{prefix}_rmsd'] = float(parts[1])

        return res

    @property
    def _dtypes(self):
        return {
            'raw_pose_vina_score': float,
            'raw_pose_gnina_score': float,
            'raw_pose_cnn_score': float,
            'raw_pose_rmsd': float,
            'raw_pose_vina_efficiency': float,
            'raw_pose_gnina_efficiency': float,

            'minimized_vina_score': float,
            'minimized_gnina_score': float,
            'minimized_cnn_score': float,
            'minimized_rmsd': float,
            'minimized_vina_efficiency': float,
            'minimized_gnina_efficiency': float,
        }


class MedChemEvaluator(AbstractEvaluator):
    ID = 'medchem'

    def __init__(self, connectivity_threshold=1.0):
        self.connectivity_threshold = connectivity_threshold

    def evaluate(self, molecule, protein=None):
        molecule = self.load_molecule(molecule)

        size = self.calculate_molecule_size(molecule)
        valid = self.is_valid(molecule)

        result = {
            'valid': valid,
            'connected': None,
            'valence_satisfied': None,
            'chemistry_sanity': None,
            'qed': None,
            'sa': None,
            'logp': None,
            'tpsa': None,
            'mol_wt': None,
            'hba': None,
            'hbd': None,
            'lipinski': None,
            'lipinski_violations': None,
            'veber': None,
            'n_rotatable_bonds': None,
            'size': size,
        }

        if not valid:
            return result

        Chem.SanitizeMol(molecule)

        connected = self.is_connected(molecule)
        valence_satisfied = self.valence_satisfied(molecule)
        chemistry_sanity = self.chemistry_sanity(molecule, connected, valence_satisfied)

        logp = self.calculate_logp(molecule)
        tpsa = rdMolDescriptors.CalcTPSA(molecule)
        mol_wt = Descriptors.MolWt(molecule)
        hba = Lipinski.NumHAcceptors(molecule)
        hbd = Lipinski.NumHDonors(molecule)
        n_rotatable_bonds = Lipinski.NumRotatableBonds(molecule)

        qed = self.calculate_qed(molecule)
        sa = self.calculate_sa(molecule)

        lipinski_violations = int(mol_wt > 500) + int(logp > 5) + int(hba > 10) + int(hbd > 5)
        lipinski = lipinski_violations <= 1
        veber = (tpsa <= 140) and (n_rotatable_bonds <= 10)

        result.update({
            'connected': connected,
            'valence_satisfied': valence_satisfied,
            'chemistry_sanity': chemistry_sanity,
            'qed': qed,
            'sa': sa,
            'logp': logp,
            'tpsa': tpsa,
            'mol_wt': mol_wt,
            'hba': hba,
            'hbd': hbd,
            'lipinski': lipinski,
            'lipinski_violations': lipinski_violations,
            'veber': veber,
            'n_rotatable_bonds': n_rotatable_bonds,
        })
        return result

    @staticmethod
    def is_valid(rdmol):
        if rdmol is None or rdmol.GetNumAtoms() < 1:
            return False

        _mol = Chem.Mol(rdmol)
        try:
            Chem.SanitizeMol(_mol)
        except ValueError:
            return False

        return True

    def is_connected(self, rdmol):
        if rdmol.GetNumAtoms() < 1:
            return False

        frags = Chem.GetMolFrags(rdmol)
        if len(frags) == 0:
            return False
        largest = max(len(frag) for frag in frags)
        return (largest / rdmol.GetNumAtoms()) >= self.connectivity_threshold

    @staticmethod
    def valence_satisfied(rdmol):
        _mol = Chem.Mol(rdmol)
        try:
            Chem.SanitizeMol(_mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            return True
        except Exception:
            return False

    @staticmethod
    def chemistry_sanity(rdmol, connected=None, valence_satisfied=None):
        try:
            no_dummy = all(atom.GetAtomicNum() > 0 for atom in rdmol.GetAtoms())
            no_radical = all(atom.GetNumRadicalElectrons() == 0 for atom in rdmol.GetAtoms())
            no_query = not rdmol.HasQuery()
            return bool(no_dummy and no_radical and no_query and connected and valence_satisfied)
        except Exception:
            return False

    @staticmethod
    def calculate_qed(rdmol):
        try:
            return QED.qed(rdmol)
        except:
            return None

    @staticmethod
    def calculate_sa(rdmol):
        try:
            sa = calculateScore(rdmol)
            return sa
        except:
            return None

    @staticmethod
    def calculate_logp(rdmol):
        try:
            return Crippen.MolLogP(rdmol)
        except:
            return None

    @staticmethod
    def calculate_molecule_size(mol):
        return mol.GetNumHeavyAtoms()

    @property
    def _dtypes(self):
        return {
            'valid': bool,
            'connected': bool,
            'valence_satisfied': bool,
            'chemistry_sanity': bool,
            'qed': float,
            'sa': float,
            'logp': float,
            'tpsa': float,
            'mol_wt': float,
            'hba': int,
            'hbd': int,
            'lipinski': bool,
            'lipinski_violations': int,
            'veber': bool,
            'n_rotatable_bonds': int,
            'size': int,
        }


class ClashEvaluator(AbstractEvaluator):
    ID = 'clashes'

    def __init__(self, margin=0.75, ignore={'H'}):
        self.margin = margin
        self.ignore = ignore

    def evaluate(self, molecule=None, protein=None):
        result = {
            'passed_clash_score_ligands': None,
            'passed_clash_score_pockets': None,
            'passed_clash_score_between': None,
        }
        if molecule is not None:
            molecule = self.load_molecule(molecule)
            clash_score = self.clash_score(molecule)
            result['clash_score_ligands'] = clash_score
            result['passed_clash_score_ligands'] = (clash_score == 0)

        if protein is not None:
            protein = Chem.MolFromPDBFile(str(protein), sanitize=False)
            clash_score = self.clash_score(protein)
            result['clash_score_pockets'] = clash_score
            result['passed_clash_score_pockets'] = (clash_score == 0)

        if molecule is not None and protein is not None:
            clash_score = self.clash_score(molecule, protein)
            result['clash_score_between'] = clash_score
            result['passed_clash_score_between'] = (clash_score == 0)

        return result

    def clash_score(self, rdmol1, rdmol2=None):
        """
        Computes a clash score as the number of atoms that have at least one
        clash divided by the number of atoms in the molecule.

        INTERMOLECULAR CLASH SCORE
        If rdmol2 is provided, the score is the percentage of atoms in rdmol1
        that have at least one clash with rdmol2.
        We define a clash if two atoms are closer than "margin times the sum of
        their van der Waals radii".

        INTRAMOLECULAR CLASH SCORE
        If rdmol2 is not provided, the score is the percentage of atoms in rdmol1
        that have at least one clash with other atoms in rdmol1.
        In this case, a clash is defined by margin times the atoms' smallest
        covalent radii (among single, double and triple bond radii). This is done
        so that this function is applicable even if no connectivity information is
        available.
        """

        intramolecular = rdmol2 is None
        if intramolecular:
            rdmol2 = rdmol1

        coord1, radii1 = self.coord_and_radii(rdmol1, intramolecular=intramolecular)
        coord2, radii2 = self.coord_and_radii(rdmol2, intramolecular=intramolecular)

        dist = np.sqrt(np.sum((coord1[:, None, :] - coord2[None, :, :]) ** 2, axis=-1))
        if intramolecular:
            np.fill_diagonal(dist, np.inf)

        clashes = dist < self.margin * (radii1[:, None] + radii2[None, :])
        clashes = np.any(clashes, axis=1)
        return np.mean(clashes)

    def coord_and_radii(self, rdmol, intramolecular):
        _periodic_table = Chem.GetPeriodicTable()
        _get_radius = _periodic_table.GetRcovalent if intramolecular else _periodic_table.GetRvdw

        coord = rdmol.GetConformer().GetPositions()
        radii = np.array([_get_radius(a.GetSymbol()) for a in rdmol.GetAtoms()])

        mask = np.array([a.GetSymbol() not in self.ignore for a in rdmol.GetAtoms()])
        coord = coord[mask]
        radii = radii[mask]

        assert coord.shape[0] == radii.shape[0]
        return coord, radii

    @property
    def _dtypes(self):
        return {
            'clash_score_ligands': float,
            'clash_score_pockets': float,
            'clash_score_between': float,
            'passed_clash_score_ligands': bool,
            'passed_clash_score_pockets': bool,
            'passed_clash_score_between': bool,
        }


class RingCountEvaluator(AbstractEvaluator):
    ID = 'ring_count'

    def evaluate(self, molecule, protein=None):
        _mol = self.load_molecule(molecule)

        try:
            _mol.UpdatePropertyCache()
        except ValueError:
            return {}
        Chem.GetSymmSSSR(_mol)

        rings = _mol.GetRingInfo().AtomRings()
        ring_sizes = [len(r) for r in rings]

        ring_counts = defaultdict(int)
        for k in ring_sizes:
            ring_counts[f"num_{k}_rings"] += 1

        return ring_counts

    @property
    def _dtypes(self):
        return {'*': int}


class ChemblRingEvaluator(AbstractEvaluator):
    ID = 'chembl_ring_systems'

    def __init__(self):
        self.ring_system_lookup = RingSystemLookup()  # ChEMBL

    def evaluate(self, molecule, protein=None):

        results = {
            'min_ring_smi': None,
            'min_ring_freq_gt0_': None,
            'min_ring_freq_gt10_': None,
            'min_ring_freq_gt100_': None,
        }

        molecule = self.load_molecule(molecule)

        try:
            Chem.SanitizeMol(molecule)
            freq_list = self.ring_system_lookup.process_mol(molecule)
        except ValueError:
            return results

        min_ring, min_freq = get_min_ring_frequency(freq_list)

        return {
            'min_ring_smi': min_ring,
            'min_ring_freq_gt0_': min_freq > 0,
            'min_ring_freq_gt10_': min_freq > 10,
            'min_ring_freq_gt100_': min_freq > 100,
        }

    @property
    def _dtypes(self):
        return {
            'min_ring_smi': str,
            'min_ring_freq_gt0_': bool,
            'min_ring_freq_gt10_': bool,
            'min_ring_freq_gt100_': bool,
        }


class REOSEvaluator(AbstractEvaluator):
    # Based on https://practicalcheminformatics.blogspot.com/2024/05/generative-molecular-design-isnt-as.html
    ID = 'reos'

    def __init__(self):
        self.reos = REOS()

    def evaluate(self, molecule, protein=None):

        molecule = self.load_molecule(molecule)
        try:
            Chem.SanitizeMol(molecule)
        except ValueError:
            return {rule_set: False for rule_set in self.reos.get_available_rule_sets()}

        results = {}
        for rule_set in self.reos.get_available_rule_sets():
            self.reos.set_active_rule_sets([rule_set])
            if rule_set == 'PW':
                self.reos.drop_rule('furans')

            reos_res = self.reos.process_mol(molecule)
            results[rule_set] = reos_res[0] == 'ok'

        results['all'] = all([bool(value) if not is_nan(value) else False for value in results.values()])
        return results

    @property
    def _dtypes(self):
        return {'*': bool}


class FullEvaluator(AbstractEvaluator):
    def __init__(
            self,
            pb_conf: str = 'dock',
            gnina: Optional[Union[Path, str]] = None,
            reduce: Optional[Union[Path, str]] = None,
            connectivity_threshold: float = 1.0,
            margin: float = 0.75,
            ignore: Set[str] = {'H'},
            exclude_evaluators: Collection[str] = [],
    ):
        all_evaluators = [
            RepresentationEvaluator(),
            MolPropertyEvaluator(),
            PoseBustersEvaluator(pb_conf=pb_conf),
            MedChemEvaluator(connectivity_threshold=connectivity_threshold),
            ClashEvaluator(margin=margin, ignore=ignore),
            GeometryEvaluator(),
            FixedGeometryEvaluator(),
            RingCountEvaluator(),
            RingComplexityEvaluator(),
            EnergyEvaluator(),
            StrainEnergyEvaluator(),
            ChemblRingEvaluator(),
            REOSEvaluator(),
        ]

        if gnina is not None:
            all_evaluators.append(GninaEvalulator(gnina=gnina))
        else:
            print(f'Evaluator [{GninaEvalulator.ID}] is not included')
        if reduce is not None:
            all_evaluators.append(InteractionsEvaluator(reduce=reduce))
        else:
            print(f'Evaluator [{InteractionsEvaluator.ID}] is not included')

        self.evaluators = []
        for e in all_evaluators:
            if e.ID in exclude_evaluators:
                print(f'Excluded Evaluator [{e.ID}]')
            else:
                self.evaluators.append(e)

        print('Will use the following evaluators:')
        for e in self.evaluators:
            print(f'- [{e.ID}]')

    def evaluate(self, molecule, protein):
        results = {}
        for evaluator in self.evaluators:
            results.update(evaluator(molecule, protein))
        return results

    @property
    def _dtypes(self):
        all_dtypes = {}
        for evaluator in self.evaluators:
            all_dtypes.update(evaluator.dtypes)
        return all_dtypes


########################################################################################
################################# Collection Metrics ###################################
########################################################################################


class AbstractCollectionEvaluator:
    ID = None

    def __call__(self, smiles: Collection[str], timeout=7000):
        """
        Args:
            smiles (Collection[smiles]): input list of SMILES

        Returns:
            metrics (dict): dictionary of metrics
        """
        if self.ID is not None:
            print(f'Running CollectionEvaluator [{self.ID}]')

        RDLogger.DisableLog('rdApp.*')
        self.check_format(smiles)
        # timeout handler
        signal.signal(signal.SIGALRM, timeout_handler)
        try:
            signal.alarm(timeout)
            results = self.evaluate(smiles)
        except TimeoutError:
            print(f'Error when evaluating [{self.ID}]: Timeout after {timeout} seconds')
            signal.alarm(0)
            return {}
        except Exception as e:
            print(f'Error when evaluating [{self.ID}]: {e}')
            signal.alarm(0)
            return {}
        finally:
            print(f'Finished CollectionEvaluator [{self.ID}]')
            signal.alarm(0)
        return results

    @staticmethod
    def check_format(smiles):
        assert len(smiles) > 0, 'List of input SMILES cannot be empty'
        assert isinstance(smiles, Collection), 'Only list of SMILES supported'
        assert isinstance(smiles[0], str), 'Only list of SMILES supported'


class InternalDiversityEvaluator(AbstractCollectionEvaluator):
    ID = 'internal_diversity'

    def __init__(self, radius=2, n_bits=2048):
        self.radius = radius
        self.n_bits = n_bits

    def evaluate(self, smiles: Collection[str]):
        smiles = [safe_canonicalize_smiles(s) for s in smiles]
        smiles = [s for s in smiles if s is not None]
        smiles = sorted(set(smiles))

        mols = [Chem.MolFromSmiles(s) for s in smiles]
        mols = [m for m in mols if m is not None]

        if len(mols) < 2:
            return {
                'internal_diversity': None,
                'mean_pairwise_tanimoto': None,
            }

        fps = [AllChem.GetMorganFingerprintAsBitVect(m, self.radius, nBits=self.n_bits) for m in mols]

        sims = []
        for i in range(len(fps)):
            sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))

        mean_sim = float(np.mean(sims)) if len(sims) > 0 else None
        return {
            'internal_diversity': None if mean_sim is None else 1.0 - mean_sim,
            'mean_pairwise_tanimoto': mean_sim,
        }


class MurckoScaffoldDiversityEvaluator(AbstractCollectionEvaluator):
    ID = 'murcko'

    def __init__(self, reference_smiles: Collection[str] = None):
        self.reference_smiles = reference_smiles

    @staticmethod
    def _scaffolds(smiles):
        scaffolds = []
        for smi in smiles:
            mol = mol_from_smiles_safe(smi)
            if mol is None:
                continue
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                if scaf:
                    scaffolds.append(scaf)
            except Exception:
                pass
        return scaffolds

    def evaluate(self, smiles: Collection[str]):
        smiles = [safe_canonicalize_smiles(s) for s in smiles]
        smiles = [s for s in smiles if s is not None]
        smiles = sorted(set(smiles))

        scaffolds = self._scaffolds(smiles)
        unique_scaffolds = sorted(set(scaffolds))

        out = {
            'murcko_unique_scaffolds': len(unique_scaffolds),
            'murcko_scaffold_diversity': None if len(smiles) == 0 else len(unique_scaffolds) / len(smiles),
        }

        if self.reference_smiles is not None:
            ref_scaffolds = set(self._scaffolds(self.reference_smiles))
            if len(unique_scaffolds) > 0:
                novel = [s for s in unique_scaffolds if s not in ref_scaffolds]
                out['murcko_scaffold_novelty'] = len(novel) / len(unique_scaffolds)
            else:
                out['murcko_scaffold_novelty'] = None

        return out


class UniquenessEvaluator(AbstractCollectionEvaluator):
    ID = 'uniqueness'

    def evaluate(self, smiles: Collection[str]):
        smiles = [safe_canonicalize_smiles(s) for s in smiles]
        smiles = [s for s in smiles if s is not None]
        if len(smiles) == 0:
            return {'uniqueness': None}
        return {'uniqueness': len(set(smiles)) / len(smiles)}


class NoveltyEvaluator(AbstractCollectionEvaluator):
    ID = 'novelty'

    def __init__(self, reference_smiles: Collection[str]):
        self.reference_smiles = set(
            [s for s in (safe_canonicalize_smiles(x) for x in reference_smiles) if s is not None]
        )
        assert len(self.reference_smiles) > 0, 'reference smiles cannot be empty'

    def evaluate(self, smiles: Collection[str]):
        smiles = [safe_canonicalize_smiles(s) for s in smiles]
        smiles = [s for s in smiles if s is not None]
        smiles = set(smiles)
        if len(smiles) == 0:
            return {'novelty': None}
        novel = [smi for smi in smiles if smi not in self.reference_smiles]
        return {'novelty': len(novel) / len(smiles)}


def canonical_smiles(smiles):
    for smi in smiles:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                yield Chem.MolToSmiles(mol)
        except:
            yield None


class FCDEvaluator(AbstractCollectionEvaluator):
    ID = 'fcd'

    def __init__(self, reference_smiles: Collection[str]):
        self.reference_smiles = list(reference_smiles)
        assert len(self.reference_smiles) > 0, 'List of refernce SMILES cannot be empty'

    def evaluate(self, smiles: Collection[str]):
        if len(smiles) > len(self.reference_smiles):
            print('Number of reference molecules should be greater than number of input molecules')
            return {'fcd': None}

        np.random.seed(42)
        reference_smiles = np.random.choice(self.reference_smiles, len(smiles), replace=False).tolist()
        reference_smiles_canonical = [w for w in canonical_smiles(reference_smiles) if w is not None]
        smiles_canonical = [w for w in canonical_smiles(smiles) if w is not None]
        fcd = get_fcd(reference_smiles_canonical, smiles_canonical)
        return {'fcd': fcd}


class RingDistributionEvaluator(AbstractCollectionEvaluator):
    ID = 'ring_system_distribution'

    def __init__(self, reference_smiles: Collection[str], jsd_on_k_most_freq: Collection[int] = ()):
        self.ring_system_finder = RingSystemFinder()
        self.ref_ring_dict = self.compute_ring_dict(reference_smiles)
        self.jsd_on_k_most_freq = jsd_on_k_most_freq

    def compute_ring_dict(self, molecules):

        ring_system_dict = defaultdict(int)

        for mol in tqdm(molecules, desc="Computing ring systems"):

            if isinstance(mol, str):
                mol = Chem.MolFromSmiles(mol)

            try:
                ring_system_list = self.ring_system_finder.find_ring_systems(mol, as_mols=True)
            except ValueError:
                print(f"WARNING[{type(self).__name__}]: error while computing ring systems; skipping molecule.")
                continue

            for ring in ring_system_list:
                inchi_key = Chem.MolToInchiKey(ring)
                ring_system_dict[inchi_key] += 1

        return ring_system_dict

    def precision(self, query_ring_dict):
        query_ring_systems = set(query_ring_dict.keys())
        ref_ring_systems = set(self.ref_ring_dict.keys())
        intersection = ref_ring_systems & query_ring_systems
        return len(intersection) / len(query_ring_systems) if len(query_ring_systems) > 0 else 0

    def recall(self, query_ring_dict):
        query_ring_systems = set(query_ring_dict.keys())
        ref_ring_systems = set(self.ref_ring_dict.keys())
        intersection = ref_ring_systems & query_ring_systems
        return len(intersection) / len(ref_ring_systems) if len(ref_ring_systems) > 0 else 0

    def jsd(self, query_ring_dict, k_most_freq=None):

        if k_most_freq is None:
            # example on the union of all ring systems
            sample_space = set(self.ref_ring_dict.keys()) | set(query_ring_dict.keys())
        else:
            # evaluate only on the k most common rings from the reference set
            sorted_rings = [k for k, v in sorted(self.ref_ring_dict.items(), key=lambda item: item[1], reverse=True)]
            sample_space = sorted_rings[:k_most_freq]

        p = np.zeros(len(sample_space))
        q = np.zeros(len(sample_space))

        for i, inchi_key in enumerate(sample_space):
            p[i] = self.ref_ring_dict.get(inchi_key, 0)
            q[i] = query_ring_dict.get(inchi_key, 0)

        # normalize
        p = p / np.sum(p)
        q = q / np.sum(q)

        return jensenshannon(p, q)

    def evaluate(self, smiles: Collection[str]):

        query_ring_dict = self.compute_ring_dict(smiles)

        out = {
            "precision": self.precision(query_ring_dict),
            "recall": self.recall(query_ring_dict),
            "jsd": self.jsd(query_ring_dict),
        }

        out.update(
            {f"jsd_{k}_most_freq": self.jsd(query_ring_dict, k_most_freq=k) for k in self.jsd_on_k_most_freq}
        )

        return out


class FullCollectionEvaluator(AbstractCollectionEvaluator):
    def __init__(
            self,
            reference_smiles: Collection[str] = None,
            exclude_evaluators: Collection[str] = []
    ):
        self.evaluators = [
            UniquenessEvaluator(),
            InternalDiversityEvaluator(),
            MurckoScaffoldDiversityEvaluator(reference_smiles=reference_smiles),
        ]

        if reference_smiles is not None and len(reference_smiles) > 0:
            self.evaluators.extend([
                NoveltyEvaluator(reference_smiles=reference_smiles),
                FCDEvaluator(reference_smiles=reference_smiles),
                RingDistributionEvaluator(reference_smiles, jsd_on_k_most_freq=[10, 100, 1000, 10000]),
            ])

        self.evaluators = [e for e in self.evaluators if e.ID not in exclude_evaluators]

    def evaluate(self, smiles):
        results = {}
        for evaluator in self.evaluators:
            results.update(evaluator(smiles))
        return results


