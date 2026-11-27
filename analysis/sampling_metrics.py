import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    QED,
    rdMolDescriptors,
)
from rdkit.Chem.Scaffolds import MurckoScaffold

from analysis.sascorer import calculateScore


TARGET_BONDS = [
    "C-C", "C=C", "C-O", "C=O", "C-N", "C-F", "C=N", "C-Cl", "C-S"
]

TARGET_ANGLE_PATTERNS = [
    "CCC", "CC=C", "OC=O", "NC=O", "CNC", "COC", "CN=C", "CSC"
]

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "Cl": 1.75,
}


def load_smiles_txt(path):
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return set(x.strip() for x in f if x.strip())


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def summarize_numeric(values):
    vals = [float(v) for v in values if v is not None and not math.isnan(v)]
    if len(vals) == 0:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None, "n": 0}
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def to_canonical_smiles(mol):
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol)


def bond_symbol(bond):
    bt = bond.GetBondType()
    if bt == Chem.rdchem.BondType.SINGLE:
        return "-"
    if bt == Chem.rdchem.BondType.DOUBLE:
        return "="
    if bt == Chem.rdchem.BondType.TRIPLE:
        return "#"
    if bt == Chem.rdchem.BondType.AROMATIC:
        return ":"
    return "?"


def get_bond_pattern(bond):
    a1 = bond.GetBeginAtom().GetSymbol()
    a2 = bond.GetEndAtom().GetSymbol()
    sep = bond_symbol(bond)
    k1 = f"{a1}{sep}{a2}"
    k2 = f"{a2}{sep}{a1}"
    for k in (k1, k2):
        if k in TARGET_BONDS:
            return k
    return None


def get_angle_patterns(mol):
    out = Counter()
    for j in mol.GetAtoms():
        nbrs = list(j.GetNeighbors())
        if len(nbrs) < 2:
            continue
        for m in range(len(nbrs)):
            for n in range(m + 1, len(nbrs)):
                i = nbrs[m]
                k = nbrs[n]
                b1 = mol.GetBondBetweenAtoms(i.GetIdx(), j.GetIdx())
                b2 = mol.GetBondBetweenAtoms(j.GetIdx(), k.GetIdx())

                s1, sj, s2 = i.GetSymbol(), j.GetSymbol(), k.GetSymbol()
                p1 = f"{s1}{sj}{s2}"
                p2 = f"{s1}{sj}{bond_symbol(b2)}{s2}" if bond_symbol(b2) == "=" else p1
                p3 = f"{s2}{sj}{bond_symbol(b1)}{s1}" if bond_symbol(b1) == "=" else f"{s2}{sj}{s1}"

                for p in (p1, p2, p3):
                    if p in TARGET_ANGLE_PATTERNS:
                        out[p] += 1
    return out


def ring_profile(mol):
    ring_info = mol.GetRingInfo()
    atom_rings = [set(r) for r in ring_info.AtomRings()]
    sizes = [len(r) for r in atom_rings]

    has_5 = any(x == 5 for x in sizes)
    has_6 = any(x == 6 for x in sizes)
    has_small_strained = any(x in (3, 4) for x in sizes)
    has_large_medium = any(x >= 8 for x in sizes)

    fused_pairs = 0
    for i in range(len(atom_rings)):
        for j in range(i + 1, len(atom_rings)):
            if len(atom_rings[i] & atom_rings[j]) >= 2:
                fused_pairs += 1

    simple_fused_bicycle = fused_pairs >= 1 and len(atom_rings) == 2
    highly_fused_poly = len(atom_rings) >= 4 and fused_pairs >= 3

    return {
        "five_membered_ring": int(has_5),
        "six_membered_ring": int(has_6),
        "simple_fused_bicycle": int(simple_fused_bicycle),
        "strained_small_ring": int(has_small_strained),
        "large_medium_ring": int(has_large_medium),
        "highly_fused_polycycle": int(highly_fused_poly),
    }


def molecule_sanity_check(mol):
    try:
        mol = Chem.Mol(mol)
        Chem.SanitizeMol(mol)
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        return False

    if any(atom.GetAtomicNum() <= 0 for atom in mol.GetAtoms()):
        return False
    if Descriptors.NumRadicalElectrons(mol) > 0:
        return False
    if any(abs(atom.GetFormalCharge()) > 3 for atom in mol.GetAtoms()):
        return False
    return True


def valence_ok(mol):
    try:
        mol = Chem.Mol(mol)
        mol.UpdatePropertyCache(strict=False)
        return all(not atom.HasValenceViolation() for atom in mol.GetAtoms())
    except Exception:
        return False


def get_fp(mol):
    return Chem.RDKFingerprint(mol)


def internal_diversity(mols, max_pairs=200000, seed=2026):
    if len(mols) < 2:
        return 0.0
    fps = [get_fp(m) for m in mols]
    pairs = []
    rng = random.Random(seed)
    total_pairs = len(fps) * (len(fps) - 1) // 2
    if total_pairs <= max_pairs:
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                pairs.append((i, j))
    else:
        seen = set()
        while len(seen) < max_pairs:
            i = rng.randrange(len(fps))
            j = rng.randrange(len(fps))
            if i >= j:
                continue
            seen.add((i, j))
        pairs = list(seen)

    vals = []
    for i, j in pairs:
        vals.append(1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    return float(np.mean(vals)) if vals else 0.0


def scaffold_of(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return ""


def calc_sa_transformed(mol):
    sa = calculateScore(mol)
    return round((10.0 - sa) / 9.0, 4)


def calc_strain_energy(mol):
    mol = Chem.Mol(mol)
    if mol.GetNumConformers() == 0:
        return None
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props)
            if ff is not None:
                return float(ff.CalcEnergy())
    except Exception:
        pass
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol)
        if ff is not None:
            return float(ff.CalcEnergy())
    except Exception:
        pass
    return None


def rdkit_mol_from_generated_obj(obj):
    if hasattr(obj, "rdkit_mol"):
        return Chem.Mol(obj.rdkit_mol)
    if isinstance(obj, Chem.Mol):
        return Chem.Mol(obj)
    return None


class SamplingMetricsEvaluator:
    def __init__(self, dataset_smiles_list=None):
        self.dataset_smiles_list = dataset_smiles_list

    def evaluate(self, mol_objects, target_name="unknown"):
        total = len(mol_objects)

        valid_mols = []
        usable_mols = []
        usable_smiles = []
        scaffolds = []

        bond_counter = Counter()
        angle_counter = Counter()
        ring_counter = Counter()

        valid_count = 0
        valence_ok_count = 0
        connected_count = 0
        sanity_count = 0

        qed_vals, sa_vals, logp_vals, tpsa_vals, mw_vals, strain_vals = [], [], [], [], [], []

        for obj in mol_objects:
            mol = rdkit_mol_from_generated_obj(obj)
            if mol is None:
                continue

            is_valid = False
            try:
                Chem.SanitizeMol(mol)
                is_valid = True
            except Exception:
                is_valid = False

            if not is_valid:
                continue

            valid_count += 1
            valid_mols.append(mol)

            if valence_ok(mol):
                valence_ok_count += 1

            if molecule_sanity_check(mol):
                sanity_count += 1

            frags = Chem.GetMolFrags(mol, asMols=True)
            largest = max(frags, key=lambda x: x.GetNumAtoms()) if len(frags) > 0 else mol
            is_connected = (largest.GetNumAtoms() == mol.GetNumAtoms())
            if is_connected:
                connected_count += 1
            else:
                mol = largest

            smi = to_canonical_smiles(mol)

            usable_mols.append(mol)
            usable_smiles.append(smi)
            scaffolds.append(scaffold_of(mol))

            for b in mol.GetBonds():
                k = get_bond_pattern(b)
                if k is not None:
                    bond_counter[k] += 1

            angle_counter.update(get_angle_patterns(mol))
            ring_counter.update(ring_profile(mol))

            qed_vals.append(float(QED.qed(mol)))
            sa_vals.append(float(calc_sa_transformed(mol)))
            logp_vals.append(float(Crippen.MolLogP(mol)))
            tpsa_vals.append(float(rdMolDescriptors.CalcTPSA(mol)))
            mw_vals.append(float(Descriptors.MolWt(mol)))
            strain_vals.append(calc_strain_energy(mol))

        unique_smiles = sorted(set(usable_smiles))
        uniqueness = len(unique_smiles) / max(len(usable_smiles), 1)

        if self.dataset_smiles_list is None:
            novelty = None
        else:
            novel_smiles = [x for x in unique_smiles if x not in self.dataset_smiles_list]
            novelty = len(novel_smiles) / max(len(unique_smiles), 1)

        unique_usable_mols = [Chem.MolFromSmiles(s) for s in unique_smiles if s]
        internal_div = internal_diversity(unique_usable_mols)
        scaffold_unique = len(set([x for x in scaffolds if x]))
        scaffold_div = scaffold_unique / max(len(unique_smiles), 1)

        summary = {
            "target_name": target_name,
            "n_generated": total,
            "validity": valid_count / max(total, 1),
            "valence_satisfied_rate": valence_ok_count / max(valid_count, 1),
            "connectivity": connected_count / max(valid_count, 1),
            "chemistry_sanity_rate": sanity_count / max(valid_count, 1),
            "usable_molecule_rate_after_dedup": len(unique_smiles) / max(total, 1),
            "uniqueness": uniqueness,
            "novelty": novelty,
            "internal_diversity": internal_div,
            "bemis_murcko_scaffold_diversity": scaffold_div,
            "bond_distribution_counts": {k: int(bond_counter.get(k, 0)) for k in TARGET_BONDS},
            "angle_pattern_counts": {k: int(angle_counter.get(k, 0)) for k in TARGET_ANGLE_PATTERNS},
            "ring_pattern_ratio": {
                "five_membered_ring": ring_counter["five_membered_ring"] / max(len(usable_mols), 1),
                "six_membered_ring": ring_counter["six_membered_ring"] / max(len(usable_mols), 1),
                "simple_fused_bicycle": ring_counter["simple_fused_bicycle"] / max(len(usable_mols), 1),
                "strained_small_ring": ring_counter["strained_small_ring"] / max(len(usable_mols), 1),
                "large_medium_ring": ring_counter["large_medium_ring"] / max(len(usable_mols), 1),
                "highly_fused_polycycle": ring_counter["highly_fused_polycycle"] / max(len(usable_mols), 1),
            },
            "QED": summarize_numeric(qed_vals),
            "SA_score": summarize_numeric(sa_vals),
            "cLogP": summarize_numeric(logp_vals),
            "TPSA": summarize_numeric(tpsa_vals),
            "molecular_weight": summarize_numeric(mw_vals),
            "strain_energy": summarize_numeric(strain_vals),
            "n_valid": valid_count,
            "n_connected": connected_count,
            "n_usable": len(usable_smiles),
            "n_unique_usable": len(unique_smiles),
        }

        records = {
            "usable_smiles": unique_smiles,
            "scaffolds": [x for x in scaffolds if x],
            "qed": [x for x in qed_vals if x is not None],
            "sa": [x for x in sa_vals if x is not None],
            "logp": [x for x in logp_vals if x is not None],
            "tpsa": [x for x in tpsa_vals if x is not None],
            "mw": [x for x in mw_vals if x is not None],
            "strain": [x for x in strain_vals if x is not None],
            "bond_counter": dict(bond_counter),
            "angle_counter": dict(angle_counter),
            "ring_counter": dict(ring_counter),
            "n_generated": total,
            "n_valid": valid_count,
            "n_connected": connected_count,
            "n_sanity": sanity_count,
            "n_valence_ok": valence_ok_count,
        }
        return summary, records

    def merge_records(self, all_records, target_name="global"):
        merged = {
            "usable_smiles": [],
            "scaffolds": [],
            "qed": [],
            "sa": [],
            "logp": [],
            "tpsa": [],
            "mw": [],
            "strain": [],
            "bond_counter": Counter(),
            "angle_counter": Counter(),
            "ring_counter": Counter(),
            "n_generated": 0,
            "n_valid": 0,
            "n_connected": 0,
            "n_sanity": 0,
            "n_valence_ok": 0,
        }

        for rec in all_records:
            merged["usable_smiles"].extend(rec["usable_smiles"])
            merged["scaffolds"].extend(rec["scaffolds"])
            for k in ["qed", "sa", "logp", "tpsa", "mw", "strain"]:
                merged[k].extend(rec[k])
            merged["bond_counter"].update(rec["bond_counter"])
            merged["angle_counter"].update(rec["angle_counter"])
            merged["ring_counter"].update(rec["ring_counter"])
            for k in ["n_generated", "n_valid", "n_connected", "n_sanity", "n_valence_ok"]:
                merged[k] += rec[k]

        unique_smiles = sorted(set(merged["usable_smiles"]))
        unique_mols = [Chem.MolFromSmiles(s) for s in unique_smiles if s]
        uniqueness = len(unique_smiles) / max(len(merged["usable_smiles"]), 1)

        novelty = None
        if self.dataset_smiles_list is not None:
            novelty = len([s for s in unique_smiles if s not in self.dataset_smiles_list]) / max(len(unique_smiles), 1)

        summary = {
            "target_name": target_name,
            "n_generated": merged["n_generated"],
            "validity": merged["n_valid"] / max(merged["n_generated"], 1),
            "valence_satisfied_rate": merged["n_valence_ok"] / max(merged["n_valid"], 1),
            "connectivity": merged["n_connected"] / max(merged["n_valid"], 1),
            "chemistry_sanity_rate": merged["n_sanity"] / max(merged["n_valid"], 1),
            "usable_molecule_rate_after_dedup": len(unique_smiles) / max(merged["n_generated"], 1),
            "uniqueness": uniqueness,
            "novelty": novelty,
            "internal_diversity": internal_diversity(unique_mols),
            "bemis_murcko_scaffold_diversity": len(set([x for x in merged["scaffolds"] if x])) / max(len(unique_smiles), 1),
            "bond_distribution_counts": {k: int(merged["bond_counter"].get(k, 0)) for k in TARGET_BONDS},
            "angle_pattern_counts": {k: int(merged["angle_counter"].get(k, 0)) for k in TARGET_ANGLE_PATTERNS},
            "ring_pattern_ratio": {
                "five_membered_ring": merged["ring_counter"]["five_membered_ring"] / max(len(unique_smiles), 1),
                "six_membered_ring": merged["ring_counter"]["six_membered_ring"] / max(len(unique_smiles), 1),
                "simple_fused_bicycle": merged["ring_counter"]["simple_fused_bicycle"] / max(len(unique_smiles), 1),
                "strained_small_ring": merged["ring_counter"]["strained_small_ring"] / max(len(unique_smiles), 1),
                "large_medium_ring": merged["ring_counter"]["large_medium_ring"] / max(len(unique_smiles), 1),
                "highly_fused_polycycle": merged["ring_counter"]["highly_fused_polycycle"] / max(len(unique_smiles), 1),
            },
            "QED": summarize_numeric(merged["qed"]),
            "SA_score": summarize_numeric(merged["sa"]),
            "cLogP": summarize_numeric(merged["logp"]),
            "TPSA": summarize_numeric(merged["tpsa"]),
            "molecular_weight": summarize_numeric(merged["mw"]),
            "strain_energy": summarize_numeric(merged["strain"]),
            "n_unique_usable": len(unique_smiles),
        }
        return summary
