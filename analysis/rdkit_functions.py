import torch
from rdkit import Chem, RDLogger
from rdkit.Geometry import Point3D
from copy import deepcopy
import re
from sklearn.decomposition import PCA
from utils.ligand_utils import bond2id, ATOM_VALENCY, bond_dict
import os
import tempfile
import openbabel
from openbabel import openbabel as ob
from contextlib import contextmanager
import signal
import itertools

from utils.ligand_utils import write_xyz_file
# from analysis.ligan_reconstruct import reconstruct_from_generated


lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)



def make_mol_openbabel(positions, atom_types, atom_decoder):

    atom_types = [atom_decoder[x] for x in atom_types]

    keep_idx = [i for i, s in enumerate(atom_types) if s != '*']
    filtered_types = [atom_types[i] for i in keep_idx]
    filtered_positions = positions[keep_idx]

    with tempfile.TemporaryDirectory() as tmpdir:
        xyz_path = os.path.join(tmpdir, "molecule.xyz")
        sdf_path = os.path.join(tmpdir, "molecule.sdf")

        write_xyz_file(filtered_positions, filtered_types, xyz_path)

        obConversion = ob.OBConversion()
        obConversion.SetInAndOutFormats("xyz", "sdf")
        ob_mol = ob.OBMol()
        obConversion.ReadFile(ob_mol, xyz_path)

        obConversion.WriteFile(ob_mol, sdf_path)

        tmp_mol = Chem.SDMolSupplier(sdf_path, sanitize=False)[0]

    mol = Chem.RWMol()
    for atom in tmp_mol.GetAtoms():
        mol.AddAtom(Chem.Atom(atom.GetSymbol()))
    mol.AddConformer(tmp_mol.GetConformer(0))

    for bond in tmp_mol.GetBonds():
        mol.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(),
                    bond.GetBondType())

    return mol



class Molecule:
    def __init__(
            self,
            atom_type,
            bond_type,
            position,
            atom_decoder,
            check_validity=True,
            use_openbabel=False
    ):
        assert len(atom_type.shape) == 1
        assert len(bond_type.shape) == 2
        assert len(position.shape) == 2

        self.atom_types = atom_type.long()
        self.bond_types = bond_type.long()
        self.positions = position
        self.num_nodes = len(atom_type)
        self.num_atom_types = len(atom_decoder)

        self.rdkit_mol = self.build_molecule(
            atom_decoder,
            check_validity=check_validity,
            use_openbabel=use_openbabel
        )

        self.sync_bond_types_from_rdkit()

    def build_molecule(
            self,
            atom_decoder,
            check_validity,
            use_openbabel=False,
            verbose=False,
    ):
        if verbose:
            print("building new molecule")

        if use_openbabel:
            return self._build_molecule_openbabel(atom_decoder)

        return self._build_molecule_with_fallback(atom_decoder, check_validity=check_validity)


    def _build_molecule_with_fallback(self, atom_decoder, check_validity):
        rd_mol, mapping, dummy_atoms = self._build_molecule_rdkit(atom_decoder)

        # From PocketXMol(https://github.com/pengxingang/PocketXMol/blob/master/utils/reconstruct.py#L375)
        mol = rd_mol.GetMol()
        mol_raw = deepcopy(mol)
        if check_validity:
            try:
                Chem.SanitizeMol(deepcopy(mol))
                fixed = True
                Chem.SanitizeMol(mol)
            except Exception as e:
                fixed = False
            if not fixed:
                try:
                    Chem.Kekulize(deepcopy(mol))
                except Chem.rdchem.KekulizeException as e:
                    err = e
                    if 'Unkekulized' in err.args[0]:
                        try:
                            with time_limit(300):
                                mol, fixed = fix_aromatic(mol)
                        except TimeoutException as e:
                            print('Timeout for reconstructing mol')
                            self.bond_source = "raw"
                            return mol_raw
            # valence error for N
            if not fixed:
                try:
                    with time_limit(300):
                        mol, fixed = fix_valence(mol)
                except TimeoutException as e:
                    print('Timeout for reconstructing mol')
                    self.bond_source = "raw"
                    return mol_raw

            # print('s2')
            if not fixed:
                try:
                    with time_limit(300):
                        mol, fixed = fix_aromatic(mol, True)
                except TimeoutException as e:
                    print('Timeout for reconstructing mol')
                    self.bond_source = "raw"
                    return mol_raw

        try:
            Chem.SanitizeMol(mol)
            # Chem.Kekulize(mol)
        except Exception as e:
            self.bond_source = "raw"
            return mol_raw

        self.bond_source = "diffusion"
        return mol

    def _build_molecule_rdkit(self, atom_decoder):
        rd_mol = Chem.RWMol()
        dummy_atoms = set()
        mapping = {}
        j = 0

        for i, atom in enumerate(self.atom_types):
            a = Chem.Atom(atom_decoder[atom.item()])
            if a.GetSymbol() == '*':
                dummy_atoms.add(i)
                continue
            rd_mol.AddAtom(a)
            mapping[i] = j
            j += 1

        assert bond2id['SINGLE'] == 1
        edge_types = torch.triu(self.bond_types)
        all_bonds = torch.vstack(
            [torch.nonzero(edge_types == 1),
             torch.nonzero(edge_types == 2),
             torch.nonzero(edge_types == 3),
             torch.nonzero(edge_types == 4)]
        )
        for i, bond in enumerate(all_bonds):
            if bond[0].item() == bond[1].item():
                continue
            if bond[0].item() in dummy_atoms:
                continue
            if bond[1].item() in dummy_atoms:
                continue
            rd_mol.AddBond(mapping[bond[0].item()], mapping[bond[1].item()],
                           bond_dict[self.bond_types[bond[0], bond[1]].item()])

        flag, atomid_valence = check_valency(rd_mol)
        if not flag:
            assert len(atomid_valence) == 2
            idx = atomid_valence[0]
            v = atomid_valence[1]
            an = rd_mol.GetAtomWithIdx(idx).GetAtomicNum()
            if an in (7, 8, 16) and (v - ATOM_VALENCY[an]) == 1:
                rd_mol.GetAtomWithIdx(idx).SetFormalCharge(1)

        mapping_reverse = {v: k for k, v in mapping.items()}
        positions = self.positions.double()
        conf = Chem.Conformer(rd_mol.GetNumAtoms())
        for i in range(rd_mol.GetNumAtoms()):
            conf.SetAtomPosition(i, Point3D(
                positions[mapping_reverse[i]][0].item(),
                positions[mapping_reverse[i]][1].item(),
                positions[mapping_reverse[i]][2].item())
                                 )
        rd_mol.AddConformer(conf)

        return rd_mol, mapping, dummy_atoms


    def _build_molecule_openbabel(self, atom_decoder):
        positions_cpu = self.positions.detach().cpu().numpy()
        mol = make_mol_openbabel(positions_cpu, self.atom_types, atom_decoder)
        self.bond_source = "openbabel"
        return mol

    def sync_bond_types_from_rdkit(self):
        n = self.rdkit_mol.GetNumAtoms()
        mat = torch.zeros((n, n), dtype=torch.long)

        for bond in self.rdkit_mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            bt = bond.GetBondType()

            if bt == Chem.BondType.SINGLE:
                value = bond2id["SINGLE"]
            elif bt == Chem.BondType.DOUBLE:
                value = bond2id["DOUBLE"]
            elif bt == Chem.BondType.TRIPLE:
                value = bond2id["TRIPLE"]
            elif bt == Chem.BondType.AROMATIC:
                value = bond2id["AROMATIC"]
            else:
                raise ValueError(f"Unsupported bond type: {bt}")

            mat[i, j] = value
            mat[j, i] = value

        self.bond_types = mat



def check_valency(mol):

    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        return True, None
    except ValueError as e:
        e = str(e)
        p = e.find('#')
        e_sub = e[p:]
        atomid_valence = list(map(int, re.findall(r'\d+', e_sub)))
        return False, atomid_valence


def build_fulledge_type_mat(atom_type: torch.Tensor,
                            halfedge_index: torch.Tensor,
                            halfedge_type: torch.Tensor) -> torch.Tensor:
    n = atom_type.size(0)
    mat = torch.zeros((n, n), dtype=torch.long, device=atom_type.device)
    # halfedge_index: [2, E], halfedge_type: [E]
    src, dst = halfedge_index[0], halfedge_index[1]
    mat[src, dst] = halfedge_type
    mat[dst, src] = halfedge_type
    return mat


def build_molecule(atom_type: torch.Tensor,
                   position: torch.Tensor,
                   halfedge_index: torch.Tensor,
                   halfedge_type: torch.Tensor,
                   atom_decoder) -> "Molecule":
    bond_type = build_fulledge_type_mat(atom_type, halfedge_index, halfedge_type)
    assert (bond_type == bond_type.T).all()
    return Molecule(
        atom_type=atom_type,
        bond_type=bond_type,
        position=position,
        atom_decoder=atom_decoder
    )


def build_molecule_chains(
        chains,
        splits_index_node,
        splits_index_edge,
        halfedge_indexes,
        num_nodes,
        atom_decoder,
        save_molecules_withoutpca: bool = False,
):
    pca = PCA(n_components=3)

    # Split the chain
    atom_types = chains['lig_node_real'].tensor_split(splits_index_node, axis=1)
    positions = chains['lig_coord'].tensor_split(splits_index_node, axis=1)
    halfedge_types = chains['lig_halfedge_real'].tensor_split(splits_index_edge, axis=1)

    mols_chain = []
    mols_chain_withoutpca = []

    for i in range(len(num_nodes)):  # Iterate over the molecules
        chain_atoms = atom_types[i].long()
        chain_positions = positions[i]
        if save_molecules_withoutpca:
            chain_positions_withoutpca = deepcopy(chain_positions)

        # Convert to full edge matrix
        chain_halfedge_types = halfedge_types[i]
        chain_halfedge_indexes = halfedge_indexes[i]
        # The inital edge-type is the None-type
        fulledge_type_mat = (torch.zeros([chain_atoms.size(1), chain_atoms.size(1)], dtype=torch.long)).unsqueeze(0)
        chain_fulledge_type_mat = fulledge_type_mat.repeat(chain_atoms.size(0), 1, 1)

        for j in range(chain_fulledge_type_mat.size(0)):
            for k in range(chain_halfedge_indexes.shape[1]):
                chain_fulledge_type_mat[j][chain_halfedge_indexes[0, k], chain_halfedge_indexes[1, k]] = \
                    chain_halfedge_types[j][k]
                chain_fulledge_type_mat[j][chain_halfedge_indexes[1, k], chain_halfedge_indexes[0, k]] = \
                    chain_halfedge_types[j][k]
            assert (chain_fulledge_type_mat[j] == chain_fulledge_type_mat[j].T).all()

        # Transform the positions using PCA to align best to the final molecule
        if chain_positions[-1].shape[0] > 2:
            pca.fit(chain_positions[-1])

        mol_chain = []
        mol_chain_withoutpca = []
        for j in range(chain_atoms.shape[0]):
            pos = pca.transform(
                chain_positions[j]) if chain_positions[-1].shape[0] > 2 \
                else chain_positions[j].numpy()
            if save_molecules_withoutpca:
                pos_withoutpca = chain_positions_withoutpca[j]
            mol_chain.append(Molecule(
                atom_type=chain_atoms[j],
                bond_type=chain_fulledge_type_mat[j],
                position=torch.from_numpy(pos).to(chain_atoms.device),
                atom_decoder=atom_decoder)
            )
            if save_molecules_withoutpca:
                mol_chain_withoutpca.append(Molecule(
                    atom_type=chain_atoms[j],
                    bond_type=chain_fulledge_type_mat[j],
                    position=pos_withoutpca.to(chain_atoms.device),
                    atom_decoder=atom_decoder)
                )
        mols_chain.append(mol_chain)
        if save_molecules_withoutpca:
            mols_chain_withoutpca.append(mol_chain_withoutpca)
        # print("Molecule list generated.")

    if save_molecules_withoutpca:
        return mols_chain, mols_chain_withoutpca
    else:
        return mols_chain, None


def diagnose_sanitize(mol, name="mol"):
    test_mol = Chem.Mol(mol)

    print(f"\n===== {name} =====")
    print("SMILES:", Chem.MolToSmiles(test_mol, canonical=False))

    problems = Chem.DetectChemistryProblems(test_mol)
    for problem in problems:
        print(
            "Problem:",
            problem.GetType(),
            problem.Message()
        )

        if hasattr(problem, "GetAtomIdx"):
            print("Atom index:", problem.GetAtomIdx())

    result = Chem.SanitizeMol(test_mol, catchErrors=True)
    print("Failed sanitize flag:", result)
    print("Failed sanitize flag integer:", int(result))

    return result



def get_ring_sys(mol):
    all_rings = Chem.GetSymmSSSR(mol)
    if len(all_rings) == 0:
        ring_sys_list = []
    else:
        ring_sys_list = [all_rings[0]]
        for ring in all_rings[1:]:
            form_prev = False
            for prev_ring in ring_sys_list:
                if set(ring).intersection(set(prev_ring)):
                    prev_ring.extend(ring)
                    form_prev = True
                    break
            if not form_prev:
                ring_sys_list.append(ring)
    ring_sys_list = [list(set(x)) for x in ring_sys_list]
    return ring_sys_list


def get_all_subsets(ring_list):
    all_sub_list = []
    for n_sub in range(len(ring_list)+1):
        all_sub_list.extend(itertools.combinations(ring_list, n_sub))
    return all_sub_list


def fix_aromatic(mol, strict=False):
    mol_orig = mol
    atomatic_list = [a.GetIdx() for a in mol.GetAromaticAtoms()]
    N_ring_list = []
    S_ring_list = []
    for ring_sys in get_ring_sys(mol):
        if set(ring_sys).intersection(set(atomatic_list)):
            idx_N = [atom for atom in ring_sys if mol.GetAtomWithIdx(atom).GetSymbol() == 'N']
            if len(idx_N) > 0:
                idx_N.append(-1) # -1 for not add to this loop
                N_ring_list.append(idx_N)
            idx_S = [atom for atom in ring_sys if mol.GetAtomWithIdx(atom).GetSymbol() == 'S']
            if len(idx_S) > 0:
                idx_S.append(-1) # -1 for not add to this loop
                S_ring_list.append(idx_S)
    # enumerate S
    fixed = False
    if strict:
        S_ring_list = [s for ring in S_ring_list for s in ring if s != -1]
        permutation = get_all_subsets(S_ring_list)
    else:
        permutation = list(itertools.product(*S_ring_list))
    for perm in permutation:
        mol = deepcopy(mol_orig)
        perm = [x for x in perm if x != -1]
        for idx in perm:
            mol.GetAtomWithIdx(idx).SetFormalCharge(1)
        try:
            if strict:
                mol, fixed = fix_valence(mol)
            Chem.SanitizeMol(deepcopy(mol))
            fixed = True
            Chem.SanitizeMol(mol)
            break
        except:
            continue
    # enumerate N
    if not fixed:
        if strict:
            N_ring_list = [s for ring in N_ring_list for s in ring if s != -1]
            permutation = get_all_subsets(N_ring_list)
        else:
            permutation = list(itertools.product(*N_ring_list))
        for perm in permutation:  # each ring select one atom
            perm = [x for x in perm if x != -1]
            # print(perm)
            actions = itertools.product([0, 1], repeat=len(perm))
            for action in actions: # add H or charge
                mol = deepcopy(mol_orig)
                for idx, act_atom in zip(perm, action):
                    if act_atom == 0:
                        mol.GetAtomWithIdx(idx).SetNumExplicitHs(1)
                    else:
                        mol.GetAtomWithIdx(idx).SetFormalCharge(1)
                try:
                    if strict:
                        mol, fixed = fix_valence(mol)
                    Chem.SanitizeMol(deepcopy(mol))
                    fixed = True
                    Chem.SanitizeMol(mol)
                    break
                except:
                    continue
            if fixed:
                break
    return mol, fixed


def fix_valence(mol):
    mol = deepcopy(mol)
    fixed = False
    cnt_loop = 0
    while True:
        try:
            Chem.SanitizeMol(deepcopy(mol))
            fixed = True
            Chem.SanitizeMol(mol)
            break
        except Chem.rdchem.AtomValenceException as e:
            err = e
        except Exception as e:
            return mol, False # from HERE: rerun sample
        cnt_loop += 1
        if cnt_loop > 100:
            break
        N4_valence = re.compile(u"Explicit valence for atom # ([0-9]{1,}) N, 4, is greater than permitted")
        index = N4_valence.findall(err.args[0])
        if len(index) > 0:
            mol.GetAtomWithIdx(int(index[0])).SetFormalCharge(1)
        else:
            break
    return mol, fixed



class MolReconsError(Exception):
    pass


class TimeoutException(Exception): pass


@contextmanager
def time_limit(seconds):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)



