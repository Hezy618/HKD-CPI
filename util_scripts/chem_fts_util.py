from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from dhg.structure.graphs import Graph
import sys
sys.path.append('..')
from my_models.models import MolecularGraphSAGE
import numpy as np


def get_atom_features(atom):
    features = [atom.GetAtomicNum()]
    hybridization = atom.GetHybridization()
    if hybridization == Chem.rdchem.HybridizationType.SP3:
        features.append(0)
    elif hybridization == Chem.rdchem.HybridizationType.SP2:
        features.append(1)  
    elif hybridization == Chem.rdchem.HybridizationType.SP:
        features.append(2)  
    else:
        features.append(3)  

    features.append(atom.GetFormalCharge())
    atom_type = atom.GetSymbol()
    atom_type_dict = {"C": 0, "O": 1, "N": 2, "H": 3, "F": 4, "Cl": 5, "S": 6}  # 添加更多原子
    features.append(atom_type_dict.get(atom_type, 7)) 
    neighbors = atom.GetNeighbors()
    hydrogen_count = sum(1 for neighbor in neighbors if neighbor.GetSymbol() == 'H')
    features.append(hydrogen_count)
    features.append(len(neighbors))
    atom_one_hot = [0] * 10
    atom_one_hot[atom_type_dict.get(atom_type, 7)] = 1
    features.extend(atom_one_hot)

    return features

def get_molecular_graph_fts(model, hid_channels, smiles_list):
    fts_list = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        atom_features = []
        for atom in mol.GetAtoms():
            atom_features.append(get_atom_features(atom))
        atom_features = np.array(atom_features)
        X = torch.tensor(atom_features, dtype=torch.float)
        edges = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edges.append([i, j])
            edges.append([j, i])
        molecular_graph = Graph(num_v=len(mol.GetAtoms()), e_list=edges)
        model = MolecularGraphSAGE(in_channels=X.shape[-1], hid_channels=hid_channels)
        out = model(X, molecular_graph)
        fts_list.append(out)

    fts = torch.cat(fts_list, dim=0)
    return fts
