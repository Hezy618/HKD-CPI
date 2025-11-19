import torch
import transformers
from transformers import AutoTokenizer, RobertaModel, AutoModelForCausalLM, AutoModel, GraphormerForGraphClassification
from transformers import pipeline, AutoModelForCausalLM
from rdkit import Chem
from torch_geometric.data import Data
import numpy as np

import sys
sys.path.append('..')
from my_models.models import MolecularGraphSAGE
from util_scripts.features import atom_to_feature_vector, bond_to_feature_vector

def smiles2graph(smiles_string, device='cuda:1'):
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        return None

    # atoms
    atom_features_list = []
    for atom in mol.GetAtoms():
        atom_features_list.append(atom_to_feature_vector(atom))
    x = np.array(atom_features_list, dtype=np.int64)

    # bonds
    num_bond_features = 3  # bond type, bond stereo, is_conjugated
    if len(mol.GetBonds()) > 0:  # mol has bonds
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            edge_feature = bond_to_feature_vector(bond)

            # add edges in both directions
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        edge_index = np.array(edges_list, dtype=np.int64)
        edge_index_T = np.array(edges_list, dtype=np.int64).T

        # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = np.array(edge_features_list, dtype=np.int64)
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_index_T = edge_index
        edge_attr = np.empty((0, num_bond_features), dtype=np.int64)

    in_degree = np.zeros(len(x), dtype=np.int64)  # Initialize in-degrees
    out_degree = np.zeros(len(x), dtype=np.int64)  # Initialize out-degrees
    attn_bias = np.zeros(len(x), dtype=np.int64)  # Initialize out-degrees

    if len(mol.GetBonds()) > 0:
        for idx in range(len(edge_index)):  # Loop over edge_index to count in-degrees and out-degrees
            i, j = edge_index[idx]
            out_degree[i] += 1  # node i has an outgoing edge
            in_degree[j] += 1   # node j has an incoming edge

    graph = dict()
    graph['edge_index'] = torch.from_numpy(edge_index_T).to(device)
    graph['edge_feat'] = torch.from_numpy(edge_attr).float().to(device)
    graph['node_feat'] = torch.from_numpy(x).float().to(device)
    graph['num_nodes'] = len(x)
    graph['in_degree'] = torch.from_numpy(in_degree).to(device)
    graph['out_degree'] = torch.from_numpy(out_degree).to(device)
    graph['attn_bias'] = torch.from_numpy(attn_bias).to(device)

    return graph

