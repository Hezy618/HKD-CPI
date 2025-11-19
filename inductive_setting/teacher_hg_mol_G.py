import torch
import esm
import copy
import numpy as np
import argparse
import random
import pandas as pd
import torch_geometric.transforms as T
import torch.nn.functional as F
from transformers import AutoTokenizer, RobertaModel, AutoModelForCausalLM, AutoModelForTokenClassification, AutoModel, AutoModelForSeq2SeqLM
from torch_geometric.data import HeteroData
from torchmetrics import AUROC, AveragePrecision, F1Score
from dhg import BiGraph
from dhg.structure.graphs import Graph
from rdkit import Chem
import sys
sys.path.append('..')
from utils import get_all_protein_emcoding
from my_models.models2 import MyHGNN, MyLightGCN, MolecularGraphSAGE, Align_Module
from util_scripts.smiles2graph import smiles2graph

parser = argparse.ArgumentParser(description="Load train, test datasets and additional parameters.")
parser.add_argument("--dataset", type=str, required=True, help="Name of the train dataset.")
parser.add_argument("--epoch", type=int, required=True, help="Number of epochs for training the teacher model.")
parser.add_argument("--emb_dim", type=int, required=True, help="Embedding dim of the teacher model.")
parser.add_argument("--drop_rate", type=float, required=False, default=0.2, help="Dropout rate of the teacher model.")
parser.add_argument("--k", type=int, required=False, default=3, help="Degree of every hyperedge.")
parser.add_argument("--layer", type=int, required=False, default=2, help="Number of layers of the GCN model.")
parser.add_argument("--early_stop", type=int, required=False, default=25, help="Early stop steps of training.")
parser.add_argument("--gpu", type=str, required=True, help="Path to save teacher model.")
parser.add_argument("--lr", type=float, required=False, default=0.001, help="Learning.")
parser.add_argument("--weight_decay", type=float, required=False, default=0.0001, help="Weight decay for the optimizer.")
args = parser.parse_args()

data_path = '../data/dataset/'
device = torch.device(args.gpu if torch.cuda.is_available() else "cpu")

def calculate_mean_and_std(values):
    mean_value = np.mean(values)
    std_value = np.std(values, ddof=1) 
    return mean_value, std_value

def generate_mol_features(chem_list, pro_list):
    chem_fts_list = list()
    model_name = "DeepChem/ChemBERTa-77M-MTR"
    model_chem = RobertaModel.from_pretrained(model_name, num_labels=2, add_pooling_layer=True)
    model_chem = model_chem.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    for mol in chem_list:
        encodings = tokenizer(mol, return_tensors="pt", padding="max_length", max_length=290, truncation=True)
        encodings = encodings.to(device)
        with torch.no_grad():
            output = model_chem(**encodings)
            smiles_embeddings = output.last_hidden_state[0, 0, :]
            smiles_embeddings = smiles_embeddings.cpu()
            smiles_embeddings = np.array(smiles_embeddings, dtype = np.float64)
            chem_fts_list.append(smiles_embeddings)
            
    chem_fts = torch.tensor(chem_fts_list, dtype=torch.float32).to(device)
    
    # esm
    esm_model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
    batch_converter = alphabet.get_batch_converter()

    esm_model = esm_model.eval().to(device)
    data_tmp = []
    i = 0
    for p in pro_list:
        p = p[0:1022]
        data_tmp.append(("protein" + str(i), p))
        i = i + 1
    pro_fts_list = list()

    for i in range(len(data_tmp) // 5 + 1):
        # print(i)
        if i == len(data_tmp) // 5:
            data_part = data_tmp[i * 5:]
        else:
            data_part = data_tmp[i * 5:(i + 1) * 5]

        if not data_part:
            continue

        data_part = [(label, sequence) for label, sequence in data_part]
        _, _, batch_tokens = batch_converter(data_part)
        batch_tokens = batch_tokens.to(device)
        with torch.no_grad():
            results = esm_model(batch_tokens, repr_layers=[33], return_contacts=False)
        token_representations = results["representations"][33]

        for j, (_, seq) in enumerate(data_part):
            emb_rep = token_representations[j, 1:len(seq) + 1].mean(0)
            pro_fts_list.append(emb_rep.cpu().numpy())
        pro_fts = torch.tensor(pro_fts_list, dtype=torch.float32).to(device)

    return chem_fts, pro_fts


def generate_mol_features_based_mol_graph_fts(mol_fts):
    model_name = "DeepChem/ChemBERTa-77M-MTR"
    model_chem = RobertaModel.from_pretrained(model_name, num_labels=2, add_pooling_layer=True)
    model_chem = model_chem.eval().to(device)
    output = model_chem(inputs_embeds=mol_fts.unsqueeze(1))
    chem_fts = output.last_hidden_state.squeeze(1)

    return chem_fts


def construct_CP_bigraph(data):
    num_c, num_p = len(data['chem'].x), len(data['protein'].x)
    row, col = data['chem', 'CPI', 'protein'].edge_label_index.cpu()
    edges = []
    for i in range(len(row)):
        edges.append([row[i], col[i]])
    bigraph = BiGraph(num_u=num_c, num_v=num_p ,e_list=edges, device=device)
    return bigraph


def construct_CP_neg_bigraph(data, pro_emb):
    num_c, num_p = len(data['chem'].x), len(data['protein'].x)
    row, col = data['chem', 'CPI', 'protein'].edge_label_index.cpu()

    existing_edges = set([tuple([row[i], col[i]]) for i in range(len(row))])  # 存储已有边

    existing_edges_list = []
    for i in range(len(row)):
        existing_edges_list.append([row[i], col[i]])

    pro_similarity_matrix = F.cosine_similarity(pro_emb.unsqueeze(0), pro_emb.unsqueeze(1), dim=-1)
    pro_top_k_indices = torch.topk(pro_similarity_matrix, k=5, dim=1).indices[:, 1:]

    negative_edges = []

    for e in existing_edges_list:
        c_node, p_node = e[0], e[1]
        for i in range(pro_top_k_indices.shape[1]):
            neg_p_idx = pro_top_k_indices[p_node, i].item()
            if tuple(sorted([c_node, neg_p_idx])) not in existing_edges:
                negative_edges.append([c_node, neg_p_idx])

    neg_bigraph = BiGraph(num_u=num_c, num_v=num_p, e_list=negative_edges, device=device)
    neg_bigraph = neg_bigraph.to(device)

    return neg_bigraph


def construct_CP_graph(data):
    num_c, num_p = len(data['chem'].x), len(data['protein'].x)
    row, col = data['chem', 'CPI', 'protein'].edge_label_index.cpu()
    edges = []
    for i in range(len(row)):
        edges.append([row[i], col[i] + num_c])  # 将蛋白质节点索引偏移到化合物节点之后
        edges.append([col[i] + num_c, row[i]])
    graph = Graph(num_v=num_c + num_p, e_list=edges)
    return graph


def construct_CP_neg_graph(data, pro_emb):
    num_c, num_p = len(data['chem'].x), len(data['protein'].x)
    row, col = data['chem', 'CPI', 'protein'].edge_label_index.cpu()

    existing_edges = set([tuple(sorted([row[i], col[i]])) for i in range(len(row))])  # 存储已有边

    existing_edges_list = []
    for i in range(len(row)):
        existing_edges_list.append([row[i], col[i]])

    pro_similarity_matrix = F.cosine_similarity(pro_emb.unsqueeze(0), pro_emb.unsqueeze(1), dim=-1)
    pro_top_k_indices = torch.topk(pro_similarity_matrix, k=5, dim=1).indices[:, 1:]
    
    negative_edges = []

    for e in existing_edges_list:
        c_node, p_node = e[0], e[1]
        for i in range(pro_top_k_indices.shape[1]):
            neg_p_idx = pro_top_k_indices[p_node, i].item()
            if tuple(sorted([c_node, neg_p_idx])) not in existing_edges:
                negative_edges.append([c_node, neg_p_idx + num_c]) # 将蛋白质节点索引偏移到化合物节点之后
                negative_edges.append([neg_p_idx + num_c, c_node])

    neg_graph = Graph(num_v=num_c + num_p, e_list=negative_edges, device=device)

    return neg_graph


def load_node_csv(path, index_col, encoders=None, **kwargs):
    df = pd.read_csv(path, index_col=index_col, **kwargs)
    mapping = {index: i for i, index in enumerate(df.index.unique())}
    return  mapping


def load_edge_csv(path, src_index_col, src_mapping, dst_index_col, dst_mapping, encoders=None, **kwargs):
  labels_test = []
  df = pd.read_csv(path, **kwargs)
  df_active = df.loc[df['Y']==1]

  src = [src_mapping[index] for index in df_active[src_index_col]]
  dst = [dst_mapping[index] for index in df_active[dst_index_col]]
  edge_index = torch.tensor([src, dst])#, dtype=torch.long).type(torch.LongTensor)

  labels_test = df["Y"]

  temp_list = df["Y"].tolist()

  edge_attr = torch.tensor(temp_list, dtype=torch.long)
  src = [src_mapping[index] for index in df[src_index_col]]
  dst = [dst_mapping[index] for index in df[dst_index_col]]
  edge_label_index = torch.tensor([src, dst], dtype=torch.long).type(torch.LongTensor)

  return edge_index,edge_label_index, edge_attr



def contrastive_loss(chem_emb, pro_emb, gcn_chem_emb, gcn_pro_emb, temperature=0.1):
    def info_nce_loss(view1, view2):
        view1 = F.normalize(view1, dim=-1)
        view2 = F.normalize(view2, dim=-1)

        logits = torch.matmul(view1, view2.T) / temperature
        labels = torch.arange(logits.size(0)).long().to(view1.device)
        loss_i2j = F.cross_entropy(logits, labels)
        loss_j2i = F.cross_entropy(logits.T, labels)

        return (loss_i2j + loss_j2i) / 2

    chem_loss = info_nce_loss(chem_emb, gcn_chem_emb)
    pro_loss = info_nce_loss(pro_emb, gcn_pro_emb)

    total_loss = (chem_loss + pro_loss) / 2
    return total_loss


def dataloader_mol(path):
    cp_path = path
    cp_mapping_train = load_node_csv(
        cp_path, index_col='SMILES'
    )
    cp_mapping_p_train = load_node_csv(
        cp_path, index_col='Protein'
    )
    
    edge_index_train,edge_label_index_train, edge_label_train = load_edge_csv(
        cp_path,
        src_index_col='SMILES',
        src_mapping=cp_mapping_train,
        dst_index_col='Protein',
        dst_mapping=cp_mapping_p_train
    )

    smiles2graph_data = {}
    print('smiles to molecular graph...')
    dim = 0
    for smiles in cp_mapping_train.keys():
        if smiles not in smiles2graph_data:
            smiles2graph_data[smiles] = smiles2graph(smiles, device=device)
            if smiles2graph_data[smiles] is not None:
                dim = smiles2graph_data[smiles]['node_feat'].shape[-1]

    chem_fts, pro_fts = generate_mol_features(cp_mapping_train.keys(), cp_mapping_p_train.keys())
    data = HeteroData()
    data['chem'].num_nodes = len(cp_mapping_train)
    data['chem'].smiles_list = cp_mapping_train.keys()
    data['protein'].num_nodes = len(cp_mapping_p_train)
    data['chem', 'CPI', 'protein'].edge_index = edge_index_train.type(torch.int64).to(device)
    data['chem'].x = chem_fts
    del data['chem'].num_nodes
    data['protein'].x = pro_fts
    del data['protein'].num_nodes
    data['chem', 'CPI', 'protein'].edge_label = edge_label_train.to(device)
    data['chem', 'CPI', 'protein'].edge_label_index = edge_label_index_train.to(device)
    data = T.ToUndirected()(data)
    del data['protein', 'rev_CPI', 'chem'].edge_label
    data['molecular_graph'].graph_data = smiles2graph_data
    data['molecular_graph'].dim = dim
    return data, chem_fts, pro_fts


def train_dual_view_contra_molecular(align_layer, mol_gcn, hgnn_model, gcn_model, optimizer, data, bigraph):
    train_data_u = data
    mol_gcn.train()
    gcn_model.train()
    hgnn_model.train()
    align_layer.train()
    optimizer.zero_grad()
    mol_graph_fts_list = list()
    idx = 0
    invalid_indices = []
    invalid_set = set()
    dim = data['chem'].x.shape[-1]
    for smiles in data['chem'].smiles_list:
        mol_graph_data = data['molecular_graph'].graph_data[smiles]
        if mol_graph_data is None:
            mol_graph_fts = torch.zeros((1, dim), device=device)
            if idx not in invalid_set:
                invalid_indices.append(idx)
                invalid_set.add(idx)
        else:    
            mol_graph_fts = mol_gcn(X=mol_graph_data['node_feat'], edge_index=mol_graph_data['edge_index'])
        
        token_embs = data['chem'].x.mean(dim=0, keepdim=True)
        cat_fts = torch.cat((mol_graph_fts, token_embs), dim=-1)  # (1, dim) * 2 -> (1, dim * 2)
        mol_graph_fts = align_layer(cat_fts)  # (1, dim)
        mol_graph_fts_list.append(mol_graph_fts)
        idx += 1

    mol_graph_fts = torch.cat(mol_graph_fts_list, dim=0)
    mol_graph_fts = mol_graph_fts.to(device)

    if invalid_indices:
        valid_mask = torch.ones(len(data['molecular_graph'].graph_data.keys()), dtype=torch.bool, device=device)
        valid_mask[invalid_indices] = False
        mean_feature = mol_graph_fts[valid_mask].mean(dim=0)

        for idx in invalid_indices:
            mol_graph_fts[idx] = mean_feature

    mol_graph_fts = generate_mol_features_based_mol_graph_fts(mol_fts=mol_graph_fts)

    _, chem_emb, pro_emb, hg = hgnn_model(train_data_u, mol_graph_fts)

    pred_gcn, gcn_chem_emb, gcn_pro_emb = gcn_model(train_data_u, bigraph, mol_graph_fts)
    target = train_data_u['chem', 'CPI', 'protein'].edge_label.float()

    loss_con = contrastive_loss(chem_emb, pro_emb, gcn_chem_emb, gcn_pro_emb)

    BCEW = torch.nn.BCEWithLogitsLoss()
    loss_gcn_ce = BCEW(pred_gcn, target)
    loss = loss_gcn_ce + loss_con
    loss.backward()
    optimizer.step()
    return  float(loss), hg, chem_emb, pro_emb


@torch.no_grad()
def test_light_gcn_molecular(align_layer, mol_model, model, data, bigraph):
    model.eval()
    mol_model.eval()
    align_layer.eval()

    mol_graph_fts_list = list()
    idx = 0
    invalid_indices = []
    invalid_set = set()
    dim = data['chem'].x.shape[-1]
    for smiles in data['chem'].smiles_list:
        mol_graph_data = data['molecular_graph'].graph_data[smiles]
        if mol_graph_data is None:
            mol_graph_fts = torch.zeros((1, dim), device=device)
            if idx not in invalid_set:
                invalid_indices.append(idx)
                invalid_set.add(idx)
        else:    
            mol_graph_fts = mol_model(X=mol_graph_data['node_feat'], edge_index=mol_graph_data['edge_index'])
        
        token_embs = data['chem'].x.mean(dim=0, keepdim=True)
        cat_fts = torch.cat((mol_graph_fts, token_embs), dim=-1)  # (1, dim) * 2 -> (1, dim * 2)
        mol_graph_fts = align_layer(cat_fts)  # (1, dim * 2) -> (1, dim)
        mol_graph_fts_list.append(mol_graph_fts)
        idx += 1
    mol_graph_fts = torch.cat(mol_graph_fts_list, dim=0)
    mol_graph_fts = mol_graph_fts.to(device)

    if invalid_indices:
        valid_mask = torch.ones(len(data['molecular_graph'].graph_data.keys()), dtype=torch.bool, device=device)
        valid_mask[invalid_indices] = False
        mean_feature = mol_graph_fts[valid_mask].mean(dim=0)

        for idx in invalid_indices:
            mol_graph_fts[idx] = mean_feature

    mol_graph_fts = generate_mol_features_based_mol_graph_fts(mol_fts=mol_graph_fts)

    pred, _, _ = model(data, bigraph, mol_graph_fts)
    
    target = data['chem', 'CPI', 'protein'].edge_label.long()
    auroc, auprc, f1_score = AUROC(), AveragePrecision(), F1Score(num_classes=2, multiclass=True)
    auroc, auprc, f1_score = auroc.to(device=device), auprc.to(device=device), f1_score.to(device=device)
    
    pred_prob = torch.sigmoid(pred)
    v_auroc = auroc(pred_prob, target)
    v_auprc = auprc(pred_prob, target)
    pred_labels = (pred_prob > 0.5).float()
    v_f1_score = f1_score(pred_labels, target)
    return v_auroc, v_auprc, v_f1_score


def run_gnn_and_hgnn_molecular_model_self_distillation(output_emb_path, data_file_path, val_file_path, test_file_path, save_model_path, save_hg_path):
    data, chem_fts, pro_fts = dataloader_mol(data_file_path)
    tar_data, _, _ = dataloader_mol(val_file_path)
    test_data, _, _ = dataloader_mol(test_file_path)

    train_bigraph = construct_CP_bigraph(data)
    target_train_bigraph = construct_CP_bigraph(tar_data)
    target_test_bigraph = construct_CP_bigraph(test_data)
    chem_dim = chem_fts.shape[-1]
    protein_dim = pro_fts.shape[-1]
    
    gcn_model = MyLightGCN(chem_fts_dim=chem_dim, pro_fts_dim=protein_dim, hid_dim=args.emb_dim, drop_rate=args.drop_rate, num_layers=args.layer)
    model = MyHGNN(chem_fts_dim=chem_dim, pro_fts_dim=protein_dim, hid_dim=args.emb_dim, k=args.k, drop_rate=args.drop_rate)
    atom_fts_dim = data['molecular_graph'].dim
    mol_model = MolecularGraphSAGE(in_channels=atom_fts_dim, hid_channels=chem_dim, layers_num=2, drop_rate=args.drop_rate)
    align_layer = torch.nn.Sequential(torch.nn.Linear(chem_dim * 2, chem_dim), 
                                      torch.nn.GELU(),
                                      torch.nn.Dropout(args.drop_rate),
                                      torch.nn.Linear(chem_dim, chem_dim))
    
    model = model.to(device)
    gcn_model = gcn_model.to(device)
    mol_model = mol_model.to(device)
    align_layer = align_layer.to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) 
                                  + list(gcn_model.parameters()) 
                                  + list(mol_model.parameters())
                                  + list(align_layer.parameters()),
                                 lr=args.lr, weight_decay=1e-5)

    print("source training...")
    bad_cnt = 0
    best_auroc = 0.0
    best_auprc = 0.0
    best_model = None
    best_hg = None
    best_chem_emb = None
    best_pro_emb = None
    best_gcn_model = None
    best_align_layer = None
    for epoch in range(0, args.epoch):
        loss, hg, chem_emb, pro_emb = train_dual_view_contra_molecular(align_layer, mol_model, model, gcn_model, optimizer, data, train_bigraph)
        v_auroc, v_auprc, v_f1_score = test_light_gcn_molecular(align_layer, mol_model, gcn_model, tar_data, target_train_bigraph)

        if v_auroc <= best_auroc and v_auprc <= best_auprc:
            bad_cnt += 1
        else:
            bad_cnt = 0
            best_model = copy.deepcopy(model)
            best_gcn_model = copy.deepcopy(gcn_model)
            best_align_layer = copy.deepcopy(align_layer)
            best_mol_model = copy.deepcopy(mol_model)
            best_hg = hg
            best_chem_emb = chem_emb.detach().cpu().numpy()
            best_pro_emb = pro_emb.detach().cpu().numpy()
            best_auroc = v_auroc
            best_auprc = v_auprc
        if bad_cnt > args.early_stop:
            break
        print(f"Epoch: {epoch}, Loss:{loss}, AUROC: {v_auroc:.4f}, AUPRC: {v_auprc:.4f}, F1Score: {v_f1_score:.4f}")

    print(f"Best AUROC: {best_auroc:.4f}, Best AUPRC: {best_auprc:.4f}")

    model = best_model.to(device)
    gcn_model = best_gcn_model.to(device)
    align_layer = best_align_layer.to(device)
    mol_model = best_mol_model.to(device)
    v_auroc, v_auprc, v_f1_score = test_light_gcn_molecular(align_layer, mol_model, gcn_model, test_data, target_test_bigraph)
    print(f"v_auroc, v_auprc, v_f1_score: {v_auroc}, {v_auprc}, {v_f1_score}")

    output_chem_file_path = output_emb_path + f'tea_emb_epoch{args.epoch}_chem'
    output_protein_file_path = output_emb_path + f'tea_emb_epoch{args.epoch}_protein'
    np.save(output_chem_file_path, best_chem_emb)
    np.save(output_protein_file_path, best_pro_emb)
    torch.save(best_model, save_model_path)
    torch.save(best_hg, save_hg_path)

    return v_auroc, v_auprc, v_f1_score


if __name__ == "__main__":
    auroc_list = []
    auprc_list = []
    f1_score_list = []
    for seed in {12, 14, 16, 18, 20}:
        seed_value=seed
        torch.manual_seed(seed_value)
        random.seed(seed_value)
        np.random.seed(seed_value)

        print(f'current seed = {seed}...')
        if args.dataset == 'c.elegans':
            path = data_path + args.dataset + f'/inductive/seed{seed}/source_train_celegan{seed}.csv'
            val_file_path = data_path + args.dataset + f'/inductive/seed{seed}/target_train_celegan{seed}.csv'
            test_file_path = data_path + args.dataset + f'/inductive/seed{seed}/target_test_celegan{seed}.csv'
        else:
            path = data_path + args.dataset + f'/inductive/seed{seed}/source_train_{args.dataset}{seed}.csv'
            test_file_path = data_path + args.dataset + f'/inductive/seed{seed}/target_test_{args.dataset}{seed}.csv'
            val_file_path = data_path + args.dataset + f'/inductive/seed{seed}/target_train_{args.dataset}{seed}.csv'

        output_emb_path = data_path + args.dataset + f'/inductive/seed{seed}/'
        save_model_path = data_path + args.dataset + f'/inductive/seed{seed}/teacher_hgnn_seed{seed}_epoch{args.epoch}_{args.emb_dim}.pth'
        save_hg_path = data_path + args.dataset + f'/inductive/seed{seed}/teacher_HG_seed{seed}_epoch{args.epoch}_{args.emb_dim}.pth'
        v_auroc, v_auprc, v_f1_score = run_gnn_and_hgnn_molecular_model_self_distillation(output_emb_path, path, val_file_path, test_file_path, save_model_path, save_hg_path)
        
        auroc_list.append(v_auroc.cpu())
        auprc_list.append(v_auprc.cpu())
        f1_score_list.append(v_f1_score.cpu())
    
    mean_roc, std_roc = calculate_mean_and_std(auroc_list)
    mean_prc, std_prc = calculate_mean_and_std(auprc_list)
    mean_f1s, std_f1s = calculate_mean_and_std(f1_score_list)

    exp_data = {
        'Dataset': [args.dataset],
        'AuROC': [f'{mean_roc:.3f} + {std_roc:.3f}'],
        'AuPRC': [f'{mean_prc:.3f} + {std_prc:.3f}'],
        'F1Score': [f'{mean_f1s:.3f} + {std_f1s:.3f}']
    }
    md_path = f"./metrics/{args.dataset}/inductive/test_results_mol.md"
    df = pd.DataFrame(exp_data)
    markdown_table = df.to_markdown(index=False)
    with open(md_path, "w") as f:
        f.write(markdown_table)
        f.close()

