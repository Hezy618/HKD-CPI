import torch
import numpy as np
import dhg
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors
import numpy as np

def cpi_hypergraph_construction2(chem_fts, protein_fts, k):
    device = chem_fts.device
    protein_fts_cpu = protein_fts.detach().cpu()
    chem_fts_cpu = chem_fts.detach().cpu()
    knn_proteins = NearestNeighbors(n_neighbors=k, metric='euclidean')
    knn_compounds = NearestNeighbors(n_neighbors=k, metric='euclidean')
    knn_proteins.fit(protein_fts_cpu)
    knn_compounds.fit(chem_fts_cpu)
    distances_compounds, indices_compounds = knn_proteins.kneighbors(chem_fts_cpu)
    distances_proteins, indices_proteins = knn_compounds.kneighbors(protein_fts_cpu)
    compound_to_protein_edges = []
    protein_to_compound_edges = []
    for i, compound_neighbors in enumerate(indices_compounds):
        edge = [i] + [idx + len(chem_fts) for idx in compound_neighbors]
        compound_to_protein_edges.append(edge)

    for i, protein_neighbors in enumerate(indices_proteins):
        edge = [len(chem_fts) + i] + [idx for idx in protein_neighbors]
        protein_to_compound_edges.append(edge)
    
    all_edges = compound_to_protein_edges + protein_to_compound_edges
    all_fts = torch.cat((chem_fts, protein_fts), dim=0)
    HG = dhg.Hypergraph(num_v=len(all_fts), e_list=all_edges)
    HG = HG.to(device)

    return HG, all_fts


from sklearn.cluster import KMeans
def cpi_hypergraph_construction(chem_fts, protein_fts, k):
    device = chem_fts.device
    protein_fts_cpu = protein_fts.detach().cpu()
    chem_fts_cpu = chem_fts.detach().cpu()

    compound_to_protein_edges = list()
    protein_to_compound_edges = list()

    pro_begin_idx = len(chem_fts)
    kmeans_pro = KMeans(n_clusters=25, random_state=0)
    kmeans_chem = KMeans(n_clusters=25, random_state=0)
    kmeans_pro.fit(protein_fts_cpu)
    kmeans_chem.fit(chem_fts_cpu)
    pro_clusters = torch.tensor(kmeans_pro.cluster_centers_).float().to(device)
    chem_clusters = torch.tensor(kmeans_chem.cluster_centers_).float().to(device)

    pro_labels_dict = defaultdict(list)
    chem_labels_dict = defaultdict(list)
    pro_clusters_labels = kmeans_pro.labels_
    chem_clusters_labels = kmeans_chem.labels_
    for i, label in enumerate(pro_clusters_labels):
        pro_labels_dict[label].append(i)
    
    for i, label in enumerate(chem_clusters_labels):
        chem_labels_dict[label].append(i)

    distances_pro = torch.cdist(protein_fts, chem_clusters, p=1)
    distances_chem = torch.cdist(chem_fts, pro_clusters, p=1)

    closest_clusters_pro = torch.argmin(distances_pro, dim=1).tolist()
    closest_clusters_chem = torch.argmin(distances_chem, dim=1).tolist()

    for i, cluster in enumerate(closest_clusters_pro):
        edge = [i + pro_begin_idx]
        nei_chem_list = chem_labels_dict[cluster]
        nei_chem_fts = chem_fts[nei_chem_list]
        k = min(k, len(nei_chem_list))
        k_idx = torch.cdist(protein_fts[i].unsqueeze(0), nei_chem_fts, p=1).topk(k, largest=False).indices.squeeze(0).tolist()
        edge = edge + k_idx
        protein_to_compound_edges.append(edge)

    for i, cluster in enumerate(closest_clusters_chem):
        edge = [i]
        nei_pro_list = pro_labels_dict[cluster]
        nei_pro_fts = protein_fts[nei_pro_list]
        k = min(k, len(nei_pro_list))
        k_idx = torch.cdist(chem_fts[i].unsqueeze(0), nei_pro_fts, p=1).topk(k, largest=False).indices.squeeze(0).tolist()
        k_idx = [idx + pro_begin_idx for idx in k_idx]  # 蛋白质的id要从num_c开始
        edge = edge + k_idx
        compound_to_protein_edges.append(edge)

    all_edges = compound_to_protein_edges + protein_to_compound_edges
    all_fts = torch.cat((chem_fts, protein_fts), dim=0)
    HG = dhg.Hypergraph(num_v=len(all_fts), e_list=all_edges)
    HG = HG.to(device)

    return HG, all_fts
