import torch
import torch.nn as nn
import sys
import dhg
from dhg.nn import HGNNConv, HGNNPConv, GATConv, MultiHeadWrapper
from dhg import BiGraph
from dhg.structure.graphs import Graph
from torch.nn import Linear, Dropout
import torch_geometric.transforms as T
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GINConv, MLP, global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.data import HeteroData
from torch.nn import Dropout
sys.path.append('..')
from util_scripts.hg_util import cpi_hypergraph_construction


class FeatureTransformationLayer(nn.Module):
    def __init__(self, input_dim, trans_dim, drop_rate):
        super(FeatureTransformationLayer, self).__init__()
        self.trans_layer = nn.Linear(input_dim, input_dim)
        self.layer_norm = nn.LayerNorm(input_dim)

        self.mlp = nn.Sequential(
                nn.Linear(input_dim, trans_dim * 2),
                nn.GELU(),
                nn.Dropout(p=drop_rate),
                nn.Linear(trans_dim * 2, trans_dim)
            )


    def forward(self, x):
        trans_x = self.trans_layer(x)
        x = self.layer_norm(trans_x + x)
        x = self.mlp(x)
        return x


class MolFeatureTransform(nn.Module):
    def __init__(self, chem_fts_dim, pro_fts_dim, trans_dim, drop_rate=0.3):
        super(MolFeatureTransform, self).__init__()

        self.fusion_layer = nn.Sequential(nn.Linear(chem_fts_dim * 2, trans_dim * 2),
                                          nn.GELU(),
                                          nn.Linear(trans_dim * 2, trans_dim * 2))
        self.chem_transform = FeatureTransformationLayer(trans_dim * 2, trans_dim, drop_rate)
        self.pro_transform = FeatureTransformationLayer(pro_fts_dim, trans_dim, drop_rate)


    def forward(self, chem_fts, mol_graph_fts, pro_fts):
        cat_fts = torch.cat([chem_fts, mol_graph_fts], dim=-1)
        chem_fts = self.fusion_layer(cat_fts)
        chem_fts = self.chem_transform(chem_fts)
        pro_fts = self.pro_transform(pro_fts)
        
        return chem_fts, pro_fts


class MyHGNN(nn.Module):
    def __init__(
        self,
        chem_fts_dim: int,
        pro_fts_dim: int,
        hid_dim: int,
        use_bn: bool = False,
        drop_rate: float = 0.4,
        k: int=2
    ) -> None:
        super().__init__()
        self.trans_layer = MolFeatureTransform(chem_fts_dim=chem_fts_dim, pro_fts_dim=pro_fts_dim, trans_dim=hid_dim, drop_rate=drop_rate)
        self.layers0 = HGNNConv(hid_dim, hid_dim, use_bn=use_bn, drop_rate=drop_rate)
        self.layers1 = HGNNConv(hid_dim, hid_dim, use_bn=use_bn, drop_rate=drop_rate)
        self.predictor = nn.Sequential(nn.Linear(hid_dim * 2, hid_dim),
                                       nn.GELU(),
                                       nn.Dropout(p=drop_rate),
                                       nn.Linear(hid_dim, 1))
        self.k = k

    def forward(self, data, mol_graph_fts) -> torch.Tensor:
        c_fts, p_fts = data['chem'].x, data['protein'].x
        chem_fts, pro_fts = self.trans_layer(c_fts, mol_graph_fts, p_fts)
        hg, X = cpi_hypergraph_construction(chem_fts, pro_fts, k=self.k)
        emb = self.layers0(X, hg)
        emb = self.layers1(emb, hg)

        row, col = data['chem', 'CPI', 'protein'].edge_label_index
        # concat(C, P)
        cat_fts = torch.cat([emb[row], emb[col + len(chem_fts)]], dim=-1)
        outs = self.predictor(cat_fts)
        outs = outs.view(-1)
        chem_emb = emb[:len(chem_fts)]
        protein_emb = emb[len(chem_fts):]
        return outs, chem_emb, protein_emb, hg
    
    
class MyHGNNP(nn.Module):
    def __init__(
        self,
        chem_fts_dim: int,
        pro_fts_dim: int,
        hid_dim: int,
        use_bn: bool = False,
        drop_rate: float = 0.4,
        k: int=5
    ) -> None:
        super().__init__()
        self.k = k
        self.trans_layer = MolFeatureTransform(chem_fts_dim=chem_fts_dim, pro_fts_dim=pro_fts_dim, trans_dim=hid_dim, drop_rate=drop_rate)
        self.layers0 = HGNNPConv(hid_dim, hid_dim, use_bn=use_bn, drop_rate=drop_rate)
        self.layers1 = HGNNPConv(hid_dim, hid_dim, use_bn=use_bn, drop_rate=drop_rate)
        self.predictor = nn.Sequential(nn.Linear(hid_dim * 2, hid_dim),
                                       nn.ReLU(),
                                       nn.Dropout(p=drop_rate),
                                       nn.Linear(hid_dim, 1))
 
    def forward(self, data) -> torch.Tensor:
        c_fts, p_fts = data['chem'].x, data['protein'].x
        chem_fts, pro_fts = self.trans_layer(c_fts, p_fts)
        hg, X = cpi_hypergraph_construction(chem_fts, pro_fts, k=self.k)
        emb = self.layers0(X, hg)
        emb = self.layers1(emb, hg)
        row, col = data['chem', 'CPI', 'protein'].edge_label_index
        cat_fts = torch.cat([emb[row], emb[col + len(chem_fts)]], dim=-1)
        outs = self.predictor(cat_fts)
        outs = outs.view(-1)
        chem_emb = emb[:len(chem_fts)]
        protein_emb = emb[len(chem_fts):]
        return outs, chem_emb, protein_emb, hg


class MyLightGCN2(nn.Module):
    def __init__(
        self,
        chem_fts_dim: int,
        pro_fts_dim: int,
        hid_dim: int,
        drop_rate: float = 0.4,
        num_layers: int = 2
    ) -> None:
        super().__init__()
        self.drop_rate = drop_rate
        self.num_layers = num_layers
        self.trans_layer = MolFeatureTransform(chem_fts_dim=chem_fts_dim, pro_fts_dim=pro_fts_dim, trans_dim=hid_dim, drop_rate=drop_rate)
        self.layer_norm = nn.LayerNorm(hid_dim)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(GCN_Block(hid_dim, drop_rate))
        self.predictor = nn.Sequential(nn.Linear(hid_dim * 2, hid_dim),
                                       nn.ReLU(),
                                       nn.Dropout(p=self.drop_rate),
                                       nn.Linear(hid_dim, 1))
        
    def forward(self, data: HeteroData, cp_bigraph: BiGraph, mol_graph_fts, is_hg_bigraph = False, hg=None):
        c_fts, p_fts = data['chem'].x, data['protein'].x
        chem_fts, pro_fts = self.trans_layer(c_fts, mol_graph_fts, p_fts)
        u_embs = chem_fts
        i_embs = pro_fts
        num_u, num_v = len(u_embs), len(i_embs)
        all_embs = torch.cat([u_embs, i_embs], dim=0)

        if is_hg_bigraph:
            he_embs = hg.v2e_aggregation(all_embs)
            num_e = len(he_embs)
            all_embs = torch.cat([all_embs, he_embs])
            for layer in self.layers:
                all_embs = layer(all_embs, cp_bigraph)
            all_embs, _ = torch.split(all_embs, [num_u + num_v, num_e], dim=0)

            c_fts, p_fts = torch.split(all_embs, [num_u, num_v], dim=0)
            c_fts, p_fts = c_fts + chem_fts, p_fts + pro_fts

            row, col = data['chem', 'CPI', 'protein'].edge_label_index
            cat_fts = torch.cat([c_fts[row], p_fts[col]], dim=-1)
            X = self.predictor(cat_fts)
            X = X.view(-1)

        else:
            for layer in self.layers:
                all_embs = layer(all_embs, cp_bigraph)

            c_fts, p_fts = torch.split(all_embs, [num_u, num_v], dim=0)
            c_fts, p_fts = c_fts + chem_fts, p_fts + pro_fts

            row, col = data['chem', 'CPI', 'protein'].edge_label_index
            cat_fts = torch.cat([c_fts[row], p_fts[col]], dim=-1)
            X = self.predictor(cat_fts)
            X = X.view(-1)
        
        return X, c_fts, p_fts


class MyLightGCN(nn.Module):
    def __init__(
        self,
        chem_fts_dim: int,
        pro_fts_dim: int,
        hid_dim: int,
        drop_rate: float = 0.4,
        num_layers: int = 4
    ) -> None:
        super().__init__()
        self.drop_rate = drop_rate
        self.num_layers = num_layers
        self.trans_layer = MolFeatureTransform(chem_fts_dim=chem_fts_dim, pro_fts_dim=pro_fts_dim, trans_dim=hid_dim, drop_rate=drop_rate)
        self.layer_norm = nn.LayerNorm(hid_dim)
        self.layers = nn.ModuleList()

        for _ in range(num_layers):
            self.layers.append(GCN_Block(hid_dim, drop_rate))
        self.predictor = nn.Sequential(nn.Linear(hid_dim * 2, hid_dim),
                                       nn.GELU(),
                                       nn.Dropout(p=self.drop_rate),
                                       nn.Linear(hid_dim, 1))


    def forward(self, data: HeteroData, cp_bigraph: BiGraph, mol_graph_fts):
        c_fts, p_fts = data['chem'].x, data['protein'].x
        chem_fts, pro_fts = self.trans_layer(c_fts, mol_graph_fts, p_fts)
        u_embs = chem_fts
        i_embs = pro_fts
        num_u, num_v = len(u_embs), len(i_embs)
        all_embs = torch.cat([u_embs, i_embs], dim=0)

        for layer in self.layers:
            all_embs = layer(all_embs, cp_bigraph)

        c_fts, p_fts = torch.split(all_embs, [num_u, num_v], dim=0)
        c_fts, p_fts = self.layer_norm(c_fts + chem_fts), self.layer_norm(p_fts + pro_fts)
        row, col = data['chem', 'CPI', 'protein'].edge_label_index
        cat_fts = torch.cat([c_fts[row], p_fts[col]], dim=-1)
        X = self.predictor(cat_fts)
        X = X.view(-1)    
        
        return X, c_fts, p_fts

class MyLightGCN3(nn.Module):
    def __init__(
        self,
        chem_fts_dim: int,
        pro_fts_dim: int,
        hid_dim: int,
        drop_rate: float = 0.4,
        num_layers: int = 2
    ) -> None:
        super().__init__()
        self.drop_rate = drop_rate
        self.num_layers = num_layers
        self.trans_layer = MolFeatureTransform(chem_fts_dim=chem_fts_dim, pro_fts_dim=pro_fts_dim, trans_dim=hid_dim, drop_rate=drop_rate)
        self.predictor = nn.Sequential(nn.Linear(hid_dim * 2, hid_dim),
                                       nn.ReLU(),
                                       nn.Dropout(p=self.drop_rate),
                                       nn.Linear(hid_dim, 1))
        self.layernorm = nn.LayerNorm(hid_dim)
        self.dropout = Dropout(p=drop_rate)
        self.mlp = nn.Sequential(nn.Linear(hid_dim, hid_dim),
                                 nn.GELU(),
                                 nn.Dropout(p=drop_rate),
                                 nn.Linear(hid_dim, hid_dim))
        self.gelu = nn.GELU()
        
    def forward(self, data: HeteroData, cp_bigraph: BiGraph, mol_graph_fts):
        c_fts, p_fts = data['chem'].x, data['protein'].x
        chem_fts, pro_fts = self.trans_layer(c_fts, mol_graph_fts, p_fts)
        u_embs = chem_fts
        i_embs = pro_fts
        num_u, num_v = len(u_embs), len(i_embs)
        all_embs = torch.cat([u_embs, i_embs], dim=0)
        embs_list = [all_embs]

        all_embs = cp_bigraph.smoothing_with_GCN(all_embs, drop_rate=self.drop_rate)
        trans_all_embs = self.gelu(self.dropout(all_embs)) + all_embs
        trans_all_embs = self.mlp(trans_all_embs) + trans_all_embs
        trans_all_embs = self.layernorm(trans_all_embs)
        embs_list.append(all_embs)

        embs = torch.stack(embs_list, dim=1)
        embs = torch.mean(embs, dim=1)
        c_fts, p_fts = torch.split(embs, [num_u, num_v], dim=0)
        row, col = data['chem', 'CPI', 'protein'].edge_label_index
        cat_fts = torch.cat([c_fts[row], p_fts[col]], dim=-1)
        X = self.predictor(cat_fts)
        X = X.view(-1)
        
        return X, c_fts, p_fts


class GCN_Block(nn.Module):
    def __init__(
        self,
        dim: int,
        drop_rate: float = 0.4,
    ) -> None:
        super().__init__()
        self.drop_rate = drop_rate
        self.layernorm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim),
                                 nn.GELU(),
                                 nn.Dropout(p=drop_rate),
                                 nn.Linear(dim, dim))
        
    def forward(self, all_embs, cp_bigraph):
        gcn_embs = cp_bigraph.smoothing_with_GCN(all_embs, drop_rate=self.drop_rate)
        all_embs = self.mlp(gcn_embs) + all_embs
        all_embs = self.layernorm(all_embs)
        
        return all_embs
    



class Align_Module(nn.Module):
    def __init__(self, dim: int, drop_rate: float = 0.4):
        super().__init__()
        self.dim = dim
        self.drop_rate = drop_rate
        self.token_proj = nn.Linear(dim, dim)
        self.graph_proj = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim * 2)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(p=drop_rate),
            nn.Linear(dim, dim),
        )
    
    def forward(self, token_embs, graph_embs):
        token_proj = self.token_proj(token_embs)
        graph_proj = self.graph_proj(graph_embs)

        similarity = torch.matmul(token_proj, graph_proj.T)  # (n, 1)
        attention_weights = F.softmax(similarity, dim=-1)

        weighted_token_embs = torch.matmul(attention_weights.T, token_embs)  # (1, dim)

        cat_embs = torch.cat((weighted_token_embs, graph_embs), dim=-1)
        cat_embs = self.ln(cat_embs)
        result = self.mlp(cat_embs)
        
        return result



class Align_Module2(nn.Module):
    def __init__(
        self,
        dim: int,
        drop_rate: float = 0.4,
    ) -> None:
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim=dim, num_heads=1, dropout=drop_rate)
        self.mlp = nn.Sequential(nn.Linear(dim * 2, dim * 2),
                                 nn.GELU(),
                                 nn.Dropout(p=drop_rate),
                                 nn.Linear(dim * 2, dim))
        
    def forward(self, token_embs, graph_embs):
        token_embs = self.att(token_embs, token_embs, token_embs)[0].mean(dim=0, keepdim=True)
        cat_embs = torch.cat((token_embs, graph_embs), dim=-1)
        result = self.mlp(cat_embs)
        return result



class MolecularGraphSAGE3(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        aggr: str = "mean",
        layers_num: int = 2,
        pooling: str = "mean",
        drop_rate: float = 0.4
    ) -> None:
        super().__init__()
        
        self.layers = nn.ModuleList()
        self.pooling = pooling
        
        for _ in range(layers_num):
            self.layers.append(SAGEConv(in_channels, in_channels, aggr=aggr))

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hid_channels),
            nn.GELU(),
            nn.Dropout(p=drop_rate),
            nn.Linear(hid_channels, hid_channels),
        )
        self.layer_norm = nn.LayerNorm(hid_channels)
        self.token_trans = nn.Linear(hid_channels, hid_channels)
        
    def forward(self, X, edge_index):
        for i in range(len(self.layers)):
            X = self.layers[i](X, edge_index)
        
        X = self.mlp(X)
        
        batch = torch.zeros(X.size(0), dtype=torch.long).to(X.device)
        if self.pooling == "mean":
            x = global_mean_pool(X, batch)
        elif self.pooling == "add":
            x = global_add_pool(X, batch)
        elif self.pooling == "max":
            x = global_max_pool(X, batch)
        else:
            raise ValueError(f"Unsupported pooling method: {self.pooling}")

        x = self.token_trans(x)
        
        return x



class MolecularGraphSAGE(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        aggr: str = "mean",
        layers_num: int = 2,
        pooling: str = "mean",
        drop_rate: float = 0.4
    ) -> None:
        super().__init__()
        
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(in_channels, hid_channels, aggr=aggr))
        self.pooling = pooling
        
        for _ in range(layers_num - 1):
            self.layers.append(SAGEConv(hid_channels, hid_channels, aggr=aggr))
        
        self.mlp = nn.Sequential(
            nn.Linear(hid_channels, hid_channels),
            nn.GELU(),
            nn.Dropout(p=drop_rate),
            nn.Linear(hid_channels, hid_channels),
        )
        self.layer_norm = nn.LayerNorm(hid_channels)
        self.token_trans = nn.Linear(hid_channels, hid_channels)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(p=drop_rate)
        
        
    def forward(self, X, edge_index):
        X = self.layers[0](X, edge_index)
        for i in range(1, len(self.layers)):
            last_X = X
            X = self.layers[i](X, edge_index)
            X = self.layer_norm(X)
            X = self.gelu(X)
            X = self.dropout(X)
            X = self.layer_norm(X + last_X)
            X = self.mlp(X)
        
        batch = torch.zeros(X.size(0), dtype=torch.long).to(X.device)
        if self.pooling == "mean":
            x = global_mean_pool(X, batch)
        elif self.pooling == "add":
            x = global_add_pool(X, batch)
        elif self.pooling == "max":
            x = global_max_pool(X, batch)
        else:
            raise ValueError(f"Unsupported pooling method: {self.pooling}")
        x = self.token_trans(x)
        
        return x



class MolecularGraphSAGE2(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        layers_num: int = 2,
        pooling: str = "mean",
        drop_rate: float = 0.4
    ) -> None:
        super().__init__()
        
        self.layers = nn.ModuleList()
        self.ns = nn.ModuleList()
        self.dropout = nn.Dropout(p=drop_rate)
        self.gelu = nn.GELU()
        self.input_trans = self.token_trans = nn.Sequential(
            nn.Linear(in_channels, hid_channels),
            nn.GELU(),
            nn.Linear(hid_channels, hid_channels)
        )
        
        for _ in range(layers_num):
            self.layers.append(GINConv(nn.Sequential(
                nn.Linear(hid_channels, hid_channels),
                nn.GELU(),
                nn.Linear(hid_channels, hid_channels)
            )))
            self.ns.append(nn.LayerNorm(hid_channels))
        self.pooling = pooling
        self.token_trans = nn.Sequential(
            nn.Linear(hid_channels, hid_channels),
            nn.GELU(),
            nn.Linear(hid_channels, hid_channels)
        )
        
    def forward(self, X, edge_index):
        X = self.input_trans(X)
        for i in range(1, len(self.layers)):
            X = self.layers[i](X, edge_index) + X
            X = self.gelu(X)
            X = self.ns[i](X)
        
        batch = torch.zeros(X.size(0), dtype=torch.long).to(X.device)
        if self.pooling == "mean":
            x = global_mean_pool(X, batch)
        elif self.pooling == "add":
            x = global_add_pool(X, batch)
        elif self.pooling == "max":
            x = global_max_pool(X, batch)
        else:
            raise ValueError(f"Unsupported pooling method: {self.pooling}")
        x = self.token_trans(x)
        
        return x
