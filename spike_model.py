"""The SPiKE model, from the SPiKE authors' code (training design v1.0; NOTICE.md).

Source: the authors' spike/models/kg/spike.py and spike/models/base_model.py (Apache License 2.0,
LICENSE-SPiKE.txt). The computation is unchanged. Changes:
- Settings come in as a dict when the model is made (`cfg`) instead of the global `configs` of the
  authors' framework; TextAttnHGCN takes `text_rho` as an argument for the same reason.
- SPiKE subclasses nn.Module directly; BaseModel only held attributes nothing else read.
- Methods and attributes nothing calls are left out: TextAttnHGCN.non_attn_agg / forward_ui / forward_kg /
  ui_agg / kg_agg, SPiKE.full_predict / create_mae_loss / print_shapes / generate_kg_drop /
  generate_global_attn_score / generate_text_edges / _get_indices, and the attributes node_dropout,
  mae_coef, ui_mat. Node dropout is applied on every step as before (the authors' flag was never read).
- _convert_sp_mat_to_tensor builds the index tensor from one numpy array instead of a list of arrays (same
  values; torch warned that the list was very slow).
- cfg "kg" false (train.py, vehicle_market rolling design 5.4): the graph has no KG edges, so cal_loss skips
  the edge sampling, the attention scores and the masking of KG edges, and shared_layer_agg gives the
  entities a zero aggregate. With kg true (the default) nothing changes.

Needs torch, torch_scatter, torch_geometric and scipy (requirements-gpu.txt).
"""

import math
from logging import getLogger

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as scatter_softmax
from torch_scatter import scatter_mean, scatter_sum


class TextAttnHGCN(nn.Module):
    """
    Heterogeneous Graph Convolutional Network
    """
    def __init__(self, channel, n_hops, n_users,
                 n_relations,
                 node_dropout_rate=0.5, mess_dropout_rate=0.1,
                 text_user_dim=None, text_entity_dim=None, text_rho=0.25):
        super(TextAttnHGCN, self).__init__()

        self.logger = getLogger()

        self.no_attn_convs = nn.ModuleList()
        self.n_relations = n_relations
        self.n_users = n_users
        self.node_dropout_rate = node_dropout_rate
        self.mess_dropout_rate = mess_dropout_rate
        self.text_rho = text_rho

        initializer = nn.init.xavier_uniform_
        relation_emb = initializer(torch.empty(n_relations - 1, channel))  # not include interact
        self.relation_emb = nn.Parameter(relation_emb)  # [n_relations - 1, in_channel]

        self.W_Q = nn.Parameter(torch.Tensor(channel, channel))

        self.n_heads = 2
        self.d_k = channel // self.n_heads

        nn.init.xavier_uniform_(self.W_Q)

        self.n_hops = n_hops
        self.dropout = nn.Dropout(p=mess_dropout_rate)  # mess dropout

        # Adapter(1024 -> 64)
        if text_user_dim is not None:
            self.text_user_proj = nn.Sequential(
                nn.Linear(text_user_dim, text_user_dim, bias=True),
                nn.ReLU(),
                nn.Dropout(p=0.1),
                nn.Linear(text_user_dim, channel, bias=True)
            )

        if text_entity_dim is not None:
            self.text_entity_proj = nn.Sequential(
                nn.Linear(text_entity_dim, text_entity_dim, bias=True),
                nn.ReLU(),
                nn.Dropout(p=0.1),
                nn.Linear(text_entity_dim, channel, bias=True)
            )

    def shared_layer_agg(self, user_emb, entity_emb, edge_index, edge_type, inter_edge, inter_edge_w, relation_emb):
        if edge_index.shape[1] == 0:       # no knowledge graph (kg false): the entities get nothing from it
            item_agg = inter_edge_w.unsqueeze(-1) * entity_emb[inter_edge[1, :]]
            user_agg = scatter_sum(src=item_agg, index=inter_edge[0, :], dim_size=user_emb.shape[0], dim=0)
            return torch.zeros_like(entity_emb), user_agg
        n_entities = entity_emb.shape[0]
        head, tail = edge_index

        query = (entity_emb[head] @ self.W_Q).view(-1, self.n_heads, self.d_k)
        key = (entity_emb[tail] @ self.W_Q).view(-1, self.n_heads, self.d_k)

        key = key * relation_emb[edge_type - 1].view(-1, self.n_heads, self.d_k)

        edge_attn_score = (query * key).sum(dim=-1) / math.sqrt(self.d_k)

        relation_emb = relation_emb[edge_type - 1]  # exclude interact, remap [1, n_relations) to [0, n_relations-1)
        neigh_relation_emb = entity_emb[tail] * relation_emb  # [-1, channel]
        value = neigh_relation_emb.view(-1, self.n_heads, self.d_k)

        edge_attn_score = scatter_softmax(edge_attn_score, head)
        entity_agg = value * edge_attn_score.view(-1, self.n_heads, 1)
        entity_agg = entity_agg.view(-1, self.n_heads*self.d_k)
        # attn weight makes mean to sum
        entity_agg = scatter_sum(src=entity_agg, index=head, dim_size=n_entities, dim=0)

        item_agg = inter_edge_w.unsqueeze(-1) * entity_emb[inter_edge[1, :]]
        user_agg = scatter_sum(src=item_agg, index=inter_edge[0, :], dim_size=user_emb.shape[0], dim=0)
        return entity_agg, user_agg

    def forward(self, user_emb, entity_emb, edge_index, edge_type,
                inter_edge, inter_edge_w, mess_dropout=True, item_attn=None, text_user_emb=None, text_entity_emb=None):

        if item_attn is not None:
            item_attn = item_attn[inter_edge[1, :]]
            item_attn = scatter_softmax(item_attn, inter_edge[0, :])
            norm = scatter_sum(torch.ones_like(inter_edge[0, :]), inter_edge[0, :], dim=0, dim_size=user_emb.shape[0])
            norm = torch.index_select(norm, 0, inter_edge[0, :])
            item_attn = item_attn * norm
            inter_edge_w = inter_edge_w * item_attn

        if text_user_emb is not None:
            user_emb = torch.add(user_emb, self.text_user_proj(text_user_emb) * self.text_rho)

        if text_entity_emb is not None:
            entity_emb = torch.add(entity_emb, self.text_entity_proj(text_entity_emb) * self.text_rho)

        entity_res_emb = entity_emb  # [n_entity, channel]
        user_res_emb = user_emb  # [n_users, channel]

        for i in range(self.n_hops):
            entity_emb, user_emb = self.shared_layer_agg(user_emb, entity_emb, edge_index, edge_type, inter_edge, inter_edge_w, self.relation_emb)

            """message dropout"""
            if mess_dropout:
                entity_emb = self.dropout(entity_emb)
                user_emb = self.dropout(user_emb)
            entity_emb = F.normalize(entity_emb)
            user_emb = F.normalize(user_emb)

            """result emb"""
            entity_res_emb = torch.add(entity_res_emb, entity_emb)
            user_res_emb = torch.add(user_res_emb, user_emb)

        if text_user_emb is not None:
            user_res_emb = (user_res_emb - self.text_user_proj(text_user_emb) * self.text_rho)

        if text_entity_emb is not None:
            entity_res_emb = (entity_res_emb - self.text_entity_proj(text_entity_emb) * self.text_rho)

        return entity_res_emb, user_res_emb

    @torch.no_grad()
    def norm_attn_computer(self, entity_emb, edge_index, edge_type=None, print=False, return_logits=False):
        head, tail = edge_index

        query = (entity_emb[head] @ self.W_Q).view(-1, self.n_heads, self.d_k)
        key = (entity_emb[tail] @ self.W_Q).view(-1, self.n_heads, self.d_k)

        if edge_type is not None:
            key = key * self.relation_emb[edge_type - 1].view(-1, self.n_heads, self.d_k)

        edge_attn = (query * key).sum(dim=-1) / math.sqrt(self.d_k)
        edge_attn_logits = edge_attn.mean(-1).detach()
        # softmax by head_node
        edge_attn_score = scatter_softmax(edge_attn_logits, head)
        # normalization by head_node degree
        norm = scatter_sum(torch.ones_like(head), head, dim=0, dim_size=entity_emb.shape[0])
        norm = torch.index_select(norm, 0, head)
        edge_attn_score = edge_attn_score * norm
        # print attn score
        if print:
            self.logger.info("edge_attn_score std: {}".format(edge_attn_score.std()))
        if return_logits:
            return edge_attn_score, edge_attn_logits
        return edge_attn_score


def _relation_aware_edge_sampling(edge_index, edge_type, n_relations, samp_rate=0.5):
    # exclude interaction
    for i in range(n_relations - 1):
        edge_index_i, edge_type_i = _edge_sampling(
            edge_index[:, edge_type == i], edge_type[edge_type == i], samp_rate)
        if i == 0:
            edge_index_sampled = edge_index_i
            edge_type_sampled = edge_type_i
        else:
            edge_index_sampled = torch.cat(
                [edge_index_sampled, edge_index_i], dim=1)
            edge_type_sampled = torch.cat(
                [edge_type_sampled, edge_type_i], dim=0)
    return edge_index_sampled, edge_type_sampled


def _mae_edge_mask_adapt_mixed(edge_index, edge_type, topk_egde_id):
    # edge_index: [2, -1]
    # edge_type: [-1]
    n_edges = edge_index.shape[1]
    topk_egde_id = topk_egde_id.cpu().numpy()
    topk_mask = np.zeros(n_edges, dtype=bool)
    topk_mask[topk_egde_id] = True
    # add another group of random mask
    random_indices = np.random.choice(n_edges, size=topk_egde_id.shape[0], replace=False)
    random_mask = np.zeros(n_edges, dtype=bool)
    random_mask[random_indices] = True
    # combine two masks
    mask = topk_mask | random_mask

    remain_edge_index = edge_index[:, ~mask]
    remain_edge_type = edge_type[~mask]
    masked_edge_index = edge_index[:, mask]
    masked_edge_type = edge_type[mask]

    return remain_edge_index, remain_edge_type, masked_edge_index, masked_edge_type, mask


def _edge_sampling(edge_index, edge_type, samp_rate=0.5):
    # edge_index: [2, -1]
    # edge_type: [-1]
    n_edges = edge_index.shape[1]
    random_indices = np.random.choice(
        n_edges, size=int(n_edges * samp_rate), replace=False)
    return edge_index[:, random_indices], edge_type[random_indices]


def _sparse_dropout(i, v, keep_rate=0.5):
    noise_shape = i.shape[1]

    random_tensor = keep_rate
    # the drop rate is 1 - keep_rate
    random_tensor += torch.rand(noise_shape).to(i.device)
    dropout_mask = torch.floor(random_tensor).type(torch.bool)

    i = i[:, dropout_mask]
    v = v[dropout_mask] / keep_rate

    return i, v


class SPiKE(nn.Module):
    """cfg: the training settings plus user_num, item_num, relation_num, entity_num, node_num and device.
    data: text_user_emb [users, d], text_entity_emb [items + aux, d], ui_mat (scipy, users x items),
    kg_edges ([head, tail, relation] rows)."""

    def __init__(self, cfg, data):
        super(SPiKE, self).__init__()

        self.n_users = cfg['user_num']
        self.n_items = cfg['item_num']
        self.n_relations = cfg['relation_num']
        self.n_entities = cfg['entity_num']  # include items
        self.n_nodes = cfg['node_num']  # n_users + n_entities

        self.decay = cfg['decay_weight']
        self.emb_size = cfg['embedding_size']
        self.context_hops = cfg['layer_num']
        self.node_dropout_rate = cfg['node_dropout_rate']
        self.mess_dropout = cfg['mess_dropout']
        self.mess_dropout_rate = cfg['mess_dropout_rate']
        self.device = cfg['device']

        self.mae_msize = cfg['mae_msize']
        self.kg = cfg.get('kg', True)  # train config kg (vehicle_market rolling design 5.4)
        self.align_coef = cfg['align_coef']
        self.text_rho = cfg['text_rho']

        self.anchor_ratio = cfg['anchor_ratio']
        self.num_repeat = cfg['num_repeat']

        self.text_user_emb = data.text_user_emb.to(self.device)  # shape [n_users, d]
        self.text_entity_emb = data.text_entity_emb.to(self.device)  # shape [n_entities, d]

        self.text_user_emb_dim = self.text_user_emb.shape[1]
        self.text_entity_emb_dim = self.text_entity_emb.shape[1]

        self.adj_mat = self._make_si_norm_adj(data.ui_mat)

        self.inter_edge, self.inter_edge_w = self._convert_sp_mat_to_tensor(self.adj_mat)

        self.edge_index, self.edge_type = self._get_edges(data.kg_edges)

        self._init_weight()
        self.all_embed = nn.Parameter(self.all_embed)

        self.gcn = TextAttnHGCN(channel=self.emb_size,
                                n_hops=self.context_hops,
                                n_users=self.n_users,
                                n_relations=self.n_relations,
                                node_dropout_rate=self.node_dropout_rate,
                                mess_dropout_rate=self.mess_dropout_rate,
                                text_user_dim=self.text_user_emb_dim,
                                text_entity_dim=self.text_entity_emb_dim,
                                text_rho=self.text_rho)
        self.gcn.to(self.device)

    def _init_weight(self):
        initializer = nn.init.xavier_uniform_
        self.all_embed = initializer(torch.empty(self.n_nodes, self.emb_size))

    def _make_si_norm_adj(self, adj_mat):
        # D^{-1}A
        rowsum = np.array(adj_mat.sum(1))

        d_inv = np.power(rowsum, -1).flatten()
        d_inv[np.isinf(d_inv)] = 0.
        d_mat_inv = sp.diags(d_inv)

        norm_adj = d_mat_inv.dot(adj_mat)
        return norm_adj.tocoo()

    def _convert_sp_mat_to_tensor(self, X):
        coo = X.tocoo()
        i = torch.LongTensor(np.array([coo.row, coo.col]))
        v = torch.from_numpy(coo.data).float()
        return i.to(self.device), v.to(self.device)

    def _get_edges(self, kg_edges):
        graph_tensor = torch.tensor(kg_edges)  # [-1, 3]
        index = graph_tensor[:, :-1]  # [-1, 2]
        type = graph_tensor[:, -1]  # [-1, 1]
        return index.t().long().to(self.device), type.long().to(self.device)

    def cal_loss(self, batch_data):
        user, pos_item, neg_item = batch_data[:3]
        epoch_start = 0 in user.cpu().tolist()

        user_emb = self.all_embed[:self.n_users, :]
        item_emb = self.all_embed[self.n_users:, :]
        # entity_gcn_emb: [n_entity, channel]
        # user_gcn_emb: [n_users, channel]
        """node dropout"""
        if self.kg:
            # 1. graph sprasification;
            edge_index, edge_type = _relation_aware_edge_sampling(
                self.edge_index, self.edge_type, self.n_relations, 1-self.node_dropout_rate)
            # 2. compute rationale scores;
            edge_attn_score, edge_attn_logits = self.gcn.norm_attn_computer(
                item_emb, edge_index, edge_type, print=epoch_start, return_logits=True)
            # for adaptive UI MAE
            item_attn_mean_1 = scatter_mean(edge_attn_score, edge_index[0], dim=0, dim_size=self.n_entities)
            item_attn_mean_1[item_attn_mean_1 == 0.] = 1.
            item_attn_mean_2 = scatter_mean(edge_attn_score, edge_index[1], dim=0, dim_size=self.n_entities)
            item_attn_mean_2[item_attn_mean_2 == 0.] = 1.
            item_attn_mean = (0.5 * item_attn_mean_1 + 0.5 * item_attn_mean_2)[:self.n_items]
            # for adaptive MAE training
            std = torch.std(edge_attn_score).detach()
            noise = -torch.log(-torch.log(torch.rand_like(edge_attn_score)))
            edge_attn_score = edge_attn_score + noise
            topk_v, topk_attn_edge_id = torch.topk(edge_attn_score, self.mae_msize, sorted=False)
            top_attn_edge_type = edge_type[topk_attn_edge_id]

            enc_edge_index, enc_edge_type, masked_edge_index, masked_edge_type, mask_bool = _mae_edge_mask_adapt_mixed(edge_index, edge_type, topk_attn_edge_id)
        else:
            # kg false: no KG edges to sample, score or mask (vehicle_market rolling design 5.4)
            enc_edge_index, enc_edge_type = self.edge_index, self.edge_type

        inter_edge, inter_edge_w = _sparse_dropout(self.inter_edge, self.inter_edge_w, 1-self.node_dropout_rate)

        # rec task
        entity_gcn_emb, user_gcn_emb = self.gcn(user_emb,
                                                item_emb,
                                                enc_edge_index,
                                                enc_edge_type,
                                                inter_edge,
                                                inter_edge_w,
                                                mess_dropout=self.mess_dropout,
                                                text_user_emb=self.text_user_emb,
                                                text_entity_emb=self.text_entity_emb
                                                )
        u_e = user_gcn_emb[user]
        pos_e, neg_e = entity_gcn_emb[pos_item], entity_gcn_emb[neg_item]

        loss, rec_loss, reg_loss = self.create_bpr_loss(u_e, pos_e, neg_e)

        text_user_proj = self.gcn.text_user_proj(self.text_user_emb)
        text_entity_proj = self.gcn.text_entity_proj(self.text_entity_emb)

        user_gcn_emb = F.normalize(user_gcn_emb, dim=1)
        entity_gcn_emb = F.normalize(entity_gcn_emb, dim=1)
        z_gcn = torch.cat([user_gcn_emb, entity_gcn_emb], dim=0)

        text_user_proj = F.normalize(text_user_proj, dim=1)
        text_entity_proj = F.normalize(text_entity_proj, dim=1)
        z_text = torch.cat([text_user_proj, text_entity_proj], dim=0)

        def multi_anchor_alignment(z_gcn, z_text, anchor_ratio=0.4, num_repeat=4):
            N = z_gcn.size(0)
            k = max(1, int(N * anchor_ratio))
            d = z_gcn.size(1)

            anchor_indices = torch.stack([
                torch.randperm(N, device=z_gcn.device)[:k] for _ in range(num_repeat)
            ])  # (num_repeat, k)

            z_gcn_anchors = z_gcn[anchor_indices]  # (num_repeat, k, d)
            z_text_anchors = z_text[anchor_indices]  # (num_repeat, k, d)

            sim_gcn = torch.bmm(z_gcn_anchors, z_gcn_anchors.transpose(1, 2))  # (num_repeat, k, k)
            sim_text = torch.bmm(z_text_anchors, z_text_anchors.transpose(1, 2))  # (num_repeat, k, k)

            loss = F.mse_loss(sim_gcn, sim_text, reduction='mean') * self.align_coef
            return loss

        align_loss = multi_anchor_alignment(z_gcn, z_text, anchor_ratio=self.anchor_ratio, num_repeat=self.num_repeat)

        loss_dict = {
            "rec_loss": loss.item(),
            "align_loss": align_loss.item(),
        }
        return rec_loss + align_loss, loss_dict

    def generate_all(self):
        """generate() with every KG entity: (users, entities = the items, then the aux nodes). Ours (Step 7):
        tools/export_embeddings.py exports the aux rows too."""
        user_emb = self.all_embed[:self.n_users, :]
        item_emb = self.all_embed[self.n_users:, :]

        entity_emb, user_emb = self.gcn(user_emb,
                                        item_emb,
                                        self.edge_index,
                                        self.edge_type,
                                        self.inter_edge,
                                        self.inter_edge_w,
                                        mess_dropout=False,
                                        text_user_emb=self.text_user_emb,
                                        text_entity_emb=self.text_entity_emb)[:2]

        return user_emb, entity_emb

    def generate(self):
        user_emb, entity_emb = self.generate_all()
        return user_emb, entity_emb[:self.n_items]

    def rating(self, u_emb, i_emb):
        return torch.matmul(u_emb, i_emb.t())

    def create_bpr_loss(self, users, pos_items, neg_items):
        batch_size = users.shape[0]
        pos_scores = torch.sum(torch.mul(users, pos_items), axis=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), axis=1)

        mf_loss = -1 * torch.mean(nn.LogSigmoid()(pos_scores - neg_scores))

        if torch.isnan(mf_loss):
            raise ValueError("nan mf_loss")

        # cul regularizer
        regularizer = (torch.norm(users) ** 2
                       + torch.norm(pos_items) ** 2
                       + torch.norm(neg_items) ** 2) / 2
        emb_loss = self.decay * regularizer / batch_size

        return mf_loss + emb_loss, mf_loss, emb_loss
