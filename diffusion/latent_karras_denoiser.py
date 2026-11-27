import torch
import torch.nn as nn
import math
import argparse
import numpy as np
import copy
from torch_scatter import scatter_sum
from torch_scatter.composite import scatter_softmax
# from torch_cluster import radius, knn

from diffusion.equivariant_graph import EquivariantGraph
from utils.constants import INT_TYPE, FLOAT_TYPE
from diffusion.nn import MLP, GaussianSmearing
from utils.general_utils import remove_mean_batch, get_timestep_embedding


class LatentKarrasDenoiser(nn.Module):
    def __init__(self,
                 diffusion_num_blocks: int,
                 node_latent_dim: int,
                 edge_latent_dim: int,
                 node_hidden_dim: int,
                 edge_hidden_dim: int,
                 time_embedding_type: str,
                 sigma_emb_dim: int,
                 distance_emb_dim: int,

                 lig_lig_distance_cutoff: float,

                 sigma_data_latent: dict,

                 use_gate: bool,
                 act_fn: str,
                 reflection_equiv,

                 use_pocket_condition: bool = True,
                 rec_node_feature_dropout: float = 0.0,
                 rec_node_feature_noise_std: float = 0.0,

                 rec_cond_coord_noise_std: float = 0.0,
                 rec_local_geom_k: int = 8,

                 rec_graph_cond_dropout: float = 0.0,

                 ):
        super().__init__()

        if isinstance(sigma_data_latent, argparse.Namespace):
            sigma_data_latent = vars(sigma_data_latent)

        self.sigma_data_latent_keys = tuple(sigma_data_latent.keys())
        for k, v in sigma_data_latent.items():
            self.register_buffer(
                f"sigma_data_latent_{k}",
                torch.tensor(float(v), dtype=FLOAT_TYPE),
                persistent=True,
            )

        # Time embedding
        self.latent_time_embedding = get_timestep_embedding(
            embedding_type=time_embedding_type,
            dim=sigma_emb_dim
        )

        # ligand projections
        self.register_buffer("node_latent_dim", torch.as_tensor(node_latent_dim, dtype=INT_TYPE))
        self.register_buffer("edge_latent_dim", torch.as_tensor(edge_latent_dim, dtype=INT_TYPE))

        self.latent_lig_node_time_embed = torch.nn.Linear(sigma_emb_dim, node_hidden_dim)
        self.latent_lig_edge_time_embed = torch.nn.Linear(sigma_emb_dim, edge_hidden_dim)
        self.latent_lig_node_up_proj = torch.nn.Linear(self.node_latent_dim, node_hidden_dim)
        self.latent_lig_edge_up_proj = torch.nn.Linear(self.edge_latent_dim, edge_hidden_dim)

        self.diffusion_num_blocks = int(diffusion_num_blocks)

        self.latent_blocks = nn.ModuleList([
            EquivariantGraph(
                node_dim=node_hidden_dim,
                edge_dim=edge_hidden_dim,
                sigma_emb_dim=sigma_emb_dim,
                num_blocks=1,
                use_gate=use_gate,

                distance_emb_dim=distance_emb_dim,

                lig_lig_distance_cutoff=lig_lig_distance_cutoff,
                lig_pro_distance_cutoff=None,
                pro_pro_distance_cutoff=None,

                act_fn=act_fn,

                use_protein=False,
                torsion_in_uv_domain=False,
                reflection_equiv=reflection_equiv,
            )
            for _ in range(self.diffusion_num_blocks)
        ])

        self.latent_lig_node_down_proj = MLP(
            node_hidden_dim,
            self.node_latent_dim,
            node_hidden_dim, act_fn=act_fn)
        self.latent_lig_edge_down_proj = MLP(
            edge_hidden_dim,
            self.edge_latent_dim,
            edge_hidden_dim, act_fn=act_fn)

        self.use_pocket_condition = bool(use_pocket_condition)
        self.rec_node_feature_dropout = float(rec_node_feature_dropout)
        self.rec_node_feature_noise_std = float(rec_node_feature_noise_std)

        self.rec_cond_coord_noise_std = float(rec_cond_coord_noise_std)
        self.rec_local_geom_k = int(rec_local_geom_k)

        self.rec_graph_cond_dropout = float(rec_graph_cond_dropout)

        if self.use_pocket_condition:
            self.rec_geom_dim = 6

            self.rec_node_in_proj = nn.Linear(1282, node_hidden_dim)
            self.rec_geom_proj = nn.Linear(self.rec_geom_dim, node_hidden_dim)

            self.rec_ctx_norm = nn.LayerNorm(node_hidden_dim)
            self.rec_ctx_mlp = MLP(
                node_hidden_dim,
                node_hidden_dim,
                node_hidden_dim,
                act_fn=act_fn,
                norm=False,
            )

            # global graph-level conditioning -> FiLM
            self.rec_ctx_to_lig_node_gamma = nn.Linear(node_hidden_dim, node_hidden_dim)
            self.rec_ctx_to_lig_node_beta = nn.Linear(node_hidden_dim, node_hidden_dim)
            self.rec_ctx_to_lig_edge_gamma = nn.Linear(node_hidden_dim, edge_hidden_dim)
            self.rec_ctx_to_lig_edge_beta = nn.Linear(node_hidden_dim, edge_hidden_dim)

            self.rec_local_to_lig_node = nn.Linear(node_hidden_dim, node_hidden_dim)
            self.rec_local_to_lig_edge = nn.Linear(node_hidden_dim, edge_hidden_dim)

            self.pocket_latent_node_dim = self.latent_lig_node_up_proj.out_features
            self.pocket_rec_ctx_dim = self.rec_ctx_to_lig_node_gamma.in_features
            self.pocket_local_dim = self.rec_local_to_lig_node.in_features

            assert self.rec_ctx_to_lig_node_beta.in_features == self.pocket_rec_ctx_dim
            assert self.rec_ctx_to_lig_edge_gamma.in_features == self.pocket_rec_ctx_dim
            assert self.rec_ctx_to_lig_edge_beta.in_features == self.pocket_rec_ctx_dim
            assert self.rec_local_to_lig_edge.in_features == self.pocket_local_dim

            # global pocket attention pooling
            self.rec_global_pool_mlp = MLP(
                node_hidden_dim + self.rec_geom_dim,
                1,
                node_hidden_dim,
                act_fn=act_fn,
            )

            # ===== hotspot slots =====
            self.num_pocket_slots = 8
            self.pocket_slot_query = nn.Parameter(
                torch.randn(self.num_pocket_slots, node_hidden_dim) * 0.02
            )
            self.pocket_slot_key_proj = nn.Linear(node_hidden_dim, node_hidden_dim)
            self.pocket_slot_value_proj = nn.Linear(node_hidden_dim, node_hidden_dim)
            self.slot_ctx_norm = nn.LayerNorm(node_hidden_dim)
            self.slot_to_lig_node = nn.Linear(node_hidden_dim, node_hidden_dim)
            self.slot_to_lig_edge = nn.Linear(node_hidden_dim, self.pocket_local_dim)


            self.rec_pair_query_proj = nn.Linear(
                self.pocket_latent_node_dim + sigma_emb_dim + self.pocket_rec_ctx_dim,
                self.pocket_latent_node_dim,
            )

            # receptor memory -> key
            self.rec_pair_key_proj = nn.Linear(
                self.pocket_rec_ctx_dim,
                self.pocket_latent_node_dim,
            )

            # receptor memory -> value
            self.rec_pair_value_proj = nn.Linear(
                self.pocket_rec_ctx_dim,
                self.pocket_local_dim,
            )

            # geometry bias for cross-attention
            self.rec_pair_dist_expansion = GaussianSmearing(
                start=0.0,
                stop=float(lig_lig_distance_cutoff),
                num_gaussians=distance_emb_dim,
            )
            self.rec_pair_geom_bias = MLP(
                distance_emb_dim,
                1,
                node_hidden_dim,
                act_fn=act_fn,
            )
            self.rec_pair_geom_value_proj = nn.Linear(
                distance_emb_dim,
                self.pocket_local_dim,
            )
            # gate local retrieved context
            self.rec_local_gate = nn.Sequential(
                nn.Linear(
                    self.pocket_latent_node_dim + self.pocket_rec_ctx_dim,
                    self.pocket_local_dim,
                ),
                nn.Sigmoid(),
            )

            # edge-level conditioning
            self.rec_edge_dist_expansion = GaussianSmearing(
                start=0.0,
                stop=float(lig_lig_distance_cutoff),
                num_gaussians=distance_emb_dim,
            )
            self.lig_lig_distance_cutoff = lig_lig_distance_cutoff
            edge_ctx_in_dim = (
                    self.pocket_local_dim * 4
                    + edge_hidden_dim
                    + 1
                    + distance_emb_dim
            )
            self.rec_edge_ctx_mlp = MLP(
                edge_ctx_in_dim,
                self.pocket_local_dim,
                edge_hidden_dim,
                act_fn=act_fn,
            )
            self.rec_edge_gate = nn.Sequential(
                nn.Linear(
                    self.pocket_local_dim + self.pocket_rec_ctx_dim + edge_hidden_dim,
                    self.pocket_local_dim,
                ),
                nn.Sigmoid(),
            )

    def _maybe_perturb_rec_coord(self, rec_coord: torch.Tensor, rec_batch: torch.Tensor):
        if (not self.training) or (not self.use_pocket_condition):
            return rec_coord

        if self.rec_cond_coord_noise_std <= 0.0:
            return rec_coord

        eps = torch.randn_like(rec_coord) * self.rec_cond_coord_noise_std
        eps = remove_mean_batch(eps, rec_batch)
        rec_coord = rec_coord + eps
        rec_coord = remove_mean_batch(rec_coord, rec_batch)
        return rec_coord

    def _compute_rec_local_geom(self, rec_coord: torch.Tensor, rec_batch: torch.Tensor):
        """
        return [N_rec, 6]:
          0: radius to pocket center
          1: knn mean distance
          2: nearest-neighbor distance
          3: knn std
          4: knn max distance
          5: inverse local scale = 1 / (knn_mean + eps)
        """
        out = rec_coord.new_zeros(rec_coord.size(0), 6)

        if rec_coord.numel() == 0:
            return out

        num_graphs = int(rec_batch.max().item()) + 1 if rec_batch.numel() > 0 else 0

        for g in range(num_graphs):
            idx = torch.nonzero(rec_batch == g, as_tuple=False).view(-1)
            n = idx.numel()
            if n <= 1:
                continue

            coord_g = rec_coord.index_select(0, idx)  # [n, 3]
            dmat = torch.cdist(coord_g, coord_g)  # [n, n]
            dmat.fill_diagonal_(float("inf"))

            k = min(self.rec_local_geom_k, n - 1)
            knn_d, _ = torch.topk(dmat, k=k, largest=False, dim=1)

            mean_d = knn_d.mean(dim=1)
            min_d = knn_d[:, 0]
            std_d = knn_d.std(dim=1, unbiased=False)
            max_d = knn_d[:, -1]
            inv_scale = 1.0 / (mean_d + 1e-6)

            geom_g = torch.stack([
                coord_g.norm(dim=-1),
                mean_d,
                min_d,
                std_d,
                max_d,
                inv_scale,
            ], dim=-1)

            out.index_copy_(0, idx, geom_g)

        return out

    def _get_sigma_data_latent(self, key):
        return getattr(self, f"sigma_data_latent_{key}")

    def _iter_sigma_data_latent_items(self):
        for key in self.sigma_data_latent_keys:
            yield key, self._get_sigma_data_latent(key)

    def get_bridge_scales(self, sigma):
        c_skip, c_out, c_in = {}, {}, {}
        for key, sigma_data in self._iter_sigma_data_latent_items():
            c_in_tmp = 1 / (sigma_data ** 2 + sigma ** 2).sqrt()
            c_skip_tmp = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
            c_out_tmp = sigma * sigma_data / (sigma ** 2 + sigma_data ** 2).sqrt()

            c_skip[key], c_in[key], c_out[key] = c_skip_tmp, c_in_tmp, c_out_tmp
        return c_skip, c_out, c_in

    def _maybe_perturb_rec_condition(self, rec_in: torch.Tensor):
        if (not self.training) or (not self.use_pocket_condition):
            return rec_in

        if self.rec_node_feature_dropout > 0.0:
            keep = (
                    torch.rand(rec_in.size(0), 1, device=rec_in.device)
                    > self.rec_node_feature_dropout
            ).to(rec_in.dtype)
            rec_in = rec_in * keep / (1.0 - self.rec_node_feature_dropout + 1e-8)

        if self.rec_node_feature_noise_std > 0.0:
            rec_in = rec_in + torch.randn_like(rec_in) * self.rec_node_feature_noise_std

        return rec_in

    def _encode_receptor_memory(self, lig, rec):
        if (not self.use_pocket_condition) or (rec is None):
            return None, None, None, None

        rec_batch = rec['mask']['rec_node']
        num_graphs = int(lig['node_size'].shape[0])

        rec_coord_ctx = self._maybe_perturb_rec_coord(
            rec['rec_coord']['T'],
            rec_batch
        )

        rec_in = self._maybe_perturb_rec_condition(rec['rec_node']['T'])

        rec_local_geom = self._compute_rec_local_geom(
            rec_coord_ctx,
            rec_batch
        )

        rec_h = self.rec_node_in_proj(rec_in) + self.rec_geom_proj(rec_local_geom)
        rec_h = self.rec_ctx_norm(rec_h)
        rec_h = self.rec_ctx_mlp(rec_h)

        rec_pool_in = torch.cat([rec_h, rec_local_geom], dim=-1)
        rec_pool_logits = self.rec_global_pool_mlp(rec_pool_in).squeeze(-1)
        rec_pool_alpha = scatter_softmax(rec_pool_logits, rec_batch, dim=0)

        rec_ctx = scatter_sum(
            rec_pool_alpha.unsqueeze(-1) * rec_h,
            rec_batch,
            dim=0,
            dim_size=num_graphs,
        )

        # hotspot slots
        rec_k = self.pocket_slot_key_proj(rec_h)  # [Nrec, D]
        rec_v = self.pocket_slot_value_proj(rec_h)  # [Nrec, D]

        slot_queries = self.pocket_slot_query.unsqueeze(0).expand(num_graphs, -1, -1)  # [B,K,D]
        rec_slots = rec_h.new_zeros(num_graphs, self.num_pocket_slots, rec_h.size(-1))

        for g in range(num_graphs):
            mask_g = (rec_batch == g)
            if not mask_g.any():
                continue

            k_g = rec_k[mask_g]  # [Ng, D]
            v_g = rec_v[mask_g]  # [Ng, D]
            q_g = slot_queries[g]  # [K, D]

            attn_logits = torch.matmul(q_g, k_g.transpose(0, 1)) / math.sqrt(k_g.size(-1))  # [K, Ng]
            attn = torch.softmax(attn_logits, dim=-1)
            slots_g = torch.matmul(attn, v_g)  # [K, D]
            rec_slots[g] = self.slot_ctx_norm(slots_g)

        # -------- graph-level conditional dropout --------
        rec_graph_keep = self._sample_rec_graph_keep_mask(num_graphs, rec_h.device)

        if rec_graph_keep is not None:
            keep_node = rec_graph_keep.index_select(0, rec_batch).to(rec_h.dtype).unsqueeze(-1)  # [Nrec,1]
            keep_graph = rec_graph_keep.to(rec_ctx.dtype).unsqueeze(-1)  # [B,1]

            rec_h = rec_h * keep_node
            rec_ctx = rec_ctx * keep_graph
            rec_slots = rec_slots * keep_graph.unsqueeze(1)  # [B,1,1]

        return rec_h, rec_ctx, rec_slots, rec_graph_keep, rec_coord_ctx

    def _retrieve_pocket_context(
            self,
            lig,
            rec,
            rec_h,
            rec_ctx,
            rec_slots=None,
            rec_graph_keep=None,

            latent_lig_node_attr=None,
            latent_lig_coord=None,
            latent_t_emb_node=None,
            latent_lig_edge_attr=None,

            rec_coord_ctx=None,
    ):
        if rec_h is None or rec_ctx is None:
            return None, None, None

        if latent_lig_node_attr is None or latent_lig_coord is None:
            return rec_ctx, None, None

        lig_batch = lig['mask']['lig_node']
        rec_batch = rec['mask']['rec_node']

        # dense same-graph all-pairs
        lig_idx, rec_idx = self._build_same_graph_all_pairs(lig_batch, rec_batch)

        if lig_idx.numel() == 0:
            local_node_ctx = self.rec_pair_value_proj(rec_h).new_zeros(
                latent_lig_node_attr.size(0),
                self.rec_pair_value_proj.out_features,
            )
        else:
            rec_ctx_node = rec_ctx.index_select(0, lig_batch)

            lig_query_in = torch.cat([
                latent_lig_node_attr,
                # latent_lig_coord,
                latent_t_emb_node,
                rec_ctx_node,
            ], dim=-1)

            lig_q = self.rec_pair_query_proj(lig_query_in)
            rec_k = self.rec_pair_key_proj(rec_h)
            rec_v = self.rec_pair_value_proj(rec_h)

            q_pair = lig_q.index_select(0, lig_idx)
            k_pair = rec_k.index_select(0, rec_idx)
            v_pair = rec_v.index_select(0, rec_idx)

            pair_logits = (q_pair * k_pair).sum(dim=-1) / math.sqrt(lig_q.size(-1))

            if rec_coord_ctx is not None:
                lig_pair_coord = latent_lig_coord.index_select(0, lig_idx)
                rec_pair_coord = rec_coord_ctx.index_select(0, rec_idx)

                pair_dist = (lig_pair_coord - rec_pair_coord).norm(dim=-1).clamp_min(1e-6)
                pair_dist_rbf = self.rec_pair_dist_expansion(pair_dist)
                if pair_dist.max() > self.lig_lig_distance_cutoff:
                    print(
                        f"WARNING: pair_dist {pair_dist.max()} IS LARGER THAN lig_lig_distance_cutoff {self.lig_lig_distance_cutoff}!!!")

                pair_logits = pair_logits + self.rec_pair_geom_bias(pair_dist_rbf).squeeze(-1)
                v_pair = v_pair + self.rec_pair_geom_value_proj(pair_dist_rbf)


            pair_alpha = scatter_softmax(pair_logits, lig_idx, dim=0)
            local_node_ctx = scatter_sum(
                pair_alpha.unsqueeze(-1) * v_pair,
                lig_idx,
                dim=0,
                dim_size=latent_lig_node_attr.size(0),
            )

            local_gate_in = torch.cat([latent_lig_node_attr, rec_ctx_node], dim=-1)
            local_gate = self.rec_local_gate(local_gate_in)
            local_node_ctx = local_gate * local_node_ctx

        # hotspot slots retrieval
        slot_ctx = None
        if rec_slots is not None:
            slots_per_lig = rec_slots.index_select(0, lig_batch)  # [N_lig, K, D]

            slot_logits = torch.bmm(
                latent_lig_node_attr.unsqueeze(1),  # [N,1,D]
                slots_per_lig.transpose(1, 2),  # [N,D,K]
            ).squeeze(1) / math.sqrt(latent_lig_node_attr.size(-1))  # [N,K]

            slot_alpha = torch.softmax(slot_logits, dim=-1)
            slot_ctx = torch.bmm(
                slot_alpha.unsqueeze(1),  # [N,1,K]
                slots_per_lig,  # [N,K,D]
            ).squeeze(1)  # [N,D]

            local_node_ctx = local_node_ctx + self.slot_to_lig_node(slot_ctx)

        edge_src, edge_dst = lig['edge_index']
        if latent_lig_edge_attr is None:
            local_edge_ctx = 0.5 * (
                    local_node_ctx.index_select(0, edge_src) +
                    local_node_ctx.index_select(0, edge_dst)
            )
        else:
            src_ctx = local_node_ctx.index_select(0, edge_src)
            dst_ctx = local_node_ctx.index_select(0, edge_dst)
            mid_ctx = 0.5 * (src_ctx + dst_ctx)
            diff_ctx = (src_ctx - dst_ctx).abs()

            edge_vec = (
                    latent_lig_coord.index_select(0, edge_src) -
                    latent_lig_coord.index_select(0, edge_dst)
            )
            edge_len = edge_vec.norm(dim=-1).clamp_min(1e-6)
            edge_len_rbf = self.rec_edge_dist_expansion(edge_len)
            if edge_len.max() > self.lig_lig_distance_cutoff:
                print(
                    f"WARNING: edge_len {edge_len.max()} IS LARGER THAN lig_lig_distance_cutoff {self.lig_lig_distance_cutoff}!!!")

            edge_ctx_in = torch.cat([
                src_ctx,
                dst_ctx,
                mid_ctx,
                diff_ctx,
                latent_lig_edge_attr,
                edge_len.unsqueeze(-1),
                edge_len_rbf,
            ], dim=-1)

            local_edge_ctx = self.rec_edge_ctx_mlp(edge_ctx_in)

            rec_ctx_edge = rec_ctx.index_select(0, lig['mask']['lig_edge'])
            edge_gate = self.rec_edge_gate(torch.cat([
                local_edge_ctx,
                rec_ctx_edge,
                latent_lig_edge_attr,
            ], dim=-1))
            local_edge_ctx = edge_gate * local_edge_ctx

        if slot_ctx is not None and latent_lig_edge_attr is not None:
            slot_ctx_src = slot_ctx.index_select(0, edge_src)
            slot_ctx_dst = slot_ctx.index_select(0, edge_dst)
            slot_ctx_edge = 0.5 * (slot_ctx_src + slot_ctx_dst)
            local_edge_ctx = local_edge_ctx + self.slot_to_lig_edge(slot_ctx_edge)

        if rec_graph_keep is not None:
            if rec_ctx is not None:
                rec_ctx = rec_ctx * rec_graph_keep.to(rec_ctx.dtype).unsqueeze(-1)

            if local_node_ctx is not None:
                lig_keep_node = rec_graph_keep.index_select(0, lig['mask']['lig_node']) \
                    .to(local_node_ctx.dtype).unsqueeze(-1)
                local_node_ctx = local_node_ctx * lig_keep_node

            if local_edge_ctx is not None:
                lig_keep_edge = rec_graph_keep.index_select(0, lig['mask']['lig_edge']) \
                    .to(local_edge_ctx.dtype).unsqueeze(-1)
                local_edge_ctx = local_edge_ctx * lig_keep_edge

        return rec_ctx, local_node_ctx, local_edge_ctx

    def _apply_pocket_condition_to_hidden(
            self,
            lig,
            rec_ctx,
            rec_local_node_ctx,
            rec_local_edge_ctx,
            latent_lig_node_attr,
            latent_lig_edge_attr,
    ):
        if rec_ctx is not None:
            rec_ctx_node = rec_ctx.index_select(0, lig['mask']['lig_node'])
            rec_ctx_edge = rec_ctx.index_select(0, lig['mask']['lig_edge'])

            node_gamma = 0.1 * torch.tanh(self.rec_ctx_to_lig_node_gamma(rec_ctx_node))
            node_beta = self.rec_ctx_to_lig_node_beta(rec_ctx_node)

            edge_gamma = 0.1 * torch.tanh(self.rec_ctx_to_lig_edge_gamma(rec_ctx_edge))
            edge_beta = self.rec_ctx_to_lig_edge_beta(rec_ctx_edge)

            latent_lig_node_attr = latent_lig_node_attr * (1.0 + node_gamma) + node_beta
            latent_lig_edge_attr = latent_lig_edge_attr * (1.0 + edge_gamma) + edge_beta

        if rec_local_node_ctx is not None:
            latent_lig_node_attr = latent_lig_node_attr + self.rec_local_to_lig_node(rec_local_node_ctx)

        if rec_local_edge_ctx is not None:
            latent_lig_edge_attr = latent_lig_edge_attr + self.rec_local_to_lig_edge(rec_local_edge_ctx)

        return latent_lig_node_attr, latent_lig_edge_attr

    def _sample_rec_graph_keep_mask(self, num_graphs: int, device):
        if (not self.training) or (not self.use_pocket_condition):
            return None
        if self.rec_graph_cond_dropout <= 0.0:
            return None

        keep = (torch.rand(num_graphs, device=device) > self.rec_graph_cond_dropout)

        if keep.numel() > 0 and (not keep.any()):
            keep[torch.randint(num_graphs, (1,), device=device)] = True

        return keep  # [B] bool

    @staticmethod
    def _build_same_graph_all_pairs(src_batch: torch.Tensor, dst_batch: torch.Tensor):
        num_graphs = int(torch.maximum(src_batch.max(), dst_batch.max()).item()) + 1

        src_ids, dst_ids = [], []
        for g in range(num_graphs):
            s = torch.nonzero(src_batch == g, as_tuple=False).view(-1)
            d = torch.nonzero(dst_batch == g, as_tuple=False).view(-1)
            if s.numel() == 0 or d.numel() == 0:
                continue
            src_ids.append(s.repeat_interleave(d.numel()))
            dst_ids.append(d.repeat(s.numel()))

        if len(src_ids) == 0:
            empty = src_batch.new_empty((0,), dtype=torch.long)
            return empty, empty

        return torch.cat(src_ids, dim=0), torch.cat(dst_ids, dim=0)

    def forward(self,
                lig,
                rec,
                latent_sigmas,
                lig_t=None,
                sample_t=True
                ):
        if sample_t:
            lig_t = {}
            # z_t = z + σ * ε
            for key in ('lig_node', 'lig_halfedge', 'lig_coord'):
                sigma = latent_sigmas.index_select(0, lig['mask'][key]).unsqueeze(-1)
                eps = torch.randn_like(lig[key]['z']) if key != 'lig_coord' \
                    else torch.randn_like(lig['lig_coord']['z_centered'])
                if key == 'lig_coord':
                    eps = remove_mean_batch(eps, lig['mask'][key])
                if key != 'lig_coord':
                    lig_t[key] = {
                        "z_t": lig[key]['z'] + sigma * eps,
                    }
                else:
                    lig_t['lig_coord'] = {
                        "z_centered_t": lig['lig_coord']['z_centered'] + sigma * eps,
                    }
        else:
            assert lig_t is not None

        c_skip, c_out, c_in = [
            {
                key:
                    self.append_dims(
                        val,
                        lig['mask'][key],
                        lig_t[key]['z_t'].ndim if key != 'lig_coord' \
                            else lig_t['lig_coord']['z_centered_t'].ndim
                    )
                for key, val in x.items()}
            for x in self.get_bridge_scales(latent_sigmas)
        ]

        latent_lig_coord_z_centered_t_rescaled = c_in['lig_coord'] * lig_t['lig_coord']['z_centered_t']
        latent_lig_node_z_t_rescaled = c_in['lig_node'] * lig_t['lig_node']['z_t']
        latent_lig_halfedge_z_t_rescaled = c_in['lig_halfedge'] * lig_t['lig_halfedge']['z_t']
        latent_lig_edge_z_t_rescaled = torch.cat([
            latent_lig_halfedge_z_t_rescaled, latent_lig_halfedge_z_t_rescaled
        ], dim=0)

        latent_c_noise = torch.log(latent_sigmas + 1e-8) * 0.25 * 1000.0

        # Time embedding (shared)
        latent_t_emb = self.latent_time_embedding(latent_c_noise)

        latent_lig_node_label_embedding = self.latent_lig_node_time_embed(
            latent_t_emb.index_select(0, lig['mask']['lig_node']))
        latent_lig_edge_label_embedding = self.latent_lig_edge_time_embed(
            latent_t_emb.index_select(0, lig['mask']['lig_edge']))

        # Embedding
        latent_lig_node_attr = self.latent_lig_node_up_proj(
            latent_lig_node_z_t_rescaled) + latent_lig_node_label_embedding
        latent_lig_edge_attr = self.latent_lig_edge_up_proj(
            latent_lig_edge_z_t_rescaled) + latent_lig_edge_label_embedding

        num_graphs = int(lig['mask']['lig_coord'].max().item()) + 1
        zero_translation = latent_lig_coord_z_centered_t_rescaled.new_zeros(num_graphs, 3)

        latent_node_time = latent_t_emb.index_select(0, lig['mask']['lig_node'])
        latent_edge_time = latent_t_emb.index_select(0, lig['mask']['lig_edge'])

        # current states that will be updated block-by-block
        latent_lig_node_attr_cur = latent_lig_node_attr
        latent_lig_edge_attr_cur = latent_lig_edge_attr
        latent_lig_coord_cur = latent_lig_coord_z_centered_t_rescaled

        # encode receptor memory once per forward
        rec_h, rec_ctx_base, rec_slots, rec_graph_keep, rec_coord_ctx = self._encode_receptor_memory(lig, rec)

        for block in self.latent_blocks:
            rec_ctx, rec_local_node_ctx, rec_local_edge_ctx = self._retrieve_pocket_context(
                lig=lig,
                rec=rec,
                rec_h=rec_h,
                rec_ctx=rec_ctx_base,

                rec_slots=rec_slots,
                rec_graph_keep=rec_graph_keep,

                latent_lig_node_attr=latent_lig_node_attr_cur,
                latent_lig_coord=latent_lig_coord_cur,
                latent_t_emb_node=latent_node_time,
                latent_lig_edge_attr=latent_lig_edge_attr_cur,

                rec_coord_ctx=rec_coord_ctx,
            )

            latent_lig_node_attr_cur, latent_lig_edge_attr_cur = self._apply_pocket_condition_to_hidden(
                lig=lig,
                rec_ctx=rec_ctx,
                rec_local_node_ctx=rec_local_node_ctx,
                rec_local_edge_ctx=rec_local_edge_ctx,
                latent_lig_node_attr=latent_lig_node_attr_cur,
                latent_lig_edge_attr=latent_lig_edge_attr_cur,
            )

            (
                latent_lig_node_attr_cur,
                latent_lig_edge_attr_cur,
                latent_lig_coord_cur,
                _
            ) = block(
                ligand=lig,
                lig_coord_t_centered=latent_lig_coord_cur,
                lig_translation_t=zero_translation,

                lig_node_attr=latent_lig_node_attr_cur,
                lig_edge_attr=latent_lig_edge_attr_cur,
                lig_coord_T=None,
                lig_node_time_embedding=latent_node_time,
                lig_edge_time_embedding=latent_edge_time,
            )

        latent_lig_node_attr_pred = latent_lig_node_attr_cur
        latent_lig_edge_attr_pred = latent_lig_edge_attr_cur
        latent_lig_coord_t_rescaled_pred = latent_lig_coord_cur

        latent_lig_halfedges = latent_lig_edge_attr_pred.shape[0] // 2
        latent_edge_h_agg = 0.5 * (
                latent_lig_edge_attr_pred[:latent_lig_halfedges]
                + latent_lig_edge_attr_pred[latent_lig_halfedges:]
        )

        latent_pred_lig_node_attr = self.latent_lig_node_down_proj(latent_lig_node_attr_pred)
        latent_pred_lig_halfedge_attr = self.latent_lig_edge_down_proj(latent_edge_h_agg)

        denoised = {
            'lig_node': c_out['lig_node'] * latent_pred_lig_node_attr +
                        c_skip['lig_node'] * lig_t['lig_node']['z_t'],
            'lig_halfedge': c_out['lig_halfedge'] * latent_pred_lig_halfedge_attr +
                            c_skip['lig_halfedge'] * lig_t['lig_halfedge']['z_t'],
            'lig_coord': c_out['lig_coord'] * latent_lig_coord_t_rescaled_pred +
                         c_skip['lig_coord'] * lig_t['lig_coord']['z_centered_t'],
        }

        weights = self.get_weightings(latent_sigmas)

        return denoised, weights

    def get_weightings(self, sigmas):
        weightings = {
            key: (sigmas ** 2 + sigma_data ** 2) / ((sigmas * sigma_data) ** 2 + 1e-8)
            for key, sigma_data in self._iter_sigma_data_latent_items()
        }
        return weightings

    @staticmethod
    def append_dims(x, mask, target_dims):
        """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
        x = x.index_select(0, mask)
        dims_to_append = target_dims - x.ndim
        if dims_to_append < 0:
            raise ValueError(
                f"input has {x.ndim} dims but target_dims is {target_dims}, which is less"
            )
        return x[(...,) + (None,) * dims_to_append]

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

    def _clamp_latent_state_(self, lig_t, lig, clamp_value: float = 3.0):
        if clamp_value is None or clamp_value <= 0:
            return lig_t

        lig_t["lig_node"]["z_t"] = lig_t["lig_node"]["z_t"].clamp(-clamp_value, clamp_value)
        lig_t["lig_halfedge"]["z_t"] = lig_t["lig_halfedge"]["z_t"].clamp(-clamp_value, clamp_value)

        z = lig_t["lig_coord"]["z_centered_t"]
        norm = z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        z = z * torch.clamp(
            torch.as_tensor(clamp_value, device=z.device, dtype=z.dtype) / norm,
            max=1.0,
        )
        z = remove_mean_batch(z, lig["mask"]["lig_coord"])
        lig_t["lig_coord"]["z_centered_t"] = z
        return lig_t

    @torch.no_grad()
    def sample_step(
            self,
            num_steps,
            i,
            t_cur,
            t_next,
            lig,
            rec,
            lig_t,
            clamp_latent=False,
            clamp_value=3.0,
    ):

        lig_t_hat = copy.deepcopy(lig_t)

        gamma = 0

        t_hat = self.round_sigma(t_cur + gamma * t_cur)

        if gamma > 0:
            for key in ('lig_node', 'lig_halfedge', 'lig_coord'):
                _x = lig_t_hat[key]['z_t'].to(torch.float64) if key != 'lig_coord' \
                    else lig_t_hat['lig_coord']['z_centered_t']
                _upd = _x + (t_hat.to(torch.float64) ** 2 - t_cur.to(
                    torch.float64) ** 2).sqrt() * 1 * torch.randn_like(_x)

                if key == "lig_coord":
                    _upd = remove_mean_batch(_upd, lig['mask']['lig_coord'])
                    lig_t_hat["lig_coord"]['z_centered_t'] = _upd.to(lig_t_hat["lig_coord"]['z_centered_t'].dtype)
                else:
                    lig_t_hat[key]['z_t'] = _upd.to(lig_t_hat[key]['z_t'].dtype)

            if clamp_latent:
                self._clamp_latent_state_(lig_t_hat, lig, clamp_value)

        # Euler step.
        denoised, _ = self.forward(
            lig,
            rec,
            t_hat.expand(lig["node_size"].numel()),
            lig_t=lig_t_hat,
            sample_t=False
        )
        d_cur = {}
        for key in ['lig_node', 'lig_halfedge', 'lig_coord']:
            _lig_t_hat = lig_t_hat[key]['z_t'].to(torch.float64) if key != 'lig_coord' \
                else lig_t_hat['lig_coord']['z_centered_t'].to(torch.float64)
            d_cur[key] = (_lig_t_hat - denoised[key].to(torch.float64)) / t_hat.to(
                torch.float64)
            _upd = _lig_t_hat + (t_next.to(torch.float64) - t_hat.to(torch.float64)) * \
                   d_cur[key]
            if key == "lig_coord":
                _upd = remove_mean_batch(_upd, lig['mask']['lig_coord'])
                lig_t["lig_coord"]['z_centered_t'] = _upd.to(lig_t["lig_coord"]['z_centered_t'].dtype)
            else:
                lig_t[key]['z_t'] = _upd.to(lig_t[key]['z_t'].dtype)
        if clamp_latent:
            self._clamp_latent_state_(lig_t, lig, clamp_value)

        # Apply 2nd order correction.
        if i < num_steps - 1:
            denoised, _ = self.forward(
                lig,
                rec,
                t_next.expand(lig["node_size"].numel()),
                lig_t=lig_t,
                sample_t=False
            )
            for key in ['lig_node', 'lig_halfedge', 'lig_coord']:
                _lig_t = lig_t[key]['z_t'].to(torch.float64) if key != 'lig_coord' \
                    else lig_t['lig_coord']['z_centered_t'].to(torch.float64)
                _d_prime = (_lig_t - denoised[key].to(torch.float64)) / t_next.to(
                    torch.float64)
                _lig_t_hat = lig_t_hat[key]['z_t'].to(torch.float64) if key != 'lig_coord' \
                    else lig_t_hat['lig_coord']['z_centered_t'].to(torch.float64)
                _upd = _lig_t_hat + (
                        t_next.to(torch.float64) - t_hat.to(torch.float64)
                ) * (0.5 * d_cur[key] + 0.5 * _d_prime)
                if key == "lig_coord":
                    _upd = remove_mean_batch(_upd, lig['mask']['lig_coord'])
                    lig_t["lig_coord"]['z_centered_t'] = _upd.to(lig_t["lig_coord"]['z_centered_t'].dtype)
                else:
                    lig_t[key]['z_t'] = _upd.to(lig_t[key]['z_t'].dtype)
            if clamp_latent:
                self._clamp_latent_state_(lig_t, lig, clamp_value)
        return lig_t

    @torch.no_grad()
    def sample(
            self,
            lig,
            rec,
            lig_t,
            num_steps,
            rho,
            sigma_min,
            sigma_max,
            device='cpu',
            clamp_latent=True,
            clamp_value=3.0,
            init_is_sigma_state=False,
    ):
        step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
        t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (
                sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
        t_steps = torch.cat([self.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

        if not init_is_sigma_state:
            for key in ('lig_node', 'lig_halfedge',):
                lig_t[key] = {
                    "z_t": lig_t[key]['z_t'] * t_steps[0],
                }
            lig_t['lig_coord'] = {
                "z_centered_t": lig_t['lig_coord']['z_centered_t'] * t_steps[0],
            }
        else:
            lig_t['lig_coord']['z_centered_t'] = remove_mean_batch(
                lig_t['lig_coord']['z_centered_t'],
                lig['mask']['lig_coord'],
            )

        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            lig_t = self.sample_step(
                num_steps,
                i,
                t_cur,
                t_next,
                lig,
                rec,
                lig_t,
                clamp_latent=clamp_latent,
                clamp_value=clamp_value,
            )

        return lig_t
