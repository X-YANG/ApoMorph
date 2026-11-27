import torch
from torch_scatter import scatter_mean

from diffusion.equivariant_graph import EquivariantGraph
from diffusion.nn import FinalLayer
from diffusion.nn import GaussianSmearing, RecAtomEncoder
import copy
from utils.constants import FLOAT_TYPE
from utils.general_utils import get_timestep_embedding, assert_mean_zero_with_mask
from utils.batch_graph_ops import (
    empty_edge_index,
    merge_unique_edges,
    knn_graph_per_graph,
    knn_bipartite_per_graph,
    radius_bipartite_per_graph,
)


class ComplexEquivariantDynamics(torch.nn.Module):
    def __init__(self,
                 time_embedding_type,
                 sigma_emb_dim,
                 num_lig_node_types,
                 num_lig_edge_types,

                 node_emb_dim,
                 edge_emb_dim,
                 lig_node_latent_dim,
                 lig_edge_latent_dim,

                 node_hidden_dim,
                 edge_hidden_dim,

                 diffusion_num_blocks,

                 lig_lig_distance_cutoff,
                 pro_pro_distance_cutoff,
                 lig_pro_distance_cutoff,

                 cross_max_distance,

                 distance_emb_dim,
                 atom_max_neighbors,
                 cross_knn_k,

                 use_gate,

                 act_fn,

                 torsion_in_uv_domain,
                 reflection_equiv,

                 ligand_node_proportions=None,
                 ligand_edge_proportions=None,

                 dynamic_cross_each_block=False,

                 pocket_motion_mode='full',

                 ):
        super().__init__()

        self.torsion_in_uv_domain = torsion_in_uv_domain

        self.num_lig_edge_types = num_lig_edge_types
        self.sigma_emb_dim = sigma_emb_dim
        self.num_lig_node_types = num_lig_node_types
        self.atom_max_neighbors = atom_max_neighbors
        self.cross_knn_k = cross_knn_k

        self.cross_max_distance = cross_max_distance
        self.dynamic_cross_each_block = dynamic_cross_each_block

        # Distance embeddings
        self.lig_pro_atom_distance_expansion = GaussianSmearing(
            start=0.0,
            stop=lig_pro_distance_cutoff,
            num_gaussians=distance_emb_dim
        )
        self.lig_pro_distance_cutoff = lig_pro_distance_cutoff
        self.pro_pro_distance_cutoff = pro_pro_distance_cutoff
        self.pro_pro_atom_distance_expansion = GaussianSmearing(
            start=0.0,
            stop=pro_pro_distance_cutoff,
            num_gaussians=distance_emb_dim
        )

        # Time embedding
        self.time_embedding = get_timestep_embedding(
            embedding_type=time_embedding_type,
            dim=sigma_emb_dim
        )

        # ligand projections
        self.lig_node_time_embed = torch.nn.Linear(sigma_emb_dim, node_hidden_dim)
        self.lig_edge_time_embed = torch.nn.Linear(sigma_emb_dim, edge_hidden_dim)
        self.lig_node_label_emb = torch.nn.Linear(lig_node_latent_dim, node_hidden_dim)
        self.lig_edge_label_emb = torch.nn.Linear(lig_edge_latent_dim, edge_hidden_dim)
        self.lig_node_up_proj = torch.nn.Linear(node_emb_dim * 2, node_hidden_dim)
        self.lig_edge_up_proj = torch.nn.Linear(edge_emb_dim * 2, edge_hidden_dim)

        self.rec_node_time_embed = torch.nn.Linear(sigma_emb_dim, node_hidden_dim)
        self.rec_edge_time_embed = torch.nn.Linear(sigma_emb_dim, edge_hidden_dim)
        self.rec_node_up_proj = torch.nn.Linear(node_emb_dim, node_hidden_dim)
        self.rec_edge_up_proj = torch.nn.Linear(distance_emb_dim, edge_hidden_dim)

        # Cross edges
        self.lr_edge_time_embed = torch.nn.Linear(sigma_emb_dim, edge_hidden_dim)
        self.lr_edge_up_proj = torch.nn.Linear(distance_emb_dim, edge_hidden_dim)

        # Down projections with prior bias init
        self.pre_ln_node = torch.nn.LayerNorm(node_hidden_dim)
        self.pre_ln_edge = torch.nn.LayerNorm(edge_hidden_dim)

        self.lig_node_down_proj = FinalLayer(
            node_hidden_dim, self.num_lig_node_types,
            bias_init=torch.tensor(
                ligand_node_proportions, dtype=FLOAT_TYPE).log() if ligand_node_proportions is not None else None, )

        self.lig_edge_down_proj = FinalLayer(
            edge_hidden_dim, self.num_lig_edge_types,
            bias_init=torch.tensor(
                ligand_edge_proportions, dtype=FLOAT_TYPE).log() if ligand_edge_proportions is not None else None, )

        valid_modes = {"full", "sidechain_only", "fixed"}
        if pocket_motion_mode not in valid_modes:
            raise ValueError(f"Unknown pocket_motion_mode={pocket_motion_mode}")
        self.pocket_motion_mode = pocket_motion_mode
        self.enable_rec_sidechain = pocket_motion_mode in {"full", "sidechain_only"}
        self.enable_rec_backbone = pocket_motion_mode == "full"


        # EGNN backbone
        self.egnn = EquivariantGraph(
            node_hidden_dim,
            edge_hidden_dim,
            sigma_emb_dim,
            diffusion_num_blocks,
            use_gate=use_gate,
            distance_emb_dim=distance_emb_dim,

            lig_lig_distance_cutoff=lig_lig_distance_cutoff,
            lig_pro_distance_cutoff=lig_pro_distance_cutoff,
            pro_pro_distance_cutoff=pro_pro_distance_cutoff,

            act_fn=act_fn,
            reflection_equiv=reflection_equiv,

            use_protein=True,
            torsion_in_uv_domain=self.torsion_in_uv_domain,

            dynamic_cross_each_block=self.dynamic_cross_each_block,

            enable_rec_sidechain=self.enable_rec_sidechain,
            enable_rec_backbone=self.enable_rec_backbone,
        )

    def forward(self,
                ligand,
                receptor,
                lig_node_t,
                lig_edge_t,

                lig_coord_t_centered,
                lig_translation_t,

                rec_node_attr,
                rec_coord_t,

                rec_backbone_rotation_t,
                rec_backbone_translation_t,

                rec_chi_delta_t,
                rec_backbone_rotation_delta_t,
                rec_backbone_translation_delta_t,
                timestep,
                ):
        assert_mean_zero_with_mask(lig_coord_t_centered, ligand['mask']['lig_coord'])

        # Time embedding (shared)
        t_emb = self.time_embedding(timestep)

        lig_node_t, lig_edge_t = self.build_lig_graph(
            ligand,
            lig_node_attr=lig_node_t,
            lig_edge_attr=lig_edge_t,
            t_emb=t_emb,
        )

        assert_mean_zero_with_mask(receptor['rec_coord']['T'], receptor['mask']['rec_node'])

        lig_coord_T = ligand['lig_coord']['T_centered'] + (
            ligand['lig_translation']['T']
        ).index_select(0, ligand['mask']['lig_coord'])

        # Protein feature
        rec_node_attr, rec_edge_attr = self.build_rec_graph(
            receptor,
            rec_node_attr,
            t_emb,
            rec_coord_cur=rec_coord_t,
        )

        # Cross graph
        if self.dynamic_cross_each_block:
            lr_edge_attr, lr_edge_index, lr_edge_mask = None, None, None
        else:
            rec_anchor_t = scatter_mean(rec_coord_t, receptor['mask']['rec_node'], dim=0)
            lig_coord_cur = lig_coord_t_centered + (
                    lig_translation_t + rec_anchor_t
            ).index_select(0, ligand['mask']['lig_coord'])

            lr_edge_attr, lr_edge_index, lr_edge_mask = self.build_cross_graph(
                ligand,
                receptor,
                lig_coord_T,
                t_emb,
                lig_coord_cur=lig_coord_cur,
                rec_coord_cur=rec_coord_t,
            )

        (
            lig_node_attr_pred, lig_edge_attr_pred, lig_coord_t_pred, lig_translation_t_pred,
            rec_chi_delta_t_pred, rec_backbone_rotation_delta_t_pred, rec_backbone_translation_delta_t_pred
        ) = self.egnn(
            ligand=ligand,
            lig_coord_t_centered=lig_coord_t_centered,
            lig_translation_t=lig_translation_t,

            lig_node_attr=lig_node_t,
            lig_edge_attr=lig_edge_t,

            lig_coord_T=lig_coord_T,

            lig_node_time_embedding=t_emb.index_select(0, ligand['mask']['lig_node']),
            lig_edge_time_embedding=t_emb.index_select(0, ligand['mask']['lig_edge']),

            # protein information
            protein=receptor,

            rec_node_attr=rec_node_attr,
            rec_edge_attr=rec_edge_attr,
            rec_coord_t=rec_coord_t,

            rec_backbone_rotation_t=rec_backbone_rotation_t,
            rec_backbone_translation_t=rec_backbone_translation_t,

            rec_chi_delta_t=rec_chi_delta_t,
            rec_backbone_rotation_delta_t=rec_backbone_rotation_delta_t,
            rec_backbone_translation_delta_t=rec_backbone_translation_delta_t,

            rec_node_time_embedding=t_emb.index_select(0, receptor['mask']['rec_node']),
            rec_edge_time_embedding=t_emb.index_select(0, receptor['mask']['rec_edge']),
            lr_edge_attr=lr_edge_attr,
            lr_edge_index=lr_edge_index,

            lr_edge_time_embedding=(
                None if lr_edge_mask is None else t_emb.index_select(0, lr_edge_mask)
            ),
            build_cross_graph_fn=self.build_cross_graph,
            t_emb=t_emb,
        )

        lig_node_attr_pred = self.pre_ln_node(lig_node_attr_pred)
        lig_node_attr_pred = self.lig_node_down_proj(lig_node_attr_pred)

        lig_edge_attr_pred = self.pre_ln_edge(lig_edge_attr_pred)
        lig_halfedges = lig_edge_attr_pred.shape[0] // 2
        lig_edge_attr_pred = 0.5 * (
                lig_edge_attr_pred[:lig_halfedges] + lig_edge_attr_pred[lig_halfedges:]
        )
        lig_halfedge_attr_pred = self.lig_edge_down_proj(lig_edge_attr_pred)

        return {
            'lig_node': lig_node_attr_pred,
            'lig_halfedge': lig_halfedge_attr_pred,

            'lig_coord_centered': lig_coord_t_pred,
            'lig_translation': lig_translation_t_pred,

            'rec_chi_delta': rec_chi_delta_t_pred,
            'rec_backbone_rotation_delta': rec_backbone_rotation_delta_t_pred,
            'rec_backbone_translation_delta': rec_backbone_translation_delta_t_pred,
        }

    def build_lig_graph(self, data, lig_node_attr, lig_edge_attr, t_emb):
        lig_node_attr = torch.cat([lig_node_attr, data['lig_node']['T']], dim=1)
        lig_edge_attr = torch.cat([lig_edge_attr, data['lig_edge']['T']], dim=1)

        lig_node_label_embedding = self.lig_node_time_embed(
            t_emb.index_select(0, data['mask']['lig_node']))
        lig_edge_label_embedding = self.lig_edge_time_embed(
            t_emb.index_select(0, data['mask']['lig_edge']))

        lig_node_label_embedding = lig_node_label_embedding + self.lig_node_label_emb(data['lig_node']['z'])
        lig_edge_label_embedding = lig_edge_label_embedding + self.lig_edge_label_emb(data['lig_edge']['z'])

        # Embedding
        lig_node_attr = self.lig_node_up_proj(lig_node_attr) + lig_node_label_embedding
        lig_edge_attr = self.lig_edge_up_proj(lig_edge_attr) + lig_edge_label_embedding

        return lig_node_attr, lig_edge_attr

    def build_rec_graph(self, data, rec_node_attr, t_emb, rec_coord_cur=None):
        k = self.atom_max_neighbors if self.atom_max_neighbors else 10

        def _make_undirected_unique(edge_index):

            ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)

            ii = torch.minimum(ei[0], ei[1])
            jj = torch.maximum(ei[0], ei[1])
            uniq_pairs = torch.unique(torch.stack([ii, jj], dim=0), dim=1)

            edge_index = torch.cat([uniq_pairs, uniq_pairs.flip(0)], dim=1)
            return edge_index

        # 1) static graph on T
        edge_index_static = knn_graph_per_graph(
            data['rec_coord']['T'],
            batch=data['mask']['rec_node'],
            k=k,
            loop=False,
        )
        edge_index_static = _make_undirected_unique(edge_index_static)

        # 2) dynamic graph on current geometry
        if rec_coord_cur is not None:
            edge_index_dynamic = knn_graph_per_graph(
                rec_coord_cur,
                batch=data['mask']['rec_node'],
                k=k,
                loop=False,
            )
            edge_index_dynamic = _make_undirected_unique(edge_index_dynamic)

            edge_index = torch.cat([edge_index_static, edge_index_dynamic], dim=1)
            edge_index = torch.unique(edge_index, dim=1)
        else:
            edge_index = edge_index_static

        data['edge_index'] = edge_index
        data['mask']['rec_edge'] = data['mask']['rec_node'][data['edge_index'][0]]

        # Dist features
        src, dst = data['edge_index']

        edge_vec_T = data['rec_coord']['T'][dst.long()] - data['rec_coord']['T'][src.long()]
        edge_d_T = edge_vec_T.norm(dim=-1)
        edge_length_emb_T = self.pro_pro_atom_distance_expansion(edge_d_T)
        if edge_d_T.max() > self.pro_pro_distance_cutoff:
            print(
                f"WARNING: lig_dist {edge_d_T.max()} IS LARGER THAN pro_pro_distance_cutoff {self.pro_pro_distance_cutoff}!!!")

        rec_node_label_embedding = self.rec_node_time_embed(
            t_emb.index_select(0, data['mask']['rec_node']))
        rec_edge_label_embedding = self.rec_edge_time_embed(
            t_emb.index_select(0, data['mask']['rec_edge']))

        # Embedding
        rec_node_attr = self.rec_node_up_proj(rec_node_attr) + rec_node_label_embedding
        rec_edge_attr = self.rec_edge_up_proj(edge_length_emb_T) + rec_edge_label_embedding

        return rec_node_attr, rec_edge_attr

    def build_cross_graph(
            self,
            ligand,
            protein,
            lig_coord_T,
            t_emb,
            lig_coord_cur=None,
            rec_coord_cur=None,
    ):
        device = lig_coord_T.device
        lig_batch = ligand['mask']['lig_coord']
        rec_batch = protein['mask']['rec_node']

        def _empty_edges():
            return empty_edge_index(device)

        def _radius_edges(rec_pos, lig_pos):
            return radius_bipartite_per_graph(
                x=rec_pos,
                y=lig_pos,
                batch_x=rec_batch,
                batch_y=lig_batch,
                r=self.cross_max_distance,
                max_num_neighbors=max(64, self.cross_knn_k * 4),
            )

        def _knn_edges(rec_pos, lig_pos):
            return knn_bipartite_per_graph(
                x=rec_pos,
                y=lig_pos,
                batch_x=rec_batch,
                batch_y=lig_batch,
                k=self.cross_knn_k,
            )

        def _merge_edges(*edge_list):
            ei = merge_unique_edges(*edge_list, device=device)
            if ei.numel() == 0:
                return ei
            batch_ok = (lig_batch[ei[0]] == rec_batch[ei[1]])
            ei = ei[:, batch_ok]
            return torch.unique(ei, dim=1)

        # static edges on T
        edge_static = _merge_edges(
            _radius_edges(protein['rec_coord']['T'], lig_coord_T),
            _knn_edges(protein['rec_coord']['T'], lig_coord_T),
        )

        # dynamic edges on current geometry
        if lig_coord_cur is not None and rec_coord_cur is not None:
            edge_dynamic = _merge_edges(
                _radius_edges(rec_coord_cur, lig_coord_cur),
                _knn_edges(rec_coord_cur, lig_coord_cur),
            )
            edge_all = _merge_edges(edge_static, edge_dynamic)
        else:
            edge_all = edge_static

        assert edge_all.numel() != 0

        # Dist features
        lig_idx, rec_idx = edge_all[0], edge_all[1]

        lr_edge_vec_T = protein['rec_coord']['T'][
                            rec_idx] - lig_coord_T[lig_idx]
        lr_edge_length_emb_T = self.lig_pro_atom_distance_expansion(lr_edge_vec_T.norm(dim=-1))
        if lr_edge_vec_T.norm(dim=-1).max() > self.lig_pro_distance_cutoff:
            print(
                f"WARNING: lig_dist {lr_edge_vec_T.norm(dim=-1).max()} IS LARGER THAN lig_pro_distance_cutoff {self.lig_pro_distance_cutoff}!!!")

        # Construct mask
        lr_edge_batch_y = ligand['mask']['lig_coord'][lig_idx]  # (E,)
        lr_edge_batch_x = protein['mask']['rec_node'][rec_idx]  # (E,)

        assert (lr_edge_batch_x == lr_edge_batch_y).all(), "Found cross-sample edges in radius bipartite graph."

        lr_edge_mask = lr_edge_batch_x
        lr_edge_label_embedding = self.lr_edge_time_embed(t_emb.index_select(0, lr_edge_mask))

        lr_edge_attr = self.lr_edge_up_proj(lr_edge_length_emb_T) + lr_edge_label_embedding
        lr_edge_index = edge_all
        return lr_edge_attr, lr_edge_index, lr_edge_mask
