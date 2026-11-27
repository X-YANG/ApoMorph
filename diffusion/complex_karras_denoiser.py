import torch
import argparse
import copy
import numpy as np
import torch.nn.functional as F
from torch_scatter import scatter_sum, scatter_mean
from torch_scatter.composite import scatter_softmax
from utils.protein_utils import (
    set_chis, modulo_with_wrapped_range,
    normalize_uv, uv_to_angle,
)
from utils.constants import INT_TYPE, FLOAT_TYPE

from diffusion.nn import (
    CatEmbedding, LigTranslationFromApoHead, RecAtomEncoder,
    IPABlock, LigTranslationRefineHead, MLP
)
from utils.general_utils import (
    to_d,
    get_sigmas_karras,
    assert_mean_zero_with_mask, set_time_state_from_T,
    remove_mean_batch,

    apply_frames_to_coords,
    apply_dt_update,
    split_lig_coord, compose_lig_coord,
    append_dims
)
from utils.so3 import so3_log_map, so3_exp_map
from utils.batch_graph_ops import (
    empty_edge_index,
    merge_unique_edges,
    knn_bipartite_per_graph,
    radius_bipartite_per_graph,
)


class ComplexKarrasDenoiser(torch.nn.Module):
    def __init__(self,
                 complex_equivariant_dynamics: torch.nn.Module,
                 lig_autoencoder: torch.nn.Module,
                 num_lig_node_types,
                 num_lig_edge_types,
                 node_emb_dim,
                 edge_emb_dim,
                 hidden_dim,

                 sigma_data: dict,
                 sigma_data_end: dict,
                 sigma_min,
                 sigma_max,
                 cov_xy: dict,

                 master_sigma_key,

                 cross_max_distance,
                 lig_pro_distance_cutoff,

                 distance_emb_dim,
                 cross_knn_k,

                 scale_coord_std,

                 torsion_in_uv_domain,  # "angle_space" or "uv_space"

                 training_stage,
                 act_fn,
                 plm_embedding_type,
                 num_rec_node_types,

                 latent_robust_prob=0.0,
                 latent_robust_node_noise_std=0.0,
                 latent_robust_halfedge_noise_std=0.0,
                 latent_robust_coord_noise_std=0.0,

                 lig_node_edge_embedding_noise_std=0.0,
                 lig_node_feature_dropout=0.0,
                 lig_edge_feature_dropout=0.0,

                 rec_node_feature_noise_std=0.0,
                 rec_node_feature_dropout=0.0,
                 rec_cond_coord_noise_std=0.0,

                 translation_local_radius=5.0,
                 translation_local_topk=32,
                 translation_refine_radius=4.5,
                 translation_refine_topk=24,
                 translation_num_refine_iters=2,
                 translation_refine_step_scale=0.5,
                 translation_refine_max_step=1.0,
                 translation_lig_feat_dropout=0.05,
                 translation_lig_coord_noise_std=0.05,

                 translation_deform_sigma=6.0,
                 translation_deform_max_step=0.5,

                 pocket_motion_mode="full",
                 ):
        super().__init__()

        self.torsion_in_uv_domain = torsion_in_uv_domain
        self.training_stage = training_stage

        if isinstance(sigma_data, argparse.Namespace):
            sigma_data = vars(sigma_data)
        if isinstance(sigma_data_end, argparse.Namespace):
            sigma_data_end = vars(sigma_data_end)
        if isinstance(cov_xy, argparse.Namespace):
            cov_xy = vars(cov_xy)
        if isinstance(sigma_min, argparse.Namespace):
            sigma_min = vars(sigma_min)
        if isinstance(sigma_max, argparse.Namespace):
            sigma_max = vars(sigma_max)

        self.master_sigma_key = master_sigma_key
        self.use_per_key_sigma = isinstance(sigma_min, dict) or isinstance(sigma_max, dict)

        self.sigma_data = {}
        for k, v in sigma_data.items():
            buf_name = f"sigma_data_{k}"
            self.register_buffer(buf_name, torch.tensor(float(v), dtype=FLOAT_TYPE))
            self.sigma_data[k] = buf_name

        self.sigma_data_end = {}
        for k, v in sigma_data_end.items():
            buf_name = f"sigma_data_end_{k}"
            self.register_buffer(buf_name, torch.tensor(float(v), dtype=FLOAT_TYPE))
            self.sigma_data_end[k] = buf_name

        self.cov_xy = {}
        for k, v in cov_xy.items():
            buf_name = f"cov_xy_{k}"
            self.register_buffer(buf_name, torch.tensor(float(v), dtype=FLOAT_TYPE))
            self.cov_xy[k] = buf_name

        self.sigma_min_by_key = {}
        self.sigma_max_by_key = {}

        if self.use_per_key_sigma:
            if not isinstance(sigma_min, dict) or not isinstance(sigma_max, dict):
                raise TypeError("sigma_min and sigma_max must be both dict in per-key sigma mode.")

            if self.master_sigma_key not in sigma_min or self.master_sigma_key not in sigma_max:
                raise KeyError(f"master_sigma_key={self.master_sigma_key} not found in sigma_min/sigma_max.")

            for k, v in sigma_min.items():
                buf_name = f"sigma_min_{k}"
                self.register_buffer(buf_name, torch.tensor(float(v), dtype=FLOAT_TYPE))
                self.sigma_min_by_key[k] = buf_name

            for k, v in sigma_max.items():
                buf_name = f"sigma_max_{k}"
                self.register_buffer(buf_name, torch.tensor(float(v), dtype=FLOAT_TYPE))
                self.sigma_max_by_key[k] = buf_name

            self.register_buffer(
                'sigma_min',
                torch.tensor(float(sigma_min[self.master_sigma_key]), dtype=FLOAT_TYPE)
            )
            self.register_buffer(
                'sigma_max',
                torch.tensor(float(sigma_max[self.master_sigma_key]), dtype=FLOAT_TYPE)
            )
        else:
            self.register_buffer('sigma_min', torch.tensor(float(sigma_min), dtype=FLOAT_TYPE))
            self.register_buffer('sigma_max', torch.tensor(float(sigma_max), dtype=FLOAT_TYPE))

        self.register_buffer('c', torch.as_tensor(1.))

        self.scale_coord_std = scale_coord_std.detach().clone()

        self.node_emb_dim = torch.tensor(node_emb_dim, dtype=INT_TYPE)
        self.edge_emb_dim = torch.tensor(edge_emb_dim, dtype=INT_TYPE)

        # ====== Embedding ======
        self.lig_node_embedding = CatEmbedding(
            num_lig_node_types,
            node_emb_dim,
            cat_emb_init_sigma=0.1,
            node_edge_noise_std=lig_node_edge_embedding_noise_std,
            bias=True,
        )
        self.lig_edge_embedding = CatEmbedding(
            num_lig_edge_types,
            edge_emb_dim,
            cat_emb_init_sigma=0.1,
            node_edge_noise_std=lig_node_edge_embedding_noise_std,
            bias=True,
        )

        self.complex_equivariant_dynamics = complex_equivariant_dynamics
        self.lig_autoencoder = lig_autoencoder

        self.rec_trans_ipa = IPABlock(
            node_dim=node_emb_dim,
            n_heads=4,
            n_points=4,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
            distance_cutoff=lig_pro_distance_cutoff,
            distance_emb_dim=distance_emb_dim,
        )

        self.lig_translation_from_apo_head = LigTranslationFromApoHead(
            node_emb_dim=node_emb_dim,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
            distance_cutoff=lig_pro_distance_cutoff,
            distance_emb_dim=distance_emb_dim,
            num_heads=6,
        )

        self.lig_translation_refine_head = LigTranslationRefineHead(
            node_emb_dim=node_emb_dim,
            sigma_emb_dim=None,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
            distance_cutoff=lig_pro_distance_cutoff,
            distance_emb_dim=distance_emb_dim,
            num_heads=6,
            max_step=translation_refine_max_step,
        )

        self.lig_pro_distance_cutoff = lig_pro_distance_cutoff
        self.cross_max_distance = cross_max_distance
        self.cross_knn_k = cross_knn_k

        self.rec_node_embedding = RecAtomEncoder(
            emb_dim=node_emb_dim,
            feature_dims=num_rec_node_types,
            plm_embedding_type=plm_embedding_type
        )

        self.latent_robust_prob = float(latent_robust_prob)
        self.latent_robust_node_noise_std = latent_robust_node_noise_std
        self.latent_robust_halfedge_noise_std = latent_robust_halfedge_noise_std
        self.latent_robust_coord_noise_std = latent_robust_coord_noise_std

        self.lig_node_feature_dropout = float(lig_node_feature_dropout)
        self.lig_edge_feature_dropout = float(lig_edge_feature_dropout)

        self.rec_node_feature_dropout = float(rec_node_feature_dropout)
        self.rec_node_feature_noise_std = float(rec_node_feature_noise_std)
        self.rec_cond_coord_noise_std = float(rec_cond_coord_noise_std)

        self.translation_local_radius = float(translation_local_radius)
        self.translation_local_topk = int(translation_local_topk)
        self.translation_refine_radius = float(translation_refine_radius)
        self.translation_refine_topk = int(translation_refine_topk)
        self.translation_num_refine_iters = int(translation_num_refine_iters)
        self.translation_refine_step_scale = float(translation_refine_step_scale)
        self.translation_lig_feat_dropout = float(translation_lig_feat_dropout)
        self.translation_lig_coord_noise_std = float(translation_lig_coord_noise_std)

        self.translation_deform_sigma = float(translation_deform_sigma)
        self.translation_deform_max_step = float(translation_deform_max_step)

        self.pocket_hotspot_mlp = MLP(
            in_dim=node_emb_dim,
            out_dim=1,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )

        self.translation_local_deform_mlp = MLP(
            in_dim=node_emb_dim + (node_emb_dim + 1) + 1 + 1,
            out_dim=1,
            hidden_dim=hidden_dim,
            act_fn=act_fn,
        )

        valid_modes = {"full", "sidechain_only", "fixed"}
        if pocket_motion_mode not in valid_modes:
            raise ValueError(f"Unknown pocket_motion_mode={pocket_motion_mode}")
        self.pocket_motion_mode = pocket_motion_mode
        self.enable_rec_sidechain = pocket_motion_mode in {"full", "sidechain_only"}
        self.enable_rec_backbone = pocket_motion_mode == "full"

    def _build_lr_edge_for_refine(
            self,
            lig_abs_pos,  # [N_lig, 3]
            lig_node_batch,  # [N_lig]
            rec_node_pos,  # [N_rec, 3]
            rec_node_batch,  # [N_rec]
            radius=None,
            knn_k=None,
    ):
        device = lig_abs_pos.device

        def _empty():
            return empty_edge_index(device)

        if lig_abs_pos.numel() == 0 or rec_node_pos.numel() == 0:
            return _empty()

        radius = self.translation_refine_radius if radius is None else float(radius)
        knn_k = self.translation_refine_topk if knn_k is None else int(knn_k)

        ei_radius = radius_bipartite_per_graph(
            x=rec_node_pos,
            y=lig_abs_pos,
            batch_x=rec_node_batch,
            batch_y=lig_node_batch,

            r=radius,
            max_num_neighbors=max(64, knn_k * 4),
        )

        ei_knn = knn_bipartite_per_graph(
            x=rec_node_pos,
            y=lig_abs_pos,
            batch_x=rec_node_batch,
            batch_y=lig_node_batch,

            k=knn_k,
        )

        ei = merge_unique_edges(ei_radius, ei_knn, device=device)

        if ei.numel() == 0:
            return _empty()

        batch_ok = (lig_node_batch[ei[0]] == rec_node_batch[ei[1]])
        ei = ei[:, batch_ok]
        ei = torch.unique(ei, dim=1)

        if ei.numel() == 0:
            return _empty()

        return ei

    def _compute_pocket_hotspot_center(
            self,
            rec_node_attr,
            rec_node_pos,
            rec_node_batch,
            num_graphs,
    ):
        hotspot_logits = self.pocket_hotspot_mlp(rec_node_attr).squeeze(-1)  # [N_rec]
        hotspot_alpha = scatter_softmax(hotspot_logits, rec_node_batch, dim=0)

        hotspot_center = scatter_sum(
            hotspot_alpha.unsqueeze(-1) * rec_node_pos,
            rec_node_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B,3]

        return hotspot_center

    def _pool_lig_translation_context(
            self,
            lig_node_feat,
            lig_coord_centered,
            lig_node_batch,
            num_graphs,
    ):
        lig_graph_feat = scatter_mean(
            lig_node_feat,
            lig_node_batch,
            dim=0,
            dim_size=num_graphs,
        )  # [B, D]

        lig_size = scatter_mean(
            (lig_coord_centered ** 2).sum(dim=-1, keepdim=True),
            lig_node_batch,
            dim=0,
            dim_size=num_graphs,
        ).clamp_min(1e-8).sqrt()  # [B, 1]

        return torch.cat([lig_graph_feat, lig_size], dim=-1)  # [B, D+1]

    def _compute_single_hotspot_soft_weight(
            self,
            rec_node_pos,
            rec_node_batch,
            hotspot_center,  # [B, 3]
    ):
        sigma2 = self.translation_deform_sigma ** 2
        center_node = hotspot_center.index_select(0, rec_node_batch)  # [N,3]
        d2 = ((rec_node_pos - center_node) ** 2).sum(dim=-1)  # [N]
        soft_weight = torch.exp(-0.5 * d2 / sigma2)  # [N] in (0,1]
        return soft_weight

    def _deform_local_receptor(
            self,
            rec_node_attr,
            rec_node_pos,
            rec_node_batch,
            lig_ctx,  # [B, D+1]
            center,  # [B, 3]
            soft_weight,  # [N]
    ):
        lig_ctx_node = lig_ctx.index_select(0, rec_node_batch)  # [N, D+1]
        center_node = center.index_select(0, rec_node_batch)  # [N, 3]
        rel = rec_node_pos - center_node  # [N, 3]

        rho = rel.norm(dim=-1, keepdim=True).clamp_min(1e-8)  # [N,1]
        direction = rel / rho

        inp = torch.cat([
            rec_node_attr,
            lig_ctx_node,
            rho,
            soft_weight.unsqueeze(-1),
        ], dim=-1)

        step = self.translation_local_deform_mlp(inp)

        delta = step * direction

        if self.translation_deform_max_step is not None:
            dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = torch.clamp(self.translation_deform_max_step / dn, max=1.0)
            delta = delta * scale

        delta = delta * soft_weight.unsqueeze(-1)
        rec_node_pos_deformed = rec_node_pos + delta
        return rec_node_pos_deformed, delta

    def _get_sigma_bound(self, key, which: str):
        if not self.use_per_key_sigma:
            return getattr(self, which)

        table = self.sigma_min_by_key if which == "sigma_min" else self.sigma_max_by_key
        if key not in table:
            raise KeyError(f"{key} not found in {which}.")
        return getattr(self, table[key])

    def _sigma_from_master(self, key, sigma_master: torch.Tensor):
        if not self.use_per_key_sigma:
            return sigma_master

        master_sigma_min = self._get_sigma_bound(self.master_sigma_key, "sigma_min")
        master_sigma_max = self._get_sigma_bound(self.master_sigma_key, "sigma_max")
        key_sigma_min = self._get_sigma_bound(key, "sigma_min")
        key_sigma_max = self._get_sigma_bound(key, "sigma_max")

        tau = (sigma_master - master_sigma_min) / (master_sigma_max - master_sigma_min + 1e-12)
        tau = tau.clamp(0.0, 1.0)
        return key_sigma_min + tau * (key_sigma_max - key_sigma_min)

    def _use_c_in_for_ligand_key(self, key: str):
        if key in ("lig_node", "lig_halfedge"):
            return True
        if key in ("lig_coord", "lig_translation"):
            return not self.use_per_key_sigma
        raise KeyError(key)

    def _use_c_in_for_rec_backbone_translation(self):
        return not self.use_per_key_sigma

    # Bridge scaling
    def get_bridge_scales(self, sigma):
        c_skip, c_out, c_in = {}, {}, {}

        for key in self.sigma_data_end.keys():
            sigma_key = self._sigma_from_master(key, sigma)
            sigma_max_key = self._get_sigma_bound(key, "sigma_max")
            ratio2 = (sigma_key / sigma_max_key) ** 2

            sd_end = getattr(self, self.sigma_data_end[key])
            sd = getattr(self, self.sigma_data[key])
            cov_xy = getattr(self, self.cov_xy[key])

            A = (
                    sigma_key ** 4 / sigma_max_key ** 4 * sd_end ** 2
                    + (1 - ratio2) ** 2 * sd ** 2
                    + 2 * ratio2 * (1 - ratio2) * cov_xy
                    + self.c ** 2 * sigma_key ** 2 * (1 - ratio2)
            )
            A = A.clamp_min(1e-20)

            c_in_tmp = A.rsqrt()
            c_skip_tmp = ((1 - ratio2) * sd ** 2 + ratio2 * cov_xy) / A
            inner = (
                    (ratio2 ** 2) * (sd_end ** 2 * sd ** 2 - cov_xy ** 2)
                    + sd ** 2 * self.c ** 2 * sigma_key ** 2 * (1 - ratio2)
            )
            c_out_tmp = inner.clamp_min(0).sqrt() * c_in_tmp

            c_skip[key], c_in[key], c_out[key] = c_skip_tmp, c_in_tmp, c_out_tmp

        return c_skip, c_out, c_in

    @staticmethod
    def _broadcast_coeff(coeff_1d: torch.Tensor, mask_1d: torch.Tensor, target: torch.Tensor):
        if coeff_1d.device != target.device:
            coeff_1d = coeff_1d.to(target.device)
        if mask_1d.device != target.device:
            mask_1d = mask_1d.to(target.device)

        c = coeff_1d.index_select(0, mask_1d)  # [N]
        dims_to_append = target.ndim - 1
        return c.view(-1, *([1] * dims_to_append))

    # ----------------------------------------------------------------------
    # Bridge sampling: ligand + protein(backbone + torsion)
    # ----------------------------------------------------------------------
    def bridge_sample(self, ligand, protein, t, c_in):
        def sample_ve(x0, xT, sigma, sigma_max, remove_mean=False, batch_mask=None):
            ratio = sigma / sigma_max
            ratio2 = ratio * ratio
            std_t = sigma * torch.sqrt((1.0 - ratio2).clamp_min(0.0))
            mu_t = ratio2 * xT + (1.0 - ratio2) * x0
            noise = torch.randn_like(x0)
            if remove_mean:
                noise = remove_mean_batch(noise, batch_mask)
            return mu_t + std_t * noise

        ligand_t = {}
        protein_t = {}

        # ===================== Ligand =====================
        for key in ('lig_node', 'lig_halfedge', 'lig_coord', 'lig_translation'):
            x0 = ligand[key]['0'] if key != 'lig_coord' else ligand[key]['0_centered']
            xT = ligand[key]['T'] if key != 'lig_coord' else ligand[key]['T_centered']
            mask = ligand['mask'][key]

            sigma_master = t.index_select(0, mask).unsqueeze(-1)
            sigma_key = self._sigma_from_master(key, sigma_master)
            sigma_max_key = self._get_sigma_bound(key, "sigma_max")

            x_t = sample_ve(
                x0, xT, sigma_key, sigma_max_key,
                remove_mean=True if key == 'lig_coord' else False,
                batch_mask=mask if key == 'lig_coord' else None,
            )

            if key != 'lig_coord':
                ligand_t[key] = {"t": x_t}
                if self._use_c_in_for_ligand_key(key):
                    c_in_temp = self._broadcast_coeff(c_in[key], mask, x_t)
                    ligand_t[key]["t_rescaled"] = c_in_temp * x_t
                else:
                    ligand_t[key]["t_rescaled"] = x_t
            else:
                ligand_t[key] = {"t_centered": x_t}
                if self._use_c_in_for_ligand_key(key):
                    c_in_temp = self._broadcast_coeff(c_in[key], mask, x_t)
                    ligand_t[key]["t_centered_rescaled"] = c_in_temp * x_t
                else:
                    ligand_t[key]["t_centered_rescaled"] = x_t

        # ===================== Protein torsion =====================
        chi0 = protein["rec_chi_delta"]["0"]  # rel
        chiT = protein["rec_chi_delta"]["T"]  # 0
        chi_mask = protein["mask"]["rec_residue"]  # [R,4] bool
        k = protein["chi_k"].view(-1, 4)  # [R,4]

        sigma_chi_master = t.index_select(0, chi_mask).unsqueeze(-1)
        sigma_chi = self._sigma_from_master("rec_chi", sigma_chi_master)
        sigma_chi_max = self._get_sigma_bound("rec_chi", "sigma_max")

        if self.enable_rec_sidechain:
            chi_delta_t = sample_ve(chi0, chiT, sigma_chi, sigma_chi_max)
            chi_delta_t = chi_delta_t.masked_fill(
                ~protein['mask']['rec_chi'], 0.0
            )
            chi_delta_t = modulo_with_wrapped_range(chi_delta_t, k)
        else:
            chi_delta_t = torch.zeros_like(chi0)

        chi_delta_t_rescaled = chi_delta_t
        protein_t["rec_chi_delta"] = dict(t=chi_delta_t)
        protein_t["rec_chi_delta"]["t_rescaled"] = chi_delta_t_rescaled
        rec_chi_real_t_rescaled = modulo_with_wrapped_range(
            protein["rec_chi_real"]["T"] + chi_delta_t_rescaled,
            k,
        )

        # ===== Protein backbone (always relative DOF) =====
        w0 = protein["rec_backbone_rotation_delta"]["0"]  # [R,3] (log R_rel)
        wT = protein["rec_backbone_rotation_delta"]["T"]  # [R,3]   (零)
        t0_vec = protein["rec_backbone_translation_delta"]["0"]  # [R,3] (Δt_rel)
        tT_vec = protein["rec_backbone_translation_delta"]["T"]  # [R,3] (零)

        m_res = protein["mask"]["rec_residue"]  # [R]
        sigma_res_master = t.index_select(0, m_res).unsqueeze(-1)
        sigma_backbone_r = self._sigma_from_master("rec_backbone_r", sigma_res_master)
        sigma_backbone_r_max = self._get_sigma_bound("rec_backbone_r", "sigma_max")
        sigma_backbone_t = self._sigma_from_master("rec_backbone_t", sigma_res_master)
        sigma_backbone_t_max = self._get_sigma_bound("rec_backbone_t", "sigma_max")

        if self.enable_rec_backbone:
            w_t_raw = sample_ve(w0, wT, sigma_backbone_r, sigma_backbone_r_max)  # so(3) 向量
            w_t = w_t_raw

            dt_t = sample_ve(t0_vec, tT_vec, sigma_backbone_t, sigma_backbone_t_max)  # translation 增量
        else:

            w_t = torch.zeros_like(w0)
            dt_t = torch.zeros_like(t0_vec)

        protein_t["rec_backbone_rotation_delta"] = {"t": w_t}

        protein_t["rec_backbone_rotation_delta"]["t_rescaled"] = w_t

        protein_t["rec_backbone_translation_delta"] = {"t": dt_t}
        if self._use_c_in_for_rec_backbone_translation():
            protein_t["rec_backbone_translation_delta"]["t_rescaled"] = self._broadcast_coeff(
                coeff_1d=c_in["rec_backbone"],
                mask_1d=protein["mask"]["rec_residue"],
                target=dt_t,
            ) * dt_t
        else:
            protein_t["rec_backbone_translation_delta"]["t_rescaled"] = dt_t

        R_apo = protein["rec_backbone_rotation"]['T']  # [R,3,3]
        t_apo = protein["rec_backbone_translation"]['T']  # [R,3]
        R_t = so3_exp_map(protein_t["rec_backbone_rotation_delta"]["t_rescaled"]) @ R_apo
        t_t = t_apo + protein_t["rec_backbone_translation_delta"]["t_rescaled"]

        protein_t["rec_backbone_rotation"] = {
            "t_rescaled": R_t,
        }
        protein_t["rec_backbone_translation"] = {
            "t_rescaled": t_t,
        }

        X_torsion = set_chis(
            num_residue=protein['num_residue'],
            atom_name=protein['atom_type'],  # [N_atom]
            atom2residue=protein['atom2residue'],  # [N_atom]
            residue_type=protein['residue_type'],  # [R]
            atom14index=protein['atom14index'],  # [N_atom]
            node_position=protein['rec_coord']['T'],
            cur_chis=protein["rec_chi_real"]["T"],  # apo χ
            chis=rec_chi_real_t_rescaled,
            k=k,
        )

        X_t = apply_frames_to_coords(
            X_torsion=X_torsion,
            RT=protein["rec_backbone_rotation"]["T"],  # [R,3,3]  apo backbone frame
            tT=protein["rec_backbone_translation"]["T"],  # [R,3]
            Rt=protein_t["rec_backbone_rotation"]["t_rescaled"],  # [R,3,3]
            tt=protein_t["rec_backbone_translation"]["t_rescaled"],  # [R,3]
            atom2residue=protein['atom2residue'],
        )

        protein_t["rec_coord"] = {
            "t_rescaled": X_t,
        }

        return ligand_t, protein_t

    def _predict_translation_T(
            self,
            lig_node_feat,
            lig_coord_centered,
            lig_node_batch,
            rec_node_attr,
            rec_node_pos,
            rec_node_batch,
            num_refine_iters=None,
            refine_step_scale=None,
    ):
        if num_refine_iters is None:
            num_refine_iters = self.translation_num_refine_iters
        if refine_step_scale is None:
            refine_step_scale = self.translation_refine_step_scale

        if lig_node_batch.numel() == 0:
            empty = lig_coord_centered.new_zeros((0, 3))
            return empty, {}

        if rec_node_batch.numel() == 0:
            num_graphs = int(lig_node_batch.max().item()) + 1
            zeros = lig_coord_centered.new_zeros((num_graphs, 3))
            return zeros, {
                "hotspot_center": zeros,
                "translation_coarse": zeros,
                "translation_residual_coarse": zeros,
            }

        num_graphs = int(
            torch.maximum(lig_node_batch.max(), rec_node_batch.max()).item()
        ) + 1

        # ligand-side perturbation only for translation branch
        lig_node_feat_in, lig_coord_centered_in = self._maybe_perturb_lig_translation_condition(
            lig_node_feat=lig_node_feat,
            lig_coord_centered=lig_coord_centered,
            lig_node_batch=lig_node_batch,
        )

        _mean = scatter_mean(rec_node_pos, rec_node_batch, dim=0)
        assert _mean.abs().max() < 1e-3, f"Mean is not zero: {_mean.abs().max().item()}"

        # learned hotspot center
        hotspot_center = self._compute_pocket_hotspot_center(
            rec_node_attr=rec_node_attr,
            rec_node_pos=rec_node_pos,
            rec_node_batch=rec_node_batch,
            num_graphs=num_graphs,
        )  # [B,3]

        lig_ctx = self._pool_lig_translation_context(
            lig_node_feat=lig_node_feat_in,
            lig_coord_centered=lig_coord_centered_in,
            lig_node_batch=lig_node_batch,
            num_graphs=num_graphs,
        )

        soft_weight = self._compute_single_hotspot_soft_weight(
            rec_node_pos=rec_node_pos,
            rec_node_batch=rec_node_batch,
            hotspot_center=hotspot_center,
        )

        rec_node_pos_deformed, _ = self._deform_local_receptor(
            rec_node_attr=rec_node_attr,
            rec_node_pos=rec_node_pos,
            rec_node_batch=rec_node_batch,
            lig_ctx=lig_ctx,
            center=hotspot_center,
            soft_weight=soft_weight,
        )

        # coarse head only sees hotspot-local pocket
        rec_node_attr_local, rec_node_pos_local_abs, rec_node_batch_local = self._select_local_rec_nodes(
            rec_node_attr=rec_node_attr,
            rec_node_pos=rec_node_pos_deformed,
            rec_node_batch=rec_node_batch,
            center=hotspot_center,
            radius=self.translation_local_radius,
            topk=self.translation_local_topk,
        )

        rec_node_pos_local_rel = (
                rec_node_pos_local_abs
                - hotspot_center.index_select(0, rec_node_batch_local)
        )

        # predict residual, not absolute translation
        translation_residual_coarse = self.lig_translation_from_apo_head(
            lig_node_feat=lig_node_feat_in,
            lig_coord_centered=lig_coord_centered_in,
            lig_node_batch=lig_node_batch,
            rec_node_attr=rec_node_attr_local,
            rec_node_pos=rec_node_pos_local_rel,
            rec_node_batch=rec_node_batch_local,
        )

        translation_coarse = hotspot_center + translation_residual_coarse
        translation = translation_coarse

        # local refine
        for _ in range(num_refine_iters):
            rec_node_attr_refine, rec_node_pos_refine, rec_node_batch_refine = self._select_local_rec_nodes(
                rec_node_attr=rec_node_attr,
                rec_node_pos=rec_node_pos_deformed,
                rec_node_batch=rec_node_batch,
                center=translation,
                radius=self.translation_refine_radius,
                topk=self.translation_refine_topk,
            )

            lig_abs_pos = lig_coord_centered_in + translation.index_select(0, lig_node_batch)

            lr_edge_index = self._build_lr_edge_for_refine(
                lig_abs_pos=lig_abs_pos,
                lig_node_batch=lig_node_batch,
                rec_node_pos=rec_node_pos_refine,
                rec_node_batch=rec_node_batch_refine,
                radius=self.translation_refine_radius,
                knn_k=self.translation_refine_topk,
            )

            if lr_edge_index.numel() == 0:
                break

            delta = self.lig_translation_refine_head(
                lig_node_feat=lig_node_feat_in,
                lig_coord_centered=lig_coord_centered_in,
                lig_node_batch=lig_node_batch,
                rec_node_attr=rec_node_attr_refine,
                rec_node_pos=rec_node_pos_refine,
                rec_node_batch=rec_node_batch_refine,
                current_translation=translation,
                lr_edge_index=lr_edge_index,
                lr_edge_time_embedding=None,
            )

            translation = translation + refine_step_scale * delta

        aux = {
            "hotspot_center": hotspot_center,
            "translation_coarse": translation_coarse,
            "translation_residual_coarse": translation_residual_coarse,
        }
        return translation, aux

    def _compute_pocket_anchor(self, rec_coord, rec_node_batch):
        assert rec_coord.numel() != 0
        return scatter_mean(rec_coord, rec_node_batch, dim=0)

    def _compose_lig_coord_from_rel(
            self,
            lig_coord_centered,  # [N_lig,3]
            lig_rel_translation,  # [B,3]
            lig_coord_batch,  # [N_lig]
            pocket_anchor,  # [B,3]
    ):
        lig_abs_translation = lig_rel_translation + pocket_anchor
        return lig_coord_centered + lig_abs_translation.index_select(0, lig_coord_batch)

    def forward(
            self,
            lig,
            rec,
            sigmas,
            sample_t=True,
            lig_t=None,
            rec_t=None,
            using_lig_node_edge_embedding_noise=False,
            encoder_sample=False,
    ):
        # clip sigmas
        sigmas = torch.minimum(sigmas, torch.ones_like(sigmas) * self.sigma_max)

        c_skip_all, c_out_all, c_in_all = self.get_bridge_scales(sigmas)

        rec_node_attr = self.rec_node_embedding(rec['rec_node']['T'])
        rec_node_pos_cond = rec['rec_coord']['T']
        rec_node_attr, rec_node_pos_cond = self._maybe_perturb_rec_head_condition(
            rec_node_attr,
            rec_node_pos_cond,
            rec['mask']['rec_node']
        )

        rec_node_R_cond = rec['rec_backbone_rotation']['T'].index_select(
            0, rec['atom2residue'].long()
        )

        assert rec_node_attr.size(0) == rec_node_pos_cond.size(0) == rec_node_R_cond.size(0), \
            f"shape mismatch: attr={rec_node_attr.shape}, pos={rec_node_pos_cond.shape}, R={rec_node_R_cond.shape}"

        rec_node_attr = self.rec_trans_ipa(
            h=rec_node_attr,
            pos=rec_node_pos_cond,  # [N_rec, 3]
            R=rec_node_R_cond,  # [N_rec, 3, 3]
            batch=rec['mask']['rec_node'],
        )

        lig_translation_head_pred = None
        lig_translation_head_aux = None
        if sample_t:

            lig, z_distribution = self.generate_end_point(
                lig,
                rec,
                using_lig_node_edge_embedding_noise,
                encoder_sample=encoder_sample,
            )

            lig_translation_head_pred, lig_translation_head_aux = self._predict_translation_T(
                lig_node_feat=lig['lig_node']['T'],
                lig_coord_centered=lig['lig_coord']['T_centered'],
                lig_node_batch=lig['mask']['lig_node'],
                rec_node_attr=rec_node_attr,
                rec_node_pos=rec_node_pos_cond,
                rec_node_batch=rec['mask']['rec_node'],
            )

            lig['lig_translation']['T'] = lig_translation_head_pred

            lig_t, rec_t = self.bridge_sample(lig, rec, sigmas, c_in_all)

        else:
            lig_t, rec_t = self._ensure_t_rescaled_and_rec_coord(
                lig, rec, lig_t, rec_t, c_in_all
            )
            z_distribution = None

        lig['lig_edge']['T'] = torch.cat(
            [lig['lig_halfedge']['T'],
             lig['lig_halfedge']['T']], dim=0
        )
        lig_t['lig_edge'] = {
            't_rescaled': torch.cat(
                [lig_t['lig_halfedge']['t_rescaled'],
                 lig_t['lig_halfedge']['t_rescaled']], dim=0
            )
        }

        # Time encoding
        c_noise = torch.log(sigmas + 1e-8) * 0.25 * 1000

        model_output = self.complex_equivariant_dynamics(
            ligand=lig,
            receptor=rec,

            lig_node_t=lig_t["lig_node"]["t_rescaled"],
            lig_edge_t=lig_t["lig_edge"]["t_rescaled"],

            lig_coord_t_centered=lig_t["lig_coord"]["t_centered_rescaled"],
            lig_translation_t=lig_t["lig_translation"]["t_rescaled"],

            rec_node_attr=rec_node_attr,
            rec_coord_t=rec_t["rec_coord"]["t_rescaled"],

            rec_backbone_rotation_t=rec_t["rec_backbone_rotation"]["t_rescaled"],
            rec_backbone_translation_t=rec_t["rec_backbone_translation"]["t_rescaled"],

            rec_chi_delta_t=rec_t["rec_chi_delta"]["t_rescaled"],
            rec_backbone_translation_delta_t=rec_t["rec_backbone_translation_delta"]["t_rescaled"],
            rec_backbone_rotation_delta_t=rec_t["rec_backbone_rotation_delta"]["t_rescaled"],

            timestep=c_noise,
        )

        weights = self.get_weightings(sigmas)

        denoised = {}
        if self._use_c_in_for_ligand_key("lig_coord"):
            denoised["lig_coord_centered"] = self._karras_denoise(
                model_pred=model_output["lig_coord_centered"],
                x_t_raw=lig_t["lig_coord"]["t_centered"],
                c_skip_1d=c_skip_all["lig_coord"],
                c_out_1d=c_out_all["lig_coord"],
                mask_1d=lig["mask"]["lig_coord"],
            )
        else:
            denoised["lig_coord_centered"] = model_output["lig_coord_centered"]

        if self._use_c_in_for_ligand_key("lig_translation"):
            denoised["lig_translation"] = self._karras_denoise(
                model_pred=model_output["lig_translation"],
                x_t_raw=lig_t["lig_translation"]["t"],
                c_skip_1d=c_skip_all["lig_translation"],
                c_out_1d=c_out_all["lig_translation"],
                mask_1d=lig["mask"]["lig_translation"],
            )
        else:
            denoised["lig_translation"] = model_output["lig_translation"]

        if lig_translation_head_pred is not None:
            denoised["lig_translation_head"] = lig_translation_head_pred

        if lig_translation_head_aux is not None:
            if "hotspot_center" in lig_translation_head_aux:
                denoised["lig_translation_hotspot_center"] = lig_translation_head_aux["hotspot_center"]
            if "translation_coarse" in lig_translation_head_aux:
                denoised["lig_translation_coarse"] = lig_translation_head_aux["translation_coarse"]
            if "translation_residual_coarse" in lig_translation_head_aux:
                denoised["lig_translation_residual_coarse"] = lig_translation_head_aux["translation_residual_coarse"]

        denoised["lig_node_real"] = model_output["lig_node"]
        denoised["lig_halfedge_real"] = model_output["lig_halfedge"]

        # ---- rec deltas (Karras on deltas) ----
        m_res = rec["mask"]["rec_residue"]
        k = rec["chi_k"].view(-1, 4)

        chi_delta_pred = model_output["rec_chi_delta"]

        denoised["rec_chi_delta"] = modulo_with_wrapped_range(chi_delta_pred, k)

        denoised["rec_backbone_rotation_delta"] = model_output["rec_backbone_rotation_delta"]

        if self._use_c_in_for_rec_backbone_translation():
            denoised["rec_backbone_translation_delta"] = self._karras_denoise(
                model_pred=model_output["rec_backbone_translation_delta"],
                x_t_raw=rec_t["rec_backbone_translation_delta"]["t"],
                c_skip_1d=c_skip_all["rec_backbone_t"],
                c_out_1d=c_out_all["rec_backbone_t"],
                mask_1d=m_res,
            )
        else:
            denoised["rec_backbone_translation_delta"] = model_output["rec_backbone_translation_delta"]

        if not self.enable_rec_sidechain:
            assert (denoised["rec_chi_delta"] == 0).all()
        if not self.enable_rec_backbone:
            assert (denoised["rec_backbone_rotation_delta"] == 0).all()
            assert (denoised["rec_backbone_translation_delta"] == 0).all()

        # ---- recover rec_coord from predicted deltas ----
        chi_real_t = modulo_with_wrapped_range(
            rec["rec_chi_real"]["T"] + chi_delta_pred,
            k
        )
        R_t, t_t = self._make_se3_t(
            rec, denoised["rec_backbone_rotation_delta"],
            denoised["rec_backbone_translation_delta"]
        )
        denoised["rec_coord"] = self._decode_rec_coord_from_se3_chi(
            rec, R_t, t_t, chi_real_t
        )

        rec_anchor_0_pred = self._compute_pocket_anchor(
            denoised["rec_coord"],
            rec["mask"]["rec_node"],
        )
        denoised["lig_coord"] = self._compose_lig_coord_from_rel(
            denoised["lig_coord_centered"],
            denoised["lig_translation"],
            lig["mask"]["lig_coord"],
            rec_anchor_0_pred,
        )

        return denoised, weights, z_distribution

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

    def _rescale(self, x, coeff_1d, mask_1d):
        # coeff_1d: [B] or [N] 1d，mask_1d: 1d/idx/bool，x: target shape
        return self._broadcast_coeff(coeff_1d, mask_1d, x) * x

    def _make_se3_t(self, rec, w_delta_rescaled, t_delta_rescaled):
        R_apo = rec["rec_backbone_rotation"]["T"]
        t_apo = rec["rec_backbone_translation"]["T"]
        R_t = so3_exp_map(w_delta_rescaled) @ R_apo
        t_t = t_apo + t_delta_rescaled
        return R_t, t_t

    def _decode_rec_coord_from_se3_chi(self, rec, R_t, t_t, chi_real_t):

        k = rec["chi_k"].view(-1, 4)
        X_torsion = set_chis(
            num_residue=rec["num_residue"],
            atom_name=rec["atom_type"],
            atom2residue=rec["atom2residue"],
            residue_type=rec["residue_type"],
            atom14index=rec["atom14index"],
            node_position=rec["rec_coord"]["T"],
            cur_chis=rec["rec_chi_real"]["T"],
            chis=chi_real_t,
            k=k,
        )
        R_apo = rec["rec_backbone_rotation"]["T"]
        t_apo = rec["rec_backbone_translation"]["T"]
        return apply_frames_to_coords(
            X_torsion=X_torsion,
            RT=R_apo,
            tT=t_apo,
            Rt=R_t,
            tt=t_t,
            atom2residue=rec["atom2residue"],
        )

    def _karras_denoise(self, model_pred, x_t_raw, c_skip_1d, c_out_1d, mask_1d):
        c_skip = self._broadcast_coeff(c_skip_1d, mask_1d, model_pred)
        c_out = self._broadcast_coeff(c_out_1d, mask_1d, model_pred)
        return c_out * model_pred + c_skip * x_t_raw

    def _ensure_t_rescaled_and_rec_coord(self, lig, rec, lig_t, rec_t, c_in_all):
        for key in ("lig_node", "lig_halfedge", "lig_translation"):
            if self._use_c_in_for_ligand_key(key):
                lig_t[key]["t_rescaled"] = self._rescale(
                    lig_t[key]["t"], c_in_all[key], lig["mask"][key]
                )
            else:
                lig_t[key]["t_rescaled"] = lig_t[key]["t"]

        if self._use_c_in_for_ligand_key("lig_coord"):
            lig_t["lig_coord"]["t_centered_rescaled"] = self._rescale(
                lig_t["lig_coord"]["t_centered"], c_in_all["lig_coord"], lig["mask"]["lig_coord"]
            )
        else:
            lig_t["lig_coord"]["t_centered_rescaled"] = lig_t["lig_coord"]["t_centered"]

        rec_t["rec_chi_delta"]["t_rescaled"] = modulo_with_wrapped_range(
            rec_t["rec_chi_delta"]["t"], rec["chi_k"].view(-1, 4)
        )
        rec_chi_real_t_rescaled = modulo_with_wrapped_range(
            rec["rec_chi_real"]["T"] + rec_t["rec_chi_delta"]["t_rescaled"],
            rec["chi_k"].view(-1, 4)
        )

        rec_t["rec_backbone_rotation_delta"]["t_rescaled"] = rec_t["rec_backbone_rotation_delta"]["t"]

        if self._use_c_in_for_rec_backbone_translation():
            rec_t["rec_backbone_translation_delta"]["t_rescaled"] = self._rescale(
                rec_t["rec_backbone_translation_delta"]["t"],
                c_in_all["rec_backbone"],
                rec["mask"]["rec_residue"]
            )
        else:
            rec_t["rec_backbone_translation_delta"]["t_rescaled"] = rec_t["rec_backbone_translation_delta"]["t"]

        if not self.enable_rec_sidechain:
            rec_t["rec_chi_delta"]["t"] = torch.zeros_like(
                rec_t["rec_chi_delta"]["t"]
            )
            rec_t["rec_chi_delta"]["t_rescaled"] = torch.zeros_like(
                rec_t["rec_chi_delta"]["t_rescaled"]
            )

        if not self.enable_rec_backbone:
            rec_t["rec_backbone_rotation_delta"]["t"] = torch.zeros_like(
                rec_t["rec_backbone_rotation_delta"]["t"]
            )
            rec_t["rec_backbone_rotation_delta"]["t_rescaled"] = torch.zeros_like(
                rec_t["rec_backbone_rotation_delta"]["t_rescaled"]
            )

            rec_t["rec_backbone_translation_delta"]["t"] = torch.zeros_like(
                rec_t["rec_backbone_translation_delta"]["t"]
            )
            rec_t["rec_backbone_translation_delta"]["t_rescaled"] = torch.zeros_like(
                rec_t["rec_backbone_translation_delta"]["t_rescaled"]
            )


        R_t, t_t = self._make_se3_t(
            rec,
            rec_t["rec_backbone_rotation_delta"]["t_rescaled"],
            rec_t["rec_backbone_translation_delta"]["t_rescaled"],
        )
        rec_t["rec_backbone_rotation"] = {"t_rescaled": R_t}
        rec_t["rec_backbone_translation"] = {"t_rescaled": t_t}

        rec_t["rec_coord"] = {
            "t_rescaled": self._decode_rec_coord_from_se3_chi(
                rec,
                R_t,
                t_t,
                rec_chi_real_t_rescaled
            )
        }
        return lig_t, rec_t

    def get_snr(self, sigmas):
        return sigmas ** -2

    def get_weightings(self, sigma):
        weightings = {}

        for key in ["lig_coord", "lig_translation"]:
            sigma_key = self._sigma_from_master(key, sigma)
            sigma_max_key = self._get_sigma_bound(key, "sigma_max")
            ratio2 = (sigma_key / sigma_max_key) ** 2

            sd_end = getattr(self, self.sigma_data_end[key])
            sd = getattr(self, self.sigma_data[key])
            cov_xy = getattr(self, self.cov_xy[key])

            A = (
                    sigma_key ** 4 / sigma_max_key ** 4 * sd_end ** 2
                    + (1 - ratio2) ** 2 * sd ** 2
                    + 2 * ratio2 * (1 - ratio2) * cov_xy
                    + self.c ** 2 * sigma_key ** 2 * (1 - ratio2)
            )

            denom = (
                    ratio2 ** 2 * (sd_end ** 2 * sd ** 2 - cov_xy ** 2)
                    + sd ** 2 * self.c ** 2 * sigma_key ** 2 * (1 - ratio2)
            ).clamp_min(1e-20)

            weightings[key] = A / denom

        if self.use_per_key_sigma:
            sigma_key = self._sigma_from_master("rec_backbone_t", sigma)
            weightings["rec_backbone_t"] = torch.ones_like(sigma_key)
        else:

            sigma_key = self._sigma_from_master("rec_backbone_t", sigma)
            sigma_max_key = self._get_sigma_bound("rec_backbone_t", "sigma_max")
            ratio2 = (sigma_key / sigma_max_key) ** 2

            sd_end = getattr(self, self.sigma_data_end["rec_backbone_t"])
            sd = getattr(self, self.sigma_data["rec_backbone_t"])
            cov_xy = getattr(self, self.cov_xy["rec_backbone_t"])

            A = (
                    sigma_key ** 4 / sigma_max_key ** 4 * sd_end ** 2
                    + (1 - ratio2) ** 2 * sd ** 2
                    + 2 * ratio2 * (1 - ratio2) * cov_xy
                    + self.c ** 2 * sigma_key ** 2 * (1 - ratio2)
            )
            denom = (
                    ratio2 ** 2 * (sd_end ** 2 * sd ** 2 - cov_xy ** 2)
                    + sd ** 2 * self.c ** 2 * sigma_key ** 2 * (1 - ratio2)
            ).clamp_min(1e-20)

            weightings["rec_backbone_t"] = A / denom

        return weightings

    @staticmethod
    def _tensor_rms(x: torch.Tensor):
        if x.numel() == 0:
            return x.new_tensor(1.0)
        return x.detach().float().pow(2).mean().sqrt().clamp_min(1e-8).to(x.dtype)

    def _maybe_apply_stage1_latent_robustness(self, lig):
        if (not self.training) or (self.training_stage != 1):
            return lig
        if self.latent_robust_prob <= 0.0:
            return lig

        device = lig['lig_node']['z'].device
        if torch.rand((), device=device) > self.latent_robust_prob:
            return lig

        def _rand_std(max_std: float, ref: torch.Tensor):
            if max_std <= 0.0:
                return None
            return torch.rand((), device=ref.device, dtype=ref.dtype) * max_std

        node_std = _rand_std(self.latent_robust_node_noise_std, lig['lig_node']['z'])
        if node_std is not None:
            lig['lig_node']['z'] = lig['lig_node']['z'] + torch.randn_like(lig['lig_node']['z']) * node_std

        halfedge_std = _rand_std(self.latent_robust_halfedge_noise_std, lig['lig_halfedge']['z'])
        if halfedge_std is not None:
            lig['lig_halfedge']['z'] = lig['lig_halfedge']['z'] + torch.randn_like(
                lig['lig_halfedge']['z']) * halfedge_std

        coord_std = _rand_std(self.latent_robust_coord_noise_std, lig['lig_coord']['z_centered'])
        if coord_std is not None:
            coord_noise = torch.randn_like(lig['lig_coord']['z_centered']) * coord_std
            coord_noise = remove_mean_batch(coord_noise, lig['mask']['lig_coord'])
            lig['lig_coord']['z_centered'] = lig['lig_coord']['z_centered'] + coord_noise
            lig['lig_coord']['z_centered'] = remove_mean_batch(
                lig['lig_coord']['z_centered'],
                lig['mask']['lig_coord']
            )

        return lig

    # shared feature-dim dropout
    def _maybe_dropout_feat(self, x, p):
        if (not self.training) or (self.training_stage != 1) or p <= 0:
            return x
        # return F.dropout(x, p=p, training=True)
        keep_prob = 1.0 - p
        if keep_prob <= 0.0:
            return torch.zeros_like(x)

        # shared feature-dim dropout:
        # sample one mask over feature dimension, then broadcast to all rows
        mask = torch.empty(
            1, x.size(-1), device=x.device, dtype=x.dtype
        ).bernoulli_(keep_prob)

        return x * (mask / keep_prob)

    def _maybe_perturb_rec_head_condition(self, rec_node_attr, rec_node_pos, rec_node_batch):
        if self.pocket_motion_mode != "fixed":
            _mean = scatter_mean(rec_node_pos, rec_node_batch, dim=0)
            assert _mean.abs().max() < 1e-3, f"Mean is not zero: {_mean.abs().max().item()}"

        if (not self.training) or (self.training_stage != 1):
            return rec_node_attr, rec_node_pos

        if self.rec_node_feature_dropout > 0.0:
            keep = (
                    torch.rand(rec_node_attr.size(0), 1, device=rec_node_attr.device)
                    > self.rec_node_feature_dropout
            ).to(rec_node_attr.dtype)
            rec_node_attr = rec_node_attr * keep / (1.0 - self.rec_node_feature_dropout + 1e-8)

        if self.rec_node_feature_noise_std > 0.0:
            rec_node_attr = rec_node_attr + (
                    torch.randn_like(rec_node_attr) * self.rec_node_feature_noise_std
            )

        if self.rec_cond_coord_noise_std > 0.0:
            coord_noise = torch.randn_like(rec_node_pos) * self.rec_cond_coord_noise_std
            coord_noise = remove_mean_batch(coord_noise, rec_node_batch)
            rec_node_pos = rec_node_pos + coord_noise
            rec_node_pos = remove_mean_batch(rec_node_pos, rec_node_batch)

        return rec_node_attr, rec_node_pos

    def _maybe_perturb_lig_translation_condition(
            self,
            lig_node_feat,
            lig_coord_centered,
            lig_node_batch,
    ):
        if (not self.training) or (self.training_stage != 1):
            return lig_node_feat, lig_coord_centered

        if self.translation_lig_feat_dropout > 0.0:
            lig_node_feat = self._maybe_dropout_feat(
                lig_node_feat, self.translation_lig_feat_dropout
            )

        if self.translation_lig_coord_noise_std > 0.0:
            coord_noise = (
                    torch.randn_like(lig_coord_centered) * self.translation_lig_coord_noise_std
            )
            coord_noise = remove_mean_batch(coord_noise, lig_node_batch)
            lig_coord_centered = lig_coord_centered + coord_noise
            lig_coord_centered = remove_mean_batch(lig_coord_centered, lig_node_batch)

        return lig_node_feat, lig_coord_centered

    def _select_local_rec_nodes(
            self,
            rec_node_attr,
            rec_node_pos,
            rec_node_batch,
            center,  # [B,3]
            radius,
            topk,
    ):
        if rec_node_pos.numel() == 0:
            return rec_node_attr, rec_node_pos, rec_node_batch

        keep_mask = torch.zeros(
            rec_node_pos.size(0),
            dtype=torch.bool,
            device=rec_node_pos.device,
        )

        num_graphs = int(rec_node_batch.max().item()) + 1
        for g in range(num_graphs):
            mask_g = (rec_node_batch == g)
            if not mask_g.any():
                continue

            pos_g = rec_node_pos[mask_g]
            dist_g = (pos_g - center[g].unsqueeze(0)).norm(dim=-1)

            local_mask_g = dist_g <= radius

            if topk is not None and topk > 0:
                k = min(int(topk), dist_g.numel())
                idx = torch.topk(dist_g, k=k, largest=False).indices
                topk_mask_g = torch.zeros_like(local_mask_g)
                topk_mask_g[idx] = True
                local_mask_g = local_mask_g | topk_mask_g

            keep_mask[mask_g] = local_mask_g

        # 极端 fallback
        if not keep_mask.any():
            return rec_node_attr, rec_node_pos, rec_node_batch

        return (
            rec_node_attr[keep_mask],
            rec_node_pos[keep_mask],
            rec_node_batch[keep_mask],
        )

    def generate_end_point(
            self,
            lig,
            rec,
            using_lig_node_edge_embedding_noise,
            encoder_sample=True,
            only_for_reconstruction=False,
    ):

        def maybe_detach(tensor):
            return tensor.detach() if self.training_stage != 1 else tensor

        # ========== Node & Halfedge embedding ==========
        lig_node_0 = self.lig_node_embedding(
            lig['lig_node_real']['0'],
            using_lig_node_edge_embedding_noise
        )
        lig_halfedge_0 = self.lig_edge_embedding(
            lig['lig_halfedge_real']['0'],
            using_lig_node_edge_embedding_noise
        )

        lig_node_0 = self._maybe_dropout_feat(
            lig_node_0, self.lig_node_feature_dropout
        )
        lig_halfedge_0 = self._maybe_dropout_feat(
            lig_halfedge_0, self.lig_edge_feature_dropout
        )

        lig['lig_node'] = {'0': maybe_detach(lig_node_0)}
        lig['lig_halfedge'] = {'0': maybe_detach(lig_halfedge_0)}

        # ========== Graph Connectivity  ==========
        lig['edge_index'] = torch.cat(
            [lig['halfedge_index'],
             lig['halfedge_index'].flip(0)], dim=1
        )

        lig_edge_0 = torch.cat(
            [lig['lig_halfedge']['0'], lig['lig_halfedge']['0']], dim=0
        )

        lig['mask']['lig_edge'] = torch.cat(
            [lig['mask']['lig_halfedge'], lig['mask']['lig_halfedge']], dim=0
        )

        # ========== Encode to latent ==========
        lig_coord_0_clean = lig['lig_coord']['0']

        lig_coord_0_encode = lig['lig_coord'].get('0_noisy', lig_coord_0_clean)

        lig_coord_0_centered_clean, lig_translation_0_abs = split_lig_coord(
            lig_coord_0_clean,
            lig['mask']['lig_coord']
        )

        lig_coord_0_centered_encode, _ = split_lig_coord(
            lig_coord_0_encode,
            lig['mask']['lig_coord']
        )

        if not only_for_reconstruction:
            rec_anchor_0 = self._compute_pocket_anchor(
                rec['rec_coord']['0'],
                rec['mask']['rec_node'],
            )
            lig['lig_coord']['0_centered'] = lig_coord_0_centered_clean
            lig.setdefault('lig_translation', {})
            lig['lig_translation']['0'] = lig_translation_0_abs - rec_anchor_0
        else:
            lig['lig_coord']['0_centered_encode'] = lig_coord_0_centered_encode
            lig.setdefault('lig_translation', {})
            lig['lig_translation']['0'] = lig_translation_0_abs

        enc_out = self.lig_autoencoder.encode(
            lig,
            lig_coord_0_centered_encode,
            lig_edge_0,
            sample=encoder_sample,
        )

        lig['lig_coord']['z_centered'] = maybe_detach(enc_out['z_coord'])
        lig['lig_node']['z'] = maybe_detach(enc_out['z_node'])
        lig['lig_halfedge']['z'] = maybe_detach(enc_out['z_halfedge'])

        lig = self._maybe_apply_stage1_latent_robustness(lig)

        if self.training_stage == 1:
            lig['lig_edge'] = {
                'z': torch.cat([lig['lig_halfedge']['z'],
                                lig['lig_halfedge']['z']], dim=0)
            }
            _lig_coord_T_centered, _lig_node_T, _lig_halfedge_T = \
                self.lig_autoencoder.decode(lig)
            lig['lig_coord']['T_centered'] = maybe_detach(_lig_coord_T_centered)
            lig['lig_node']['T'] = maybe_detach(_lig_node_T)
            lig['lig_halfedge']['T'] = maybe_detach(_lig_halfedge_T)

        return lig, enc_out['posterior']

    def calculate_score(
            self,
            lig,
            rec,
            sig,
            lig_t,
            rec_t,
            sample_t,
            using_lig_node_edge_embedding_noise,
            using_score_interpolation=False,
            guidance=None,
            _sigma_max=None,
    ):
        denoised, _, _ = self.forward(
            lig=lig,
            rec=rec,
            sigmas=sig,
            sample_t=sample_t,
            lig_t=lig_t,
            rec_t=rec_t,
            using_lig_node_edge_embedding_noise=using_lig_node_edge_embedding_noise
        )

        # Clean information and unnormalized
        del (
            lig['lig_edge']['T'],

            lig_t['lig_node']['t_rescaled'],
            lig_t['lig_halfedge']['t_rescaled'],
            lig_t['lig_coord']['t_centered_rescaled'],
            lig_t['lig_translation']['t_rescaled'],
            lig_t['lig_edge'],

            rec['mask']['rec_edge'],
            rec['edge_index'],

            rec_t['rec_chi_delta']['t_rescaled'],
            rec_t['rec_backbone_rotation_delta']['t_rescaled'],
            rec_t['rec_backbone_translation_delta']['t_rescaled'],
            rec_t['rec_backbone_rotation'],
            rec_t['rec_backbone_translation'],
            rec_t['rec_coord'],

            denoised['lig_coord'],
            denoised['rec_coord']
        )

        d_cat_cur, temp = self.score_interpolation(
            cat_logits=denoised,
            x_cat_emb_t=lig_t,
            sigma=sig,
            lig=lig,
            guidance=guidance,
            _sigma_max=_sigma_max,
        )

        if using_score_interpolation:
            denoised['lig_node'] = d_cat_cur['lig_node']
            denoised['lig_halfedge'] = d_cat_cur['lig_halfedge']
        else:
            denoised['lig_node'] = temp['lig_node']
            denoised['lig_halfedge'] = temp['lig_halfedge']

        return denoised

    def _sigma_slope_from_master(self, key):
        if not self.use_per_key_sigma:
            return self.sigma_max.new_tensor(1.0)

        master_min = self._get_sigma_bound(self.master_sigma_key, "sigma_min")
        master_max = self._get_sigma_bound(self.master_sigma_key, "sigma_max")
        key_min = self._get_sigma_bound(key, "sigma_min")
        key_max = self._get_sigma_bound(key, "sigma_max")

        return (key_max - key_min) / (master_max - master_min + 1e-12)

    def compute_d_and_gt2(
            self,
            _lig_t,
            _poc_t,
            _lig_T,
            _poc_T,
            _denoised,
            _sigma,
            stochastic,
            guidance,
            include_discrete=True,
            stochastic_keys=None,
    ):
        d, gt2 = {}, {}

        keys_cont_coords = [
            'lig_coord',
            'lig_translation',
            'rec_chi_delta',
            'rec_backbone_rotation_delta',
            'rec_backbone_translation_delta'
        ]
        if include_discrete:
            keys_cont_coords = [
                'lig_coord',
                'lig_translation',
                'lig_node',
                'lig_halfedge',
                'rec_chi_delta',
                'rec_backbone_rotation_delta',
                'rec_backbone_translation_delta'
            ]

        key_map = {
            'lig_coord': 'lig_coord',
            'lig_translation': 'lig_translation',
            'lig_node': 'lig_node',
            'lig_halfedge': 'lig_halfedge',
            'rec_chi_delta': 'rec_chi',
            'rec_backbone_rotation_delta': 'rec_backbone_r',
            'rec_backbone_translation_delta': 'rec_backbone_t',
        }

        for key in keys_cont_coords:
            if 'lig' in key:
                x_t = _lig_t[key]['t'].to(torch.float64) if key != 'lig_coord' \
                    else _lig_t[key]['t_centered'].to(torch.float64)
                x_T = _lig_T[key]['T'].to(torch.float64) if key != 'lig_coord' \
                    else _lig_T[key]['T_centered'].to(torch.float64)
            else:
                x_t = _poc_t[key]['t'].to(torch.float64)
                x_T = _poc_T[key]['T'].to(torch.float64)

            use_stochastic = stochastic
            if stochastic_keys is not None:
                use_stochastic = key in stochastic_keys

            d_k, gt2_k = to_d(
                x=x_t,
                sigma=self._sigma_from_master(
                    key_map[key], _sigma.to(torch.float64)
                ),
                denoised=_denoised[key].to(torch.float64) if key != 'lig_coord'
                else _denoised["lig_coord_centered"].to(torch.float64),
                x_T=x_T,
                sigma_max=self._get_sigma_bound(
                    key_map[key], "sigma_max"
                ).to(x_t.device, torch.float64),
                w=guidance,
                stochastic=use_stochastic,
                wrapped=(key == 'rec_chi_delta'),
                k=_poc_T["chi_k"].view(-1, 4) if key == 'rec_chi_delta' else None,
                chi_mask=_poc_T["mask"]["rec_chi"] if key == 'rec_chi_delta' else None,
            )

            alpha_k = self._sigma_slope_from_master(key_map[key])
            d_k = d_k * alpha_k
            if gt2_k is not None:
                gt2_k = gt2_k * alpha_k
            d[key], gt2[key] = d_k, gt2_k

        if not self.enable_rec_sidechain:
            d["rec_chi_delta"] = torch.zeros_like(d["rec_chi_delta"])
            if gt2["rec_chi_delta"] is not None:
                gt2["rec_chi_delta"] = torch.zeros_like(gt2["rec_chi_delta"])

        if not self.enable_rec_backbone:
            for key in (
                    "rec_backbone_rotation_delta",
                    "rec_backbone_translation_delta",
            ):
                d[key] = torch.zeros_like(d[key])
                if gt2[key] is not None:
                    gt2[key] = torch.zeros_like(gt2[key])


        return d, gt2

    @torch.no_grad()
    def sample_heun(
            self,
            ligand: dict,
            pocket: dict,
            n_chain_steps_in_one_molecule_to_save: int,
            n_samples_to_keep_chain: int,
            sigmas: torch.Tensor,
            churn_step_ratio: float,
            guidance,

            use_2nd_order_correction: bool,
            deterministic_Heun: bool,
            progress: bool = True,
            return_all_steps: bool = False,
    ):

        ligand_t, pocket_t = set_time_state_from_T(ligand, pocket)

        if return_all_steps and n_samples_to_keep_chain <= 0:
            raise ValueError("return_all_steps requires n_samples_to_keep_chain > 0")

        if return_all_steps:
            n_chain_steps_in_one_molecule_to_save = len(sigmas)

        if n_samples_to_keep_chain > 0:
            chains = {
                'lig_node_real': torch.zeros(
                    (n_chain_steps_in_one_molecule_to_save,
                     ligand['node_size'][:n_samples_to_keep_chain].sum().item()), device=sigmas.device
                ),
                'lig_halfedge_real': torch.zeros(
                    (n_chain_steps_in_one_molecule_to_save,
                     ligand['halfedge_size'][:n_samples_to_keep_chain].sum().item()), device=sigmas.device
                ),
                'lig_coord': torch.zeros(
                    (n_chain_steps_in_one_molecule_to_save,) +
                    ligand['lig_coord']['T_centered'][
                    :ligand['node_size'][:n_samples_to_keep_chain].sum().item()].size(),
                    device=sigmas.device,
                ),
                'rec_coord': torch.zeros(
                    (n_chain_steps_in_one_molecule_to_save,) +
                    pocket['rec_coord']['T'][:pocket['node_size'][:n_samples_to_keep_chain].sum().item()].size(),
                    device=sigmas.device,
                ),
            }
            return_frames = np.trunc(
                np.linspace(0, len(sigmas) - 1, n_chain_steps_in_one_molecule_to_save, endpoint=False)
            ).astype(np.int64)

        s_in = ligand['node_size'].new_ones([ligand['node_size'].shape[0]]).to(sigmas.device)
        indices = range(len(sigmas) - 1)

        if return_all_steps:
            initial_denoised = self.calculate_score(
                lig=ligand,
                rec=pocket,
                lig_t=ligand_t,
                rec_t=pocket_t,
                sig=sigmas[0] * s_in,
                sample_t=False,
                using_lig_node_edge_embedding_noise=False,
                using_score_interpolation=False,
            )

            n_lig = int(
                ligand["node_size"][:n_samples_to_keep_chain].sum().item()
            )
            n_edge = int(
                ligand["halfedge_size"][:n_samples_to_keep_chain].sum().item()
            )
            n_rec = int(
                pocket["node_size"][:n_samples_to_keep_chain].sum().item()
            )

            initial_probs = self.score_interpolation(
                cat_logits=initial_denoised,
                x_cat_emb_t=ligand_t,
                sigma=sigmas[0] * s_in,
                lig=ligand,
                return_probs=True,
            )

            chains["lig_node_real"][0] = initial_probs[
                                             "lig_node_real"
                                         ][:n_lig].argmax(dim=1)

            chains["lig_halfedge_real"][0] = initial_probs[
                                                 "lig_halfedge_real"
                                             ][:n_edge].argmax(dim=1)

            std = self.scale_coord_std.to(
                device=ligand_t["lig_coord"]["t_centered"].device
            )

            rec_initial = pocket["rec_coord"]["T"][:n_rec].float() * std
            rec_batch = pocket["mask"]["rec_node"][:n_rec]
            rec_anchor = self._compute_pocket_anchor(rec_initial, rec_batch)

            lig_initial = self._compose_lig_coord_from_rel(
                ligand_t["lig_coord"]["t_centered"][:n_lig].float() * std,
                ligand_t["lig_translation"]["t"][
                :n_samples_to_keep_chain
                ].float() * std,
                ligand["mask"]["lig_coord"][:n_lig],
                rec_anchor,
            )

            chains["lig_coord"][0] = lig_initial
            chains["rec_coord"][0] = rec_initial

        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        if use_2nd_order_correction:
            assert 0.0 <= churn_step_ratio < 1.0, "churn_step_ratio must be in [0,1)."

        # ---------- main loop ----------
        for i in indices:
            if use_2nd_order_correction:
                if deterministic_Heun:
                    _sigma = sigmas[i] * s_in

                    denoised = self.calculate_score(
                        lig=ligand,
                        rec=pocket,
                        lig_t=ligand_t,
                        rec_t=pocket_t,
                        sig=_sigma,
                        sample_t=False,
                        using_lig_node_edge_embedding_noise=False,
                        using_score_interpolation=False,
                    )

                    d1, _ = self.compute_d_and_gt2(
                        _lig_t=ligand_t,
                        _poc_t=pocket_t,
                        _lig_T=ligand,
                        _poc_T=pocket,
                        _denoised=denoised,
                        _sigma=sigmas[i],
                        stochastic=False,
                        guidance=guidance,
                        include_discrete=True,  # 2阶时离散量进 to_d
                    )

                    dt = sigmas[i + 1] - sigmas[i]

                    if sigmas[i + 1] == 0:
                        ligand_t, pocket_t = apply_dt_update(
                            _lig_t=ligand_t,
                            _rec_t=pocket_t,
                            _lig=ligand,
                            d=d1,
                            dt=dt,
                            stochastic=False,
                            k=pocket["chi_k"].view(-1, 4)
                        )
                    else:
                        ligand_t_euler = copy.deepcopy(ligand_t)
                        pocket_t_euler = copy.deepcopy(pocket_t)

                        ligand_t_euler, pocket_t_euler = apply_dt_update(
                            _lig_t=ligand_t_euler,
                            _rec_t=pocket_t_euler,
                            _lig=ligand,
                            d=d1,
                            dt=dt,
                            stochastic=False,
                            k=pocket["chi_k"].view(-1, 4)
                        )

                        _sigma_next = sigmas[i + 1] * s_in
                        denoised_2 = self.calculate_score(
                            lig=ligand,
                            rec=pocket,
                            lig_t=ligand_t_euler,
                            rec_t=pocket_t_euler,
                            sig=_sigma_next,
                            sample_t=False,
                            using_lig_node_edge_embedding_noise=False,
                            using_score_interpolation=False,
                        )

                        d2, _ = self.compute_d_and_gt2(
                            _lig_t=ligand_t_euler,
                            _poc_t=pocket_t_euler,
                            _lig_T=ligand,
                            _poc_T=pocket,
                            _denoised=denoised_2,
                            _sigma=sigmas[i + 1],
                            stochastic=False,
                            guidance=guidance,
                            include_discrete=True,  # 2阶时离散量进 to_d
                        )

                        d = {k: 0.5 * (d1[k] + d2[k]) for k in d1.keys()}

                        ligand_t, pocket_t = apply_dt_update(
                            _lig_t=ligand_t,
                            _rec_t=pocket_t,
                            _lig=ligand,
                            d=d,
                            dt=dt,
                            stochastic=False,
                            k=pocket["chi_k"].view(-1, 4)
                        )

                else:
                    sigma_hat = (
                                        sigmas[i + 1].to(torch.float64) - sigmas[i].to(torch.float64)
                                ) * churn_step_ratio + sigmas[i].to(torch.float64)
                    _sigma = sigmas[i] * s_in

                    # not lig_node and lig_edge
                    stochastic_keys = {
                        "lig_coord",
                        "rec_chi_delta",
                        "rec_backbone_rotation_delta",
                        "rec_backbone_translation_delta",
                        "lig_translation",
                        # "lig_node",
                        # 'lig_halfedge'
                    }

                    denoised = self.calculate_score(
                        lig=ligand,
                        rec=pocket,
                        lig_t=ligand_t,
                        rec_t=pocket_t,
                        sig=_sigma,
                        sample_t=False,
                        using_lig_node_edge_embedding_noise=False,
                        using_score_interpolation=False,
                    )

                    d_1, gt2_1 = self.compute_d_and_gt2(
                        _lig_t=ligand_t,
                        _poc_t=pocket_t,
                        _lig_T=ligand,
                        _poc_T=pocket,
                        _denoised=denoised,
                        _sigma=sigmas[i],
                        stochastic=True,
                        guidance=guidance,
                        include_discrete=True,
                        stochastic_keys=stochastic_keys,
                    )

                    dt1 = sigma_hat - sigmas[i]

                    ligand_t, pocket_t = apply_dt_update(
                        _lig_t=ligand_t,
                        _rec_t=pocket_t,
                        _lig=ligand,
                        d=d_1,
                        dt=dt1,
                        gt2=gt2_1,
                        stochastic=True,
                        k=pocket["chi_k"].view(-1, 4),
                        noise_keys=stochastic_keys,
                    )

                    # 2) evaluate at sigma_hat, build drift d on [t_{i-1}, t_i - s(...)]
                    _sigma_hat = sigma_hat.to(ligand_t['lig_coord']['t_centered'].dtype) * s_in

                    denoised = self.calculate_score(
                        lig=ligand,
                        rec=pocket,
                        lig_t=ligand_t,
                        rec_t=pocket_t,
                        sig=_sigma_hat,
                        sample_t=False,
                        using_lig_node_edge_embedding_noise=False,
                        using_score_interpolation=False,
                    )

                    d_mid, _ = self.compute_d_and_gt2(
                        _lig_t=ligand_t,
                        _poc_t=pocket_t,
                        _lig_T=ligand,
                        _poc_T=pocket,
                        _denoised=denoised,
                        _sigma=sigma_hat,
                        stochastic=False,
                        guidance=guidance,
                        stochastic_keys=stochastic_keys,
                    )

                    dt2 = sigmas[i + 1] - sigma_hat

                    if sigmas[i + 1] == 0:
                        ligand_t, pocket_t = apply_dt_update(
                            _lig_t=ligand_t,
                            _rec_t=pocket_t,
                            _lig=ligand,
                            d=d_mid,
                            dt=dt2,
                            stochastic=False,
                            k=pocket["chi_k"].view(-1, 4),
                            noise_keys=stochastic_keys,
                        )
                    else:
                        ligand_t2 = copy.deepcopy(ligand_t)
                        pocket_t2 = copy.deepcopy(pocket_t)
                        ligand_t2, pocket_t2 = apply_dt_update(
                            _lig_t=ligand_t2,
                            _rec_t=pocket_t2,
                            _lig=ligand,
                            d=d_mid,
                            dt=dt2,
                            stochastic=False,
                            k=pocket["chi_k"].view(-1, 4),
                            noise_keys=stochastic_keys,
                        )

                        _sigma_i1 = sigmas[i + 1] * s_in

                        denoised_2 = self.calculate_score(
                            lig=ligand,
                            rec=pocket,
                            lig_t=ligand_t2,
                            rec_t=pocket_t2,
                            sig=_sigma_i1,
                            sample_t=False,
                            using_lig_node_edge_embedding_noise=False,
                            using_score_interpolation=False,
                        )

                        d_2, _ = self.compute_d_and_gt2(
                            _lig_t=ligand_t2,
                            _poc_t=pocket_t2,
                            _lig_T=ligand,
                            _poc_T=pocket,
                            _denoised=denoised_2,
                            _sigma=sigmas[i + 1],
                            stochastic=False,
                            guidance=guidance,
                            stochastic_keys=stochastic_keys,
                        )

                        d_prime = {key: (d_mid[key] + d_2[key]) / 2 for key in d_2.keys()}

                        ligand_t, pocket_t = apply_dt_update(
                            _lig_t=ligand_t,
                            _rec_t=pocket_t,
                            _lig=ligand,
                            d=d_prime,
                            dt=dt2,
                            stochastic=False,
                            k=pocket["chi_k"].view(-1, 4),
                            noise_keys=stochastic_keys,
                        )

                        # Clean information
                        del ligand_t2, pocket_t2
            else:
                # 1st-order deterministic step
                _sigma = sigmas[i] * s_in

                denoised = self.calculate_score(
                    lig=ligand,
                    rec=pocket,
                    lig_t=ligand_t,
                    rec_t=pocket_t,
                    sig=_sigma,
                    sample_t=False,
                    using_lig_node_edge_embedding_noise=False,
                    using_score_interpolation=True,
                    guidance=guidance,
                    _sigma_max=self.sigma_max,
                )

                d, _ = self.compute_d_and_gt2(
                    _lig_t=ligand_t,
                    _poc_t=pocket_t,
                    _lig_T=ligand,
                    _poc_T=pocket,
                    _denoised=denoised,
                    _sigma=sigmas[i],
                    stochastic=False,
                    guidance=guidance,
                    include_discrete=False,
                )

                alpha_node = self._sigma_slope_from_master("lig_node").to(
                    denoised['lig_node'].device, denoised['lig_node'].dtype
                )
                alpha_edge = self._sigma_slope_from_master("lig_halfedge").to(
                    denoised['lig_halfedge'].device, denoised['lig_halfedge'].dtype
                )

                d['lig_node'] = denoised['lig_node'] * alpha_node
                d['lig_halfedge'] = denoised['lig_halfedge'] * alpha_edge

                dt = sigmas[i + 1] - sigmas[i]
                ligand_t, pocket_t = apply_dt_update(
                    _lig_t=ligand_t,
                    _rec_t=pocket_t,
                    _lig=ligand,
                    d=d,
                    dt=dt,
                    stochastic=False,
                    k=pocket["chi_k"].view(-1, 4)
                )

            if n_samples_to_keep_chain > 0:
                if return_all_steps or i in return_frames:
                    write_index = i + 1 if return_all_steps else int(
                        np.where(return_frames == i)[0][0]
                    )

                    if return_all_steps and i < len(sigmas) - 2:
                        frame_sigma = sigmas[i + 1] * s_in
                        frame_denoised = self.calculate_score(
                            lig=ligand,
                            rec=pocket,
                            lig_t=copy.deepcopy(ligand_t),
                            rec_t=copy.deepcopy(pocket_t),
                            sig=frame_sigma,
                            sample_t=False,
                            using_lig_node_edge_embedding_noise=False,
                            using_score_interpolation=False,
                        )
                    else:
                        frame_sigma = _sigma
                        frame_denoised = denoised

                    probs = self.score_interpolation(
                        cat_logits=frame_denoised,
                        x_cat_emb_t=ligand_t,
                        sigma=frame_sigma,
                        lig=ligand,
                        return_probs=True,
                    )

                    _lig_node_real = torch.argmax(
                        probs['lig_node_real'][
                        :ligand['node_size'][:n_samples_to_keep_chain].sum().item()
                        ], dim=1
                    )
                    _lig_halfedge_real = torch.argmax(
                        probs['lig_halfedge_real'][
                        :ligand['halfedge_size'][:n_samples_to_keep_chain].sum().item()
                        ], dim=1
                    )

                    std = self.scale_coord_std.to(ligand_t['lig_coord']['t_centered'].device)

                    _rec_chi_delta_t = modulo_with_wrapped_range(
                        pocket_t["rec_chi_delta"]["t"][
                        :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()],
                        pocket["chi_k"].view(-1, 4)[
                        :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()]  # [R,4]
                    )
                    _rec_chi_real_t = modulo_with_wrapped_range(
                        pocket["rec_chi_real"]["T"][
                        :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()] + _rec_chi_delta_t,
                        pocket["chi_k"].view(-1, 4)[
                        :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()]
                    )
                    _rec_backbone_rotation_t = so3_exp_map(
                        pocket_t["rec_backbone_rotation_delta"]['t'][
                        :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()]) @ \
                                               pocket["rec_backbone_rotation"][
                                                   'T'][
                                               :pocket['num_residue'][
                                                :n_samples_to_keep_chain].sum().item()]  # [N_res,3,3]
                    _rec_backbone_translation_t = pocket["rec_backbone_translation"]['T'][
                                                  :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()] + \
                                                  pocket_t["rec_backbone_translation_delta"]['t'][
                                                  :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()]
                    _X_torsion = set_chis(
                        num_residue=pocket['num_residue'][:n_samples_to_keep_chain],
                        atom_name=pocket['atom_type'][
                                  :pocket['node_size'][:n_samples_to_keep_chain].sum().item()],  # [N_atom]
                        atom2residue=pocket['atom2residue'][
                                     :pocket['node_size'][:n_samples_to_keep_chain].sum().item()],  # [N_atom]
                        residue_type=pocket['residue_type'][
                                     :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()],  # [R]
                        atom14index=pocket['atom14index'][
                                    :pocket['node_size'][:n_samples_to_keep_chain].sum().item()],  # [N_atom]
                        node_position=pocket['rec_coord']['T'][
                                      :pocket['node_size'][:n_samples_to_keep_chain].sum().item()],

                        cur_chis=pocket['rec_chi_real']['T'][
                                 :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()],  # apo χ
                        chis=_rec_chi_real_t,
                        k=pocket["chi_k"].view(-1, 4)[
                          :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()],
                    )
                    _rec_coord = apply_frames_to_coords(
                        X_torsion=_X_torsion,
                        RT=pocket["rec_backbone_rotation"]['T'][
                           :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()],
                        # [R,3,3]  apo backbone frame
                        tT=pocket["rec_backbone_translation"]['T'][
                           :pocket['num_residue'][:n_samples_to_keep_chain].sum().item()],  # [R,3]
                        Rt=_rec_backbone_rotation_t,  # [R,3,3]
                        tt=_rec_backbone_translation_t,  # [R,3]
                        atom2residue=pocket['atom2residue'][
                                     :pocket['node_size'][:n_samples_to_keep_chain].sum().item()],
                    )
                    _rec_coord = (_rec_coord.float() * std)

                    _lig_coord_centered = ligand_t['lig_coord']['t_centered'][
                                          :ligand['node_size'][:n_samples_to_keep_chain].sum().item()
                                          ].float() * std

                    _lig_translation = ligand_t['lig_translation']['t'][
                                       :n_samples_to_keep_chain
                                       ].float() * std

                    _rec_batch = pocket["mask"]["rec_node"][
                                 :pocket['node_size'][:n_samples_to_keep_chain].sum().item()
                                 ]

                    _rec_anchor_t = self._compute_pocket_anchor(_rec_coord, _rec_batch)

                    _lig_coord = self._compose_lig_coord_from_rel(
                        _lig_coord_centered,
                        _lig_translation,
                        ligand["mask"]["lig_coord"][
                        :ligand['node_size'][:n_samples_to_keep_chain].sum().item()
                        ],
                        _rec_anchor_t,
                    )

                    chains['lig_node_real'][write_index] = _lig_node_real
                    chains['lig_halfedge_real'][write_index] = _lig_halfedge_real
                    chains['lig_coord'][write_index] = _lig_coord
                    chains['rec_coord'][write_index] = _rec_coord

        # ---------- final categorical decoding ----------
        _sigma_last = sigmas[:-1][-1] * s_in

        denoised, _, _ = self.forward(
            ligand,
            pocket,
            _sigma_last,
            lig_t=ligand_t,
            rec_t=pocket_t,
            sample_t=False,
            using_lig_node_edge_embedding_noise=False
        )

        del (
            ligand['lig_edge']['T'],

            ligand_t['lig_node']['t_rescaled'],
            ligand_t['lig_halfedge']['t_rescaled'],
            ligand_t['lig_coord']['t_centered_rescaled'],
            ligand_t['lig_translation']['t_rescaled'],
            ligand_t['lig_edge'],

            pocket['mask']['rec_edge'],
            pocket['edge_index'],

            pocket_t['rec_chi_delta']['t_rescaled'],
            pocket_t['rec_backbone_rotation_delta']['t_rescaled'],
            pocket_t['rec_backbone_translation_delta']['t_rescaled'],
            pocket_t['rec_backbone_rotation'],
            pocket_t['rec_backbone_translation'],
            pocket_t['rec_coord'],

            denoised['lig_coord'],
            denoised['rec_coord']
        )

        probs = self.score_interpolation(
            cat_logits=denoised,
            x_cat_emb_t=ligand_t,
            sigma=_sigma_last,
            lig=ligand,
            return_probs=True
        )

        ligand_t['lig_node_real'] = {
            "t": torch.argmax(
                probs['lig_node_real'], dim=1)
        }

        ligand_t['lig_halfedge_real'] = {
            "t": torch.argmax(
                probs['lig_halfedge_real'], dim=1)
        }

        del ligand_t['lig_node'], ligand_t['lig_halfedge']

        rec_chi_delta_t = modulo_with_wrapped_range(
            pocket_t["rec_chi_delta"]["t"],
            pocket["chi_k"].view(-1, 4)  # [R,4]
        )
        rec_chi_real_t = modulo_with_wrapped_range(
            pocket["rec_chi_real"]["T"] + rec_chi_delta_t,
            pocket["chi_k"].view(-1, 4)  # [R,4]
        )
        rec_backbone_rotation_t = so3_exp_map(
            pocket_t["rec_backbone_rotation_delta"]['t']) @ pocket["rec_backbone_rotation"]['T']  # [N_res,3,3]
        rec_backbone_translation_t = pocket["rec_backbone_translation"]['T'] + \
                                     pocket_t["rec_backbone_translation_delta"]['t']
        X_torsion = set_chis(
            num_residue=pocket['num_residue'],  #
            atom_name=pocket['atom_type'],  # [N_atom]
            atom2residue=pocket['atom2residue'],  # [N_atom]
            residue_type=pocket['residue_type'],  # [R]
            atom14index=pocket['atom14index'],  # [N_atom]
            node_position=pocket['rec_coord']['T'],
            cur_chis=pocket['rec_chi_real']['T'],  # apo χ
            chis=rec_chi_real_t,
            k=pocket["chi_k"].view(-1, 4),
        )
        pocket_t['rec_coord'] = {
            "t": apply_frames_to_coords(
                X_torsion=X_torsion,
                RT=pocket["rec_backbone_rotation"]['T'],  # [R,3,3]  apo backbone frame
                tT=pocket["rec_backbone_translation"]['T'],  # [R,3]
                Rt=rec_backbone_rotation_t,  # [R,3,3]
                tt=rec_backbone_translation_t,  # [R,3]
                atom2residue=pocket['atom2residue'],
            )  # [N_atom,3]
        }

        # assert self.scale_coords_method == 'using_variance'
        std = self.scale_coord_std.to(ligand_t['lig_coord']['t_centered'].device)
        ligand_t['lig_coord']['t_centered'] = ligand_t['lig_coord']['t_centered'].float() * std
        ligand_t['lig_translation']['t'] = ligand_t['lig_translation']['t'].float() * std

        pocket_t['rec_coord']['t'] = (pocket_t['rec_coord']['t'].float() * std)

        rec_anchor_t = self._compute_pocket_anchor(
            pocket_t['rec_coord']['t'],
            pocket["mask"]["rec_node"],
        )

        ligand_t['lig_coord']['t'] = self._compose_lig_coord_from_rel(
            ligand_t['lig_coord']['t_centered'],
            ligand_t['lig_translation']['t'],
            ligand["mask"]["lig_coord"],
            rec_anchor_t,
        )

        if n_samples_to_keep_chain:
            chains['lig_node_real'][-1] = ligand_t['lig_node_real']["t"][
                                          :ligand['node_size'][:n_samples_to_keep_chain].sum().item()]
            chains['lig_halfedge_real'][-1] = ligand_t['lig_halfedge_real']["t"][
                                              :ligand['halfedge_size'][:n_samples_to_keep_chain].sum().item()]
            chains['lig_coord'][-1] = ligand_t['lig_coord']['t'][
                                      :ligand['node_size'][:n_samples_to_keep_chain].sum().item()]
            chains['rec_coord'][-1] = pocket_t['rec_coord']['t'][
                                      :pocket['node_size'][:n_samples_to_keep_chain].sum().item()]
            chains = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in chains.items()}
            return ligand_t, pocket_t, chains
        else:
            return ligand_t, pocket_t, None

    @torch.no_grad()
    def sample_given_pocket(
            self,
            val_lig,
            val_rec,
            n_chain_steps_in_one_molecule_to_save,
            n_samples_to_keep_chain,
            sampling_steps,
            churn_step_ratio,
            rho,
            guidance,
            use_2nd_order_correction,
            deterministic_Heun,

            return_all_steps: bool = False,
    ):
        sigmas = get_sigmas_karras(
            sampling_steps,
            self.sigma_min,
            self.sigma_max - 1e-4,
            rho
        )

        assert_mean_zero_with_mask(val_lig['lig_coord']['z_centered'],
                                   val_lig['mask']['lig_coord'])

        val_lig['lig_edge'] = {
            'z': torch.cat([val_lig['lig_halfedge']['z'],
                            val_lig['lig_halfedge']['z']], dim=0)
        }
        _lig_coord_T, _lig_node_T, _lig_halfedge_T = \
            self.lig_autoencoder.decode(val_lig)
        val_lig['lig_coord']['T_centered'] = _lig_coord_T
        val_lig['lig_node']['T'] = _lig_node_T
        val_lig['lig_halfedge']['T'] = _lig_halfedge_T

        rec_node_attr = self.rec_node_embedding(val_rec['rec_node']['T'])

        rec_node_pos = val_rec['rec_coord']['T']
        rec_node_R = val_rec['rec_backbone_rotation']['T'].index_select(
            0, val_rec['atom2residue'].long()
        )

        rec_node_attr = self.rec_trans_ipa(
            rec_node_attr,
            rec_node_pos,
            rec_node_R,
            batch=val_rec['mask']['rec_node'],
        )

        lig_translation_T, _ = self._predict_translation_T(
            lig_node_feat=val_lig['lig_node']['T'],
            lig_coord_centered=val_lig['lig_coord']['T_centered'],
            lig_node_batch=val_lig['mask']['lig_node'],
            rec_node_attr=rec_node_attr,
            rec_node_pos=val_rec['rec_coord']['T'],
            rec_node_batch=val_rec['mask']['rec_node'],
        )

        _mean = scatter_mean(val_rec['rec_coord']['T'], val_rec['mask']['rec_node'], dim=0)
        assert _mean.abs().max() < 1e-3, f"Mean is not zero: {_mean.abs().max().item()}"

        val_lig['lig_translation'] = {
            'T': lig_translation_T
        }

        # Denoised
        ligand, pocket, chains = self.sample_heun(
            ligand=val_lig,
            pocket=val_rec,
            n_chain_steps_in_one_molecule_to_save=n_chain_steps_in_one_molecule_to_save,
            n_samples_to_keep_chain=n_samples_to_keep_chain,
            sigmas=sigmas,
            churn_step_ratio=churn_step_ratio,
            guidance=guidance,
            use_2nd_order_correction=use_2nd_order_correction,
            deterministic_Heun=deterministic_Heun,
            return_all_steps=return_all_steps,
        )

        assert_mean_zero_with_mask(ligand['lig_coord']['t_centered'],
                                   val_lig['mask']['lig_coord'])

        return ligand, pocket, chains

    def score_interpolation(
            self,
            cat_logits,
            x_cat_emb_t,
            sigma,
            lig,
            guidance=None,
            _sigma_max=None,
            return_probs=False,

    ):
        if return_probs:
            # transform logits for categorical features to probabilities
            probs = {
                key: F.softmax(cat_logits[key].to(torch.float64), dim=1)
                for key in cat_logits.keys() if
                key in ['lig_node_real', 'lig_halfedge_real']
            }
            return probs

        def interpolate_emb(key):
            p = F.softmax(cat_logits[key].to(torch.float64), dim=1)
            true_emb = self.lig_node_embedding.get_all_feat_emb().to(torch.float64) if "node" in key \
                else self.lig_edge_embedding.get_all_feat_emb().to(torch.float64)
            return torch.matmul(p, true_emb)

        # take prob-weighted average of normalized ground truth embeddings
        x_cat_emb_0_hat = {
            key: interpolate_emb(key + '_real')
            for key in ['lig_node', 'lig_halfedge']
        }

        # plug interpolated embedding into score function to interpolate score
        # sigma_cat = {key: sigma.index_select(0, lig['mask'][key]) for key in ['lig_node', 'lig_halfedge']}
        sigma_cat = {
            key: self._sigma_from_master(key, sigma.index_select(0, lig['mask'][key]))
            for key in ['lig_node', 'lig_halfedge']
        }

        if guidance is None:
            w_bridge = torch.as_tensor(1.0, dtype=torch.float64, device=sigma.device)
        else:
            w_bridge = guidance
            if not torch.is_tensor(w_bridge):
                w_bridge = torch.as_tensor(w_bridge, dtype=torch.float64, device=sigma.device)
            else:
                w_bridge = w_bridge.to(device=sigma.device, dtype=torch.float64)

        interpolated_score = {}
        for key in ['lig_node', 'lig_halfedge']:
            _x = x_cat_emb_t[key]['t'].to(torch.float64)
            _x_T = lig[key]['T'].to(torch.float64)
            _denoised = x_cat_emb_0_hat[key].to(torch.float64)
            _sigma = sigma_cat[key]

            if self.use_per_key_sigma:
                _sigma_max_key = self._get_sigma_bound(key, "sigma_max").to(_x.device, torch.float64)
            else:
                _sigma_max_key = (_sigma_max if _sigma_max is not None else self.sigma_max).to(_x.device, torch.float64)

            _d, _ = to_d(
                x=_x,
                sigma=_sigma,
                denoised=_denoised,
                x_T=_x_T,
                sigma_max=_sigma_max_key,
                w=w_bridge,
                stochastic=False,
            )
            interpolated_score[key] = _d

        return interpolated_score, x_cat_emb_0_hat
