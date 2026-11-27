import torch
from torch.nn import Linear, ModuleList
from torch_scatter import scatter_mean
import math

from diffusion.nn import (
    GaussianSmearing,
    IPABlock,
    CrossIPABlock,
    NodeBlock,
    EdgeBlock,
    PosUpdateBlock,
    NONLINEARITIES,
    LigTranslationRefineHead,
)
from utils.protein_utils import set_chis, modulo_with_wrapped_range
from utils.general_utils import (
    pairwise_relative_and_distance,
    coord2crossproduct,
    apply_frames_to_coords,
assert_mean_zero_with_mask,
)
from utils.so3 import so3_exp_map, so3_log_map


class EquivariantGraph(torch.nn.Module):
    def __init__(
            self,
            node_dim,
            edge_dim,
            sigma_emb_dim,
            num_blocks,
            use_gate,
            distance_emb_dim,

            lig_lig_distance_cutoff,
            lig_pro_distance_cutoff,
            pro_pro_distance_cutoff,

            act_fn,
            use_protein,
            torsion_in_uv_domain,
            reflection_equiv,
            eps_dist: float = 1e-8,

            max_rotation_step=None,
            max_torsion_step=None,
            max_trans_step=None,

            dynamic_cross_each_block=False,

            enable_rec_sidechain=True,
            enable_rec_backbone=True,
    ):
        super().__init__()

        self.enable_rec_sidechain = enable_rec_sidechain
        self.enable_rec_backbone = enable_rec_backbone
        is_fixed_pocket = (
                not self.enable_rec_backbone
                and not self.enable_rec_sidechain
        )

        self.num_rec_update_blocks = (
            num_blocks - 1 if is_fixed_pocket else num_blocks
        )

        self.num_residue_update_blocks = (
            num_blocks - 2 if is_fixed_pocket else num_blocks
        )
        assert self.num_rec_update_blocks >= 0
        assert self.num_residue_update_blocks >= 0

        self.torsion_in_uv_domain = torsion_in_uv_domain
        self.use_protein = use_protein
        assert (not self.torsion_in_uv_domain) or self.use_protein

        self.reflection_equiv = reflection_equiv
        self.num_blocks = num_blocks
        self.use_gate = use_gate
        self.eps_dist = float(eps_dist)
        self.max_torsion_step = max_torsion_step
        self.max_trans_step = max_trans_step
        self.max_rotation_step = max_rotation_step

        self.dynamic_cross_each_block = dynamic_cross_each_block

        self.lig_lig_distance_cutoff = lig_lig_distance_cutoff
        self.lig_lig_atom_distance_expansion = GaussianSmearing(
            start=0.0,
            stop=lig_lig_distance_cutoff,
            num_gaussians=distance_emb_dim,
        )
        self.lig_lig_atom_distance_expansion = GaussianSmearing(
            start=0.0,
            stop=lig_lig_distance_cutoff,
            num_gaussians=distance_emb_dim,
        )

        if lig_pro_distance_cutoff is not None:
            self.lig_pro_distance_cutoff = lig_pro_distance_cutoff
            self.lig_pro_atom_distance_expansion = GaussianSmearing(
                start=0.0,
                stop=lig_pro_distance_cutoff,
                num_gaussians=distance_emb_dim,
            )
        if pro_pro_distance_cutoff is not None:
            self.pro_pro_distance_cutoff = pro_pro_distance_cutoff
            self.pro_pro_atom_distance_expansion = GaussianSmearing(
                start=0.0,
                stop=pro_pro_distance_cutoff,
                num_gaussians=distance_emb_dim,
            )

        # ========== Ligand blocks ==========
        self.lig_node_blocks = ModuleList()
        self.lig_edge_embs = ModuleList()
        self.lig_edge_blocks = ModuleList()
        self.pos_blocks = ModuleList()

        # ========== Protein blocks ==========
        if self.use_protein:
            self.lig_translation_heads = ModuleList()

            self.lr_edge_embs = ModuleList()
            self.lr_edge_blocks = ModuleList()
            self.rec_node_blocks = ModuleList()
            self.rec_edge_blocks = ModuleList()
            self.rec_edge_embs = ModuleList()

            self.rec_IPA_blocks = ModuleList()
            self.cross_IPA_blocks = ModuleList()

            if self.enable_rec_backbone:
                self.dR_layers = ModuleList([
                    torch.nn.Sequential(
                        Linear(node_dim, node_dim * 2),
                        NONLINEARITIES[act_fn],
                        Linear(node_dim * 2, 3),
                    )
                    for _ in range(self.num_rec_update_blocks)
                ])
                self.dT_layers = ModuleList([
                    torch.nn.Sequential(
                        Linear(node_dim, node_dim * 2),
                        NONLINEARITIES[act_fn],
                        Linear(node_dim * 2, 3),
                    )
                    for _ in range(self.num_rec_update_blocks)
                ])

            if self.enable_rec_sidechain:
                self.torsion_layers = ModuleList([
                    torch.nn.Sequential(
                        Linear(node_dim, node_dim * 2),
                        NONLINEARITIES[act_fn],
                        Linear(node_dim * 2, 4),
                    )
                    for _ in range(self.num_rec_update_blocks)
                ])

            self.residue_to_atom_projs = ModuleList([
                Linear(node_dim, node_dim) for _ in range(self.num_rec_update_blocks - 1)
            ])

            if self.enable_rec_backbone:
                self.res_geom_proj = ModuleList([
                    Linear(node_dim + 4, node_dim)  # 4 = relative_in_local(3) + dist(1)
                    for _ in range(self.num_rec_update_blocks)
                ])
                for proj in self.res_geom_proj:
                    torch.nn.init.zeros_(proj.weight)
                    torch.nn.init.zeros_(proj.bias)


        # ========== build blocks ==========
        for i in range(num_blocks):
            self.lig_node_blocks.append(
                NodeBlock(
                    node_dim=node_dim,
                    edge_dim=edge_dim,
                    sigma_emb_dim=sigma_emb_dim,
                    hidden_dim=node_dim,
                    use_gate=use_gate,
                    act_fn=act_fn,
                    use_protein=use_protein,
                )
            )

            self.lig_edge_embs.append(
                Linear(edge_dim + distance_emb_dim, edge_dim)
            )

            self.lig_edge_blocks.append(
                EdgeBlock(
                    edge_dim=edge_dim,
                    node_dim=node_dim,
                    sigma_emb_dim=sigma_emb_dim,
                    hidden_dim=edge_dim * 2,
                    use_gate=use_gate,
                    act_fn=act_fn,
                    use_protein=use_protein,
                )
            )

            self.pos_blocks.append(
                PosUpdateBlock(
                    node_dim=node_dim,
                    edge_dim=edge_dim,
                    sigma_emb_dim=sigma_emb_dim,
                    distance_emb_dim=distance_emb_dim,
                    hidden_dim=edge_dim,
                    use_gate=use_gate,
                    act_fn=act_fn,
                    reflection_equiv=reflection_equiv,
                    use_protein=self.use_protein,
                )
            )

            if self.use_protein:
                self.lig_translation_heads.append(
                    LigTranslationRefineHead(
                        node_emb_dim=node_dim,

                        sigma_emb_dim=sigma_emb_dim,

                        hidden_dim=node_dim,
                        act_fn=act_fn,
                        distance_emb_dim=distance_emb_dim,
                        distance_cutoff=lig_pro_distance_cutoff,
                        num_heads=8,
                        max_step=self.max_trans_step,
                    )
                )

                self.lr_edge_embs.append(
                    Linear(edge_dim + distance_emb_dim, edge_dim)
                )

                if i < self.num_rec_update_blocks:
                    self.lr_edge_blocks.append(
                        EdgeBlock(
                            edge_dim=edge_dim,
                            node_dim=node_dim,
                            sigma_emb_dim=sigma_emb_dim,
                            hidden_dim=edge_dim * 2,
                            use_gate=use_gate,
                            act_fn=act_fn,
                        )
                    )

                    self.rec_edge_blocks.append(
                        EdgeBlock(
                            edge_dim=edge_dim,
                            node_dim=node_dim,
                            sigma_emb_dim=sigma_emb_dim,
                            hidden_dim=edge_dim * 2,
                            use_gate=use_gate,
                            act_fn=act_fn,
                            use_protein=use_protein,
                        )
                    )

                    self.rec_node_blocks.append(
                        NodeBlock(
                            node_dim=node_dim,
                            edge_dim=edge_dim,
                            sigma_emb_dim=sigma_emb_dim,
                            hidden_dim=node_dim,
                            use_gate=use_gate,
                            act_fn=act_fn,
                            use_protein=use_protein,
                        )
                    )

                    self.rec_edge_embs.append(
                        Linear(edge_dim + distance_emb_dim, edge_dim)
                    )

                if i < self.num_residue_update_blocks:
                    self.rec_IPA_blocks.append(
                        IPABlock(
                            node_dim=node_dim,
                            act_fn=act_fn,
                            distance_cutoff=pro_pro_distance_cutoff,
                            distance_emb_dim=distance_emb_dim,
                        )
                    )

                    self.cross_IPA_blocks.append(
                        CrossIPABlock(
                            rec_dim=node_dim,
                            lig_dim=node_dim,
                            distance_cutoff=lig_pro_distance_cutoff,
                            distance_emb_dim=distance_emb_dim,
                        )
                    )

    # --------------------------------------------------------------------------
    # helper
    # --------------------------------------------------------------------------
    def _decode_current_rec_coords(
            self,
            protein,
            rec_chi_delta_t,
            rec_backbone_rotation_delta_t,
            rec_backbone_translation_delta_t,
    ):
        chi_base = protein["rec_chi_real"]["T"]
        chi_k = protein["chi_k"].view(-1, 4)
        R_apo = protein["rec_backbone_rotation"]["T"]
        t_apo = protein["rec_backbone_translation"]["T"]

        rec_chi_real_t = modulo_with_wrapped_range(chi_base + rec_chi_delta_t, chi_k)
        rec_backbone_rotation_t = so3_exp_map(rec_backbone_rotation_delta_t) @ R_apo
        rec_backbone_translation_t = t_apo + rec_backbone_translation_delta_t

        X_torsion = set_chis(
            num_residue=protein["num_residue"],
            atom_name=protein["atom_type"],
            atom2residue=protein["atom2residue"],
            residue_type=protein["residue_type"],
            atom14index=protein["atom14index"],
            node_position=protein["rec_coord"]["T"],
            cur_chis=chi_base,
            chis=rec_chi_real_t,
            k=chi_k,
        )

        rec_coord_t = apply_frames_to_coords(
            X_torsion=X_torsion,
            RT=R_apo,
            tT=t_apo,
            Rt=rec_backbone_rotation_t,
            tt=rec_backbone_translation_t,
            atom2residue=protein["atom2residue"],
        )

        return (
            rec_coord_t,
            rec_chi_real_t,
            rec_backbone_rotation_t,
            rec_backbone_translation_t,
        )

    def _reembed_lig_edges(self, i, lig_edge_attr_state, ligand, lig_coord_t_centered):
        lig_rel, lig_dist = pairwise_relative_and_distance(
            lig_coord_t_centered,
            lig_coord_t_centered,
            ligand["edge_index"],
            eps=self.eps_dist,
        )
        lig_edge_dist_emb = self.lig_lig_atom_distance_expansion(lig_dist)
        if lig_dist.max() > self.lig_lig_distance_cutoff:
            print(f"WARNING: lig_dist {lig_dist.max()} IS LARGER THAN lig_lig_distance_cutoff {self.lig_lig_distance_cutoff}!!!")
        lig_edge_attr = self.lig_edge_embs[i](torch.cat([lig_edge_attr_state, lig_edge_dist_emb], dim=-1)
                                              )
        return lig_rel, lig_dist, lig_edge_attr

    def _reembed_cross_edges(self, i, lr_edge_attr_state, lr_edge_index, lig_coord_full_t, rec_coord_t):
        lr_rel, lr_dist = pairwise_relative_and_distance(
            lig_coord_full_t,
            rec_coord_t,
            lr_edge_index,
            eps=self.eps_dist,
        )
        lr_edge_dist_emb = self.lig_pro_atom_distance_expansion(lr_dist)
        if lr_dist.max() > self.lig_pro_distance_cutoff:
            print(
                f"WARNING: lig_dist {lr_dist.max()} IS LARGER THAN lig_pro_distance_cutoff {self.lig_pro_distance_cutoff}!!!")
        lr_edge_attr = self.lr_edge_embs[i](torch.cat([lr_edge_attr_state, lr_edge_dist_emb], dim=-1)
                                            )
        return lr_rel, lr_dist, lr_edge_attr

    def _reembed_rec_edges(self, i, rec_edge_attr_state, protein, rec_coord_t):
        rec_rel, rec_dist = pairwise_relative_and_distance(
            rec_coord_t,
            rec_coord_t,
            protein["edge_index"],
            eps=self.eps_dist,
        )
        rec_edge_dist_emb = self.pro_pro_atom_distance_expansion(rec_dist)
        if rec_dist.max() > self.pro_pro_distance_cutoff:
            print(
                f"WARNING: lig_dist {rec_dist.max()} IS LARGER THAN pro_pro_distance_cutoff {self.pro_pro_distance_cutoff}!!!")
        rec_edge_attr = self.rec_edge_embs[i](torch.cat([rec_edge_attr_state, rec_edge_dist_emb], dim=-1)
                                              )
        return rec_rel, rec_dist, rec_edge_attr

    def _update_lig_translation(
            self,
            i,
            ligand,
            lig_node_attr,
            lig_coord_t_centered,
            lig_translation_t,
            protein,
            rec_node_attr,
            rec_coord_t,
            lr_edge_index,

            lr_edge_time_embedding,
    ):
        rec_anchor_t = scatter_mean(
            rec_coord_t,
            protein["mask"]["rec_node"],
            dim=0,
        )

        current_translation_abs = lig_translation_t + rec_anchor_t

        d_trans = self.lig_translation_heads[i](
            lig_node_feat=lig_node_attr,
            lig_coord_centered=lig_coord_t_centered,
            lig_node_batch=ligand["mask"]["lig_node"],
            rec_node_attr=rec_node_attr,
            rec_node_pos=rec_coord_t,
            rec_node_batch=protein["mask"]["rec_node"],
            current_translation=current_translation_abs,
            lr_edge_index=lr_edge_index,

            lr_edge_time_embedding=lr_edge_time_embedding,
        )
        lig_translation_t = lig_translation_t + d_trans
        return lig_translation_t

    def forward(
            self,
            ligand: dict,
            lig_coord_t_centered: torch.Tensor,
            lig_translation_t: torch.Tensor,

            lig_node_attr: torch.Tensor,
            lig_edge_attr: torch.Tensor,

            lig_coord_T: torch.Tensor,
            lig_node_time_embedding: torch.Tensor,
            lig_edge_time_embedding: torch.Tensor,

            # Protein
            protein: dict | None = None,
            rec_node_attr: torch.Tensor | None = None,
            rec_edge_attr: torch.Tensor | None = None,

            rec_coord_t: torch.Tensor | None = None,
            rec_backbone_rotation_t: torch.Tensor | None = None,
            rec_backbone_translation_t: torch.Tensor | None = None,

            rec_chi_delta_t: torch.Tensor | None = None,
            rec_backbone_rotation_delta_t: torch.Tensor | None = None,
            rec_backbone_translation_delta_t: torch.Tensor | None = None,

            rec_node_time_embedding: torch.Tensor | None = None,
            rec_edge_time_embedding: torch.Tensor | None = None,
            lr_edge_attr: torch.Tensor | None = None,
            lr_edge_index: torch.Tensor | None = None,
            lr_edge_time_embedding: torch.Tensor | None = None,

            build_cross_graph_fn=None,
            t_emb: torch.Tensor | None = None,
    ):
        assert_mean_zero_with_mask(lig_coord_t_centered, ligand["mask"]["lig_coord"])

        if self.use_protein:
            assert protein is not None
            assert rec_node_attr is not None
            assert rec_edge_attr is not None
            assert rec_chi_delta_t is not None
            assert rec_backbone_rotation_delta_t is not None
            assert rec_backbone_translation_delta_t is not None
            assert rec_node_time_embedding is not None
            assert rec_edge_time_embedding is not None

            if self.dynamic_cross_each_block:
                assert build_cross_graph_fn is not None
                assert t_emb is not None
            else:
                assert lr_edge_attr is not None
                assert lr_edge_index is not None
                assert lr_edge_time_embedding is not None

            atom2res = protein["atom2residue"]
            num_res = int(protein["num_residue"].sum().item())

            assert atom2res.max() < num_res, \
                f"atom2res max={atom2res.max()} >= num_res={num_res}"

        for i in range(self.num_blocks):
            if self.use_protein and (
                    i > 0 or
                    rec_coord_t is None or
                    rec_backbone_rotation_t is None or
                    rec_backbone_translation_t is None
            ):
                (
                    rec_coord_t,
                    _,
                    rec_backbone_rotation_t,
                    rec_backbone_translation_t,
                ) = self._decode_current_rec_coords(
                    protein=protein,
                    rec_chi_delta_t=rec_chi_delta_t,
                    rec_backbone_rotation_delta_t=rec_backbone_rotation_delta_t,
                    rec_backbone_translation_delta_t=rec_backbone_translation_delta_t,
                )

            if self.use_protein:
                rec_anchor_t = scatter_mean(
                    rec_coord_t,
                    protein["mask"]["rec_node"],
                    dim=0,
                )

                lig_coord_full_t = lig_coord_t_centered + (
                        lig_translation_t + rec_anchor_t
                ).index_select(0, ligand["mask"]["lig_coord"])

            else:
                # ligand-only AE path
                lig_coord_full_t = lig_coord_t_centered

            if self.use_protein and self.dynamic_cross_each_block:
                lr_edge_attr, lr_edge_index, lr_edge_mask = build_cross_graph_fn(
                    ligand,
                    protein,
                    lig_coord_T,
                    t_emb,
                    lig_coord_cur=lig_coord_full_t,
                    rec_coord_cur=rec_coord_t,
                )
                lr_edge_time_embedding = t_emb.index_select(0, lr_edge_mask)

            # ------------------------------------------------------------------
            # 1) ligand side
            # ------------------------------------------------------------------
            lig_rel, lig_dist, lig_edge_attr_geom = self._reembed_lig_edges(
                i=i,
                lig_edge_attr_state=lig_edge_attr,
                ligand=ligand,
                lig_coord_t_centered=lig_coord_t_centered,
            )

            if self.use_protein:
                _, _, lr_edge_attr_for_lig = self._reembed_cross_edges(
                    i=i,
                    lr_edge_attr_state=lr_edge_attr,
                    lr_edge_index=lr_edge_index,
                    lig_coord_full_t=lig_coord_full_t,
                    rec_coord_t=rec_coord_t,
                )
            else:
                lr_edge_attr_for_lig = None

            lig_node_attr_update = self.lig_node_blocks[i](
                node_attr_target=lig_node_attr,
                edge_index_target=ligand["edge_index"],
                edge_attr_target=lig_edge_attr_geom,
                node_time_target=lig_node_time_embedding,
                node_attr_environment=rec_node_attr,
                edge_index_cross=lr_edge_index,
                edge_attr_cross=lr_edge_attr_for_lig,
                node_time_environment=rec_node_time_embedding,
            )

            lig_edge_attr_update = self.lig_edge_blocks[i](
                bond_attr_target=lig_edge_attr_geom,
                bond_index_target=ligand["edge_index"],
                node_attr_target=lig_node_attr,
                bond_time_target=lig_edge_time_embedding,
                node_attr_environment=rec_node_attr,
                bond_attr_cross=lr_edge_attr_for_lig,
                bond_index_cross=lr_edge_index,
                bond_time_cross=lr_edge_time_embedding,
            )

            lig_node_attr = lig_node_attr + lig_node_attr_update
            lig_edge_attr = lig_edge_attr_geom + lig_edge_attr_update

            # ligand centered pos update
            if lig_coord_T is not None:
                relative_vec_xt_xT = lig_coord_full_t - lig_coord_T
                dist_xt_xT = torch.norm(relative_vec_xt_xT, dim=-1, p=2)
                dii_xt_xT = self.lig_lig_atom_distance_expansion(dist_xt_xT)
                if dist_xt_xT.max() > self.lig_lig_distance_cutoff:
                    print(
                        f"WARNING: dist_xt_xT {dist_xt_xT.max()} IS LARGER THAN lig_lig_distance_cutoff {self.lig_lig_distance_cutoff}!!!")

                rel_xt_z = lig_coord_t_centered - ligand["lig_coord"]["z_centered"]
                dist_xt_z = torch.norm(rel_xt_z, dim=-1, p=2)
                dii_xt_z = self.lig_lig_atom_distance_expansion(dist_xt_z)
                if dist_xt_z.max() > self.lig_lig_distance_cutoff:
                    print(
                        f"WARNING: dist_xt_z {dist_xt_z.max()} IS LARGER THAN lig_lig_distance_cutoff {self.lig_lig_distance_cutoff}!!!")

            else:
                dii_xt_xT = dii_xt_z = None

            if self.reflection_equiv:
                coord_cross_product = None
            else:
                coord_cross_product = coord2crossproduct(
                    lig_coord_t_centered,
                    ligand["edge_index"],
                )

            dlig = self.pos_blocks[i](
                dii_xt_xT=dii_xt_xT,

                dii_xt_z=dii_xt_z,

                node_attr=lig_node_attr,
                edge_attr=lig_edge_attr,
                edge_index=ligand["edge_index"],
                relative_vec=lig_rel,
                distance=lig_dist,
                coord_cross_product=coord_cross_product,
                bond_time_target=lig_edge_time_embedding,
            )

            dlig = dlig - scatter_mean(
                dlig,
                ligand["mask"]["lig_coord"],
                dim=0,
            )[ligand["mask"]["lig_coord"]]

            lig_coord_t_centered = lig_coord_t_centered + dlig

            # ------------------------------------------------------------------
            # 2) per-block translation refinement
            # ------------------------------------------------------------------
            if self.use_protein:
                lig_translation_t = self._update_lig_translation(
                    i=i,
                    ligand=ligand,
                    lig_node_attr=lig_node_attr,
                    lig_coord_t_centered=lig_coord_t_centered,
                    lig_translation_t=lig_translation_t,
                    protein=protein,
                    rec_node_attr=rec_node_attr,
                    rec_coord_t=rec_coord_t,
                    lr_edge_index=lr_edge_index,

                    lr_edge_time_embedding=lr_edge_time_embedding,
                )

                rec_anchor_t = scatter_mean(
                    rec_coord_t,
                    protein["mask"]["rec_node"],
                    dim=0,
                )

                lig_coord_full_t = lig_coord_t_centered + (
                        lig_translation_t + rec_anchor_t
                ).index_select(0, ligand["mask"]["lig_coord"])

            if self.use_protein and i < self.num_rec_update_blocks:
                _, _, rec_edge_attr_geom = self._reembed_rec_edges(
                    i=i,
                    rec_edge_attr_state=rec_edge_attr,
                    protein=protein,
                    rec_coord_t=rec_coord_t,
                )

                _, _, lr_edge_attr_for_rec = self._reembed_cross_edges(
                    i=i,
                    lr_edge_attr_state=lr_edge_attr,
                    lr_edge_index=lr_edge_index,
                    lig_coord_full_t=lig_coord_full_t,
                    rec_coord_t=rec_coord_t,
                )

                rec_edge_attr = rec_edge_attr_geom + self.rec_edge_blocks[i](
                    bond_attr_target=rec_edge_attr_geom,
                    bond_index_target=protein["edge_index"],
                    node_attr_target=rec_node_attr,
                    bond_time_target=rec_edge_time_embedding,
                    node_attr_environment=lig_node_attr,
                    bond_attr_cross=lr_edge_attr_for_rec,
                    bond_index_cross=lr_edge_index[[1, 0], :],
                    bond_time_cross=lr_edge_time_embedding,
                )

                lr_edge_attr_refined = lr_edge_attr_for_rec + self.lr_edge_blocks[i](
                    bond_attr_target=lr_edge_attr_for_rec,
                    bond_index_target=lr_edge_index,
                    node_attr_target=lig_node_attr,
                    bond_time_target=lr_edge_time_embedding,
                    node_attr_environment=rec_node_attr,
                    bond_attr_cross=None,
                    bond_index_cross=None,
                    bond_time_cross=None,
                    target_index="lr"
                )
                if not self.dynamic_cross_each_block:
                    lr_edge_attr = lr_edge_attr_refined

                rec_node_attr = rec_node_attr + self.rec_node_blocks[i](
                    node_attr_target=rec_node_attr,
                    edge_index_target=protein["edge_index"],
                    edge_attr_target=rec_edge_attr,
                    node_time_target=rec_node_time_embedding,
                    node_attr_environment=lig_node_attr,
                    edge_index_cross=lr_edge_index[[1, 0], :],
                    edge_attr_cross = lr_edge_attr_refined,
                    node_time_environment=lig_node_time_embedding,
                )

                if i < self.num_residue_update_blocks:
                    residue_feature = scatter_mean(
                        rec_node_attr,
                        atom2res,
                        dim=0,
                        dim_size=num_res,
                    )

                    # residue self geometric update
                    residue_feature = self.rec_IPA_blocks[i](
                        h=residue_feature,
                        pos=rec_backbone_translation_t,
                        R=rec_backbone_rotation_t,
                        batch=protein["mask"]["rec_residue"],
                    )

                    # ligand -> residue cross geometric update
                    residue_feature = self.cross_IPA_blocks[i](
                        residue_feature,
                        rec_backbone_translation_t,
                        lig_node_attr,
                        lig_coord_full_t,
                        rec_batch=protein["mask"]["rec_residue"],
                        lig_batch=ligand["mask"]["lig_node"],
                    )

                if self.enable_rec_backbone:
                    lig_center_per_graph = scatter_mean(
                        lig_coord_full_t,
                        ligand["mask"]["lig_coord"],
                        dim=0,
                    )  # [B, 3]
                    # residue batch index
                    res_batch = protein["mask"]["rec_residue"]  # [N_res]，
                    lig_center_per_res = lig_center_per_graph[res_batch]  # [N_res, 3]

                    relative_global = lig_center_per_res - rec_backbone_translation_t  # [N_res, 3]
                    relative_dist = relative_global.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [N_res, 1]

                    # rec_backbone_rotation_t: [N_res, 3, 3]
                    relative_in_local = torch.bmm(
                        rec_backbone_rotation_t.transpose(-1, -2),  # R^T: [N_res, 3, 3]
                        relative_global.unsqueeze(-1),  # [N_res, 3, 1]
                    ).squeeze(-1)  # [N_res, 3]，

                    geom_feat = torch.cat([
                        relative_in_local,  # [N_res, 3]
                        relative_dist,  # [N_res, 1]
                    ], dim=-1)  # [N_res, 4]

                    residue_feature_frame  = self.res_geom_proj[i](
                        torch.cat([residue_feature, geom_feat], dim=-1)
                    )
                    residue_feature_frame = residue_feature + residue_feature_frame

                if i < self.num_rec_update_blocks - 1:
                    rec_node_attr = rec_node_attr + self.residue_to_atom_projs[i](residue_feature[atom2res])

                if self.enable_rec_backbone:
                    # frame update
                    d_r_local = self.dR_layers[i](residue_feature_frame)
                    if self.max_rotation_step is not None:
                        d_r_local = torch.tanh(d_r_local) * self.max_rotation_step
                    else:
                        d_r_local = torch.tanh(d_r_local)
                    dR_local = so3_exp_map(d_r_local)
                    # composition update: local increment on current frame
                    rec_backbone_rotation_t = torch.matmul(rec_backbone_rotation_t, dR_local)

                    R_rel = torch.matmul(
                        rec_backbone_rotation_t,
                        protein["rec_backbone_rotation"]["T"].transpose(-1, -2)
                    )
                    rec_backbone_rotation_delta_t = so3_log_map(R_rel)

                    angle_inc = torch.norm(d_r_local, dim=-1)  # [num_res]
                    max_inc = angle_inc.max().item()
                    if max_inc > 0.9 * math.pi:
                        print(f"Warning: large rotation increment {max_inc} in block {i}")

                    d_t_local = self.dT_layers[i](residue_feature_frame)
                    if self.max_trans_step is not None:
                        d_t_local = torch.tanh(d_t_local) * self.max_trans_step
                    else:
                        d_t_local = torch.tanh(d_t_local)

                    d_t_global = torch.matmul(
                        rec_backbone_rotation_t,
                        d_t_local.unsqueeze(-1),
                    ).squeeze(-1)

                    rec_backbone_translation_delta_t = (
                            rec_backbone_translation_delta_t + d_t_global
                    )
                else:
                    rec_backbone_rotation_delta_t = torch.zeros_like(
                        rec_backbone_rotation_delta_t
                    )
                    rec_backbone_translation_delta_t = torch.zeros_like(
                        rec_backbone_translation_delta_t
                    )
                    rec_backbone_rotation_t = protein["rec_backbone_rotation"]["T"]
                    rec_backbone_translation_t = protein["rec_backbone_translation"]["T"]

                if self.enable_rec_sidechain:
                    # torsion update
                    d_torsion = self.torsion_layers[i](residue_feature)
                    if self.max_torsion_step is not None:
                        d_torsion = torch.tanh(d_torsion) * self.max_torsion_step
                    else:
                        d_torsion = torch.tanh(d_torsion)
                    d_torsion = d_torsion.masked_fill(~protein["mask"]["rec_chi"], 0.0)
                    rec_chi_delta_t = rec_chi_delta_t + d_torsion
                else:
                    rec_chi_delta_t = torch.zeros_like(rec_chi_delta_t)

        # ----------------------------------------------------------------------
        # output
        # ----------------------------------------------------------------------
        if self.use_protein:
            return (
                lig_node_attr,
                lig_edge_attr,
                lig_coord_t_centered,
                lig_translation_t,
                rec_chi_delta_t,
                rec_backbone_rotation_delta_t,
                rec_backbone_translation_delta_t,
            )

        return (
            lig_node_attr,
            lig_edge_attr,
            lig_coord_t_centered,
            lig_translation_t,
        )
