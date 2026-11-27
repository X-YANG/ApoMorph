import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from utils.protein_utils import modulo_with_wrapped_range
from utils.so3 import so3_exp_map, so3_log_map


class TrainLoss(nn.Module):
    def __init__(
            self,
            training_stage,
            lambda_train,
            torsion_in_uv_domain,
            dataset_infos=None,
            radian_beta: float = 0.1 * torch.pi,
            radian_circle_penalty: float = 0.0,
            scale_coord_std=None,
            using_decoder_aware_consistency=False,
    ):
        super().__init__()

        self.training_stage = training_stage
        self.lambda_train = lambda_train
        self.torsion_in_uv_domain = torsion_in_uv_domain

        self.dataset_infos = dataset_infos
        self.scale_coord_std = scale_coord_std

        self.radian_beta = float(radian_beta)
        self.radian_circle_penalty = float(radian_circle_penalty)

        self.so3_eps = 1e-12
        self.so3_max_norm = math.pi - 1e-4

        self.using_decoder_aware_consistency = using_decoder_aware_consistency

        self.translation_beta = (
            1.0 / float(scale_coord_std)
            if scale_coord_std is not None else 0.5
        )
        self.translation_norm_weight = 0.25
        self.translation_dir_weight = 0.10
        self.translation_hard_mining_ratio = 0.25

        self.contact_beta = (
            0.5 / float(scale_coord_std)
            if scale_coord_std is not None else 0.2
        )

        self.reset()

    # TODO translation schedule的
    def set_translation_loss_config(
            self,
            norm_weight=None,
            dir_weight=None,
            hard_mining_ratio=None,
    ):
        if norm_weight is not None:
            self.translation_norm_weight = float(norm_weight)
        if dir_weight is not None:
            self.translation_dir_weight = float(dir_weight)
        if hard_mining_ratio is not None:
            self.translation_hard_mining_ratio = float(hard_mining_ratio)

    @staticmethod
    def _is_nonempty_tensor(x):
        return isinstance(x, torch.Tensor) and x.numel() > 0

    @staticmethod
    def _zero(device):
        return torch.tensor(0.0, device=device)

    def _lambda(self, idx: int) -> float:
        if idx < len(self.lambda_train):
            return float(self.lambda_train[idx])
        return 0.0

    def _ddp_reduce_sum_count(self, total_sum: float, total_count: float):
        if dist.is_available() and dist.is_initialized():
            backend = dist.get_backend()
            if backend == "nccl" and torch.cuda.is_available():
                device = torch.device("cuda", torch.cuda.current_device())
            else:
                device = torch.device("cpu")

            stats = torch.tensor([total_sum, total_count], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            return float(stats[0].item()), float(stats[1].item())

        return float(total_sum), float(total_count)

    def _update_meter(self, name: str, numerator, denominator: int):
        if denominator <= 0:
            return
        if isinstance(numerator, torch.Tensor):
            numerator = float(numerator.detach().double().cpu().item())
        else:
            numerator = float(numerator)

        self._meter_sum[name] = self._meter_sum.get(name, 0.0) + numerator
        self._meter_count[name] = self._meter_count.get(name, 0.0) + float(denominator)

    def _compute_meter(self, name: str, fallback: float = -1.0) -> float:
        total_sum = self._meter_sum.get(name, 0.0)
        total_count = self._meter_count.get(name, 0.0)
        total_sum, total_count = self._ddp_reduce_sum_count(total_sum, total_count)
        if total_count <= 0:
            return float(fallback)
        return float(total_sum / total_count)

    def _broadcast_weight(self, weight_1d, mask_1d, target):
        w = weight_1d.index_select(0, mask_1d).to(device=target.device, dtype=target.dtype)
        while w.ndim < target.ndim:
            w = w.unsqueeze(-1)
        return w

    def _mse_value(self, pred, target):
        if pred.numel() == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0
        diff = pred - target
        numerator = diff.pow(2).sum()
        denominator = int(diff.numel())
        loss = numerator / max(denominator, 1)
        return loss, numerator, denominator

    def _weighted_mse_value(self, pred, target, weight_index, mask_index, weights, masks):
        if pred.numel() == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0
        w = self._broadcast_weight(weights[weight_index], masks[mask_index], pred)
        diff = pred - target
        numerator = (diff.pow(2) * w).sum()
        denominator = int(diff.numel())
        loss = numerator / max(denominator, 1)
        return loss, numerator, denominator

    def _weighted_translation_value(self, pred, target,
                                    weight_index=None, mask_index=None, weights=None, masks=None):
        """
        pred, target: [B, 3]
        """
        if pred.numel() == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0

        if weights is not None:
            w = weights[weight_index].index_select(0, masks[mask_index]).to(
                device=pred.device, dtype=pred.dtype
            )  # [B]
        else:
            w = 1.0

        diff = pred - target
        err = torch.linalg.norm(diff, dim=-1)  # [B]

        beta = self.translation_beta
        huber = torch.where(
            err < beta,
            0.5 * err.pow(2) / beta,
            err - 0.5 * beta,
        )  # [B]

        pred_norm = torch.linalg.norm(pred, dim=-1)
        target_norm = torch.linalg.norm(target, dim=-1)

        norm_loss = F.smooth_l1_loss(
            pred_norm, target_norm,
            reduction="none",
            beta=beta,
        )  # [B]

        dir_loss = torch.zeros_like(huber)
        valid = (pred_norm > 1e-8) & (target_norm > 1e-8)
        if valid.any():
            cos = F.cosine_similarity(
                pred[valid], target[valid], dim=-1, eps=1e-8
            )
            dir_loss[valid] = 1.0 - cos

        per_graph = (
                huber
                + self.translation_norm_weight * norm_loss
                + self.translation_dir_weight * dir_loss
        )  # [B]

        # hard example mining
        if self.translation_hard_mining_ratio > 1e-8 and per_graph.numel() >= 8:
            k = max(1, int(per_graph.numel() * self.translation_hard_mining_ratio))
            hard_idx = torch.topk(per_graph.detach(), k=k).indices
            boost = torch.ones_like(per_graph)
            boost[hard_idx] = 2.0
        else:
            boost = torch.ones_like(per_graph)

        numerator = (per_graph * w * boost).sum()
        denominator = int(per_graph.numel())
        loss = numerator / max(denominator, 1)

        return loss, numerator, denominator

    def _weighted_smooth_l1_value(self, pred, target, weight_index, mask_index, weights, masks, beta=1.0):
        if pred.numel() == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0

        w = self._broadcast_weight(weights[weight_index], masks[mask_index], pred)
        output = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)

        numerator = (output * w).sum()
        denominator = int(output.numel())
        loss = numerator / max(denominator, 1)
        return loss, numerator, denominator

    def _cross_entropy_value(self, pred, target, mining_ratio=0.0):
        if pred.numel() == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0

        output = F.cross_entropy(pred, target, reduction="none")
        denominator = int(output.numel())

        if mining_ratio > 1e-5 and output.shape[0] > 10:
            k = max(1, int(output.shape[0] * mining_ratio))
            hard_loss, _ = torch.topk(output, k)
            numerator = output.sum() + hard_loss.sum()
            denominator += int(hard_loss.numel())
        else:
            numerator = output.sum()

        loss = numerator / max(denominator, 1)
        return loss, numerator, denominator

    def _radian_smooth_l1_value(self, pred, target, k, mask, weight=None):
        if pred.numel() == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0

        valid = mask.bool()
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0

        diff = target - pred
        diff = modulo_with_wrapped_range(diff, k.to(diff.device))

        abs_d = diff.abs()
        beta = self.radian_beta

        smooth_l1 = torch.where(
            abs_d < beta,
            0.5 * diff.pow(2) / beta,
            abs_d - 0.5 * beta,
        )
        smooth_l1 = torch.where(valid, smooth_l1, torch.zeros_like(smooth_l1))

        if self.radian_circle_penalty > 0.0:
            turns = torch.div(pred.abs(), torch.pi, rounding_mode="trunc")
            turns = torch.where(valid, turns, torch.zeros_like(turns))
            smooth_l1 = smooth_l1 + self.radian_circle_penalty * turns

        if weight is not None:
            numerator = (smooth_l1 * weight).sum()
        else:
            numerator = smooth_l1.sum()

        loss = numerator / max(n_valid, 1)
        return loss, numerator, n_valid

    def _so3_geo_value(self, pred, target, weight=None):
        if pred.numel() == 0:
            return pred.new_zeros(()), pred.new_zeros(()), 0

        R_p = so3_exp_map(pred)
        R_t = so3_exp_map(target)
        delta_r = R_p.transpose(-2, -1) @ R_t
        xi = so3_log_map(delta_r)

        xi_norm = torch.linalg.norm(xi, dim=-1, keepdim=True)
        factor = (self.so3_max_norm / (xi_norm + self.so3_eps)).clamp(max=1.0)
        xi = xi * factor

        per_res_sq = xi.pow(2).sum(dim=-1)
        if weight is not None:
            numerator = (per_res_sq * weight).sum()
        else:
            numerator = per_res_sq.sum()

        denominator = int(per_res_sq.numel())
        loss = numerator / max(denominator, 1)
        return loss, numerator, denominator

    def _gaussian_kl_value(self, mu, sig, free_bits: float = 0.0):
        if mu.numel() == 0:
            return mu.new_zeros(()), mu.new_zeros(()), 0

        sig = sig.expand_as(mu)
        kl = 0.5 * (mu.pow(2) + sig.pow(2) - 1.0 - torch.log(sig.pow(2) + 1e-8))
        kl = kl.sum(dim=-1)

        if free_bits > 0.0:
            kl = kl.clamp_min(free_bits)

        numerator = kl.sum()
        denominator = int(kl.shape[0])
        loss = numerator / max(denominator, 1)
        return loss, numerator, denominator

    def forward(self, pred, true, masks, weights, lig_z_distribution):
        device = pred["lig_coord"].device

        if self.training_stage == 1:
            if self._is_nonempty_tensor(true["lig_coord"]["0_centered"]):
                loss_lig_pos_centered, num, den = self._weighted_mse_value(
                    pred=pred["lig_coord_centered"],
                    target=true["lig_coord"]["0_centered"],
                    weight_index="lig_coord",
                    mask_index="lig_coord",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("lig_pos_centered_loss", num, den)
            else:
                loss_lig_pos_centered = self._zero(device)

            if self._is_nonempty_tensor(true["lig_translation"]["0"]):
                loss_lig_translation, num, den = self._weighted_translation_value(
                    pred=pred["lig_translation"],
                    target=true["lig_translation"]["0"],
                    weight_index="lig_translation",
                    mask_index="lig_translation",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("lig_translation_loss", num, den)
            else:
                loss_lig_translation = self._zero(device)


            if self._is_nonempty_tensor(true["lig_coord"]["0"]):
                loss_lig_pos, num, den = self._weighted_mse_value(
                    pred=pred["lig_coord"],
                    target=true["lig_coord"]["0"],
                    weight_index="lig_coord",
                    mask_index="lig_coord",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("lig_pos_loss", num, den)
            else:
                loss_lig_pos = self._zero(device)

            if self._is_nonempty_tensor(true.get("lig_translation_head", None)):
                loss_lig_translation_head, num, den = self._mse_value(
                    pred=pred["lig_translation_head"],
                    target=true["lig_translation_head"],
                )
                self._update_meter("lig_translation_head_loss", num, den)
            else:
                loss_lig_translation_head = self._zero(device)


            if (
                    self._is_nonempty_tensor(pred.get("lig_translation_hotspot_center", None))
                    and self._is_nonempty_tensor(true.get("lig_translation_hotspot_center", None))
            ):
                loss_lig_translation_hotspot, num, den = self._mse_value(
                    pred=pred["lig_translation_hotspot_center"],
                    target=true["lig_translation_hotspot_center"],
                )
                self._update_meter("lig_translation_hotspot_loss", num, den)
            else:
                loss_lig_translation_hotspot = self._zero(device)

            if (
                    self._is_nonempty_tensor(pred.get("lig_translation_coarse", None))
                    and self._is_nonempty_tensor(true.get("lig_translation_coarse", None))
            ):
                loss_lig_translation_coarse, num, den = self._weighted_translation_value(
                    pred=pred["lig_translation_coarse"],
                    target=true["lig_translation_coarse"],
                )
                self._update_meter("lig_translation_coarse_loss", num, den)
            else:
                loss_lig_translation_coarse = self._zero(device)



            if self._is_nonempty_tensor(true.get("lig_node_real", None)):
                loss_lig_node, num, den = self._cross_entropy_value(
                    pred["lig_node_real"],
                    true["lig_node_real"],
                )
                self._update_meter("lig_node_loss", num, den)
            else:
                loss_lig_node = self._zero(device)

            if self._is_nonempty_tensor(true.get("lig_halfedge_real", None)):
                loss_lig_edge, num, den = self._cross_entropy_value(
                    pred["lig_halfedge_real"],
                    true["lig_halfedge_real"],
                )
                self._update_meter("lig_edge_loss", num, den)
            else:
                loss_lig_edge = self._zero(device)

            loss_rec_torsion, num, den = self._radian_smooth_l1_value(
                pred=pred["rec_chi_delta"],
                target=true["rec_chi_delta"]["0"],
                k=masks["chi_k"],
                mask=masks["rec_chi"],
            )
            self._update_meter("rec_torsion_loss", num, den)

            loss_rec_rotation, num, den = self._so3_geo_value(
                pred=pred["rec_backbone_rotation_delta"],
                target=true["rec_backbone_rotation_delta"]["0"],
            )
            self._update_meter("rec_rotation_loss", num, den)

            loss_rec_translation, num, den = self._mse_value(
                pred=pred["rec_backbone_translation_delta"],
                target=true["rec_backbone_translation_delta"]["0"],
            )
            self._update_meter("rec_translation_loss", num, den)

            if self._is_nonempty_tensor(true.get("lig_interaction_distance", None)):
                loss_lig_interaction, num, den = self._weighted_mse_value(
                    pred["lig_interaction_distance"],
                    true["lig_interaction_distance"],
                    weight_index="lig_coord",
                    mask_index="lig_interaction",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("lig_interaction_loss", num, den)
            else:
                loss_lig_interaction = self._zero(device)

            if self._is_nonempty_tensor(true.get("lig2rec_interaction_distance", None)):
                loss_lig2rec_interaction, num, den = self._weighted_mse_value(
                    pred["lig2rec_interaction_distance"],
                    true["lig2rec_interaction_distance"],
                    weight_index="lig_coord",
                    mask_index="lig2rec_interaction",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("lig2rec_interaction_loss", num, den)
            else:
                loss_lig2rec_interaction = self._zero(device)

            if self._is_nonempty_tensor(true.get("lig2rec_nearest_distance", None)):
                loss_lig2rec_nearest, num, den = self._weighted_smooth_l1_value(
                    pred=pred["lig2rec_nearest_distance"],
                    target=true["lig2rec_nearest_distance"],
                    weight_index="lig_coord",
                    mask_index="lig2rec_nearest",
                    weights=weights,
                    masks=masks,
                    beta=self.contact_beta,
                )
                self._update_meter("lig2rec_nearest_loss", num, den)
            else:
                loss_lig2rec_nearest = self._zero(device)

            if self._is_nonempty_tensor(true["rec_coord"]["0"]):
                loss_rec_pos, num, den = self._mse_value(
                    pred["rec_coord"],
                    true["rec_coord"]["0"],
                )
                self._update_meter("rec_pos_loss", num, den)
            else:
                loss_rec_pos = self._zero(device)

            if self._is_nonempty_tensor(lig_z_distribution["coord_mu"]):
                loss_kl_coord, num, den = self._gaussian_kl_value(
                    lig_z_distribution["coord_mu"],
                    lig_z_distribution["coord_sig"],
                    free_bits=0.0,
                )
                self._update_meter("kl_coord_loss", num, den)
            else:
                loss_kl_coord = self._zero(device)

            if self._is_nonempty_tensor(lig_z_distribution["node_mu"]):
                loss_kl_node, num, den = self._gaussian_kl_value(
                    lig_z_distribution["node_mu"],
                    lig_z_distribution["node_sig"],
                    free_bits=0.0,
                )
                self._update_meter("kl_node_loss", num, den)
            else:
                loss_kl_node = self._zero(device)

            if self._is_nonempty_tensor(lig_z_distribution["halfedge_mu"]):
                loss_kl_halfedge, num, den = self._gaussian_kl_value(
                    lig_z_distribution["halfedge_mu"],
                    lig_z_distribution["halfedge_sig"],
                    free_bits=0.0,
                )
                self._update_meter("kl_halfedge_loss", num, den)
            else:
                loss_kl_halfedge = self._zero(device)

            return (
                loss_lig_pos_centered,
                loss_lig_translation,
                loss_lig_pos,
                loss_lig_translation_head,


                loss_lig_translation_hotspot,
                loss_lig_translation_coarse,


                loss_lig_node,
                loss_lig_edge,

                loss_rec_torsion,
                loss_rec_rotation,
                loss_rec_translation,

                loss_lig_interaction,
                loss_lig2rec_interaction,
                loss_lig2rec_nearest,
                loss_rec_pos,

                loss_kl_coord,
                loss_kl_node,
                loss_kl_halfedge,
            )

        elif self.training_stage == 2:
            if self._is_nonempty_tensor(true["latent_lig_coord"]["z_centered"]):
                latent_loss_pos_centered, num, den = self._weighted_mse_value(
                    pred=pred["lig_coord"],
                    target=true["latent_lig_coord"]["z_centered"],
                    weight_index="lig_coord",
                    mask_index="lig_coord",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("latent_pos_centered_loss", num, den)
            else:
                latent_loss_pos_centered = self._zero(device)

            if self._is_nonempty_tensor(true["latent_lig_node"]["z"]):
                latent_loss_node, num, den = self._weighted_mse_value(
                    pred=pred["lig_node"],
                    target=true["latent_lig_node"]["z"],
                    weight_index="lig_node",
                    mask_index="lig_node",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("latent_node_loss", num, den)
            else:
                latent_loss_node = self._zero(device)

            if self._is_nonempty_tensor(true["latent_lig_halfedge"]["z"]):
                latent_loss_halfedge, num, den = self._weighted_mse_value(
                    pred=pred["lig_halfedge"],
                    target=true["latent_lig_halfedge"]["z"],
                    weight_index="lig_halfedge",
                    mask_index="lig_halfedge",
                    weights=weights,
                    masks=masks,
                )
                self._update_meter("latent_edge_loss", num, den)
            else:
                latent_loss_halfedge = self._zero(device)

            (decoder_consistency_coord_centered,
             decoder_consistency_node,
             decoder_consistency_halfedge,
             decoder_consistency_translation) = None, None, None, None
            if self.using_decoder_aware_consistency:
                if self._is_nonempty_tensor(true['decoder_teacher']["lig_coord_T_centered"]):
                    decoder_consistency_coord_centered, num, den = self._mse_value(
                        pred['decoder_student']["lig_coord_T_centered"],
                        true['decoder_teacher']["lig_coord_T_centered"],
                    )
                    self._update_meter("consistency_pos_centered_loss", num, den)

                    decoder_consistency_node, num, den = self._mse_value(
                        pred['decoder_student']["lig_node_T"],
                        true['decoder_teacher']["lig_node_T"],
                    )
                    self._update_meter("consistency_node_loss", num, den)

                    decoder_consistency_halfedge, num, den = self._mse_value(
                        pred['decoder_student']["lig_halfedge_T"],
                        true['decoder_teacher']["lig_halfedge_T"],
                    )
                    self._update_meter("consistency_edge_loss", num, den)

                    decoder_consistency_translation, num, den = self._mse_value(
                        pred['decoder_student']["lig_translation_T"],
                        true['decoder_teacher']["lig_translation_T"],
                    )
                    self._update_meter("consistency_translation_loss", num, den)

            return (latent_loss_pos_centered, latent_loss_node, latent_loss_halfedge,
                    decoder_consistency_coord_centered, decoder_consistency_node,
                    decoder_consistency_halfedge, decoder_consistency_translation)

        else:
            raise NotImplementedError

    def reset(self):
        self._meter_sum: Dict[str, float] = {}
        self._meter_count: Dict[str, float] = {}

    def log_step_metrics(
            self,
            loss,

            loss_lig_pos_centered=None,
            loss_lig_translation=None,
            loss_lig_pos=None,
            loss_lig_translation_head=None,

            loss_lig_translation_hotspot=None,
            loss_lig_translation_coarse=None,

            loss_lig_node=None,
            loss_lig_edge=None,

            loss_rec_torsion=None,
            loss_rec_rotation=None,
            loss_rec_translation=None,

            loss_lig_interaction=None,
            loss_lig2rec_interaction=None,
            loss_lig2rec_nearest=None,
            loss_rec_pos=None,

            loss_kl_coord=None,
            loss_kl_node=None,
            loss_kl_halfedge=None,

            latent_loss_pos_centered=None,
            latent_loss_node=None,
            latent_loss_edge=None,

            consistency_loss_pos_centered=None,
            consistency_loss_node=None,
            consistency_loss_edge=None,
            consistency_loss_translation=None,

            log=False,
    ):
        if not log:
            return None

        def to_float(x):
            if isinstance(x, torch.Tensor):
                return float(x.detach().cpu())
            return float(x) if x is not None else None

        if self.training_stage  == 1:
            to_log = {
                "train_loss/batch_loss": to_float(loss),
                "train_loss/lig_pos_centered_loss": to_float(loss_lig_pos_centered),
                "train_loss/lig_translation_loss": to_float(loss_lig_translation),
                "train_loss/lig_pos_loss": to_float(loss_lig_pos),
                "train_loss/loss_lig_translation_head": to_float(loss_lig_translation_head),



                "train_loss/lig_translation_hotspot_loss": to_float(loss_lig_translation_hotspot),
                "train_loss/lig_translation_coarse_loss": to_float(loss_lig_translation_coarse),


                "train_loss/H_loss": to_float(loss_lig_node),
                "train_loss/E_loss": to_float(loss_lig_edge),

                "train_loss/rec_torsion_loss": to_float(loss_rec_torsion),
                "train_loss/rec_rotation_loss": to_float(loss_rec_rotation),
                "train_loss/rec_translation_loss": to_float(loss_rec_translation),
                "train_loss/lig_interaction_loss": to_float(loss_lig_interaction),
                "train_loss/lig2rec_interaction_loss": to_float(loss_lig2rec_interaction),
                "train_loss/lig2rec_nearest_loss": to_float(loss_lig2rec_nearest),
                "train_loss/rec_pos_loss": to_float(loss_rec_pos),
                "train_loss/kl_coord_loss": to_float(loss_kl_coord),
                "train_loss/kl_node_loss": to_float(loss_kl_node),
                "train_loss/kl_halfedge_loss": to_float(loss_kl_halfedge),
            }
            return to_log

        elif self.training_stage == 2:
            if self.using_decoder_aware_consistency:
                return {
                    "train_loss/batch_loss": to_float(loss),
                    "train_loss/latent_lig_pos_centered_loss": to_float(latent_loss_pos_centered),
                    "train_loss/latent_H_loss": to_float(latent_loss_node),
                    "train_loss/latent_E_loss": to_float(latent_loss_edge),

                    "train_loss/consistency_lig_pos_centered_loss": to_float(consistency_loss_pos_centered),
                    "train_loss/consistency_H_loss": to_float(consistency_loss_node),
                    "train_loss/consistency_E_loss": to_float(consistency_loss_edge),
                    "train_loss/consistency_lig_translation_loss": to_float(consistency_loss_translation),
                }
            else:
                return {
                    "train_loss/batch_loss": to_float(loss),
                    "train_loss/latent_lig_pos_centered_loss": to_float(latent_loss_pos_centered),
                    "train_loss/latent_H_loss": to_float(latent_loss_node),
                    "train_loss/latent_E_loss": to_float(latent_loss_edge),
                }

        else:
            raise NotImplementedError

    def log_epoch_metrics(self):
        if self.training_stage == 1:
            epoch_lig_pos_centered_loss = self._compute_meter("lig_pos_centered_loss")
            epoch_lig_translation_loss = self._compute_meter("lig_translation_loss")
            epoch_lig_pos_loss = self._compute_meter("lig_pos_loss")
            epoch_lig_translation_head_loss = self._compute_meter("lig_translation_head_loss")

            epoch_lig_translation_hotspot_loss = self._compute_meter("lig_translation_hotspot_loss")
            epoch_lig_translation_coarse_loss = self._compute_meter("lig_translation_coarse_loss")


            epoch_lig_node_loss = self._compute_meter("lig_node_loss")
            epoch_lig_edge_loss = self._compute_meter("lig_edge_loss")
            epoch_rec_torsion_loss = self._compute_meter("rec_torsion_loss")
            epoch_rec_rotation_loss = self._compute_meter("rec_rotation_loss")
            epoch_rec_translation_loss = self._compute_meter("rec_translation_loss")
            epoch_lig_interaction_loss = self._compute_meter("lig_interaction_loss")
            epoch_lig2rec_interaction_loss = self._compute_meter("lig2rec_interaction_loss")
            epoch_lig2rec_nearest_loss = self._compute_meter("lig2rec_nearest_loss")
            epoch_rec_pos_loss = self._compute_meter("rec_pos_loss")
            epoch_kl_coord_loss = self._compute_meter("kl_coord_loss")
            epoch_kl_node_loss = self._compute_meter("kl_node_loss")
            epoch_kl_halfedge_loss = self._compute_meter("kl_halfedge_loss")

            def used(x):
                return 0.0 if x < 0 else x

            epoch_loss = (
                    self._lambda(0) * used(epoch_lig_pos_centered_loss) +
                    self._lambda(1) * used(epoch_lig_translation_loss) +
                    self._lambda(2) * used(epoch_lig_pos_loss) +
                    self._lambda(3) * used(epoch_lig_translation_head_loss) +


                    self._lambda(4) * used(epoch_lig_translation_hotspot_loss) +
                    self._lambda(5) * used(epoch_lig_translation_coarse_loss) +



                    self._lambda(6) * used(epoch_lig_node_loss) +
                    self._lambda(7) * used(epoch_lig_edge_loss) +


                    self._lambda(8) * used(epoch_rec_torsion_loss) +
                    self._lambda(9) * used(epoch_rec_rotation_loss) +
                    self._lambda(10) * used(epoch_rec_translation_loss) +

                    self._lambda(11) * used(epoch_lig_interaction_loss) +
                    self._lambda(12) * used(epoch_lig2rec_interaction_loss) +
                    self._lambda(13) * used(epoch_lig2rec_nearest_loss) +
                    self._lambda(14) * used(epoch_rec_pos_loss) +

                    self._lambda(15) * used(epoch_kl_coord_loss) +
                    self._lambda(16) * used(epoch_kl_node_loss) +
                    self._lambda(17) * used(epoch_kl_halfedge_loss)
            )

            to_log = {
                "train_epoch/lig_pos_centered_loss": epoch_lig_pos_centered_loss,
                "train_epoch/lig_translation_loss": epoch_lig_translation_loss,
                "train_epoch/lig_pos_loss": epoch_lig_pos_loss,
                "train_epoch/lig_translation_head_loss": epoch_lig_translation_head_loss,


                "train_epoch/lig_translation_hotspot_loss": epoch_lig_translation_hotspot_loss,
                "train_epoch/lig_translation_coarse_loss": epoch_lig_translation_coarse_loss,


                "train_epoch/H_loss": epoch_lig_node_loss,
                "train_epoch/E_loss": epoch_lig_edge_loss,

                "train_epoch/rec_torsion_loss": epoch_rec_torsion_loss,
                "train_epoch/rec_rotation_loss": epoch_rec_rotation_loss,
                "train_epoch/rec_translation_loss": epoch_rec_translation_loss,

                "train_epoch/lig_interaction_loss": epoch_lig_interaction_loss,
                "train_epoch/lig2rec_interaction_loss": epoch_lig2rec_interaction_loss,
                "train_epoch/lig2rec_nearest_loss": epoch_lig2rec_nearest_loss,
                "train_epoch/rec_pos_loss": epoch_rec_pos_loss,

                "train_epoch/kl_coord_loss": epoch_kl_coord_loss,
                "train_epoch/kl_node_loss": epoch_kl_node_loss,
                "train_epoch/kl_halfedge_loss": epoch_kl_halfedge_loss,

                "train_epoch/epoch_loss": epoch_loss,
            }
            return to_log

        elif self.training_stage == 2:
            latent_epoch_lig_pos_centered_loss = self._compute_meter("latent_pos_centered_loss")
            latent_epoch_node_loss = self._compute_meter("latent_node_loss")
            latent_epoch_edge_loss = self._compute_meter("latent_edge_loss")

            if self.using_decoder_aware_consistency:
                consistency_epoch_lig_pos_centered_loss = self._compute_meter("consistency_pos_centered_loss")
                consistency_epoch_node_loss = self._compute_meter("consistency_node_loss")
                consistency_epoch_edge_loss = self._compute_meter("consistency_edge_loss")
                consistency_epoch_lig_translation_loss = self._compute_meter("consistency_translation_loss")

            def used(x):
                return 0.0 if x < 0 else x

            latent_epoch_loss = (
                    self._lambda(0) * used(latent_epoch_lig_pos_centered_loss) +
                    self._lambda(1) * used(latent_epoch_node_loss) +
                    self._lambda(2) * used(latent_epoch_edge_loss)
            )

            if self.using_decoder_aware_consistency:
                latent_epoch_loss = (
                        latent_epoch_loss
                        + self._lambda(3) * used(consistency_epoch_lig_pos_centered_loss)
                        + self._lambda(4) * used(consistency_epoch_node_loss)
                        + self._lambda(5) * used(consistency_epoch_edge_loss)
                        + self._lambda(6) * used(consistency_epoch_lig_translation_loss)
                )

                return {
                    "train_epoch/latent_lig_pos_centered_loss": latent_epoch_lig_pos_centered_loss,
                    "train_epoch/latent_H_loss": latent_epoch_node_loss,
                    "train_epoch/latent_E_loss": latent_epoch_edge_loss,
                    "train_epoch/latent_epoch_loss": latent_epoch_loss,

                    "train_epoch/consistency_lig_pos_centered_loss": consistency_epoch_lig_pos_centered_loss,
                    "train_epoch/consistency_H_loss": consistency_epoch_node_loss,
                    "train_epoch/consistency_E_loss": consistency_epoch_edge_loss,
                    "train_epoch/consistency_lig_translation_loss": consistency_epoch_lig_translation_loss,
                }

            else:
                return {
                    "train_epoch/latent_lig_pos_centered_loss": latent_epoch_lig_pos_centered_loss,
                    "train_epoch/latent_H_loss": latent_epoch_node_loss,
                    "train_epoch/latent_E_loss": latent_epoch_edge_loss,
                    "train_epoch/latent_epoch_loss": latent_epoch_loss,
                }

        else:
            raise NotImplementedError
