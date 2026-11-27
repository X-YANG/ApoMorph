from torchmetrics import Metric, MeanSquaredError, KLDivergence
from torch import Tensor
import torch
from torch.nn import functional as F
from torch_scatter import scatter_softmax, scatter_sum
import math
from utils.protein_utils import modulo_with_wrapped_range, res_atom_name_vocab, residue_list
from utils.so3 import so3_exp_map, so3_log_map


class VALSUMLOSS(Metric):
    full_state_update = True

    def __init__(self):
        super().__init__(dist_sync_on_step=False)
        self.add_state('total_loss', default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state('total_samples', default=torch.tensor(0.), dist_reduce_fx="sum")

    def update(self, batch_mse) -> None:
        self.total_loss += torch.sum(batch_mse)
        self.total_samples += batch_mse.numel()

    def compute(self):
        return self.total_loss / self.total_samples


class MSEExceptBatch(Metric):
    full_state_update = True

    def __init__(self):
        super().__init__(dist_sync_on_step=False)
        self.add_state('total_mse', default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state('total_samples', default=torch.tensor(0.), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor, mask=None, weights=None) -> None:
        assert preds.shape == target.shape, f"Preds has shape {preds.shape} while target has shape {target.shape}"

        mse = torch.sum((preds - target) ** 2)

        if len(target.shape) == 1:
            samples = target.shape[0]
        elif len(target.shape) == 2:
            samples = target.shape[0] * target.shape[1]
        else:
            raise NotImplementedError

        self.total_mse += mse
        self.total_samples += samples

    def compute(self):
        return self.total_mse / self.total_samples

class SmoothL1ExceptBatch(Metric):
    full_state_update = True

    def __init__(self, beta=1.0):
        super().__init__(dist_sync_on_step=False)
        self.beta = float(beta)
        self.add_state('total_loss', default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state('total_samples', default=torch.tensor(0.), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor, mask=None, weights=None) -> None:
        assert preds.shape == target.shape, f"Preds has shape {preds.shape} while target has shape {target.shape}"

        loss = F.smooth_l1_loss(preds, target, reduction='none', beta=self.beta).sum()

        if len(target.shape) == 1:
            samples = target.shape[0]
        elif len(target.shape) == 2:
            samples = target.shape[0] * target.shape[1]
        else:
            raise NotImplementedError

        self.total_loss += loss
        self.total_samples += samples

    def compute(self):
        return self.total_loss / self.total_samples


class ValLigInteractionMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig_interaction_distance'],
                       target['lig_interaction_distance'])


class ValRadianLossMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights):
        super().update(preds['rec_chi_uv'][mask['rec_chi_uv']],
                       target['rec_chi_uv'][mask['rec_chi_uv']])


class ValRadianLossinEuclideanMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights):
        super().update(preds['rec_coord'][mask['rec_coord']],
                       target['rec_coord'][mask['rec_coord']])


class ValLig2RecInteractionMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig2rec_interaction_distance'],
                       target['lig2rec_interaction_distance'])

class ValLig2RecNearestSmoothL1(SmoothL1ExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['lig2rec_nearest_distance'],
            target['lig2rec_nearest_distance'],
        )

class ValLigPosMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig_coord'],
                       target['lig_coord']['0'],
                       )

class ValLigPosCenteredMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig_coord_centered'],
                       target['lig_coord']['0_centered'],
                       )

class ValLigTranslationMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig_translation'],
                       target['lig_translation']['0'],
                       )


class ValLigTranslationTrainStyleLoss(Metric):
    full_state_update = True

    def __init__(
        self,
        scale_coord_std=None,
        translation_norm_weight: float = 0.25,
        translation_dir_weight: float = 0.10,
        translation_hard_mining_ratio: float = 0.25,
    ):
        super().__init__(dist_sync_on_step=False)

        self.translation_beta = (
            1.0 / float(scale_coord_std)
            if scale_coord_std is not None else 0.5
        )
        self.translation_norm_weight = float(translation_norm_weight)
        self.translation_dir_weight = float(translation_dir_weight)
        self.translation_hard_mining_ratio = float(translation_hard_mining_ratio)

        self.add_state("total_loss", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0.), dist_reduce_fx="sum")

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

    def update(self, preds, target, mask, weights, z_distribution):
        pred = preds["lig_translation"]
        tgt = target["lig_translation"]["0"]

        if pred.numel() == 0:
            return

        diff = pred - tgt
        err = torch.linalg.norm(diff, dim=-1)  # [B]

        beta = self.translation_beta
        huber = torch.where(
            err < beta,
            0.5 * err.pow(2) / beta,
            err - 0.5 * beta,
        )  # [B]

        pred_norm = torch.linalg.norm(pred, dim=-1)
        tgt_norm = torch.linalg.norm(tgt, dim=-1)

        norm_loss = F.smooth_l1_loss(
            pred_norm, tgt_norm,
            reduction="none",
            beta=beta,
        )  # [B]

        dir_loss = torch.zeros_like(huber)
        valid = (pred_norm > 1e-8) & (tgt_norm > 1e-8)
        if valid.any():
            cos = F.cosine_similarity(pred[valid], tgt[valid], dim=-1, eps=1e-8)
            dir_loss[valid] = 1.0 - cos

        per_graph = (
            huber
            + self.translation_norm_weight * norm_loss
            + self.translation_dir_weight * dir_loss
        )  # [B]

        if self.translation_hard_mining_ratio > 1e-8 and per_graph.numel() >= 8:
            k = max(1, int(per_graph.numel() * self.translation_hard_mining_ratio))
            hard_idx = torch.topk(per_graph.detach(), k=k).indices
            boost = torch.ones_like(per_graph)
            boost[hard_idx] = 2.0
        else:
            boost = torch.ones_like(per_graph)

        # loss_sum = (per_graph * w * boost).sum()
        loss_sum = (per_graph * boost).sum()
        self.total_loss += loss_sum
        self.total_samples += torch.tensor(
            per_graph.numel(),
            device=self.total_samples.device,
            dtype=self.total_samples.dtype,
        )

    def compute(self):
        return self.total_loss / self.total_samples


class ValLigTranslationHotspotMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        if "lig_translation_hotspot_center" not in preds:
            return

        tgt = target.get("lig_translation_hotspot_center", None)
        if tgt is None:
            tgt = target["lig_translation"]["0"]

        super().update(
            preds["lig_translation_hotspot_center"],
            tgt,
        )


class ValLigTranslationCoarseTrainStyleLoss(Metric):
    full_state_update = True

    def __init__(
        self,
        scale_coord_std=None,
        translation_norm_weight: float = 0.25,
        translation_dir_weight: float = 0.10,
        translation_hard_mining_ratio: float = 0.25,
    ):
        super().__init__(dist_sync_on_step=False)

        self.translation_beta = (
            1.0 / float(scale_coord_std)
            if scale_coord_std is not None else 0.5
        )
        self.translation_norm_weight = float(translation_norm_weight)
        self.translation_dir_weight = float(translation_dir_weight)
        self.translation_hard_mining_ratio = float(translation_hard_mining_ratio)

        self.add_state("total_loss", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0.), dist_reduce_fx="sum")

    def update(self, preds, target, mask, weights, z_distribution):
        if "lig_translation_coarse" not in preds:
            return

        pred = preds["lig_translation_coarse"]
        tgt = target.get("lig_translation_coarse", None)
        if tgt is None:
            tgt = target["lig_translation"]["0"]

        if pred.numel() == 0:
            return

        diff = pred - tgt
        err = torch.linalg.norm(diff, dim=-1)  # [B]

        beta = self.translation_beta
        huber = torch.where(
            err < beta,
            0.5 * err.pow(2) / beta,
            err - 0.5 * beta,
        )

        pred_norm = torch.linalg.norm(pred, dim=-1)
        tgt_norm = torch.linalg.norm(tgt, dim=-1)

        norm_loss = F.smooth_l1_loss(
            pred_norm, tgt_norm,
            reduction="none",
            beta=beta,
        )

        dir_loss = torch.zeros_like(huber)
        valid = (pred_norm > 1e-8) & (tgt_norm > 1e-8)
        if valid.any():
            cos = F.cosine_similarity(pred[valid], tgt[valid], dim=-1, eps=1e-8)
            dir_loss[valid] = 1.0 - cos

        per_graph = (
            huber
            + self.translation_norm_weight * norm_loss
            + self.translation_dir_weight * dir_loss
        )

        if self.translation_hard_mining_ratio > 1e-8 and per_graph.numel() >= 8:
            k = max(1, int(per_graph.numel() * self.translation_hard_mining_ratio))
            hard_idx = torch.topk(per_graph.detach(), k=k).indices
            boost = torch.ones_like(per_graph)
            boost[hard_idx] = 2.0
        else:
            boost = torch.ones_like(per_graph)

        loss_sum = (per_graph * boost).sum()
        self.total_loss += loss_sum
        self.total_samples += torch.tensor(
            per_graph.numel(),
            device=self.total_samples.device,
            dtype=self.total_samples.dtype,
        )

    def compute(self):
        return self.total_loss / self.total_samples


class ValLigTranslationHeadMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig_translation_head'],
                       target['lig_translation_head'],
                       )

class HMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights):
        if isinstance(target['lig_node'], dict):
            super().update(preds['lig_node'],
                           target['lig_node']['0'],
                           )
        else:
            super().update(preds['lig_node'],
                           target['lig_node'],
                           )


class EMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights):
        if isinstance(target['lig_halfedge'], dict):
            super().update(preds['lig_halfedge'],
                           target['lig_halfedge']['0'],
                           )
        else:
            super().update(preds['lig_halfedge'],
                           target['lig_halfedge'],
                           )


class ValLigPosMSE_latent(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['lig_coord'],
            target['latent_lig_coord']['z_centered'],
        )


class ValHMSE_latent(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['lig_node'],
            target['latent_lig_node']['z'],
        )


class ValEMSE_latent(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['lig_halfedge'],
            target['latent_lig_halfedge']['z'],
        )



class ValLigPosMSE_consistency(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['decoder_student']["lig_coord_T_centered"],
            target['decoder_teacher']["lig_coord_T_centered"],
        )


class ValHMSE_consistency(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['decoder_student']["lig_node_T"],
            target['decoder_teacher']["lig_node_T"],
        )


class ValEMSE_consistency(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['decoder_student']["lig_halfedge_T"],
            target['decoder_teacher']["lig_halfedge_T"],
        )


class ValLigTranslationMSE_consistency(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['decoder_student']["lig_translation_T"],
            target['decoder_teacher']["lig_translation_T"],
        )



class CrossEntropyMetric(Metric):
    full_state_update = True

    def __init__(self,
                 use_focal_loss_in_ce=False,
                 focusing_parameter_alpha=1.0,
                 focusing_parameter_gamma=0.0):
        super().__init__(dist_sync_on_step=False)
        self.add_state('total_ce', default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state('total', default=torch.tensor(0.), dist_reduce_fx="sum")

        alpha = focusing_parameter_alpha
        if not isinstance(alpha, torch.Tensor):
            alpha = torch.as_tensor(alpha, dtype=torch.float32)
        gamma = focusing_parameter_gamma
        if not isinstance(gamma, torch.Tensor):
            gamma = torch.as_tensor(gamma, dtype=torch.float32)

        self.add_state('alpha', default=alpha, dist_reduce_fx=None)
        self.add_state('gamma', default=gamma, dist_reduce_fx=None)

        self.use_focal_loss_in_ce = use_focal_loss_in_ce

    def update(self, preds, target, mining_ratio=0.0) -> None:
        # Calculate the cross entropy loss for each sample
        output = F.cross_entropy(preds, target, reduction='none')

        if self.use_focal_loss_in_ce:
            raise NotImplementedError

        # 2. Hard Example Mining: batch内部top-k% loss加权
        N = output.shape[0]
        if mining_ratio > 1e-5 and N > 10:
            k = max(1, int(N * mining_ratio))
            hard_loss, _ = torch.topk(output, k)
            # 总loss = 普通分支 + 难例分支, 可加权
            output = torch.cat([output, hard_loss])

            output = output.sum()

            self.total_ce += output
            self.total += preds.size(0)
            self.total += hard_loss.size(0)

        else:
            output = output.sum()
            self.total_ce += output
            self.total += preds.size(0)


    def compute(self):
        return self.total_ce / self.total


class ValECE(CrossEntropyMetric):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig_halfedge_real'],
                       target['lig_halfedge_real']
                       )


class ValHCE(CrossEntropyMetric):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['lig_node_real'],
                       target['lig_node_real']
                       )


class RadianSmoothL1LossMasked(Metric):
    full_state_update = True

    def __init__(self,
                 radian_beta=1.0,
                 radian_circle_penalty=0.0,
                 ):
        super().__init__(dist_sync_on_step=False)
        assert radian_beta > 0, "beta must be > 0"
        self.radian_beta = float(radian_beta)
        self.radian_circle_penalty = float(radian_circle_penalty)
        self.add_state("total_radian", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0.), dist_reduce_fx="sum")

    def update(self,
               pred: torch.Tensor,
               target: torch.Tensor,
               k: torch.Tensor,
               mask: torch.Tensor,
               weight: torch.Tensor = None
               ):
        if target.shape != pred.shape:
            raise ValueError(f"Mismatched shapes: {pred.shape} != {target.shape}")

        valid = mask.bool()
        n_valid = int(valid.sum().item())

        if n_valid == 0:
            raise RuntimeError("RadianSmoothL1LossMasked: no valid elements in target (all NaN).")

        pred_invalid_on_valid = (~torch.isfinite(pred)) & valid

        if pred_invalid_on_valid.any():
            # Save debug info and raise so the problem is caught immediately.
            cnt = int(pred_invalid_on_valid.sum().item())
            msg = f"[LOSS-ERR] pred has {cnt} non-finite values at positions where target is valid. Aborting."
            print(msg)
            raise RuntimeError(msg)

        diff = target - pred
        diff = modulo_with_wrapped_range(diff, k.to(diff.device))

        abs_d = diff.abs()
        radian_beta = self.radian_beta

        smooth_L1_loss = torch.where(
            abs_d < radian_beta,
            0.5 * (diff ** 2) / radian_beta,
            abs_d - 0.5 * radian_beta
        )

        smooth_L1_loss = torch.where(
            valid,
            smooth_L1_loss,
            torch.zeros_like(smooth_L1_loss)
        )

        if self.radian_circle_penalty > 0.0:
            turns = torch.div(pred.abs(), torch.pi, rounding_mode="trunc")
            turns = torch.where(valid, turns, torch.zeros_like(turns))
            smooth_L1_loss = smooth_L1_loss + self.radian_circle_penalty * turns

        if weight is not None:
            self.total_radian += (smooth_L1_loss * weight).sum()
        else:
            self.total_radian += smooth_L1_loss.sum()

        self.total_samples += torch.tensor(n_valid, device=self.total_samples.device, dtype=self.total_samples.dtype)

    def compute(self) -> torch.Tensor:
        return self.total_radian / self.total_samples


class ValRadianSmoothL1LossMasked(RadianSmoothL1LossMasked):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(preds['rec_chi_delta'],
                       target['rec_chi_delta']['0'],
                       k=mask['chi_k'],
                       mask=mask['rec_chi'],
                       )


class SO3GeoLoss(Metric):
    full_state_update = True

    def __init__(self,
                 eps: float = 1e-12,
                 ):
        super().__init__(dist_sync_on_step=False)

        self.eps = float(eps)
        self.max_norm = math.pi - 1e-4

        self.add_state("total_so3_loss",
                       default=torch.tensor(0., dtype=torch.float64),
                       dist_reduce_fx="sum")
        # total number of residues/samples (int)
        self.add_state("total_samples",
                       default=torch.tensor(0, dtype=torch.long),
                       dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None,
               weight: torch.Tensor = None):
        assert pred.dim() == 2 and pred.size(1) == 3
        assert target.dim() == 2 and target.size(1) == 3

        device = pred.device

        # compute rotation matrices
        R_p = so3_exp_map(pred)  # [N,3,3]
        R_t = so3_exp_map(target)  # [N,3,3]

        # relative rotation
        DeltaR = R_p.transpose(-2, -1) @ R_t  # [N,3,3]

        xi = so3_log_map(DeltaR)  # [N, 3]

        # norm + stable scaling (factor <= 1)
        xi_norm = torch.linalg.norm(xi, dim=-1, keepdim=True)  # [N,1]
        factor = (self.max_norm / (xi_norm + self.eps)).clamp(max=1.0)
        xi = xi * factor

        per_res_sq = (xi * xi).sum(dim=-1)  # [N]

        if weight is not None:
            total_sum = (per_res_sq * weight).sum()
        else:
            total_sum = per_res_sq.sum()

        count = per_res_sq.numel()  # N
        self.total_so3_loss += total_sum.to(self.total_so3_loss.dtype)
        self.total_samples += torch.tensor(count, dtype=self.total_samples.dtype, device=device)

    def compute(self) -> torch.Tensor:
        return self.total_so3_loss / self.total_samples


class ValSO3GeoLoss(SO3GeoLoss):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            pred=preds['rec_backbone_rotation_delta'],
            target=target['rec_backbone_rotation_delta']['0'],
        )


class ValRecTranslationMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['rec_backbone_translation_delta'],
            target['rec_backbone_translation_delta']['0']
        )


class ValRecPosMSE(MSEExceptBatch):
    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            preds['rec_coord'], target['rec_coord']['0']
        )


class DifferentiableEnergy(Metric):
    full_state_update = True

    def __init__(self,
                 dataset_infos,
                 cutoff=8.0,
                 w_lj=1.0, w_geom=0.3, w_hb=0.3, w_chi=0.2,
                 scale_coords=False,
                 scale_coord_std=None,
                 ):
        super().__init__(dist_sync_on_step=False)

        self.atom_decoder = {v: k for k, v in dataset_infos['atom_encoder'].items()}

        self.cutoff = float(cutoff)
        self.cutoff = float(cutoff)
        self.cutoff = float(cutoff)
        self.w_lj = float(w_lj)
        self.w_geom = float(w_geom)
        self.w_hb = float(w_hb)
        self.w_chi = float(w_chi)

        self.scale_coords = scale_coords
        self.scale_coord_std = scale_coord_std

        # --- GAFF v1.81 Rmin/2 and ε values ---
        self.param_db = {
            ("C", "sp3"): {"rmin2": 1.9080, "eps": 0.1094},  # c3
            ("C", "sp2"): {"rmin2": 1.9080, "eps": 0.0860},  # c2
            ("C", "sp2_ar"): {"rmin2": 1.9080, "eps": 0.0860},  # ca
            ("C", "sp"): {"rmin2": 1.9080, "eps": 0.1060},  # c
            ("N", "sp3"): {"rmin2": 1.8240, "eps": 0.1700},  # n3
            ("N", "sp2"): {"rmin2": 1.8240, "eps": 0.1700},  # n2
            ("N", "sp"): {"rmin2": 1.8240, "eps": 0.1700},  # n
            ("O", "sp3"): {"rmin2": 1.7210, "eps": 0.2104},  # oh
            ("O", "sp2"): {"rmin2": 1.6612, "eps": 0.2100},  # o
            ("S", "sp3"): {"rmin2": 2.0000, "eps": 0.2500},  # s
            ("P", "sp3"): {"rmin2": 2.1000, "eps": 0.2000},  # p3
            ("F", "sp3"): {"rmin2": 1.5600, "eps": 0.0610},  # f
            ("Cl", "sp3"): {"rmin2": 1.9480, "eps": 0.2650},  # cl
        }

        # precompute σ for each entry (pair sigma = 2*rmin2 / 2^{1/6})
        for k, v in self.param_db.items():
            v["sigma"] = 2 * v["rmin2"] / 2 ** (1 / 6)

        self.ideal_chi = {
            "ARG": [-60, 180, -90, -90],
            "ASN": [-60, 120],
            "ASP": [-60, 120],
            "CYS": [-60],
            "GLN": [-60, 180, -90],
            "GLU": [-60, 180, -90],
            "HIS": [-60, 90],
            "ILE": [-60, 180],
            "LEU": [-60, 180],
            "LYS": [-60, 180, -90, -90],
            "MET": [-60, 180, -90],
            "PHE": [-60, 90],
            "PRO": [-60],
            "SER": [-60],
            "THR": [-60],
            "TRP": [-60, 90],
            "TYR": [-60, 90],
            "VAL": [-60],
            "ALA": [],
            "GLY": [],
        }

        # --- 37 protein atom types  (σ, ε, q) ---
        names = list(res_atom_name_vocab.keys())
        self.protein_params = torch.zeros((len(names), 3), dtype=torch.float)
        for i, name in enumerate(names):
            elem = name[0]
            if elem == "C":
                if name in ["CG", "CD1", "CD2", "CE1", "CE2", "CZ", "CZ2", "CZ3"]:
                    self.protein_params[i] = torch.tensor([3.40, 0.12, 0.00])
                elif name in ["CO", "OD1", "OE1", "OE2"]:  # 羰
                    self.protein_params[i] = torch.tensor([2.96, 0.17, -0.55])
                else:
                    self.protein_params[i] = torch.tensor([3.50, 0.09, -0.05])
            elif elem == "N":
                self.protein_params[i] = torch.tensor([3.20, 0.11, -0.35])
            elif elem == "O":
                if name in ["OD1", "OD2", "OE1", "OE2"]:
                    self.protein_params[i] = torch.tensor([2.96, 0.17, -0.55])
                else:
                    self.protein_params[i] = torch.tensor([3.07, 0.12, -0.45])
            elif elem == "S":
                self.protein_params[i] = torch.tensor([3.60, 0.25, -0.30])
            elif elem == "P":
                self.protein_params[i] = torch.tensor([3.80, 0.20, +0.20])
            else:
                self.protein_params[i] = torch.tensor([3.5, 0.1, 0.0])

        # --- donor / acceptor rules & bond template ---
        self.is_donor = {e: (e in ["N", "O", "F"]) for e in ["C", "N", "O", "F", "P", "S", "Cl"]}
        self.protein_atom_map = {
            0: "C", 1: "C", 2: "C", 3: "C", 4: "C", 5: "C", 6: "C", 7: "C", 8: "C", 9: "C",
            10: "C", 11: "C", 12: "C", 13: "C", 14: "C", 15: "C", 16: "C",
            17: "N", 18: "N", 19: "N", 20: "N", 21: "N", 22: "N", 23: "N", 24: "N", 25: "N",
            26: "O", 27: "O", 28: "O", 29: "O", 30: "O", 31: "O", 32: "O", 33: "O", 34: "O",
            35: "S", 36: "S"
        }
        self.is_acceptor = {e: (e in ["O", "N", "S"]) for e in ["C", "N", "O", "F", "P", "S", "Cl"]}
        self.ideal_bond = {
            # --- Carbon–Carbon ---
            ("C_sp3", "C_sp3", 1): 1.54,  # alkane
            ("C_sp2", "C_sp2", 1): 1.48,  # conjugated single
            ("C_sp2_ar", "C_sp2_ar", 1): 1.39,  # aromatic
            ("C_sp2", "C_sp2", 2): 1.34,  # C=C
            ("C_sp", "C_sp", 3): 1.20,  # C≡C
            ("C_sp3", "C_sp2", 1): 1.51,  # e.g. alkene–CH3
            ("C_sp3", "C_sp", 1): 1.46,  # e.g. propyne

            # --- Carbon–Oxygen ---
            ("C_sp3", "O_sp3", 1): 1.43,  # alcohol, ether
            ("C_sp2", "O_sp3", 1): 1.36,  # ester, acid
            ("C_sp2", "O_sp2", 2): 1.23,  # carbonyl
            ("C_sp2_ar", "O_sp3", 1): 1.36,  # phenolic
            ("C_sp3", "O_sp2", 1): 1.37,  # carbonyl-adjacent
            ("C_sp", "O_sp2", 1): 1.20,  # carbonyl–C≡O (rare)

            # --- Carbon–Nitrogen ---
            ("C_sp3", "N_sp3", 1): 1.47,  # amine
            ("C_sp2", "N_sp2", 1): 1.34,  # amide/imine C–N
            ("C_sp2_ar", "N_sp2_ar", 1): 1.39,  # aromatic N
            ("C_sp", "N_sp", 3): 1.16,  # nitrile C≡N
            ("C_sp3", "N_sp2", 1): 1.45,  # partial conjugation

            # --- Carbon–Sulfur / Phosphorus ---
            ("C_sp3", "S_sp3", 1): 1.82,
            ("C_sp2", "S_sp3", 1): 1.75,
            ("C_sp3", "P_sp3", 1): 1.84,
            ("C_sp2", "P_sp3", 1): 1.78,

            # --- Oxygen–Hydrogen (if you later add H) ---
            ("O_sp3", "H", 1): 0.96,
            ("N_sp3", "H", 1): 1.01,

            # --- fallback defaults ---
            (None, None, 1): 1.52,
            (None, None, 2): 1.33,
            (None, None, 3): 1.20,
            (None, None, 4): 1.40,
        }

        self.flat_width = 0.3
        self.tol_len = 0.02

        self.add_state("total_energy", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0.), dist_reduce_fx="sum")

    def _get_vdw_params(self, elem: str, hybrid: str) -> dict:
        """
        Retrieve Lennard-Jones parameters (σ, ε) for a given element
        and hybridization type, following GAFF v1.81.
        Includes fallbacks for hybrid types not defined in GAFF.
        """
        key = (elem, hybrid)
        if key in self.param_db:
            return self.param_db[key]

        if hybrid == "sp2_ar":
            key = (elem, "sp2")

        elif elem in ("P", "S"):
            key = (elem, "sp3")

        elif elem == "N" and hybrid == "sp2_ar":
            key = (elem, "sp2")

        elif hybrid.startswith("sp") and (elem, "sp3") in self.param_db:
            key = (elem, "sp3")

        else:
            key = ("C", "sp3")

        return self.param_db[key]

    # ------------ hybridization inference ------------
    def _infer_hybrid(self, atom_types, halfedge_index, halfedge_type, n_atoms):
        orders = torch.zeros((n_atoms, n_atoms), dtype=torch.float, device=self.device)
        i, j = halfedge_index
        orders[i, j] = halfedge_type.float()
        orders[j, i] = halfedge_type.float()
        hybrids = []
        for idx, elem in enumerate(atom_types):
            bonds = orders[idx][orders[idx] > 0]
            n_bonds = int(bonds.numel())
            mean_ord = float(bonds.mean()) if n_bonds > 0 else 0.0
            n_arom = int((orders[idx] == 4).sum())

            # --- elements with no bonds ---
            if n_bonds == 0:
                # e.g. isolated atom or pseudo atom
                hybrids.append("sp3")
                continue

            # --- Carbon rules ---
            if self.atom_decoder[elem] == "C":
                if n_arom >= 2:
                    hybrids.append("sp2_ar")
                    continue
                # triple bonds or cumulative double bonds → sp
                if mean_ord > 1.8 and n_bonds <= 2:
                    hybrids.append("sp")
                    continue
                # typical double bonds (C=O, C=C, C=N) → sp2
                if 1.2 <= mean_ord <= 1.8:
                    hybrids.append("sp2")
                    continue
                hybrids.append("sp3")
                continue

            # --- Nitrogen rules ---
            elif self.atom_decoder[elem] == "N":
                if n_arom >= 2:
                    hybrids.append("sp2_ar")
                    continue
                # amide or imine N (double bond to C/O) → sp2
                if any(
                        (orders[idx, j] >= 1.8 and self.atom_decoder[atom_types[j]].startswith(("C", "O")))
                        for j in range(n_atoms)
                ):
                    hybrids.append("sp2")
                    continue
                # sp (nitrile N≡C)
                if mean_ord > 1.8:
                    hybrids.append("sp")
                    continue
                hybrids.append("sp3")
                continue

            # --- Oxygen rules ---
            elif self.atom_decoder[elem] == "O":
                # carbonyl or carboxyl oxygen → sp2
                if n_bonds == 1 and 1.8 <= mean_ord <= 2.2:
                    neighbor = [j for j in range(n_atoms) if orders[idx, j] > 0][0]
                    if self.atom_decoder[atom_types[neighbor]].startswith("C"):
                        hybrids.append("sp2")
                        continue
                # hydroxyl or ether oxygen (only single bonds) → sp3
                if mean_ord < 1.2:
                    hybrids.append("sp3")
                    continue
                hybrids.append("sp2")
                continue

            # --- Fluorine rules ---
            elif self.atom_decoder[elem] == "F":
                hybrids.append("sp3")
                continue

            # --- Phosphorus rules ---
            elif self.atom_decoder[elem] == "P":
                # phosphate P=O or P=O double → mostly sp3d (approx sp3 here)
                if any(orders[idx, j] >= 1.8 and self.atom_decoder[atom_types[j]] == "O"
                       for j in range(n_atoms)):
                    hybrids.append("sp3")
                    continue
                if mean_ord >= 1.8 and n_bonds <= 3:
                    hybrids.append("sp2")
                    continue
                hybrids.append("sp3")
                continue

            # --- Sulfur rules ---
            elif self.atom_decoder[elem] == "S":
                # 1×double to O + singles → sp2 (sulfoxide/sulfone)
                if any(orders[idx, j] >= 1.8 and self.atom_decoder[atom_types[j]] == "O"
                       for j in range(n_atoms)):
                    hybrids.append("sp2")
                    continue
                hybrids.append("sp3")
                continue

            # --- Chlorine rules ---
            elif self.atom_decoder[elem] == "Cl":
                hybrids.append("sp3")
                continue

            # --- default rule by mean order ---
            if n_arom >= 2:
                hybrids.append("sp2_ar")
            elif mean_ord < 1.2:
                hybrids.append("sp3")
            elif mean_ord < 1.8:
                hybrids.append("sp2")
            else:
                hybrids.append("sp")

        return hybrids

    # ------------ param gather ------------
    def _lig_params(self, types, halfedge_index, halfedge_type, hyb):
        # hyb = self._infer_hybrid(types, halfedge_index, halfedge_type, len(types))
        σ, ε, q = [], [], []
        for t, h in zip(types, hyb):
            p = self._get_vdw_params(self.atom_decoder[t], h)
            σ.append(p["sigma"])
            ε.append(p["eps"])
            # q.append(p["q"])
        return (torch.tensor(σ, device=self.device),
                torch.tensor(ε, device=self.device),
                # torch.tensor(q, device=self.device)
                )

    def _rec_params(self, atom_idx):
        val = self.protein_params[atom_idx]
        return val[:, 0], val[:, 1]

    # ------------ kernels ------------
    def _LJ_energy(self, xyz_a, σ_a, ε_a,
                   xyz_b=None, σ_b=None, ε_b=None):
        if xyz_b is None:
            xyz_b, σ_b, ε_b = xyz_a, σ_a, ε_a
            same = True
        else:
            same = False

        r = torch.cdist(xyz_a, xyz_b)
        r_eff = torch.sqrt(r * r + 1e-6)

        σ_ij = (σ_a[:, None] + σ_b[None, :]) / 2
        ε_ij = torch.sqrt(ε_a[:, None] * ε_b[None, :])

        inv_r6 = (σ_ij / r_eff) ** 6
        inv_r6 = torch.clamp(inv_r6, max=1e6)
        lj = 4 * ε_ij * (inv_r6 ** 2 - inv_r6)

        mask = torch.ones_like(r, dtype=torch.bool)
        if same:
            mask = ~torch.eye(len(r), dtype=torch.bool, device=r.device)

        lj = torch.where(r_eff < self.cutoff, lj, torch.zeros_like(lj))
        lj = lj * mask
        lj = torch.where(torch.isfinite(lj), lj, torch.zeros_like(lj))

        E_LJ = lj.sum() / (len(σ_a) + len(σ_b))

        return E_LJ

    def _bond_energy(self, xyz, a_types, he_index, he_type, hyb):

        if he_index.numel() == 0:
            return torch.tensor(0.0, device=self.device)

        i, j = he_index

        pairs = torch.stack([i, j], dim=1)

        norm_pairs = torch.sort(pairs, dim=1).values
        uniq = torch.unique(norm_pairs, dim=0)
        assert uniq.shape[0] == norm_pairs.shape[0], (
            f"[DifferentiableEnergy::_bond_energy] Detected duplicate bonds!"
            f" edge_index may not be half-edge; duplicates={norm_pairs.shape[0] - uniq.shape[0]}"
        )
        # ===========================================
        mask = he_type > 0
        i = i[mask]
        j = j[mask]
        o = he_type[mask]

        d = torch.norm(xyz[i] - xyz[j], dim=-1)

        ideal = []
        for idx_i, idx_j, o_ in zip(i.tolist(), j.tolist(), o.tolist()):
            elemA = self.atom_decoder[a_types[idx_i]]
            elemB = self.atom_decoder[a_types[idx_j]]
            hybridA = hyb[idx_i]
            hybridB = hyb[idx_j]
            key = (f"{elemA}_{hybridA}", f"{elemB}_{hybridB}", int(o_))
            L = (self.ideal_bond.get(key)
                 or self.ideal_bond.get((f"{elemB}_{hybridB}", f"{elemA}_{hybridA}", int(o_)))
                 or self.ideal_bond.get((None, None, int(o_))))
            ideal.append(L)

        diff = torch.abs(d - torch.tensor(ideal, device=self.device))
        flat = F.relu(diff - self.flat_width)
        E_geom = (flat / self.tol_len).mean()
        return E_geom

    def _Hbond_energy(self, xa, donor_mask, xb, accept_mask):
        donors = donor_mask.nonzero().flatten()
        accepts = accept_mask.nonzero().flatten()
        if donors.numel() == 0 or accepts.numel() == 0:
            return torch.tensor(0.0, device=self.device)
        r = torch.cdist(xa[donors], xb[accepts]).clamp_min(1e-3)
        m = (r < 3.5).float()
        w = torch.exp(-((r - 2.8) ** 2) / (2 * 0.3 ** 2))
        return -(w * m).mean()

    def _chi_energy(self, rec):
        chis_pred = rec.get("chis_pred")  # (R,4)
        residue_type = rec.get("residue_type")  # list[str] or tensor idx
        chi_k = rec.get("chi_k")

        if chis_pred is None or residue_type is None:
            return torch.tensor(0., device=self.device)

        E = 0.0
        R = len(residue_type)

        for i in range(R):
            res = residue_list[int(residue_type[i])]
            ideal_list = self.ideal_chi.get(res, [])
            if len(ideal_list) == 0:
                continue

            ideal = torch.tensor([math.radians(v) for v in ideal_list],
                                 device=self.device)

            chi_i = chis_pred[i][:len(ideal)]
            k_i = chi_k[i][:len(ideal)] if isinstance(chi_k, torch.Tensor) else 1
            chi_real = chi_i * k_i

            diff = torch.atan2(torch.sin(chi_real - ideal),
                               torch.cos(chi_real - ideal))
            E += torch.mean(diff ** 2)

        return E / max(1, R)

    def update(self, lig_batch, rec_batch):

        lig = lig_batch[0]
        rec = rec_batch[0]

        n_samples = int(lig['lig_atom_batch'].max().item()) + 1
        E_list = []

        for b in range(n_samples):

            lig_mask = lig['lig_atom_batch'] == b
            lig_idx = lig_mask.nonzero(as_tuple=False).flatten()
            coords_l = lig["coords"][lig_idx]
            if self.scale_coords:
                coords_l = coords_l * self.scale_coord_std

            types_l = [lig["atom_types"][i].item() if torch.is_tensor(lig["atom_types"][i])
                       else lig["atom_types"][i] for i in lig_idx]

            halfedge_mask = (lig["lig_halfedge_batch"] == b)
            he_index_b = lig["halfedge_index"][:, halfedge_mask]
            he_type_b = lig["halfedge_type"][halfedge_mask]

            idmap = {int(g.item()): idx for idx, g in enumerate(lig_idx)}
            remap = torch.tensor([[idmap[int(i)] for i in he_index_b[0]],
                                  [idmap[int(j)] for j in he_index_b[1]]],
                                 device=self.device, dtype=torch.long)

            rec_mask = rec['rec_atom_batch'] == b
            rec_idx = rec_mask.nonzero(as_tuple=False).flatten()
            coords_r = rec["coords"][rec_idx]
            if self.scale_coords:
                coords_r = coords_r * self.scale_coord_std
            rec_atom_type = rec["rec_atom_type"][rec_idx]
            residue_type = rec["residue_type"][rec["residue_mask"] == b]
            chi_pred = rec["rec_chi"][rec["residue_mask"] == b]
            chi_k = rec["chi_k"][rec["residue_mask"] == b]

            hyb_l = self._infer_hybrid(types_l, remap, he_type_b, len(types_l))

            σl, εl = self._lig_params(types_l, remap, he_type_b, hyb_l)
            σr, εr = self._rec_params(rec_atom_type)

            E_lj_l = self._LJ_energy(coords_l, σl, εl)
            E_geom = self._bond_energy(coords_l, types_l, remap, he_type_b, hyb_l)
            E_lj_c = self._LJ_energy(coords_l, σl, εl, coords_r, σr, εr)

            donor_mask = torch.tensor([self.is_donor[self.atom_decoder[t]] for t in types_l], device=self.device)
            accept_mask = torch.tensor(
                [self.is_acceptor[self.protein_atom_map[int(t.item())]] for t in rec_atom_type],
                device=self.device
            )
            E_hb = self._Hbond_energy(coords_l, donor_mask, coords_r, accept_mask)

            E_chi = self._chi_energy({"chis_pred": chi_pred, "residue_type": residue_type, "chi_k": chi_k})

            E_tot = (self.w_lj * (E_lj_l + E_lj_c)
                     + self.w_geom * E_geom
                     - self.w_hb * E_hb +
                     self.w_chi * E_chi)
            E_list.append(E_tot)

        if len(E_list) > 0:
            E_stack = torch.stack(E_list)
            self.total_energy += E_stack.sum()
            self.total_samples += len(E_list)

    def compute(self) -> torch.Tensor:
        return self.total_energy / self.total_samples


class ValDifferentiableEnergy(DifferentiableEnergy):
    def update(self, lig, rec):
        super().update(preds['rec_chi'],
                       target['rec_chi']
                       )


class GaussianKLStandardNormal(Metric):
    full_state_update = True

    def __init__(self, free_bits: float = 0.0):
        super().__init__(dist_sync_on_step=False)
        self.free_bits = free_bits
        self.add_state('total_kl', default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state('total_samples', default=torch.tensor(0.), dist_reduce_fx="sum")

    def update(self, mu: Tensor, sig: Tensor) -> None:
        sig = sig.expand_as(mu)

        kl = 0.5 * (mu.pow(2) + sig.pow(2) - 1.0 - torch.log(sig.pow(2) + 1e-8))
        kl = kl.sum(dim=-1)  # [N_nodes] or [N_edges]

        if self.free_bits > 0.0:
            kl = kl.clamp_min(self.free_bits)

        self.total_kl += kl.sum()
        self.total_samples += kl.shape[0]

    def compute(self):
        return self.total_kl / self.total_samples


class ValKLCoord(GaussianKLStandardNormal):
    def __init__(self):
        super().__init__(free_bits=0.0)

    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            z_distribution['coord_mu'],
            z_distribution['coord_sig'],
        )


class ValKLNode(GaussianKLStandardNormal):
    def __init__(self):
        super().__init__(free_bits=0.0)

    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            z_distribution['node_mu'],
            z_distribution['node_sig'],
        )


class ValKLHalfedge(GaussianKLStandardNormal):
    def __init__(self):
        super().__init__(free_bits=0.0)

    def update(self, preds, target, mask, weights, z_distribution):
        super().update(
            z_distribution['halfedge_mu'],
            z_distribution['halfedge_sig'],
        )


