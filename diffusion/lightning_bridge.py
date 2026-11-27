from argparse import Namespace
import os
import gc
import pytorch_lightning as pl
import torch
from torch_scatter import scatter_mean
from torch.utils.data import DataLoader
from pathlib import Path
import time
import torchmetrics
import numpy as np
from pytorch_lightning.utilities import rank_zero_only
import torch.distributed as dist
from rdkit import Chem
from Bio.PDB import PDBParser
from typing import Optional, Dict, Any
from copy import deepcopy
from contextlib import contextmanager
from collections import defaultdict

from utils.esm_utils import ESMEmbedder, map_residue_embedding_to_atoms
from diffusion.complex_karras_denoiser import ComplexKarrasDenoiser
from diffusion.resample import create_named_schedule_sampler
from diffusion.complex_equivariant_dynamics import ComplexEquivariantDynamics
from diffusion.egnn_autoencoder import EGNN_AutoEncoder
from diffusion.latent_karras_denoiser import LatentKarrasDenoiser
from diffusion.distributions import JointDistributionNodes

from utils.constants import FLOAT_TYPE, INT_TYPE, BOOL_TYPE
from datasets.npz_dataset import NPZDataset
from metrics.train_loss import TrainLoss
from metrics.molecular_metrics import TrainMolecularMetrics, ValPerClassMolecularMetrics
import metrics.abstract_metrics as custom_metrics
from analysis.rdkit_functions import build_molecule, build_molecule_chains
from utils.ligand_utils import bond2id
from utils.protein_utils import (
    extract_backbone_coords, compute_local_frame,
    compute_chis_for_pocket_numpy,
    build_chi_period_table,
    compute_atom14index, build_atom14_targets_and_map,
    residue_list, res_atom_name_vocab,
)
from utils.general_utils import (
    get_pocket_from_ligand, extract_sequence_from_struct,
    parse_pocket_atoms_from_struct_or_residues,
    repeat_pocket_to_rec, sample_lig_from_gaussian, add_rdkit_mol_as_ligand,
    remove_all_nonstandard_residues,
    iter_pocket_atoms_in_parse_order,
    remove_mean_batch,
    build_same_graph_lig2rec_pairs,
    atom_decoder_from_encoder,
)
from utils.so3 import so3_exp_map, so3_log_map


class LightningBridge(pl.LightningModule):
    model_dtype = torch.float32
    best_val_loss = 1e8
    start_epoch_time = None

    def __init__(self, args, dataset_infos):
        super(LightningBridge, self).__init__()

        self.last_lr = None
        self.scheduler = None

        self.args = args
        self.training_stage = getattr(args.general, "training_stage", 1)

        self.model_stage1 = getattr(args, "model_stage1", args.model)
        self.model_stage2 = getattr(args, "model_stage2", args.model)

        _torsion_in_uv_domain = getattr(
            self.model_stage1, "torsion_in_uv_domain", False
        )
        self.register_buffer('torsion_in_uv_domain', torch.tensor(_torsion_in_uv_domain))

        self.register_buffer('scale_coord_std', torch.tensor(2.4421))

        self.cross_max_distance = getattr(
            self.model_stage1, 'cross_max_distance', 8.0
        )

        assert args.general.dataset in ['crossdocked']
        self.dataset_name = args.general.dataset
        self.name = args.general.dataset

        self.num_lig_node_types = self.model_stage1.num_lig_node_types
        self.num_lig_edge_types = self.model_stage1.num_lig_edge_types

        self.datadir = args.general.datadir
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.data_transform = None

        self.lr = args.general.initial_lr
        self.batch_size = args.general.batch_size
        self.num_workers = args.general.num_workers
        self.dataloader_drop_last = args.general.dataloader_drop_last

        self.lig_augment_noise = bool(getattr(args.model, "lig_augment_noise", False))
        self.lig_pos_noise_std = float(getattr(args.model, "lig_pos_noise_std", 0.0))

        self.using_decoder_aware_consistency = bool(
            getattr(self.model_stage2, "using_decoder_aware_consistency", False)
        )

        # Train metrics
        self.lambda_train = args.general.lambda_train
        self.train_loss = TrainLoss(
            training_stage=self.training_stage,
            lambda_train=args.general.lambda_train,

            torsion_in_uv_domain=self.torsion_in_uv_domain,
            dataset_infos=dataset_infos,

            scale_coord_std=getattr(self, 'scale_coord_std', None),

            using_decoder_aware_consistency=self.using_decoder_aware_consistency,

        )
        if self.training_stage == 1:
            self.train_metrics = TrainMolecularMetrics(dataset_infos)

        # Val Metrics
        if self.training_stage == 1:
            self.val_class_metrics = ValPerClassMolecularMetrics(dataset_infos)

            self.val_metrics = torchmetrics.MetricCollection([
                custom_metrics.ValLigPosCenteredMSE()
            ])
            # self.val_metrics.add_metrics(custom_metrics.ValLigTranslationMSE())
            self.val_metrics.add_metrics(
                custom_metrics.ValLigTranslationTrainStyleLoss(
                    scale_coord_std=self.scale_coord_std
                )
            )

            self.val_metrics.add_metrics(custom_metrics.ValLigTranslationHotspotMSE())
            self.val_metrics.add_metrics(
                custom_metrics.ValLigTranslationCoarseTrainStyleLoss(
                    scale_coord_std=float(self.scale_coord_std)
                )
            )

            self.val_metrics.add_metrics(custom_metrics.ValLigPosMSE())
            self.val_metrics.add_metrics(custom_metrics.ValLigTranslationHeadMSE())

            self.val_metrics.add_metrics(custom_metrics.ValHCE())
            self.val_metrics.add_metrics(custom_metrics.ValECE())

            self.val_metrics.add_metrics(
                custom_metrics.ValRadianSmoothL1LossMasked(
                    radian_beta=getattr(args.general, 'radian_beta', 0.1 * torch.pi),
                    radian_circle_penalty=getattr(args.general, 'radian_circle_penalty', 0.)))
            self.val_metrics.add_metrics(custom_metrics.ValSO3GeoLoss())
            self.val_metrics.add_metrics(custom_metrics.ValRecTranslationMSE())

            self.val_metrics.add_metrics(custom_metrics.ValLigInteractionMSE())
            self.val_metrics.add_metrics(custom_metrics.ValLig2RecInteractionMSE())
            self.val_metrics.add_metrics(
                custom_metrics.ValLig2RecNearestSmoothL1(
                    beta=(0.5 / float(self.scale_coord_std)) if self.scale_coord_std is not None else 0.2
                )
            )
            self.val_metrics.add_metrics(custom_metrics.ValRecPosMSE())

            self.val_metrics.add_metrics(custom_metrics.ValKLCoord())
            self.val_metrics.add_metrics(custom_metrics.ValKLNode())
            self.val_metrics.add_metrics(custom_metrics.ValKLHalfedge())

        elif self.training_stage == 2:
            self.val_metrics = torchmetrics.MetricCollection([custom_metrics.ValLigPosMSE_latent()])
            self.val_metrics.add_metrics(custom_metrics.ValHMSE_latent())
            self.val_metrics.add_metrics(custom_metrics.ValEMSE_latent())

            if self.using_decoder_aware_consistency:
                self.val_metrics.add_metrics(custom_metrics.ValLigPosMSE_consistency())
                self.val_metrics.add_metrics(custom_metrics.ValHMSE_consistency())
                self.val_metrics.add_metrics(custom_metrics.ValEMSE_consistency())
                self.val_metrics.add_metrics(custom_metrics.ValLigTranslationMSE_consistency())
        else:
            raise NotImplementedError

        self.save_hyperparameters(ignore=['train_metrics', 'val_sampling_metrics', 'test_sampling_metrics',
                                          'train_smiles'])

        schedule_cfg = self.model_stage2 if self.training_stage == 2 else self.model_stage1
        self.schedule_sampler = create_named_schedule_sampler(self.training_stage, schedule_cfg)

        ligand_node_type_counts_raw = np.load(
            Path(
                args.general.datadir).expanduser().resolve() / 'statistics' / 'train_ligand_node_type_counts.npy')
        ligand_edge_type_counts_raw = np.load(
            Path(args.general.datadir).expanduser().resolve() / 'statistics' / 'train_ligand_edge_type_counts.npy')

        eps = 1e-8
        ligand_node_type_proportions = ligand_node_type_counts_raw / ligand_node_type_counts_raw.sum()
        ligand_node_type_proportions = np.clip(ligand_node_type_proportions, eps, None)
        ligand_node_type_proportions /= ligand_node_type_proportions.sum()
        ligand_edge_type_proportions = ligand_edge_type_counts_raw / ligand_edge_type_counts_raw.sum()
        ligand_edge_type_proportions = np.clip(ligand_edge_type_proportions, eps, None)
        ligand_edge_type_proportions /= ligand_edge_type_proportions.sum()

        s1 = self.model_stage1
        noise_cfg = self.model_stage2 if self.training_stage == 2 else self.model_stage1

        complex_equivariant_dynamics = ComplexEquivariantDynamics(
            time_embedding_type=s1.time_embedding_type,
            sigma_emb_dim=s1.sigma_emb_dim,

            num_lig_node_types=s1.num_lig_node_types,
            num_lig_edge_types=s1.num_lig_edge_types,

            node_emb_dim=s1.node_emb_dim,
            edge_emb_dim=s1.edge_emb_dim,

            lig_node_latent_dim=s1.lig_node_latent_dim,
            lig_edge_latent_dim=s1.lig_edge_latent_dim,

            node_hidden_dim=s1.node_hidden_dim,
            edge_hidden_dim=s1.edge_hidden_dim,

            diffusion_num_blocks=s1.diffusion_num_blocks,

            lig_lig_distance_cutoff=getattr(
                s1, 'lig_lig_distance_cutoff', 12.0
            ),
            pro_pro_distance_cutoff=getattr(
                s1, 'pro_pro_distance_cutoff', 15.0
            ),
            lig_pro_distance_cutoff=getattr(
                s1, 'lig_pro_distance_cutoff', 20.0
            ),

            cross_max_distance=self.cross_max_distance,
            cross_knn_k=getattr(
                s1, 'cross_knn_k', 8
            ),

            distance_emb_dim=getattr(
                s1, 'distance_emb_dim', 16
            ),
            atom_max_neighbors=getattr(
                s1, 'atom_max_neighbors', 8
            ),
            use_gate=s1.use_gate,
            act_fn=getattr(s1, 'act_fn', 'relu'),

            torsion_in_uv_domain=self.torsion_in_uv_domain,
            reflection_equiv=getattr(s1, 'reflection_equiv', False),

            dynamic_cross_each_block=getattr(s1, 'dynamic_cross_each_block', False),

            ligand_node_proportions=ligand_node_type_proportions,
            ligand_edge_proportions=ligand_edge_type_proportions,

            pocket_motion_mode=getattr(s1, "pocket_motion_mode", "full"),
        )

        lig_autoencoder = EGNN_AutoEncoder(
            node_emb_dim=s1.node_emb_dim,
            edge_emb_dim=s1.edge_emb_dim,
            node_hidden_dim=s1.node_hidden_dim,
            edge_hidden_dim=s1.edge_hidden_dim,
            lig_node_latent_dim=s1.lig_node_latent_dim,
            lig_edge_latent_dim=s1.lig_edge_latent_dim,
            encoder_num_blocks=getattr(s1, 'encoder_num_blocks', 1),
            decoder_num_blocks=getattr(s1, 'decoder_num_blocks', 1),
            use_gate=s1.use_gate,
            distance_emb_dim=getattr(s1, 'distance_emb_dim', 16),
            lig_lig_distance_cutoff=getattr(s1, 'lig_lig_distance_cutoff', 10.0),
            act_fn=getattr(s1, 'act_fn', 'relu'),
            reflection_equiv=getattr(s1, 'reflection_equiv', False),
        )

        self.diffusion = ComplexKarrasDenoiser(
            complex_equivariant_dynamics=complex_equivariant_dynamics,
            lig_autoencoder=lig_autoencoder,
            num_lig_node_types=s1.num_lig_node_types,
            num_lig_edge_types=s1.num_lig_edge_types,
            node_emb_dim=s1.node_emb_dim,
            edge_emb_dim=s1.edge_emb_dim,
            hidden_dim=s1.node_hidden_dim,

            sigma_data=s1.sigma_data,
            sigma_data_end=s1.sigma_data_end,
            sigma_min=s1.sigma_min,
            sigma_max=s1.sigma_max,
            cov_xy=s1.cov_xy,

            master_sigma_key=getattr(s1, 'master_sigma_key', 'lig_coord'),

            cross_max_distance=self.cross_max_distance,
            lig_pro_distance_cutoff=getattr(s1, 'lig_pro_distance_cutoff', 20.0),
            distance_emb_dim=getattr(s1, 'distance_emb_dim', 16),
            cross_knn_k=getattr(
                s1, 'cross_knn_k', 8
            ),

            scale_coord_std=self.scale_coord_std,
            torsion_in_uv_domain=self.torsion_in_uv_domain,
            training_stage=self.training_stage,
            act_fn=getattr(s1, 'act_fn', 'relu'),
            plm_embedding_type=s1.plm_embedding_type,
            num_rec_node_types=s1.num_rec_node_types,


            latent_robust_prob=getattr(
                s1, 'latent_robust_prob', 0.0
            ),
            latent_robust_node_noise_std=getattr(
                s1, 'latent_robust_node_noise_std', 0.0
            ),
            latent_robust_halfedge_noise_std=getattr(
                s1, 'latent_robust_halfedge_noise_std', 0.0
            ),
            latent_robust_coord_noise_std=getattr(
                s1, 'latent_robust_coord_noise_std', 0.0
            ),


            lig_node_edge_embedding_noise_std=getattr(
                noise_cfg, 'lig_node_edge_embedding_noise_std', 0.01
            ),

            lig_node_feature_dropout=getattr(
                noise_cfg, 'lig_node_feature_dropout', 0.0
            ),
            lig_edge_feature_dropout=getattr(
                noise_cfg, 'lig_edge_feature_dropout', 0.0
            ),

            rec_node_feature_dropout=getattr(
                noise_cfg, 'rec_node_feature_dropout', 0.0
            ),
            rec_node_feature_noise_std=getattr(
                noise_cfg, 'rec_node_feature_noise_std', 0.0
            ),
            rec_cond_coord_noise_std=getattr(
                noise_cfg, 'rec_cond_coord_noise_std', 0.0
            ),

            translation_local_radius=getattr(
                s1, 'translation_local_radius', 5.0
            ),
            translation_local_topk=getattr(
                s1, 'translation_local_topk', 32
            ),
            translation_refine_radius=getattr(
                s1, 'translation_refine_radius', 4.5
            ),
            translation_refine_topk=getattr(
                s1, 'translation_refine_topk', 24
            ),
            translation_num_refine_iters=getattr(
                s1, 'translation_num_refine_iters', 2
            ),
            translation_refine_step_scale=getattr(
                s1, 'translation_refine_step_scale', 0.5
            ),
            translation_refine_max_step=getattr(
                s1, 'translation_refine_max_step', 1.0
            ),
            translation_lig_feat_dropout=getattr(
                noise_cfg, 'translation_lig_feat_dropout', 0.1
            ),
            translation_lig_coord_noise_std=getattr(
                noise_cfg, 'translation_lig_coord_noise_std', 0.1
            ),

            pocket_motion_mode=getattr(s1, "pocket_motion_mode", "full"),
        )

        self.latent_diffusion = None

        self.register_buffer(
            "latent_node_mean",
            torch.zeros(int(s1.lig_node_latent_dim), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "latent_halfedge_mean",
            torch.zeros(int(s1.lig_edge_latent_dim), dtype=torch.float32),
            persistent=True,
        )

        self.register_buffer(
            "latent_node_scale",
            torch.ones(int(s1.lig_node_latent_dim), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "latent_halfedge_scale",
            torch.ones(int(s1.lig_edge_latent_dim), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "latent_coord_scale",
            torch.tensor(1.0, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "latent_mean_initialized",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )

        self._latent_bank = None
        self._latent_bank_meta = None

        # -------- stage2 EMA for latent_diffusion --------
        self.latent_ema_enabled = bool(
            getattr(
                self.model_stage2, "use_ema", False)
        )
        self.latent_ema_decay = float(
            getattr(
                self.model_stage2, "ema_decay", 0.9999)
        )
        self._latent_ema_state = None
        self._latent_ema_backup = None
        self._latent_ema_applied_for_val = False

        self.log_every_steps = args.general.log_every_steps

        self.dataset_infos = dataset_infos

        #  distribution of nodes
        self.size_distribution = JointDistributionNodes(np.load(
            Path(
                args.general.datadir).expanduser().resolve() / 'statistics' / 'train_ligand_pocket_node_size_distribution.npy'))

        self.set_stage(self.training_stage)

    def _adapt_stat_tensor_for_buffer(self, x: torch.Tensor, ref: torch.Tensor, name: str):
        if x.shape == ref.shape:
            return x

        if x.ndim == 0 and ref.ndim == 1 and ref.numel() == 1:
            print(f"[latent stats] adapt scalar -> [1] for {name}", flush=True)
            return x.reshape(1)

        raise RuntimeError(
            f"Incompatible shape for {name}: got {tuple(x.shape)}, expected {tuple(ref.shape)}"
        )

    def _sanitize_state_dict_for_latent_stats(self, state_dict):
        state_dict = dict(state_dict)

        keys = [
            "latent_node_mean",
            "latent_halfedge_mean",
            "latent_node_scale",
            "latent_halfedge_scale",
            "latent_coord_scale",
        ]

        for k in keys:
            if k not in state_dict:
                continue
            ref = getattr(self, k)
            try:
                state_dict[k] = self._adapt_stat_tensor_for_buffer(state_dict[k], ref, k)
            except RuntimeError:
                print(
                    f"[state_dict sanitize] drop incompatible key {k}: "
                    f"ckpt_shape={tuple(state_dict[k].shape)}, model_shape={tuple(ref.shape)}",
                    flush=True
                )
                state_dict.pop(k, None)

        missing_any = any(k not in state_dict for k in keys)
        if missing_any:
            state_dict.pop("latent_mean_initialized", None)

        return state_dict

    @staticmethod
    def _ns_get(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _to_namespace(x):
        if isinstance(x, Namespace):
            return x
        if isinstance(x, dict):
            return Namespace(**{k: LightningBridge._to_namespace(v) for k, v in x.items()})
        if isinstance(x, list):
            return [LightningBridge._to_namespace(v) for v in x]
        return x

    @staticmethod
    def _move_to_device(x, device):
        if torch.is_tensor(x):
            return x.to(device)
        if isinstance(x, dict):
            return {k: LightningBridge._move_to_device(v, device) for k, v in x.items()}
        if isinstance(x, list):
            return [LightningBridge._move_to_device(v, device) for v in x]
        if isinstance(x, tuple):
            return tuple(LightningBridge._move_to_device(v, device) for v in x)
        return x

    def _latent_stats_cache_file(self):
        s2_encoder_sample = bool(getattr(self.model_stage2, "encoder_sample", True))
        stage1_ckpt = getattr(self.args.general, "stage1_ckpt", None)
        if stage1_ckpt is None:
            raise ValueError("stage1_ckpt is required for stage2 latent stats cache.")
        stage1_ckpt = Path(stage1_ckpt).expanduser().resolve()
        return stage1_ckpt.parent.parent / f"{stage1_ckpt.stem}_stage2_latent_stats_encodersample{s2_encoder_sample}.pt"

    def _build_latent_diffusion(self):
        if self.latent_diffusion is not None:
            return

        s2 = self.model_stage2

        node_latent_dim = int(self.diffusion.lig_autoencoder.lig_node_latent_dim.item())
        edge_latent_dim = int(self.diffusion.lig_autoencoder.lig_edge_latent_dim.item())

        self.latent_diffusion = LatentKarrasDenoiser(
            diffusion_num_blocks=s2.diffusion_num_blocks,
            node_latent_dim=node_latent_dim,
            edge_latent_dim=edge_latent_dim,
            node_hidden_dim=s2.node_hidden_dim,
            edge_hidden_dim=s2.edge_hidden_dim,
            time_embedding_type=s2.time_embedding_type,
            sigma_emb_dim=s2.sigma_emb_dim,
            distance_emb_dim=s2.distance_emb_dim,

            lig_lig_distance_cutoff=s2.lig_lig_distance_cutoff,

            sigma_data_latent=s2.sigma_data_latent,

            use_gate=s2.use_gate,
            act_fn=s2.act_fn,
            reflection_equiv=getattr(s2, 'reflection_equiv', False),

            use_pocket_condition=getattr(s2, 'use_pocket_condition', True),
            rec_node_feature_dropout=getattr(s2, 'rec_node_feature_dropout', 0.0),
            rec_node_feature_noise_std=getattr(s2, 'rec_node_feature_noise_std', 0.0),

            rec_cond_coord_noise_std=getattr(s2, 'rec_cond_coord_noise_std', 0.0),
            rec_local_geom_k=getattr(s2, 'rec_local_geom_k', 8),

            rec_graph_cond_dropout=getattr(s2, "rec_graph_cond_dropout", 0.0),
        )
        self._maybe_init_latent_ema()

    def _maybe_init_latent_ema(self):
        if not self.latent_ema_enabled:
            return
        if self.latent_diffusion is None:
            return
        if self._latent_ema_state is not None:
            return

        self._latent_ema_state = {
            k: v.detach().cpu().clone()
            for k, v in self.latent_diffusion.state_dict().items()
        }

    @torch.no_grad()
    def _update_latent_ema(self):
        if not self.latent_ema_enabled:
            return
        if self.latent_diffusion is None:
            return

        self._maybe_init_latent_ema()
        decay = self.latent_ema_decay
        model_state = self.latent_diffusion.state_dict()

        for k, v in model_state.items():
            ema_v = self._latent_ema_state[k]
            v = v.detach().to(device=ema_v.device, dtype=ema_v.dtype)
            if torch.is_floating_point(v):
                ema_v.mul_(decay).add_(v, alpha=1.0 - decay)
            else:
                ema_v.copy_(v)

    def _load_latent_ema_from_checkpoint_dict(self, ckpt: dict):
        ema_state = ckpt.get("latent_diffusion_ema_state", None)
        if ema_state is None:
            return

        self._latent_ema_state = {
            k: v.detach().cpu().clone()
            for k, v in ema_state.items()
        }

    def _apply_latent_ema_weights(self):
        if not self.latent_ema_enabled:
            return False
        if self.latent_diffusion is None:
            return False
        if self._latent_ema_state is None:
            return False

        self._latent_ema_backup = {
            k: v.detach().clone()
            for k, v in self.latent_diffusion.state_dict().items()
        }
        self.latent_diffusion.load_state_dict(self._latent_ema_state, strict=False)
        return True

    def _restore_latent_ema_weights(self):
        if self._latent_ema_backup is None:
            return
        if self.latent_diffusion is None:
            self._latent_ema_backup = None
            return

        self.latent_diffusion.load_state_dict(self._latent_ema_backup, strict=False)
        self._latent_ema_backup = None

    @contextmanager
    def _latent_ema_scope(self):
        applied = self._apply_latent_ema_weights()
        try:
            yield
        finally:
            if applied:
                self._restore_latent_ema_weights()

    def _make_stage2_augmented_endpoint(self, lig_clean):
        if self.training_stage != 2:
            return lig_clean

        lig_aug = self._clone_stage2_latent_branch(lig_clean)
        device = lig_aug["lig_node"]["z"].device

        # =========================================================
        # 1) additive noise in normalized latent space
        # z_hat <- z_hat + eps * alpha
        # =========================================================
        noise_prob = float(getattr(self.model_stage2, "target_latent_noise_prob", 0.0))
        if torch.rand((), device=device) > noise_prob:
            return lig_aug

        # z_noisy = z + randn * std
        def _rand_std(max_std: float, ref: torch.Tensor):
            if max_std <= 0.0:
                return None
            return torch.rand((), device=ref.device, dtype=ref.dtype) * max_std

        _node_std = float(getattr(self.model_stage2, "target_node_noise_std", 0.0))
        _halfedge_std = float(getattr(self.model_stage2, "target_halfedge_noise_std", 0.0))
        _coord_std = float(getattr(self.model_stage2, "target_coord_noise_std", 0.0))

        node_std = _rand_std(_node_std, lig_aug['lig_node']['z'])
        if node_std is not None:
            lig_aug['lig_node']['z'] = (
                    lig_aug['lig_node']['z']
                    + torch.randn_like(lig_aug['lig_node']['z']) * node_std
            )

        halfedge_std = _rand_std(_halfedge_std, lig_aug['lig_halfedge']['z'])
        if halfedge_std is not None:
            lig_aug['lig_halfedge']['z'] = (
                    lig_aug['lig_halfedge']['z']
                    + torch.randn_like(lig_aug['lig_halfedge']['z']) * halfedge_std
            )

        coord_std = _rand_std(_coord_std, lig_aug['lig_coord']['z_centered'])
        if coord_std is not None:
            coord_noise = torch.randn_like(lig_aug['lig_coord']['z_centered']) * coord_std
            coord_noise = remove_mean_batch(coord_noise, lig_aug['mask']['lig_coord'])
            lig_aug['lig_coord']['z_centered'] = lig_aug['lig_coord']['z_centered'] + coord_noise
            lig_aug['lig_coord']['z_centered'] = remove_mean_batch(
                lig_aug['lig_coord']['z_centered'],
                lig_aug['mask']['lig_coord']
            )

        # =========================================================
        # 2) normalized-space prior mix
        #    z <- alpha z + sqrt(1-alpha^2) * xi
        # =========================================================
        prior_mix_prob = float(getattr(self.model_stage2, "target_prior_mix_prob", 0.0))
        if prior_mix_prob > 0.0 and torch.rand((), device=device) < prior_mix_prob:
            alpha_min = float(getattr(self.model_stage2, "target_prior_mix_alpha_min", 0.96))
            alpha_max = float(getattr(self.model_stage2, "target_prior_mix_alpha_max", 0.98))
            alpha = torch.empty((), device=device).uniform_(alpha_min, alpha_max)
            beta = torch.sqrt(torch.clamp(1.0 - alpha ** 2, min=0.0))

            lig_aug["lig_node"]["z"] = (
                    alpha * lig_aug["lig_node"]["z"] +
                    beta * torch.randn_like(lig_aug["lig_node"]["z"])
            )

            lig_aug["lig_halfedge"]["z"] = (
                    alpha * lig_aug["lig_halfedge"]["z"] +
                    beta * torch.randn_like(lig_aug["lig_halfedge"]["z"])
            )

            coord_noise = beta * torch.randn_like(lig_aug["lig_coord"]["z_centered"])
            coord_noise = remove_mean_batch(coord_noise, lig_aug["mask"]["lig_coord"])
            lig_aug["lig_coord"]["z_centered"] = remove_mean_batch(
                alpha * lig_aug["lig_coord"]["z_centered"] + coord_noise,
                lig_aug["mask"]["lig_coord"]
            )

        return lig_aug

    def set_stage(self, stage: int):
        self.training_stage = stage

        self.diffusion.training_stage = stage

        if stage == 2 and self.latent_diffusion is None:
            self._build_latent_diffusion()

        if stage == 1:
            for p in self.diffusion.parameters():
                p.requires_grad = True
            self.diffusion.train()

            if self.latent_diffusion is not None:
                for p in self.latent_diffusion.parameters():
                    p.requires_grad = False
                self.latent_diffusion.eval()

        elif stage == 2:
            assert self.latent_diffusion is not None

            for p in self.diffusion.parameters():
                p.requires_grad = False
            self.diffusion.eval()

            for p in self.latent_diffusion.parameters():
                p.requires_grad = True
            self.latent_diffusion.train()

        else:
            raise ValueError(f"Unknown stage: {stage}")

    def configure_optimizers(self):
        if self.training_stage == 1:
            init_learning_rate = 1e-6
            params = self.diffusion.parameters()

            optimizer = torch.optim.AdamW(
                params,
                lr=init_learning_rate,
                amsgrad=True,
                betas=(0.99, 0.999),
                weight_decay=self.args.general.weight_decay
            )

        elif self.training_stage == 2:
            assert self.latent_diffusion is not None
            init_learning_rate = 1e-6
            params = self.latent_diffusion.parameters()

            optimizer = torch.optim.AdamW(
                params,
                lr=init_learning_rate,
                amsgrad=True,
                betas=(0.99, 0.999),
                weight_decay=self.args.general.weight_decay
            )

        else:
            raise ValueError("Unknown training stage")

        return optimizer

    def setup(self, stage: Optional[str] = None):
        if stage != 'fit':
            raise NotImplementedError

        common_kwargs = dict(
            scale_coord_std=self.scale_coord_std,
            torsion_in_uv_domain=self.torsion_in_uv_domain,
        )

        self.train_dataset = NPZDataset(
            np_root=self.datadir,
            split='train',
            pocket_motion_mode=self.diffusion.pocket_motion_mode,
            **common_kwargs,
        )
        self.val_dataset = NPZDataset(
            np_root=self.datadir,
            split='val',
            pocket_motion_mode=self.diffusion.pocket_motion_mode,
            **common_kwargs,
        )

        if self.training_stage == 2 and not bool(self.latent_mean_initialized.item()):
            self._prepare_stage2_latent_statistics()

    def load_from_stage1(self, ckpt_path: str):
        print(f"\n[Stage1 Weight Loading] loading checkpoint from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)

        filtered_state_dict = {
            k: v for k, v in state_dict.items()
            if k.startswith("diffusion.")
        }

        state_dict = self._sanitize_state_dict_for_latent_stats(state_dict)
        load_info = self.load_state_dict(state_dict, strict=False)

        missing = getattr(load_info, 'missing_keys', [])
        unexpected = getattr(load_info, 'unexpected_keys', [])

        print(f"[Stage1 Weights Loaded] {len(filtered_state_dict)} tensors loaded.")
        if len(missing) > 0:
            print(f"  missing keys (first 5): {missing[:5]}")
        if len(unexpected) > 0:
            print(f"  unexpected keys (first 5): {unexpected[:5]}")

        return load_info

    def load_full_stage2(self, ckpt_path: str):
        print(f"\n[Stage2 Full Loading] loading checkpoint from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        load_info = self.load_state_dict(state_dict, strict=False)
        self._load_latent_ema_from_checkpoint_dict(ckpt)

        missing = getattr(load_info, 'missing_keys', [])
        unexpected = getattr(load_info, 'unexpected_keys', [])

        print(f"[Stage2 Full Loaded] {len(state_dict)} tensors loaded.")
        if len(missing) > 0:
            print(f"  missing keys (first 5): {missing[:5]}")
        if len(unexpected) > 0:
            print(f"  unexpected keys (first 5): {unexpected[:5]}")

        return load_info

    @classmethod
    def load_for_sampling(cls, ckpt_path: str, dataset_infos, map_location="cpu"):
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        hp = ckpt.get("hyper_parameters", {})
        saved_args = cls._ns_get(hp, "args", hp)
        saved_args = cls._to_namespace(saved_args)

        model = cls(args=saved_args, dataset_infos=dataset_infos)
        state_dict = model._sanitize_state_dict_for_latent_stats(ckpt["state_dict"])
        model.load_state_dict(state_dict, strict=False)
        model._load_latent_ema_from_checkpoint_dict(ckpt)
        model.eval()
        return model

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        if self.latent_ema_enabled and self._latent_ema_state is not None:
            checkpoint["latent_diffusion_ema_state"] = {
                k: v.detach().cpu().clone()
                for k, v in self._latent_ema_state.items()
            }

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        self._load_latent_ema_from_checkpoint_dict(checkpoint)

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.training_stage == 2 and self.latent_diffusion is not None:
            self._update_latent_ema()

    @torch.inference_mode()
    def _prepare_stage2_latent_statistics(self):
        if bool(self.latent_mean_initialized.item()):
            return

        cache_file = self._latent_stats_cache_file()

        is_dist = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_dist else 0

        print(f"[rank{rank}] enter _prepare_stage2_latent_statistics", flush=True)

        if cache_file.exists():
            print(f"[rank{rank}] found cache: {cache_file}", flush=True)
            stats = torch.load(cache_file, map_location="cpu")
            if stats.get("stage1_ckpt", None) != str(Path(self.args.general.stage1_ckpt).expanduser().resolve()):
                raise RuntimeError("Latent stats cache does not match current stage1_ckpt.")

            self.latent_node_mean.copy_(stats["latent_node_mean"])
            self.latent_halfedge_mean.copy_(stats["latent_halfedge_mean"])
            self.latent_node_scale.copy_(stats["latent_node_scale"])
            self.latent_halfedge_scale.copy_(stats["latent_halfedge_scale"])
            self.latent_coord_scale.copy_(stats["latent_coord_scale"])
            self.latent_mean_initialized.fill_(True)

            print(f"[rank{rank}] loaded latent stats cache done", flush=True)
            return

        if rank == 0:
            print(f"[rank0] start computing latent stats on CPU", flush=True)

            self.diffusion.cpu()
            self.diffusion.eval()

            old_num_threads = torch.get_num_threads()
            cpu_threads = max(1, int(os.cpu_count() * 0.5))
            torch.set_num_threads(cpu_threads)

            loader = DataLoader(
                self.train_dataset,
                batch_size=128,
                shuffle=False,
                num_workers=0,
                collate_fn=self.train_dataset.collate_fn,
                pin_memory=False,
                drop_last=False,
                persistent_workers=False,
            )

            print(f"[rank0] len(loader) = {len(loader)}", flush=True)

            # ---------- for mean ----------
            node_sum = torch.zeros_like(self.latent_node_mean, dtype=torch.float64, device="cpu")
            halfedge_sum = torch.zeros_like(self.latent_halfedge_mean, dtype=torch.float64, device="cpu")
            node_count = 0
            halfedge_count = 0

            # ---------- for second moment ----------
            node_sq_sum = torch.zeros_like(self.latent_node_mean, dtype=torch.float64, device="cpu")
            halfedge_sq_sum = torch.zeros_like(self.latent_halfedge_mean, dtype=torch.float64, device="cpu")
            coord_sq_sum = torch.tensor(0.0, dtype=torch.float64, device="cpu")

            coord_elem_count = 0

            for i, batch in enumerate(loader):
                if i % 50 == 0:
                    print(f"[rank0] latent stats batch {i}/{len(loader)}", flush=True)

                lig, rec = batch[0], batch[1]
                lig = self._move_to_device(lig, torch.device("cpu"))
                rec = self._move_to_device(rec, torch.device("cpu"))

                s2_encoder_sample = bool(getattr(self.model_stage2, "encoder_sample", True))
                lig, _ = self.diffusion.generate_end_point(
                    lig,
                    rec,
                    using_lig_node_edge_embedding_noise=False,
                    encoder_sample=s2_encoder_sample,
                )

                node_z = lig["lig_node"]["z"].detach().to(torch.float64).cpu()  # [Nn, Dn]
                halfedge_z = lig["lig_halfedge"]["z"].detach().to(torch.float64).cpu()  # [Ne, De]
                coord_z = lig["lig_coord"]["z_centered"].detach().to(torch.float64).cpu()  # [Nc, 3]

                # mean
                node_sum += node_z.sum(dim=0)
                halfedge_sum += halfedge_z.sum(dim=0)
                node_count += node_z.shape[0]
                halfedge_count += halfedge_z.shape[0]

                # second moment
                node_sq_sum += (node_z ** 2).sum(dim=0)
                halfedge_sq_sum += (halfedge_z ** 2).sum(dim=0)
                coord_sq_sum += (coord_z ** 2).sum()

                coord_elem_count += coord_z.numel()

                del batch, lig, node_z, halfedge_z, coord_z

            if node_count == 0 or halfedge_count == 0 or coord_elem_count == 0:
                raise RuntimeError("Empty latent statistics when computing stage2 stats.")

            # ---------- means ----------
            latent_node_mean = (node_sum / node_count).float()
            latent_halfedge_mean = (halfedge_sum / halfedge_count).float()

            # ---------- per-dim std for node / halfedge; scalar rms for coord ----------
            node_second_moment = node_sq_sum / max(node_count, 1)  # [Dn]
            halfedge_second_moment = halfedge_sq_sum / max(halfedge_count, 1)  # [De]

            node_var = node_second_moment - latent_node_mean.to(torch.float64).pow(2)
            halfedge_var = halfedge_second_moment - latent_halfedge_mean.to(torch.float64).pow(2)

            latent_node_scale = torch.sqrt(node_var.clamp_min(1e-12)).float()  # [Dn]
            latent_halfedge_scale = torch.sqrt(halfedge_var.clamp_min(1e-12)).float()  # [De]
            latent_coord_scale = torch.sqrt((coord_sq_sum / max(coord_elem_count, 1)).clamp_min(1e-12)).float()

            print(
                "[rank0] latent stats:"
                f" node_std_mean={float(latent_node_scale.mean()):.6f}"
                f" node_std_min={float(latent_node_scale.min()):.6f}"
                f" node_std_max={float(latent_node_scale.max()):.6f}"
                f" halfedge_std_mean={float(latent_halfedge_scale.mean()):.6f}"
                f" halfedge_std_min={float(latent_halfedge_scale.min()):.6f}"
                f" halfedge_std_max={float(latent_halfedge_scale.max()):.6f}"
                f" coord_rms={float(latent_coord_scale):.6f}",
                flush=True
            )

            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "latent_node_mean": latent_node_mean.cpu(),
                    "latent_halfedge_mean": latent_halfedge_mean.cpu(),
                    "latent_node_scale": latent_node_scale.cpu(),
                    "latent_halfedge_scale": latent_halfedge_scale.cpu(),
                    "latent_coord_scale": latent_coord_scale.cpu(),
                    "stage1_ckpt": str(Path(self.args.general.stage1_ckpt).expanduser().resolve()),
                },
                cache_file,
            )
            print(f"[rank0] latent stats cache saved to {cache_file}", flush=True)

            del loader, node_sum, halfedge_sum
            gc.collect()
            torch.set_num_threads(old_num_threads)

        if is_dist:
            print(f"[rank{rank}] before barrier", flush=True)
            dist.barrier()
            print(f"[rank{rank}] after barrier", flush=True)

        stats = torch.load(cache_file, map_location="cpu")
        self.latent_node_mean.copy_(stats["latent_node_mean"])
        self.latent_halfedge_mean.copy_(stats["latent_halfedge_mean"])
        self.latent_node_scale.copy_(stats["latent_node_scale"])
        self.latent_halfedge_scale.copy_(stats["latent_halfedge_scale"])
        self.latent_coord_scale.copy_(stats["latent_coord_scale"])
        self.latent_mean_initialized.fill_(True)
        print(f"[rank{rank}] latent stats ready", flush=True)

    def _center_stage2_latents(self, lig):
        if not bool(self.latent_mean_initialized.item()):
            raise RuntimeError("Stage2 latent means are not initialized.")

        lig['lig_node']['z'] = lig['lig_node']['z'] - self.latent_node_mean.to(
            lig['lig_node']['z'].device, lig['lig_node']['z'].dtype
        )
        lig['lig_halfedge']['z'] = lig['lig_halfedge']['z'] - self.latent_halfedge_mean.to(
            lig['lig_halfedge']['z'].device, lig['lig_halfedge']['z'].dtype
        )

        return lig

    def _scale_stage2_latents(self, lig):
        if not bool(self.latent_mean_initialized.item()):
            raise RuntimeError("Stage2 latent stats are not initialized.")

        lig['lig_node']['z'] = lig['lig_node']['z'] / self.latent_node_scale.to(
            lig['lig_node']['z'].device, lig['lig_node']['z'].dtype
        )
        lig['lig_halfedge']['z'] = lig['lig_halfedge']['z'] / self.latent_halfedge_scale.to(
            lig['lig_halfedge']['z'].device, lig['lig_halfedge']['z'].dtype
        )
        lig['lig_coord']['z_centered'] = lig['lig_coord']['z_centered'] / self.latent_coord_scale.to(
            lig['lig_coord']['z_centered'].device, lig['lig_coord']['z_centered'].dtype
        )
        return lig

    def _clone_stage2_latent_branch(self, lig):
        lig2 = dict(lig)

        lig2["lig_node"] = dict(lig["lig_node"])
        lig2["lig_halfedge"] = dict(lig["lig_halfedge"])
        lig2["lig_coord"] = dict(lig["lig_coord"])

        lig2["lig_node"]["z"] = lig["lig_node"]["z"].clone()
        lig2["lig_halfedge"]["z"] = lig["lig_halfedge"]["z"].clone()
        lig2["lig_coord"]["z_centered"] = lig["lig_coord"]["z_centered"].clone()

        return lig2

    def _apply_latent_dim_dropout(self, z, p: float):
        if p <= 0.0 or (not self.training):
            return z
        keep_prob = 1.0 - p
        mask = torch.empty(1, z.size(-1), device=z.device, dtype=z.dtype).bernoulli_(keep_prob)
        return z * (mask / keep_prob)

    @staticmethod
    def _safe_mse(pred, target):
        if pred.numel() == 0 or target.numel() == 0:
            return pred.new_zeros(())
        return (pred - target).pow(2).mean()

    def _recover_stage2_latents_to_stage1_space(
            self,
            lig,
            latent_coord,
            latent_node,
            latent_halfedge,
    ):
        # inverse scale
        z_coord = latent_coord * self.latent_coord_scale.to(
            latent_coord.device, latent_coord.dtype
        )
        z_node = latent_node * self.latent_node_scale.to(
            latent_node.device, latent_node.dtype
        )
        z_halfedge = latent_halfedge * self.latent_halfedge_scale.to(
            latent_halfedge.device, latent_halfedge.dtype
        )

        z_node = z_node + self.latent_node_mean.to(z_node.device, z_node.dtype)
        z_halfedge = z_halfedge + self.latent_halfedge_mean.to(
            z_halfedge.device, z_halfedge.dtype
        )

        z_coord = remove_mean_batch(z_coord, lig["mask"]["lig_coord"])

        dec_lig = {
            "lig_coord": {"z_centered": z_coord},
            "lig_node": {"z": z_node},
            "lig_halfedge": {"z": z_halfedge},
            "lig_edge": {"z": torch.cat([z_halfedge, z_halfedge], dim=0)},
            "mask": lig["mask"],
            "halfedge_index": lig["halfedge_index"],
            "edge_index": torch.cat(
            [lig['halfedge_index'],
             lig['halfedge_index'].flip(0)], dim=1
        ),
            "node_size": lig["node_size"],
            "halfedge_size": lig["halfedge_size"],
        }
        return dec_lig

    def _decode_stage2_latents_with_frozen_stage1(
            self,
            lig,
            rec,
            latent_coord,
            latent_node,
            latent_halfedge,
    ):
        dec_lig = self._recover_stage2_latents_to_stage1_space(
            lig=lig,
            latent_coord=latent_coord,
            latent_node=latent_node,
            latent_halfedge=latent_halfedge,
        )

        # frozen AE decoder
        lig_coord_T_centered, lig_node_T, lig_halfedge_T = \
            self.diffusion.lig_autoencoder.decode(dec_lig)

        rec_node_attr = self.diffusion.rec_node_embedding(rec["rec_node"]["T"])

        rec_node_pos = rec['rec_coord']['T']
        rec_node_R = rec['rec_backbone_rotation']['T'].index_select(
            0,
            rec['atom2residue'].long()
        )

        rec_node_attr = self.diffusion.rec_trans_ipa(
            rec_node_attr,
            rec_node_pos,
            rec_node_R,
            batch=rec["mask"]["rec_node"],
        )

        lig_translation_T, _ = self.diffusion._predict_translation_T(
            lig_node_feat=lig_node_T,
            lig_coord_centered=lig_coord_T_centered,
            lig_node_batch=dec_lig['mask']['lig_node'],
            rec_node_attr=rec_node_attr,
            rec_node_pos=rec_node_pos,
            rec_node_batch=rec['mask']['rec_node'],
        )

        return {
            "lig_coord_T_centered": lig_coord_T_centered,
            "lig_node_T": lig_node_T,
            "lig_halfedge_T": lig_halfedge_T,
            "lig_translation_T": lig_translation_T,
        }

    @torch.inference_mode()
    def _compute_retrieval_rec_ctx(self, rec):
        if self.latent_diffusion is None:
            return None
        if not bool(getattr(self.latent_diffusion, "use_pocket_condition", False)):
            return None

        if "node_size" in rec:
            node_size = rec["node_size"]
        elif "num_residue" in rec:
            node_size = rec["num_residue"]
        else:
            raise KeyError("rec must contain either 'node_size' or 'num_residue'.")

        dummy_lig = {"node_size": node_size}
        _, rec_ctx, _, _, _ = self.latent_diffusion._encode_receptor_memory(dummy_lig, rec)
        return None if rec_ctx is None else rec_ctx.detach()

    def _split_stage2_latent_batch(self, lig, rec_ctx=None):
        out = []

        node_ptr = 0
        edge_ptr = 0
        coord_ptr = 0
        batch_size = int(lig["node_size"].shape[0])

        for b in range(batch_size):
            n = int(lig["node_size"][b].item())
            e = int(lig["halfedge_size"][b].item())

            item = {
                "node_size": n,
                "halfedge_size": e,
                "lig_node_z": lig["lig_node"]["z"][node_ptr: node_ptr + n].detach().cpu(),
                "lig_halfedge_z": lig["lig_halfedge"]["z"][edge_ptr: edge_ptr + e].detach().cpu(),
                "lig_coord_z": lig["lig_coord"]["z_centered"][coord_ptr: coord_ptr + n].detach().cpu(),
                "rec_ctx": None if rec_ctx is None else rec_ctx[b].detach().cpu(),
            }
            out.append(item)

            node_ptr += n
            coord_ptr += n
            edge_ptr += e

        return out

    @torch.inference_mode()
    def prepare_latent_bank(
            self,
            cache_file=None,
            encoder_sample=False,
            # max_per_size=2048,
            force_rebuild=False,
    ):
        if self._latent_bank is not None and not force_rebuild:
            return

        cache_path = None if cache_file is None else Path(cache_file).expanduser().resolve()

        if cache_path is not None and cache_path.exists() and not force_rebuild:
            bank = torch.load(cache_path, map_location="cpu")
            self._latent_bank = bank
            self._latent_bank_meta = bank.get("meta", {})
            print(f"[latent bank] loaded from {cache_path}")
            return

        if self.train_dataset is None:
            common_kwargs = dict(
                scale_coord_std=self.scale_coord_std,
                torsion_in_uv_domain=self.torsion_in_uv_domain,
            )
            self.train_dataset = NPZDataset(
                np_root=self.datadir,
                split='train',
                pocket_motion_mode=self.diffusion.pocket_motion_mode,
                **common_kwargs,
            )

        loader = DataLoader(
            self.train_dataset,
            batch_size=500,
            shuffle=False,
            num_workers=0,
            collate_fn=self.train_dataset.collate_fn,
            pin_memory=False,
            drop_last=False,
            persistent_workers=False,
        )

        bucket_lists = defaultdict(lambda: {
            "lig_node_z": [],
            "lig_halfedge_z": [],
            "lig_coord_z": [],
            "rec_ctx": [],
        })

        self.diffusion.eval()
        self.latent_diffusion.eval()

        with self._latent_ema_scope():
            for i, batch in enumerate(loader):
                if i % 50 == 0:
                    print(f"[latent bank] batch {i}/{len(loader)}", flush=True)

                lig, rec = batch[0], batch[1]
                lig = self._move_to_device(lig, self.device)
                rec = self._move_to_device(rec, self.device)

                lig_lat, _ = self.diffusion.generate_end_point(
                    lig,
                    rec,
                    using_lig_node_edge_embedding_noise=False,
                    encoder_sample=encoder_sample,
                )

                lig_lat = self._center_stage2_latents(lig_lat)
                lig_lat = self._scale_stage2_latents(lig_lat)

                rec_ctx = self._compute_retrieval_rec_ctx(rec)
                items = self._split_stage2_latent_batch(lig_lat, rec_ctx)

                for item in items:
                    n = int(item["node_size"])
                    bucket = bucket_lists[n]

                    bucket["lig_node_z"].append(item["lig_node_z"])
                    bucket["lig_halfedge_z"].append(item["lig_halfedge_z"])
                    bucket["lig_coord_z"].append(item["lig_coord_z"])
                    if item["rec_ctx"] is not None:
                        bucket["rec_ctx"].append(item["rec_ctx"])

        bank = {
            "buckets": {},
            "available_sizes": [],
            "meta": {
                "encoder_sample": bool(encoder_sample),
                "stage1_ckpt": str(getattr(self.args.general, "stage1_ckpt", "")),
            }
        }

        for n in sorted(bucket_lists.keys()):
            bucket = bucket_lists[n]
            if len(bucket["lig_node_z"]) == 0:
                continue

            bank["buckets"][n] = {
                "lig_node_z": torch.stack(bucket["lig_node_z"], dim=0),  # [M, n, Dn]
                "lig_halfedge_z": torch.stack(bucket["lig_halfedge_z"], dim=0),  # [M, e, De]
                "lig_coord_z": torch.stack(bucket["lig_coord_z"], dim=0),  # [M, n, 3]
                "rec_ctx": None if len(bucket["rec_ctx"]) == 0 else torch.stack(bucket["rec_ctx"], dim=0),
            }
            bank["available_sizes"].append(n)

        if len(bank["available_sizes"]) == 0:
            raise RuntimeError("latent bank is empty.")

        self._latent_bank = bank
        self._latent_bank_meta = bank["meta"]

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(bank, cache_path)
            print(f"[latent bank] saved to {cache_path}")

    def _map_requested_sizes_to_latent_bank(self, num_nodes_lig: torch.Tensor):
        if self._latent_bank is None:
            raise RuntimeError("latent bank is not prepared.")

        available = [int(x) for x in self._latent_bank["available_sizes"]]
        out = num_nodes_lig.clone()

        for i in range(out.numel()):
            n = int(out[i].item())
            if n not in self._latent_bank["buckets"]:
                n = min(available, key=lambda x: abs(x - n))
            out[i] = n

        return out

    @torch.inference_mode()
    def _sample_retrieval_augmented_latent_init(
            self,
            pockets,
            num_nodes_lig,
            sigma_start,
            retrieval_topk=None,
            randomize_topk=True,
    ):
        if self._latent_bank is None:
            raise RuntimeError("latent bank is not prepared.")

        num_nodes_lig = self._map_requested_sizes_to_latent_bank(num_nodes_lig)

        node_latent_dim = int(self.diffusion.lig_autoencoder.lig_node_latent_dim.item())
        edge_latent_dim = int(self.diffusion.lig_autoencoder.lig_edge_latent_dim.item())

        # This is just for generating topology/masks/index scaffold
        lig, lig_t = sample_lig_from_gaussian(
            num_nodes_lig,
            node_dim=node_latent_dim,
            halfedge_dim=edge_latent_dim,
            device=self.device,
            coord_std=1.0,
            node_std=1.0,
            halfedge_std=1.0,
        )

        query_ctx = self._compute_retrieval_rec_ctx(pockets)
        sigma_start = float(sigma_start)

        batch_size = int(num_nodes_lig.shape[0])
        for b in range(batch_size):
            n = int(num_nodes_lig[b].item())
            bucket = self._latent_bank["buckets"][n]
            m = int(bucket["lig_node_z"].shape[0])

            if m <= 0:
                raise RuntimeError(f"latent bank bucket for size {n} is empty.")

            if query_ctx is not None and bucket["rec_ctx"] is not None:
                bank_ctx = bucket["rec_ctx"].to(device=self.device, dtype=query_ctx.dtype)  # [M, D]
                dist = (bank_ctx - query_ctx[b:b + 1]).pow(2).mean(dim=-1)  # [M]

                if retrieval_topk is not None:
                    k = min(int(retrieval_topk), int(dist.numel()))
                else:
                    k = int(dist.numel())

                topk_idx = torch.topk(dist, k=k, largest=False).indices

                if randomize_topk and k > 1:
                    pick = int(topk_idx[torch.randint(k, (1,), device=topk_idx.device)].item())
                else:
                    pick = int(topk_idx[0].item())
            else:
                pick = int(torch.randint(m, (1,), device=self.device).item())

            z_node = bucket["lig_node_z"][pick].to(self.device, lig_t["lig_node"]["z_t"].dtype)
            z_halfedge = bucket["lig_halfedge_z"][pick].to(self.device, lig_t["lig_halfedge"]["z_t"].dtype)
            z_coord = bucket["lig_coord_z"][pick].to(self.device, lig_t["lig_coord"]["z_centered_t"].dtype)

            eps_node = torch.randn_like(z_node)
            eps_halfedge = torch.randn_like(z_halfedge)
            eps_coord = torch.randn_like(z_coord)
            eps_coord = remove_mean_batch(
                eps_coord,
                torch.zeros(z_coord.size(0), dtype=torch.long, device=eps_coord.device),
            )

            x_node = z_node + sigma_start * eps_node
            x_halfedge = z_halfedge + sigma_start * eps_halfedge
            x_coord = z_coord + sigma_start * eps_coord
            x_coord = remove_mean_batch(
                x_coord,
                torch.zeros(x_coord.size(0), dtype=torch.long, device=x_coord.device),
            )

            node_mask = (lig["mask"]["lig_node"] == b)
            halfedge_mask = (lig["mask"]["lig_halfedge"] == b)
            coord_mask = (lig["mask"]["lig_coord"] == b)

            lig_t["lig_node"]["z_t"][node_mask] = x_node
            lig_t["lig_halfedge"]["z_t"][halfedge_mask] = x_halfedge
            lig_t["lig_coord"]["z_centered_t"][coord_mask] = x_coord

        return lig, lig_t


    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self.train_dataset.collate_fn,
            pin_memory=True,
            drop_last=self.dataloader_drop_last,
            persistent_workers=True if self.num_workers > 0 else False,
            prefetch_factor=2 if self.num_workers > 0 else None
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.val_dataset.collate_fn,
            pin_memory=True,
            # pin_memory=False,
            drop_last=self.dataloader_drop_last,
            persistent_workers=True if self.num_workers > 0 else False,
            # persistent_workers=False,
            prefetch_factor=2 if self.num_workers > 0 else None
        )

    @staticmethod
    def _nearest_lig2rec_distance(lig_coord, rec_coord, lig_batch, rec_batch):

        if lig_coord.numel() == 0:
            return lig_coord.new_empty((0,))

        out = lig_coord.new_zeros((lig_coord.size(0),), dtype=lig_coord.dtype)
        num_graphs = int(lig_batch.max().item()) + 1 if lig_batch.numel() > 0 else 0

        for g in range(num_graphs):
            lig_mask = (lig_batch == g)
            rec_mask = (rec_batch == g)

            if not lig_mask.any():
                continue
            if not rec_mask.any():
                out[lig_mask] = float("inf")
                continue

            dmat = torch.cdist(lig_coord[lig_mask], rec_coord[rec_mask])  # [Nl, Nr]
            out[lig_mask] = dmat.min(dim=1).values

        return out

    def _should_use_input_augmentation(self):
        return (self.lig_augment_noise is True) and (self.lig_pos_noise_std > 0)

    def forward(
            self,
            lig,
            rec,
            using_lig_node_edge_embedding_noise=False,
            lig_augment_noise=True,
            encoder_sample=False,
    ):
        if lig_augment_noise and self._should_use_input_augmentation():
            self._augment_batch_inplace(lig, rec)

        t, _ = self.schedule_sampler.sample(lig['node_size'].shape[0], self.device)

        intermediat_var = None
        lig_z_distribution = None

        if self.training_stage == 1:
            denoised, weights, lig_z_distribution = self.diffusion(
                lig,
                rec,
                t,
                using_lig_node_edge_embedding_noise=using_lig_node_edge_embedding_noise,
                encoder_sample=encoder_sample,
            )

            # For loss calculation
            lig_center_0_abs = scatter_mean(
                lig['lig_coord']['0'],
                lig['mask']['lig_coord'],
                dim=0,
            )
            true_input = {
                'lig_coord': {
                    '0': lig['lig_coord']['0'],
                    '0_centered': lig['lig_coord']['0_centered'],
                },
                'lig_translation': {'0': lig['lig_translation']['0']},
                'lig_halfedge_real': lig['lig_halfedge_real']['0'],
                'lig_node_real': lig['lig_node_real']['0'],

                'lig_translation_head': lig_center_0_abs,

                'rec_coord': {
                    "0": rec["rec_coord"]["0"]
                },
                'rec_chi_delta': {
                    '0': rec["rec_chi_delta"]["0"],
                },
                'rec_backbone_rotation_delta': {
                    '0': rec["rec_backbone_rotation_delta"]["0"],
                },
                'rec_backbone_translation_delta': {
                    '0': rec["rec_backbone_translation_delta"]["0"],
                }
            }


            if 'lig_translation_hotspot_center' in denoised:
                true_input['lig_translation_hotspot_center'] = lig_center_0_abs

            if 'lig_translation_coarse' in denoised:
                true_input['lig_translation_coarse'] = lig_center_0_abs


            mask = {
                # ligand
                'lig_node': lig['mask']['lig_node'],
                'lig_halfedge': lig['mask']['lig_halfedge'],
                'lig_coord': lig['mask']['lig_coord'],
                'lig_translation': lig['mask']['lig_translation'],

                # protein
                'rec_coord': rec['mask']['rec_node'],
                'rec_pos': rec['mask']['rec_node'],
                'chi_k': rec["chi_k"].view(-1, 4),
                "rec_residue": rec["mask"]["rec_residue"],
                "rec_chi": rec['mask']['rec_chi'],

                # auxiliary losses
                'lig_interaction': lig['mask']['lig_halfedge'],
                'lig2rec_nearest': lig['mask']['lig_coord'],
            }

            eps = 1e-8
            true_lig_relative_vec = (
                    lig['lig_coord']['0'][lig['halfedge_index'][0]]
                    - lig['lig_coord']['0'][lig['halfedge_index'][1]]
            )
            true_lig_interaction_distance = torch.norm(
                true_lig_relative_vec, dim=-1, p=2
            ).clamp_min(eps)

            denoised_lig_relative_vec = (
                    denoised['lig_coord'][lig['halfedge_index'][0]]
                    - denoised['lig_coord'][lig['halfedge_index'][1]]
            )
            denoised_lig_interaction_distance = torch.norm(
                denoised_lig_relative_vec, dim=-1, p=2
            ).clamp_min(eps)

            denoised['lig_interaction_distance'] = denoised_lig_interaction_distance
            true_input['lig_interaction_distance'] = true_lig_interaction_distance

            # Ligand to receptor
            lig_indices, rec_indices = build_same_graph_lig2rec_pairs(
                lig,
                rec,
                self.cross_max_distance
            )

            if lig_indices.numel() > 0:
                true_lr_vec = (
                        lig['lig_coord']['0'][lig_indices]
                        - rec['rec_coord']['0'][rec_indices]
                )
                true_lr_dist = torch.linalg.norm(true_lr_vec, dim=-1).clamp_min(1e-8)

                den_lr_vec = (
                        denoised['lig_coord'][lig_indices]
                        - denoised['rec_coord'][rec_indices]
                )
                den_lr_dist = torch.linalg.norm(den_lr_vec, dim=-1).clamp_min(1e-8)
                mask['lig2rec_interaction'] = lig['mask']['lig_coord'].index_select(0, lig_indices)
            else:
                true_lr_dist = lig['lig_coord']['0'].new_empty((0,))
                den_lr_dist = lig['lig_coord']['0'].new_empty((0,))
                mask['lig2rec_interaction'] = lig['mask']['lig_coord'].new_empty((0,))

            true_input['lig2rec_interaction_distance'] = true_lr_dist
            denoised['lig2rec_interaction_distance'] = den_lr_dist


            # Nearest-contact auxiliary loss
            true_input['lig2rec_nearest_distance'] = self._nearest_lig2rec_distance(
                lig_coord=lig['lig_coord']['0'],
                rec_coord=rec['rec_coord']['0'],
                lig_batch=lig['mask']['lig_coord'],
                rec_batch=rec['mask']['rec_node'],
            )

            denoised['lig2rec_nearest_distance'] = self._nearest_lig2rec_distance(
                lig_coord=denoised['lig_coord'],
                # rec_coord=rec['rec_coord']['0'],
                rec_coord=denoised['rec_coord'],
                lig_batch=lig['mask']['lig_coord'],
                rec_batch=rec['mask']['rec_node'],
            )

            intermediat_var = {
                'lig_node': {
                    '0': lig['lig_node']['0'].clone().detach().cpu(),
                    'T': lig['lig_node']['T'].clone().detach().cpu(),
                    'z': lig['lig_node']['z'].clone().detach().cpu(),
                },
                'lig_halfedge': {
                    '0': lig['lig_halfedge']['0'].clone().detach().cpu(),
                    'T': lig['lig_halfedge']['T'].clone().detach().cpu(),
                    'z': lig['lig_halfedge']['z'].clone().detach().cpu(),
                },
                'lig_coord': {
                    'T': lig['lig_coord']['T_centered'].clone().detach().cpu(),
                    'z': lig['lig_coord']['z_centered'].clone().detach().cpu(),
                },
            }

        elif self.training_stage == 2:
            lig_clean = deepcopy(lig)
            with torch.no_grad():
                lig_clean, _ = self.diffusion.generate_end_point(
                    lig_clean,
                    rec,
                    using_lig_node_edge_embedding_noise=False,
                    encoder_sample=False,
                )
                lig_clean = self._center_stage2_latents(lig_clean)
                lig_clean = self._scale_stage2_latents(lig_clean)

                if self.training:
                    lig_for_sample = deepcopy(lig)
                    s2_encoder_sample = bool(getattr(self.model_stage2, "encoder_sample", True))
                    lig_sample, _ = self.diffusion.generate_end_point(
                        lig_for_sample,
                        rec,
                        using_lig_node_edge_embedding_noise=using_lig_node_edge_embedding_noise,
                        encoder_sample=s2_encoder_sample,
                    )
                    lig_in = self._center_stage2_latents(lig_sample)
                    lig_in = self._scale_stage2_latents(lig_in)

                    use_aug = (
                            float(getattr(self.model_stage2, "target_latent_noise_prob", 0.0)) > 0.0

                    )
                    if use_aug:
                        lig_in = self._make_stage2_augmented_endpoint(lig_in)
                else:
                    lig_in = self._clone_stage2_latent_branch(lig_clean)

            denoised, weights = self.latent_diffusion(
                lig=lig_in,
                rec=rec,
                latent_sigmas=t,
                sample_t=True
            )

            # For loss calculation
            true_input = {
                'latent_lig_node': {
                    'z': lig_clean['lig_node']['z'],
                },
                'latent_lig_halfedge': {
                    'z': lig_clean['lig_halfedge']['z'],
                },
                'latent_lig_coord': {
                    'z_centered': lig_clean['lig_coord']['z_centered'],
                },
            }

            if self.using_decoder_aware_consistency:
                with torch.no_grad():
                    true_input["decoder_teacher"] = \
                        self._decode_stage2_latents_with_frozen_stage1(
                            lig=lig,
                            rec=rec,
                            latent_coord=lig_clean["lig_coord"]["z_centered"],
                            latent_node=lig_clean["lig_node"]["z"],
                            latent_halfedge=lig_clean["lig_halfedge"]["z"],
                        )
                denoised["decoder_student"] = self._decode_stage2_latents_with_frozen_stage1(
                    lig=lig,
                    rec=rec,
                    latent_coord=denoised["lig_coord"],
                    latent_node=denoised["lig_node"],
                    latent_halfedge=denoised["lig_halfedge"],
                )

            mask = {
                'lig_node': lig['mask']['lig_node'],
                'lig_halfedge': lig['mask']['lig_halfedge'],
                'lig_coord': lig['mask']['lig_coord'],
            }

        else:
            raise NotImplementedError

        return denoised, true_input, mask, weights, intermediat_var, lig_z_distribution

    def on_train_epoch_start(self):
        self.print("Starting epoch", self.current_epoch)
        self.start_epoch_time = time.time()
        self.train_loss.reset()

        if self.training_stage == 1 or self.training_stage == 3:
            self.train_metrics.reset()

    @torch.no_grad()
    def _augment_batch_inplace(self, lig, rec):
        lig['lig_coord'].pop('0_noisy', None)

        if not self._should_use_input_augmentation():
            return lig, rec

        pos_noise = torch.randn_like(lig['lig_coord']['0']) * self.lig_pos_noise_std
        pos_noise = remove_mean_batch(pos_noise, lig['mask']['lig_coord'])

        lig['lig_coord']['0_noisy'] = lig['lig_coord']['0'] + pos_noise
        return lig, rec

    @rank_zero_only
    def _log_debug_distribution(self, stats: dict):
        loggers = getattr(self, "loggers", None)
        if not loggers:
            loggers = [self.logger] if self.logger is not None else []

        if not loggers:
            return

        clean_stats = {}
        for k, v in stats.items():
            if isinstance(v, torch.Tensor):
                clean_stats[k] = float(v.detach().cpu().item())
            else:
                clean_stats[k] = float(v)

        for logger in loggers:
            if logger is None:
                continue

            if hasattr(logger, "log_metrics"):
                try:
                    logger.log_metrics(clean_stats, step=int(self.global_step))
                    continue
                except Exception:
                    pass

            experiment = getattr(logger, "experiment", None)
            if experiment is None:
                continue

            if hasattr(experiment, "log"):
                try:
                    experiment.log(clean_stats, step=int(self.global_step), commit=False)
                    continue
                except Exception:
                    pass

            if hasattr(experiment, "add_scalar"):
                try:
                    for k, v in clean_stats.items():
                        experiment.add_scalar(k, v, global_step=int(self.global_step))
                except Exception:
                    pass

    def _log_translation_bridge_debug(self, lig, stage: str):
        if not self.trainer.is_global_zero:
            return

        if 'lig_translation' not in lig:
            return
        if '0' not in lig['lig_translation'] or 'T' not in lig['lig_translation']:
            return

        with torch.no_grad():
            t0 = lig['lig_translation']['0'].detach()
            tT = lig['lig_translation']['T'].detach()

            if t0.numel() == 0:
                return
            if t0.ndim != 2 or tT.ndim != 2 or t0.size(-1) != 3 or tT.size(-1) != 3:
                return

            gap = (tT - t0).norm(dim=-1)
            t0_norm = t0.norm(dim=-1)
            tT_norm = tT.norm(dim=-1)
            gap_rel = gap / (t0_norm + 1e-6)

            stats = {
                f"{stage}/translation_T0_gap_mean": float(gap.mean().cpu()),
                f"{stage}/translation_T0_gap_median": float(gap.median().cpu()),
                f"{stage}/translation_T0_gap_rel_mean": float(gap_rel.mean().cpu()),
                f"{stage}/translation_t0_norm_mean": float(t0_norm.mean().cpu()),
                f"{stage}/translation_tT_norm_mean": float(tT_norm.mean().cpu()),
            }
            self._log_debug_distribution(stats)

    @rank_zero_only
    def _log_stage1_posterior_debug(self, posterior: dict, stage: str = "train_debug/posterior"):
        if posterior is None:
            return

        def _flatten(x: torch.Tensor):
            x = x.detach().to(torch.float32)
            if x.numel() == 0:
                return None
            if x.ndim == 1:
                return x.unsqueeze(-1)
            return x.reshape(x.shape[0], -1)

        def _collect(mu, sig, name, log_sig=None):
            mu_f = _flatten(mu)
            sig_f = _flatten(sig)
            if mu_f is None or sig_f is None:
                return {}

            out = {
                f"{stage}/{name}_mu_abs_mean": mu_f.abs().mean(),
                f"{stage}/{name}_mu_sq_mean": mu_f.pow(2).mean(),
                f"{stage}/{name}_mu_l2_mean": mu_f.norm(dim=-1).mean(),
                f"{stage}/{name}_mu_abs_max": mu_f.abs().max(),

                f"{stage}/{name}_sig_mean": sig_f.mean(),
                f"{stage}/{name}_sig_median": sig_f.median(),
                f"{stage}/{name}_sig_min": sig_f.min(),
                f"{stage}/{name}_sig_max": sig_f.max(),

                f"{stage}/{name}_frac_sig_lt_0p03": (sig_f < 0.03).float().mean(),
                f"{stage}/{name}_frac_sig_lt_0p05": (sig_f < 0.05).float().mean(),
                f"{stage}/{name}_frac_abs_mu_gt_3": (mu_f.abs() > 3.0).float().mean(),
                f"{stage}/{name}_frac_abs_mu_gt_4": (mu_f.abs() > 4.0).float().mean(),
            }

            if log_sig is not None:
                log_sig_f = _flatten(log_sig)
                out.update({
                    f"{stage}/{name}_logsig_mean": log_sig_f.mean(),
                    f"{stage}/{name}_logsig_median": log_sig_f.median(),
                    f"{stage}/{name}_logsig_min": log_sig_f.min(),
                    f"{stage}/{name}_logsig_max": log_sig_f.max(),
                })

            return out

        stats = {}
        stats.update(_collect(
            posterior["coord_mu"],
            posterior["coord_sig"],
            "coord",
            posterior.get("coord_log_sig", None),
        ))
        stats.update(_collect(
            posterior["node_mu"],
            posterior["node_sig"],
            "node",
            posterior.get("node_log_sig", None),
        ))
        stats.update(_collect(
            posterior["halfedge_mu"],
            posterior["halfedge_sig"],
            "halfedge",
            posterior.get("halfedge_log_sig", None),
        ))

        self._log_debug_distribution(stats)

    def training_step(self, data, batch_idx, *args):
        lig, rec = data[0], data[1]
        batch_size = int(lig["node_size"].shape[0])

        try:
            denoised, true_input, mask, weights, inter_var, lig_z_distribution = self.forward(
                lig=lig,
                rec=rec,
                using_lig_node_edge_embedding_noise=getattr(
                    self.args.model,
                    'using_lig_node_edge_embedding_noise',
                    False),
                lig_augment_noise=self._should_use_input_augmentation(),
                encoder_sample=True,
            )

        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                self.print('WARNING: OOM, skipping this batch')
                torch.cuda.empty_cache()
                return None
            raise

        if (
                self.training_stage == 1
                and lig_z_distribution is not None
                and self.trainer.is_global_zero
                and batch_idx % (100 * self.log_every_steps) == 0
        ):
            self._log_stage1_posterior_debug(
                lig_z_distribution,
                stage="train_debug/posterior"
            )

        if (
                self.training_stage == 1
                and inter_var is not None
                and self.trainer.is_global_zero
                and batch_idx % (2000 * self.log_every_steps) == 0
        ):
            h0_node_np = inter_var['lig_node']['0'].detach().cpu().numpy()  # [N, D]
            hT_node_np = inter_var['lig_node']['T'].detach().to(torch.float32).cpu().numpy()  # [N, D]
            hz_node_np = inter_var['lig_node']['z'].detach().to(torch.float32).cpu().numpy()

            h0_edge_np = inter_var['lig_halfedge']['0'].detach().cpu().numpy()  # [N, D]
            hT_edge_np = inter_var['lig_halfedge']['T'].detach().to(torch.float32).cpu().numpy()  # [N, D]
            hz_edge_np = inter_var['lig_halfedge']['z'].detach().to(torch.float32).cpu().numpy()

            h0_coord_np = lig['lig_coord']['0_centered'].detach().cpu().numpy()  # [N, D]
            hT_coord_np = inter_var['lig_coord']['T'].detach().cpu().numpy()  # [N, D]
            hz_coord_np = inter_var['lig_coord']['z'].detach().cpu().numpy()

            stats = {
                "debug/h0_node_var": float(h0_node_np.var()),
                "debug/h0_node_min": float(h0_node_np.min()),
                "debug/h0_node_max": float(h0_node_np.max()),

                "debug/hT_node_var": float(hT_node_np.var()),
                "debug/hT_node_min": float(hT_node_np.min()),
                "debug/hT_node_max": float(hT_node_np.max()),

                "debug/hz_node_var": float(hz_node_np.var()),
                "debug/hz_node_min": float(hz_node_np.min()),
                "debug/hz_node_max": float(hz_node_np.max()),

                "debug/h0_edge_var": float(h0_edge_np.var()),
                "debug/h0_edge_min": float(h0_edge_np.min()),
                "debug/h0_edge_max": float(h0_edge_np.max()),

                "debug/hT_edge_var": float(hT_edge_np.var()),
                "debug/hT_edge_min": float(hT_edge_np.min()),
                "debug/hT_edge_max": float(hT_edge_np.max()),

                "debug/hz_edge_var": float(hz_edge_np.var()),
                "debug/hz_edge_min": float(hz_edge_np.min()),
                "debug/hz_edge_max": float(hz_edge_np.max()),

                "debug/h0_coord_var": float(h0_coord_np.var()),
                "debug/h0_coord_min": float(h0_coord_np.min()),
                "debug/h0_coord_max": float(h0_coord_np.max()),

                "debug/hT_coord_var": float(hT_coord_np.var()),
                "debug/hT_coord_min": float(hT_coord_np.min()),
                "debug/hT_coord_max": float(hT_coord_np.max()),

                "debug/hz_coord_var": float(hz_coord_np.var()),
                "debug/hz_coord_min": float(hz_coord_np.min()),
                "debug/hz_coord_max": float(hz_coord_np.max()),
            }
            self._log_debug_distribution(stats)

        if self.training_stage == 1:
            assert lig_z_distribution is not None

            (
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
            ) = self.train_loss(
                pred=denoised,
                true=true_input,
                masks=mask,
                weights=weights,
                lig_z_distribution=lig_z_distribution,
            )

            mode = self.diffusion.pocket_motion_mode
            if mode in {"sidechain_only", "fixed"}:
                loss_rec_rotation = loss_rec_rotation * 0.0
                loss_rec_translation = loss_rec_translation * 0.0
                loss_rec_pos = loss_rec_pos * 0.0
                loss_lig2rec_interaction = loss_lig2rec_interaction * 0.0
                loss_lig2rec_nearest = loss_lig2rec_nearest * 0.0
            if mode == "fixed":
                loss_rec_torsion = loss_rec_torsion * 0.0

            loss = (
                    self.lambda_train[0] * loss_lig_pos_centered
                    + self.lambda_train[1] * loss_lig_translation
                    + self.lambda_train[2] * loss_lig_pos
                    + self.lambda_train[3] * loss_lig_translation_head

                    + self.lambda_train[4] * loss_lig_translation_hotspot
                    + self.lambda_train[5] * loss_lig_translation_coarse

                    + self.lambda_train[6] * loss_lig_node
                    + self.lambda_train[7] * loss_lig_edge

                    + self.lambda_train[8] * loss_rec_torsion
                    + self.lambda_train[9] * loss_rec_rotation
                    + self.lambda_train[10] * loss_rec_translation

                    + self.lambda_train[11] * loss_lig_interaction
                    + self.lambda_train[12] * loss_lig2rec_interaction
                    + self.lambda_train[13] * loss_lig2rec_nearest
                    + self.lambda_train[14] * loss_rec_pos

                    + self.lambda_train[15] * loss_kl_coord
                    + self.lambda_train[16] * loss_kl_node
                    + self.lambda_train[17] * loss_kl_halfedge
            )

            tl_log_dict = self.train_loss.log_step_metrics(
                loss=loss,
                loss_lig_pos_centered=loss_lig_pos_centered,
                loss_lig_translation=loss_lig_translation,
                loss_lig_pos=loss_lig_pos,
                loss_lig_translation_head=loss_lig_translation_head,

                loss_lig_translation_hotspot=loss_lig_translation_hotspot,
                loss_lig_translation_coarse=loss_lig_translation_coarse,

                loss_lig_node=loss_lig_node,
                loss_lig_edge=loss_lig_edge,
                loss_rec_torsion=loss_rec_torsion,
                loss_rec_rotation=loss_rec_rotation,
                loss_rec_translation=loss_rec_translation,
                loss_lig_interaction=loss_lig_interaction,
                loss_lig2rec_interaction=loss_lig2rec_interaction,
                loss_lig2rec_nearest=loss_lig2rec_nearest,
                loss_rec_pos=loss_rec_pos,
                loss_kl_coord=loss_kl_coord,
                loss_kl_node=loss_kl_node,
                loss_kl_halfedge=loss_kl_halfedge,
                log=(batch_idx % self.log_every_steps == 0),
            )

        elif self.training_stage == 2:
            (
                latent_loss_pos_centered,
                latent_loss_node,
                latent_loss_edge,
                consistency_loss_pos_centered,
                consistency_loss_node,
                consistency_loss_edge,
                consistency_loss_translation,
            ) = self.train_loss(
                pred=denoised,
                true=true_input,
                masks=mask,
                weights=weights,
                lig_z_distribution=None,
            )

            loss = (
                    self.lambda_train[0] * latent_loss_pos_centered
                    + self.lambda_train[1] * latent_loss_node
                    + self.lambda_train[2] * latent_loss_edge
            )

            if self.using_decoder_aware_consistency:
                loss = (
                        loss
                        + self.lambda_train[3] * consistency_loss_pos_centered
                        + self.lambda_train[4] * consistency_loss_node
                        + self.lambda_train[5] * consistency_loss_edge
                        + self.lambda_train[6] * consistency_loss_translation
                )

            tl_log_dict = self.train_loss.log_step_metrics(
                loss=loss,
                latent_loss_pos_centered=latent_loss_pos_centered,
                latent_loss_node=latent_loss_node,
                latent_loss_edge=latent_loss_edge,

                consistency_loss_pos_centered=consistency_loss_pos_centered,
                consistency_loss_node=consistency_loss_node,
                consistency_loss_edge=consistency_loss_edge,
                consistency_loss_translation=consistency_loss_translation,

                log=(batch_idx % self.log_every_steps == 0),
            )
        else:
            raise NotImplementedError

        if tl_log_dict is not None:
            tl_log_dict.pop("train_loss/batch_loss", None)
            self.log_dict(
                tl_log_dict,
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                sync_dist=True,
                batch_size=batch_size,
            )

        if self.training_stage == 1:
            tm_log_dict = self.train_metrics(
                pred=denoised,
                true=true_input,
                log=(batch_idx % self.log_every_steps == 0),
            )

            if tm_log_dict is not None:
                self.log_dict(
                    tm_log_dict,
                    on_step=True,
                    on_epoch=False,
                    sync_dist=True,
                    batch_size=batch_size,
                )

        return loss

    def on_train_epoch_end(self) -> None:
        self.print(f"Train epoch {self.current_epoch} ends")

        tle_log = self.train_loss.log_epoch_metrics()

        if self.training_stage == 1:
            self.print(
                f"Epoch {self.current_epoch} finished: "
                f"lig_pos_centered: {tle_log['train_epoch/lig_pos_centered_loss'] :.5f} -- "
                f"lig_translation: {tle_log['train_epoch/lig_translation_loss'] :.5f} -- "
                f"lig_pos: {tle_log['train_epoch/lig_pos_loss'] :.5f} -- "
                f"lig_translation_head: {tle_log['train_epoch/lig_translation_head_loss'] :.5f} -- "

                f"H: {tle_log['train_epoch/H_loss'] :.5f} -- "
                f"E: {tle_log['train_epoch/E_loss'] :.5f} -- "

                f"rec_torsion: {tle_log['train_epoch/rec_torsion_loss'] :.5f} -- "
                f"rec_rotation: {tle_log['train_epoch/rec_rotation_loss'] :.5f} -- "
                f"rec_translation: {tle_log['train_epoch/rec_translation_loss'] :.5f} -- "

                f"lig_interaction: {tle_log['train_epoch/lig_interaction_loss'] :.5f} -- "
                f"lig2rec_interaction: {tle_log['train_epoch/lig2rec_interaction_loss'] :.5f} -- "
                f"lig2rec_nearest: {tle_log['train_epoch/lig2rec_nearest_loss'] :.5f} -- "
                f"rec_pos: {tle_log['train_epoch/rec_pos_loss'] :.5f} -- "

                f"kl_coord: {tle_log['train_epoch/kl_coord_loss'] :.5f} -- "
                f"kl_node: {tle_log['train_epoch/kl_node_loss'] :.5f} -- "
                f"kl_halfedge: {tle_log['train_epoch/kl_halfedge_loss'] :.5f} -- "

                f"{time.time() - self.start_epoch_time:.2f}s "
            )

        elif self.training_stage == 2:
            self.print(f"Epoch {self.current_epoch} finished: "
                       f"latent_pos_centered: {tle_log['train_epoch/latent_lig_pos_centered_loss'] :.5f} -- "
                       f"latent_H: {tle_log['train_epoch/latent_H_loss'] :.5f} -- "
                       f"latent_E: {tle_log['train_epoch/latent_E_loss'] :.5f} -- "
                       f"{time.time() - self.start_epoch_time:.2f}s ")
        else:
            raise NotImplementedError

        self.log_dict(
            tle_log,
            on_step=False,
            on_epoch=True,
            sync_dist=False
        )

        if self.training_stage == 1:
            tme_log = self.train_metrics.log_epoch_metrics(
                self.current_epoch,
                self.local_rank,
                is_global_zero=self.trainer.is_global_zero
            )
        else:
            tme_log = None

        if tme_log is not None:
            self.log_dict(
                tme_log,
                on_epoch=True,
                on_step=False,
                sync_dist=False
            )  # Epoch loss

        self.log(
            "epoch",
            float(self.current_epoch),
            on_epoch=True,
            on_step=False,
            sync_dist=False,
        )

    def on_validation_epoch_start(self) -> None:
        self.val_metrics.reset()
        if self.training_stage == 1:
            self.val_class_metrics.reset()

        self._latent_ema_applied_for_val = False
        if self.training_stage == 2:
            self._latent_ema_applied_for_val = self._apply_latent_ema_weights()

    def validation_step(self, data, i, *args):
        lig, rec = data[0], data[1]

        denoised, true_input, mask, weights, _, lig_z_distribution = self.forward(
            lig=lig,
            rec=rec,
            using_lig_node_edge_embedding_noise=False,
            lig_augment_noise=False,
            encoder_sample=False,
        )

        self._log_translation_bridge_debug(lig, stage="val_debug")

        batch_loss, log_dict = self.compute_val_loss(
            denoised=denoised,
            true_input=true_input,
            mask=mask,
            weights=weights,
            lig_z_distribution=lig_z_distribution,
        )

        return batch_loss

    def on_validation_epoch_end(self) -> None:
        try:
            metrics = self.val_metrics.compute()

            if self.training_stage == 2:
                val_log_dict = {
                    "val/latent_lig_pos_centered_loss": metrics["ValLigPosMSE_latent"],
                    "val/latent_H_loss": metrics["ValHMSE_latent"],
                    "val/latent_E_loss": metrics["ValEMSE_latent"],
                }

                if self.using_decoder_aware_consistency:
                    val_log_dict["val/consistency_lig_pos_centered_loss"] = metrics["ValLigPosMSE_consistency"]
                    val_log_dict["val/consistency_H_loss"] = metrics["ValHMSE_consistency"]
                    val_log_dict["val/consistency_E_loss"] = metrics["ValEMSE_consistency"]
                    val_log_dict["val/consistency_lig_translation_loss"] = metrics["ValLigTranslationMSE_consistency"]

                epoch_loss = (
                        metrics["ValLigPosMSE_latent"]
                        + metrics["ValHMSE_latent"]
                        + metrics["ValEMSE_latent"]
                )

                self.log_dict(
                    val_log_dict,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )
                self.log(
                    "val/latent_epoch_loss",
                    epoch_loss,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                )

                if self.trainer.is_global_zero:
                    self.print(
                        f"Val epoch {self.current_epoch}: "
                        f"latent_epoch_loss={float(epoch_loss):.5f} -- "
                        f"latent_pos_centered={float(metrics['ValLigPosMSE_latent']):.5f} -- "
                        f"latent_H={float(metrics['ValHMSE_latent']):.5f} -- "
                        f"latent_E={float(metrics['ValEMSE_latent']):.5f}"
                    )

                self.val_metrics.reset()
                return

            val_log_dict = {
                "val_epoch/lig_pos_centered_loss": metrics["ValLigPosCenteredMSE"],
                "val_epoch/lig_translation_loss": metrics["ValLigTranslationTrainStyleLoss"],
                "val_epoch/lig_pos_loss": metrics["ValLigPosMSE"],
                "val_epoch/lig_translation_head_loss": metrics["ValLigTranslationHeadMSE"],

                "val_epoch/lig_translation_hotspot_loss": metrics["ValLigTranslationHotspotMSE"],
                "val_epoch/lig_translation_coarse_loss": metrics["ValLigTranslationCoarseTrainStyleLoss"],


                "val_epoch/H_loss": metrics["ValHCE"],
                "val_epoch/E_loss": metrics["ValECE"],

                "val_epoch/rec_torsion_loss": metrics["ValRadianSmoothL1LossMasked"],
                "val_epoch/rec_rotation_loss": metrics["ValSO3GeoLoss"],
                "val_epoch/rec_translation_loss": metrics["ValRecTranslationMSE"],

                "val_epoch/lig_interaction_loss": metrics["ValLigInteractionMSE"],
                "val_epoch/lig2rec_interaction_loss": metrics["ValLig2RecInteractionMSE"],
                "val_epoch/lig2rec_nearest_loss": metrics["ValLig2RecNearestSmoothL1"],
                "val_epoch/rec_pos_loss": metrics["ValRecPosMSE"],

                "val_epoch/kl_coord_loss": metrics["ValKLCoord"],
                "val_epoch/kl_node_loss": metrics["ValKLNode"],
                "val_epoch/kl_halfedge_loss": metrics["ValKLHalfedge"],
            }

            epoch_loss = (
                # metrics["ValLigPosCenteredMSE"]
                # + metrics["ValLigTranslationTrainStyleLoss"]
                # +
                #     metrics["ValLigPosMSE"]
                #     # + metrics["ValLigTranslationHeadMSE"]
                #
                #     + metrics["ValHCE"]
                #     + metrics["ValECE"]
                #
                #     # + metrics["ValRadianSmoothL1LossMasked"]
                #     # + metrics["ValSO3GeoLoss"]
                #     # + metrics["ValRecTranslationMSE"]
                #     + metrics["ValLigInteractionMSE"]
                #     + metrics["ValLig2RecInteractionMSE"]
                #     + metrics["ValLig2RecNearestSmoothL1"]
                    metrics["ValRecPosMSE"]
                # + metrics["ValKLCoord"]
                # + metrics["ValKLNode"]
                # + metrics["ValKLHalfedge"]
            )

            self.log_dict(
                val_log_dict,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

            self.log(
                "val_epoch/epoch_loss",
                epoch_loss,
                # prog_bar=True,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
            )

            if self.trainer.is_global_zero:
                self.print(
                    f"Val epoch {self.current_epoch}: "
                    f"epoch_loss={float(epoch_loss):.5f} -- "
                    f"lig_pos_centered={float(metrics['ValLigPosCenteredMSE']):.5f} -- "
                    f"lig_translation={float(metrics['ValLigTranslationTrainStyleLoss']):.5f} -- "
                    f"lig_pos={float(metrics['ValLigPosMSE']):.5f} -- "
                    f"H={float(metrics['ValHCE']):.5f} -- "
                    f"E={float(metrics['ValECE']):.5f}"
                )

            class_metrics = self.val_class_metrics.compute()

            if class_metrics is not None:
                node_vals = class_metrics["node"]
                edge_vals = class_metrics["edge"]

                class_log = {}
                for i, name in enumerate(self.val_class_metrics.node_names):
                    if node_vals[i] >= 0:
                        class_log[f"val_class_loss_epoch/node_{name}"] = node_vals[i]

                for i, name in enumerate(self.val_class_metrics.edge_names):
                    if edge_vals[i] >= 0:
                        class_log[f"val_class_loss_epoch/edge_{name}"] = edge_vals[i]

                if len(class_log) > 0:
                    self.log_dict(
                        class_log,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=False,
                    )

            self.val_metrics.reset()
            self.val_class_metrics.reset()

        finally:
            if self._latent_ema_applied_for_val:
                self._restore_latent_ema_weights()
                self._latent_ema_applied_for_val = False

    def compute_val_loss(self, denoised, true_input, mask, weights, lig_z_distribution, test=False):
        if self.training_stage == 1:
            assert lig_z_distribution is not None

            batch_metrics = self.val_metrics(
                denoised,
                true_input,
                mask,
                weights,
                lig_z_distribution
            )
            self.val_class_metrics.update(denoised, true_input)

            batch_loss = (

                    batch_metrics["ValLigPosMSE"] +

                    batch_metrics["ValHCE"] +
                    batch_metrics["ValECE"] +

                    batch_metrics["ValLigInteractionMSE"] +
                    batch_metrics["ValLig2RecInteractionMSE"] +
                    batch_metrics["ValLig2RecNearestSmoothL1"] +
                    batch_metrics["ValRecPosMSE"]
            )
            return batch_loss.detach(), {"val/loss_step": batch_loss.detach()}

        elif self.training_stage == 2:
            batch_metrics = self.val_metrics(
                denoised,
                true_input,
                mask,
                weights,
                lig_z_distribution
            )
            batch_loss = (
                    batch_metrics["ValLigPosMSE_latent"] +
                    batch_metrics["ValHMSE_latent"] +
                    batch_metrics["ValEMSE_latent"]
            )

            if self.using_decoder_aware_consistency:
                batch_loss = (
                    batch_loss
                    + batch_metrics["ValLigPosMSE_consistency"]
                    + batch_metrics["ValHMSE_consistency"]
                    + batch_metrics["ValEMSE_consistency"]
                    + batch_metrics["ValLigTranslationMSE_consistency"]
                )

            return batch_loss.detach(), {"val/latent_loss_step": batch_loss.detach()}

        else:
            raise NotImplementedError

    @torch.no_grad()
    def sample_molecules_given_pocket(
            self,
            val_ligs,
            val_recs,
            n_chain_steps_in_one_molecule_to_save,
            save_holo_chains,
            n_samples_to_keep_chain,
            sampling_steps,
            churn_step_ratio,
            rho,
            guidance=1.0,
            use_2nd_order_correction=True,
            deterministic_Heun=False,
            return_raw_chains: bool = False,
            return_all_steps: bool = False,
    ):

        assert val_ligs['node_size'].shape[0] == val_recs['num_residue'].shape[0]

        batch_size = val_ligs['node_size'].shape[0]

        lig, rec, chains = self.diffusion.sample_given_pocket(
            val_lig=val_ligs,
            val_rec=val_recs,
            n_chain_steps_in_one_molecule_to_save=n_chain_steps_in_one_molecule_to_save,
            n_samples_to_keep_chain=n_samples_to_keep_chain,
            sampling_steps=sampling_steps,
            churn_step_ratio=churn_step_ratio,
            rho=rho,
            guidance=guidance,
            use_2nd_order_correction=use_2nd_order_correction,
            deterministic_Heun=deterministic_Heun,
            return_all_steps=return_all_steps,
        )

        molecule_list = []

        splits_index_node = (torch.where(torch.diff(val_ligs['mask']['lig_node']))[0] + 1).cpu()

        atom_types = lig['lig_node_real']['t'].tensor_split(splits_index_node.tolist())
        positions = lig['lig_coord']['t'].tensor_split(splits_index_node.tolist())

        splits_index_edge = (torch.where(torch.diff(val_ligs['mask']['lig_halfedge']))[0] + 1).cpu()

        halfedge_types = lig['lig_halfedge_real']['t'].tensor_split(splits_index_edge.tolist())

        halfedge_indexes = val_ligs['halfedge_index'].tensor_split(splits_index_edge.tolist(), axis=1)
        halfedge_indexes_offset = (val_ligs['node_size'].cumsum(0) - val_ligs['node_size']).repeat_interleave(
            val_ligs['halfedge_size']).tensor_split(splits_index_edge.tolist(), axis=0)
        halfedge_indexes = [
            halfedge_indexes[i] - halfedge_indexes_offset[i] for i in range(len(halfedge_indexes))
        ]

        atom_decoder = atom_decoder_from_encoder(
            self.dataset_infos["atom_encoder"]
        )

        assert bond2id['SINGLE'] == 1
        for i in range(batch_size):
            molecule_list.append(build_molecule(
                atom_types[i].cpu(), positions[i].cpu(),
                halfedge_indexes[i].cpu(), halfedge_types[i].cpu(),
                atom_decoder
            ))

        # Visualize chains
        if n_samples_to_keep_chain > 0:
            molecule_chain_list, molecule_chain_list_withoutpca = build_molecule_chains(
                chains,
                splits_index_node[:n_samples_to_keep_chain - 1].tolist(),
                splits_index_edge[:n_samples_to_keep_chain - 1].tolist(),
                halfedge_indexes[:n_samples_to_keep_chain],
                num_nodes=val_ligs['node_size'][:n_samples_to_keep_chain],
                atom_decoder=atom_decoder,
                save_molecules_withoutpca=save_holo_chains,
            )
        else:
            molecule_chain_list, molecule_chain_list_withoutpca = None, None

        if return_raw_chains:
            return molecule_list, rec, molecule_chain_list, molecule_chain_list_withoutpca, chains

        return molecule_list, rec, molecule_chain_list, molecule_chain_list_withoutpca

    def reconstruction(self, ligands, pockets, args, n_samples_to_keep_chain):
        print("stop here for debug")
        (sampled_ligand, sampled_pockets,
         sampled_ligand_chains, sampled_ligand_chains_withoutpca) = self.sample_molecules_given_pocket(
            val_ligs=ligands,
            val_recs=pockets,
            n_chain_steps_in_one_molecule_to_save=args.n_chain_steps_in_one_molecule_to_save,
            save_holo_chains=args.save_holo_chains,
            n_samples_to_keep_chain=n_samples_to_keep_chain,
            sampling_steps=args.sampling_steps,
            churn_step_ratio=args.churn_step_ratio,
            rho=args.rho,
            guidance=args.guidance,
            use_2nd_order_correction=args.use_2nd_order_correction,
        )

    def prepare_pocket(
            self,
            biopython_structure,
            biopython_residues,
            repeats=1
    ):
        _pocket = parse_pocket_atoms_from_struct_or_residues(biopython_residues)
        _backbone, _backbone_mask = extract_backbone_coords(_pocket)
        _backbone_frame = compute_local_frame(_backbone)
        _chi = compute_chis_for_pocket_numpy(_pocket)
        # _R = _pocket['residue_type'].shape[0]
        _chi_mask = _chi['chi_mask'].astype(bool)  # (R,4)
        _P_table = build_chi_period_table(_pocket['residue_type'])  # (R,4)
        _k_table = (2.0 * np.pi) / np.clip(_P_table, 1e-8, None)  # (R,4)
        _P_flat = _P_table.reshape(-1).astype(np.float32)
        _k_flat = _k_table.reshape(-1).astype(np.float32)
        # _uv = chis_to_uv_np(_chi['chis'], _k_table, _chi_mask)  # (R,4,2)
        # _uv_flat = _uv.reshape(-1, 2).astype(np.float32)
        _chi_mask_flat = _chi_mask.reshape(-1)
        _chi_flat = _chi['chis'].reshape(-1).astype(np.float32)

        # ------ ESM ------
        _esm_embedder = ESMEmbedder(
            device=self.device, model_name="esm2_t33_650M_UR50D"
        )
        _seq, _residue_keys = extract_sequence_from_struct(biopython_structure)
        if len(_seq) == 0:
            raise ValueError("Empty sequence from pocket")
        _esm_res = _esm_embedder.embed(_seq)  # (L,1280)
        _esm_atom = map_residue_embedding_to_atoms(
            _esm_res, _residue_keys, _pocket['pocket_atom2res_keys']
        )
        _atom14index = compute_atom14index(
            res_type=_pocket['residue_type'],
            atom_type=_pocket['pocket_atom_type'],
            atom2res=_pocket['atom2residue']
        )
        _pocket['atom14index'] = _atom14index

        _atom14_target, _atom14_mask, _atom14_to_atom = build_atom14_targets_and_map(_pocket)
        _pocket['atom14_target_coords'] = _atom14_target
        _pocket['atom14_mask'] = _atom14_mask
        _pocket['atom14_to_atom_index'] = _atom14_to_atom

        n_res = _pocket["residue_type"].shape[0]
        pocket: Dict[str, Any] = {
            # pocket atom-level
            "pocket_coords": torch.from_numpy(_pocket['pocket_coords']).to(dtype=FLOAT_TYPE, device=self.device),
            "pocket_atom_type": torch.from_numpy(_pocket['pocket_atom_type']).to(dtype=INT_TYPE, device=self.device),
            "pocket_atom2res_type": torch.from_numpy(_pocket['pocket_atom2res_type']).to(dtype=INT_TYPE,
                                                                                         device=self.device),
            "pocket_atom2residue": torch.from_numpy(_pocket['atom2residue']).to(dtype=INT_TYPE, device=self.device),
            "pocket_residue_type": torch.from_numpy(_pocket['residue_type']).to(dtype=INT_TYPE, device=self.device),
            "pocket_atom14index": torch.from_numpy(_pocket['atom14index']).to(dtype=INT_TYPE, device=self.device),
            "pocket_num_node": torch.tensor(_pocket['pocket_coords'].shape[0], dtype=INT_TYPE, device=self.device),
            "pocket_num_residue": torch.tensor(_pocket['residue_type'].shape[0], dtype=INT_TYPE, device=self.device),
            "pocket_esm_atom": torch.from_numpy(_esm_atom).to(dtype=FLOAT_TYPE, device=self.device),

            "apo_backbone_coords": torch.from_numpy(_backbone).to(dtype=FLOAT_TYPE, device=self.device),
            "apo_backbone_frame": torch.from_numpy(_backbone_frame).to(dtype=FLOAT_TYPE, device=self.device),
            "backbone_R_rel": torch.eye(3, dtype=FLOAT_TYPE, device=self.device).unsqueeze(0).repeat(n_res, 1, 1),
            "backbone_t_rel": torch.zeros((n_res, 3), dtype=FLOAT_TYPE, device=self.device),

            # chis
            "pocket_apo_chis": torch.from_numpy(_chi_flat).to(dtype=FLOAT_TYPE, device=self.device),
            "pocket_chi_mask": torch.from_numpy(_chi_mask_flat).to(dtype=BOOL_TYPE, device=self.device),
            "pocket_chi_k_flat": torch.from_numpy(_k_flat).to(dtype=FLOAT_TYPE, device=self.device),
            "pocket_chi_period": torch.from_numpy(_P_flat).to(dtype=FLOAT_TYPE, device=self.device),
        }

        pocket["pocket_apo_chis"] = pocket["pocket_apo_chis"].masked_fill(
            ~pocket["pocket_chi_mask"], 0.0
        )

        center_before = pocket["pocket_coords"].mean(dim=0, keepdim=True)  # (1,3)
        pocket["center_before"] = center_before.squeeze(0)

        for k in [
            "pocket_coords", "apo_backbone_coords"
        ]:
            pocket[k] = pocket[k] - center_before

        if "atom14_target_coords" in pocket:
            pocket["atom14_target_coords"] = pocket["atom14_target_coords"] - center_before.view(1, 1, 3)

        c = self.scale_coord_std
        for k in [
            "pocket_coords",
            "apo_backbone_coords"
        ]:
            pocket[k] = pocket[k] / c

        if "atom14_target_coords" in pocket:
            pocket["atom14_target_coords"] = pocket["atom14_target_coords"] / c

        pockets = repeat_pocket_to_rec(pocket_one=pocket, n_samples=repeats)

        return pockets

    @torch.no_grad()
    def generation_given_pocket(
            self,
            pdb_file,
            n_samples,
            n_samples_to_keep_chain,
            args,
            pocket_ids=None,
            num_nodes_lig=None,
    ):
        assert (pocket_ids is None) ^ (args.ref_ligand is None)

        self.diffusion.eval()
        self.latent_diffusion.eval()

        # Load PDB
        pdb_struct = PDBParser(QUIET=True).get_structure('', pdb_file)
        if pocket_ids is not None:
            # define pocket with list of residues
            residues = [
                pdb_struct[0][x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                for x in pocket_ids]
        else:
            # define pocket with reference ligand
            residues = get_pocket_from_ligand(
                pdb_struct[0],
                args.ref_ligand,
                dist_cutoff=args.dist_cutoff,
            )

        pockets = self.prepare_pocket(pdb_struct, residues, repeats=n_samples)

        # Create dummy ligands
        if num_nodes_lig is None:
            num_nodes_lig = self.size_distribution.sample_conditional(
                n1=pockets['node_size'], n2=None
            )

        # Add bias
        num_nodes_lig = num_nodes_lig + args.lig_n_nodes_bias
        # Apply minimum ligand size
        num_nodes_lig = torch.clamp(num_nodes_lig, min=args.lig_n_nodes_min)
        latent_init_mode = getattr(args, "latent_init_mode", "retrieval")
        latent_sigma_start = getattr(args, "latent_init_sigma", None)
        if latent_sigma_start is None:
            latent_sigma_start = args.sigma_max

        if latent_init_mode == "retrieval":
            self.prepare_latent_bank(
                cache_file=getattr(args, "latent_bank_cache", None),
                encoder_sample=getattr(args, "latent_bank_encoder_sample", False),
                force_rebuild=getattr(args, "latent_bank_rebuild", False),
            )

            with self._latent_ema_scope():
                lig, lig_t = self._sample_retrieval_augmented_latent_init(
                    pockets=pockets,
                    num_nodes_lig=num_nodes_lig,
                    sigma_start=latent_sigma_start,
                    retrieval_topk=getattr(args, "latent_bank_topk", None),
                    randomize_topk=getattr(args, "latent_bank_random_topk", True),
                )

                lig_t = self.latent_diffusion.sample(
                    lig,
                    pockets,
                    lig_t,
                    num_steps=args.latent_sampling_steps,
                    rho=args.rho,
                    sigma_min=args.sigma_min,
                    sigma_max=latent_sigma_start,
                    device=self.device,
                    clamp_latent=getattr(args, "latent_clamp_in_sampler", False),
                    clamp_value=getattr(args, "latent_clamp_value", 3.0),
                    init_is_sigma_state=True,
                )
        else:
            node_latent_dim = int(self.diffusion.lig_autoencoder.lig_node_latent_dim.item())
            edge_latent_dim = int(self.diffusion.lig_autoencoder.lig_edge_latent_dim.item())

            lig, lig_t = sample_lig_from_gaussian(
                num_nodes_lig,
                node_dim=node_latent_dim,
                halfedge_dim=edge_latent_dim,
                device=self.device,
                coord_std=1.0,
                node_std=1.0,
                halfedge_std=1.0,
            )

            with self._latent_ema_scope():
                lig_t = self.latent_diffusion.sample(
                    lig,
                    pockets,
                    lig_t,
                    num_steps=args.latent_sampling_steps,
                    rho=args.rho,
                    sigma_min=args.sigma_min,
                    sigma_max=latent_sigma_start,
                    device=self.device,
                    clamp_latent=getattr(args, "latent_clamp_in_sampler", False),
                    clamp_value=getattr(args, "latent_clamp_value", 3.0),
                    init_is_sigma_state=False,
                )

        lig_t["lig_node"]["z_t"] = lig_t["lig_node"]["z_t"] * self.latent_node_scale.to(
            lig_t["lig_node"]["z_t"].device, lig_t["lig_node"]["z_t"].dtype
        )
        lig_t["lig_halfedge"]["z_t"] = lig_t["lig_halfedge"]["z_t"] * self.latent_halfedge_scale.to(
            lig_t["lig_halfedge"]["z_t"].device, lig_t["lig_halfedge"]["z_t"].dtype
        )
        lig_t["lig_coord"]["z_centered_t"] = lig_t["lig_coord"]["z_centered_t"] * self.latent_coord_scale.to(
            lig_t["lig_coord"]["z_centered_t"].device, lig_t["lig_coord"]["z_centered_t"].dtype
        )

        lig_t["lig_node"]["z_t"] = lig_t["lig_node"]["z_t"] + self.latent_node_mean.to(
            lig_t["lig_node"]["z_t"].device,
            lig_t["lig_node"]["z_t"].dtype,
        )
        lig_t["lig_halfedge"]["z_t"] = lig_t["lig_halfedge"]["z_t"] + self.latent_halfedge_mean.to(
            lig_t["lig_halfedge"]["z_t"].device,
            lig_t["lig_halfedge"]["z_t"].dtype,
        )

        ligands = {
            "lig_coord": {'z_centered': lig_t["lig_coord"]["z_centered_t"]},
            "mask": lig["mask"],
            "halfedge_index": lig["halfedge_index"],
            "node_size": lig["node_size"],
            "halfedge_size": lig["halfedge_size"],
            "lig_node": {"z": lig_t["lig_node"]["z_t"]},
            "lig_halfedge": {"z": lig_t["lig_halfedge"]["z_t"]},
            "edge_index": lig["edge_index"],
        }

        (
            sampled_ligand, sampled_pockets,
            sampled_ligand_chains, sampled_ligand_chains_withoutpca,
            sampled_raw_chains
        ) = self.sample_molecules_given_pocket(
            val_ligs=ligands,
            val_recs=pockets,
            n_chain_steps_in_one_molecule_to_save=args.n_chain_steps_in_one_molecule_to_save,
            save_holo_chains=args.save_holo_chains,
            n_samples_to_keep_chain=n_samples_to_keep_chain,
            sampling_steps=args.complex_sampling_steps,
            churn_step_ratio=args.churn_step_ratio,
            rho=args.rho,
            guidance=args.guidance,
            use_2nd_order_correction=args.use_2nd_order_correction,
            deterministic_Heun=args.deterministic_Heun,
            return_raw_chains=True,
        )

        # ========== map sampled pocket coords back into original PDB frame ==========
        center_before = pockets.get("center_before", None)
        if center_before is None:
            raise KeyError("Missing center_before in pockets; cannot map back to PDB frame.")

        if center_before.dim() == 1:
            center_before = center_before.unsqueeze(0).repeat(n_samples, 1)

        assert (pockets["node_size"] == pockets["node_size"][0]).all().item()

        rec_t = sampled_pockets["rec_coord"]["t"].view(n_samples, -1, 3)
        center_expand = center_before.view(center_before.shape[0], 1, 3).to(rec_t.device, rec_t.dtype)
        rec_phys = rec_t + center_expand
        B = rec_phys.shape[0]

        pockets_atom_type = pockets["atom_type"].view(B, -1)

        sampled_ligand_phys = []
        for b in range(B):
            mol_final = deepcopy(sampled_ligand[b])

            lig_pos_phys = mol_final.positions + center_before[b].to(
                mol_final.positions.device,
                mol_final.positions.dtype
            )
            mol_final.positions = lig_pos_phys

            rdm_final = deepcopy(mol_final.rdkit_mol)
            conf = rdm_final.GetConformer()

            source = getattr(mol_final, "bond_source", None) or "unknown"

            rdm_final.SetProp("_Name", f"bond_source={source}")

            rdm_final.SetProp("bond_source", source)

            if rdm_final.GetNumAtoms() != lig_pos_phys.shape[0]:
                raise ValueError(
                    f"Final ligand atom count != positions count at sample {b}: "
                    f"{rdm_final.GetNumAtoms()} vs {lig_pos_phys.shape[0]}"
                )

            for i in range(rdm_final.GetNumAtoms()):
                x, y, z = lig_pos_phys[i]
                conf.SetAtomPosition(i, (float(x), float(y), float(z)))

            mol_final.rdkit_mol = rdm_final
            sampled_ligand_phys.append(mol_final)

        sampled_ligand = sampled_ligand_phys

        # ========== build pocket-only structs and holo structs ==========
        base_template = deepcopy(pdb_struct)
        base_template = remove_all_nonstandard_residues(base_template)

        base_template_pocket = self._extract_pocket_only_structure(
            base_template,
            residues=residues,
            pocket_ids=pocket_ids,
        )

        if pocket_ids is not None:
            template_residues = [
                base_template[0][x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                for x in pocket_ids
            ]
        else:
            template_residues = []
            for r in residues:
                chain_id = r.get_parent().id
                res_id = r.id
                template_residues.append(base_template[0][chain_id][res_id])

        template_pocket_atoms = list(iter_pocket_atoms_in_parse_order(
            template_residues,
            residue_list=residue_list,
            res_atom_name_vocab=res_atom_name_vocab,
        ))

        if len(template_pocket_atoms) != rec_phys.shape[1]:
            raise ValueError(
                f"Pocket atom mismatch: {len(template_pocket_atoms)} vs {rec_phys.shape[1]}"
            )

        sampled_pocket_structs = []
        sampled_holo_complexes = []

        for b in range(B):

            pocket_struct = deepcopy(base_template_pocket)

            if pocket_ids is not None:
                pocket_residues = [
                    pocket_struct[0][x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                    for x in pocket_ids
                ]
            else:
                pocket_residues = []
                for r in residues:
                    chain_id = r.get_parent().id
                    res_id = r.id
                    pocket_residues.append(pocket_struct[0][chain_id][res_id])

            pocket_atoms = list(iter_pocket_atoms_in_parse_order(
                pocket_residues,
                residue_list=residue_list,
                res_atom_name_vocab=res_atom_name_vocab,
            ))

            if len(pocket_atoms) != rec_phys.shape[1]:
                raise ValueError(
                    f"Pocket atom mismatch at sample {b}: {len(pocket_atoms)} vs {rec_phys.shape[1]}"
                )

            for i_atom, atom in enumerate(pocket_atoms):
                atom_type_expected = int(pockets_atom_type[b][i_atom].item())
                atom_type_actual = int(res_atom_name_vocab[atom[2]])
                if atom_type_actual != atom_type_expected:
                    raise ValueError(
                        f"Pocket atom type mismatch at sample {b}, atom {i_atom}: "
                        f"{atom_type_actual} vs {atom_type_expected}"
                    )
                atom[0].set_coord(rec_phys[b, i_atom].detach().cpu().numpy())

            # pocket-only
            sampled_pocket_structs.append(deepcopy(pocket_struct))

            mol_final = sampled_ligand[b]
            rdm_final = deepcopy(mol_final.rdkit_mol)

            holo_final = add_rdkit_mol_as_ligand(
                deepcopy(pocket_struct),
                rdm_final,
                chain_id="L",
                resname="LIG",
                resseq=1,
            )
            sampled_holo_complexes.append(holo_final)

        # ========== build holo chains ==========
        if sampled_ligand_chains_withoutpca is not None:
            if sampled_raw_chains is None or ("rec_coord" not in sampled_raw_chains):
                raise ValueError("Missing chain receptor coordinates for paired holo-chain writing.")

            CB = len(sampled_ligand_chains_withoutpca)
            sampled_holo_complexes_chains = [[] for _ in range(CB)]
            T = len(sampled_ligand_chains_withoutpca[0])

            # raw chain receptor coords: [T, N_total_keep, 3]
            rec_chain = sampled_raw_chains["rec_coord"]
            if rec_chain.dim() != 3:
                raise ValueError(f"Unexpected rec_chain shape: {tuple(rec_chain.shape)}")

            rec_chain = rec_chain.view(T, CB, -1, 3).permute(1, 0, 2, 3).contiguous()  # [CB, T, N_rec, 3]

            center_chain = center_before[:CB].to(rec_chain.device, rec_chain.dtype).view(CB, 1, 1, 3)
            rec_chain_phys = rec_chain + center_chain

            for cb in range(CB):
                for t in range(T):
                    pocket_struct_t = deepcopy(sampled_pocket_structs[cb])
                    pocket_struct_t = self._overwrite_pocket_coords_in_structure(
                        pocket_struct=pocket_struct_t,
                        rec_phys_one=rec_chain_phys[cb, t],
                        atom_type_expected_one=pockets_atom_type[cb],
                        residues=residues,
                        pocket_ids=pocket_ids,
                    )

                    mol_t = sampled_ligand_chains_withoutpca[cb][t]
                    lig_t_pos_phys = mol_t.positions + center_before[cb].to(
                        mol_t.positions.device,
                        mol_t.positions.dtype
                    )

                    rdm_t = deepcopy(mol_t.rdkit_mol)
                    conf_t = rdm_t.GetConformer()

                    if rdm_t.GetNumAtoms() != lig_t_pos_phys.shape[0]:
                        raise ValueError(
                            f"Chain ligand atom count mismatch at b={cb}, t={t}: "
                            f"{rdm_t.GetNumAtoms()} vs {lig_t_pos_phys.shape[0]}"
                        )

                    for i in range(rdm_t.GetNumAtoms()):
                        x, y, z = lig_t_pos_phys[i]
                        conf_t.SetAtomPosition(i, (float(x), float(y), float(z)))

                    holo_t = add_rdkit_mol_as_ligand(
                        pocket_struct_t,
                        rdm_t,
                        chain_id="L",
                        resname="LIG",
                        resseq=1,
                    )
                    sampled_holo_complexes_chains[cb].append(holo_t)
        else:
            sampled_holo_complexes_chains = None

        return (
            sampled_ligand,
            sampled_pocket_structs,
            sampled_holo_complexes,
            sampled_ligand_chains,
            sampled_holo_complexes_chains,
        )

    ######################
    # for debug
    def _load_ref_ligand_rdkit_mol(self, ref_ligand: str):
        assert str(ref_ligand).lower().endswith(".sdf")
        suppl = Chem.SDMolSupplier(
            str(ref_ligand),
            sanitize=False,
            removeHs=False
        )
        if suppl is None or len(suppl) == 0 or suppl[0] is None:
            raise ValueError(f"Failed to read SDF: {str(ref_ligand)}")
        mols = [mol for mol in suppl if mol is not None]
        if not mols:
            raise ValueError(f"No valid molecule found in: {ref_ligand}")
        mol = mols[0]


        if mol is None:
            raise ValueError(f"Failed to load ligand from SDF: {ref_ligand}")
        if mol.GetNumConformers() == 0:
            raise ValueError(f"Ligand has no conformer: {ref_ligand}")
        return mol

    @staticmethod
    def _rdkit_bond_to_bond_id(bond):
        bt = bond.GetBondType()
        if bt == Chem.rdchem.BondType.SINGLE:
            key = "SINGLE"
        elif bt == Chem.rdchem.BondType.DOUBLE:
            key = "DOUBLE"
        elif bt == Chem.rdchem.BondType.TRIPLE:
            key = "TRIPLE"
        elif bt == Chem.rdchem.BondType.AROMATIC:
            key = "AROMATIC"
        else:
            raise ValueError(f"Unsupported RDKit bond type: {bt}")

        if key not in bond2id:
            raise KeyError(f"Bond type '{key}' not found in bond2id.")
        return int(bond2id[key])

    def _build_true_ligand_from_ref_mol(self, mol, pocket_center):
        atom_encoder = self.dataset_infos["atom_encoder"]

        conf = mol.GetConformer()
        pos = torch.tensor(
            conf.GetPositions(),
            dtype=FLOAT_TYPE,
            device=self.device
        )

        pocket_center = pocket_center.to(pos.device, pos.dtype).view(1, 3)
        pos = (pos - pocket_center) / self.scale_coord_std.to(pos.device, pos.dtype)

        lig_translation = pos.mean(dim=0, keepdim=True)  # [1,3]
        lig_coord_centered = pos - lig_translation
        _mean = lig_coord_centered.mean(dim=0)
        assert _mean.abs().max() < 1e-3, f"Mean is not zero: {_mean.abs().max().item()}"

        n = mol.GetNumAtoms()
        halfedge_index = torch.triu_indices(
            n, n, offset=1,
            device=self.device,
            dtype=torch.long
        )  # [2,E]
        E = halfedge_index.shape[1]

        atom_types = torch.empty(n, dtype=INT_TYPE, device=self.device)
        for i, atom in enumerate(mol.GetAtoms()):
            sym = atom.GetSymbol()
            candidates = [sym, sym.capitalize(), sym.upper(), sym.lower()]
            found = None
            for c in candidates:
                if c in atom_encoder:
                    found = c
                    break
            if found is None:
                raise KeyError(f"Atom symbol '{sym}' not found in dataset atom_encoder.")
            atom_types[i] = int(atom_encoder[found])

        halfedge_types = torch.zeros(E, dtype=INT_TYPE, device=self.device)
        pair2eid = {
            (int(halfedge_index[0, k].item()), int(halfedge_index[1, k].item())): k
            for k in range(E)
        }

        for bond in mol.GetBonds():
            i = int(bond.GetBeginAtomIdx())
            j = int(bond.GetEndAtomIdx())
            if i > j:
                i, j = j, i
            eid = pair2eid[(i, j)]
            halfedge_types[eid] = self._rdkit_bond_to_bond_id(bond)

        lig = {
            "mask": {
                "lig_coord": torch.zeros(n, dtype=torch.long, device=self.device),
                "lig_node": torch.zeros(n, dtype=torch.long, device=self.device),
                "lig_translation": torch.zeros(1, dtype=torch.long, device=self.device),
                "lig_halfedge": torch.zeros(E, dtype=torch.long, device=self.device),
                "lig_edge": torch.zeros(E * 2, dtype=torch.long, device=self.device),
            },
            "halfedge_index": halfedge_index,
            "edge_index": torch.cat([halfedge_index, halfedge_index.flip(0)], dim=1),
            "node_size": torch.tensor([n], dtype=INT_TYPE, device=self.device),
            "halfedge_size": torch.tensor([E], dtype=INT_TYPE, device=self.device),

            "lig_node_real": {"0": atom_types},
            "lig_halfedge_real": {"0": halfedge_types},
            "lig_coord": {
                "0": pos,
                "0_centered": lig_coord_centered,
            },
            "lig_translation": {
                "0": lig_translation,
            },
        }
        return lig

    def _repeat_latent_ligands_with_noise(
            self,
            lig_one_latent,
            n_samples,
            noise_std_node=0.02,
            noise_std_halfedge=0.02,
            noise_std_coord=0.02,
    ):

        n = int(lig_one_latent["node_size"][0].item())
        e = int(lig_one_latent["halfedge_size"][0].item())

        node_size = torch.full((n_samples,), n, dtype=INT_TYPE, device=self.device)
        halfedge_size = torch.full((n_samples,), e, dtype=INT_TYPE, device=self.device)

        lig_node_mask = torch.arange(n_samples, device=self.device).repeat_interleave(n)
        lig_coord_mask = lig_node_mask.clone()
        lig_halfedge_mask = torch.arange(n_samples, device=self.device).repeat_interleave(e)
        lig_translation_mask = torch.arange(n_samples, device=self.device)

        base_halfedge_index = lig_one_latent["halfedge_index"]
        halfedge_index = torch.cat(
            [base_halfedge_index + i * n for i in range(n_samples)],
            dim=1
        )
        edge_index = torch.cat([halfedge_index, halfedge_index.flip(0)], dim=1)

        z_node = lig_one_latent["lig_node"]["z"].repeat(n_samples, 1)
        z_halfedge = lig_one_latent["lig_halfedge"]["z"].repeat(n_samples, 1)
        z_coord = lig_one_latent["lig_coord"]["z_centered"].repeat(n_samples, 1)

        if noise_std_node > 0:
            z_node = z_node + noise_std_node * torch.randn_like(z_node)

        if noise_std_halfedge > 0:
            z_halfedge = z_halfedge + noise_std_halfedge * torch.randn_like(z_halfedge)

        if noise_std_coord > 0:
            eps = noise_std_coord * torch.randn_like(z_coord)
            eps = remove_mean_batch(eps, lig_coord_mask)
            z_coord = z_coord + eps
            z_coord = remove_mean_batch(z_coord, lig_coord_mask)

        ligands = {
            "lig_coord": {"z_centered": z_coord},
            "mask": {
                "lig_coord": lig_coord_mask,
                "lig_node": lig_node_mask,
                "lig_translation": lig_translation_mask,
                "lig_halfedge": lig_halfedge_mask,
                "lig_edge": torch.cat([lig_halfedge_mask, lig_halfedge_mask], dim=0),
            },
            "halfedge_index": halfedge_index,
            "edge_index": edge_index,
            "node_size": node_size,
            "halfedge_size": halfedge_size,
            "lig_node": {"z": z_node},
            "lig_halfedge": {"z": z_halfedge},
        }
        return ligands

    @torch.no_grad()
    def oracle_latent_perturbation_given_pocket(
            self,
            pdb_file,
            n_samples,
            n_samples_to_keep_chain,
            args,
            pocket_ids=None,
    ):
        assert (pocket_ids is None) ^ (args.ref_ligand is None), \
            "Need to choose one of pocket_ids and args.ref_ligand"

        self.diffusion.eval()
        if self.latent_diffusion is not None:
            self.latent_diffusion.eval()

        # 1) load pdb and pocket
        pdb_struct = PDBParser(QUIET=True).get_structure('', pdb_file)
        if pocket_ids is not None:
            residues = [
                pdb_struct[0][x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                for x in pocket_ids
            ]
        else:
            residues = get_pocket_from_ligand(pdb_struct[0], args.ref_ligand)

        pockets = self.prepare_pocket(pdb_struct, residues, repeats=n_samples)

        center_before = pockets.get("center_before", None)
        if center_before is None:
            raise KeyError("Missing center_before in pockets.")
        if center_before.dim() == 2:
            pocket_center_one = center_before[0]
        else:
            pocket_center_one = center_before

        # 2) load true ligand from ref_ligand
        ref_mol = self._load_ref_ligand_rdkit_mol(
            ref_ligand=str(args.ref_ligand),
        )

        true_lig_one = self._build_true_ligand_from_ref_mol(
            mol=ref_mol,
            pocket_center=pocket_center_one,
        )

        # 3) encode true ligand -> latent
        lig_one_latent, _ = self.diffusion.generate_end_point(
            true_lig_one,
            pockets,
            using_lig_node_edge_embedding_noise=False,
            encoder_sample=False,
            only_for_reconstruction=True,
        )

        del (lig_one_latent['lig_edge'], lig_one_latent['lig_coord']['T_centered'],
             lig_one_latent['lig_node']['T'], lig_one_latent['lig_halfedge']['T'])

        # 4) repeat latent and add small noise
        ligands = self._repeat_latent_ligands_with_noise(
            lig_one_latent,
            n_samples=n_samples,
            noise_std_node=getattr(args, "noise_std_node", 0.02),
            noise_std_halfedge=getattr(args, "noise_std_halfedge", 0.02),
            noise_std_coord=getattr(args, "noise_std_coord", 0.02),
        )

        # 5) decoder + complex diffusion
        (
            sampled_ligand,
            sampled_pockets,
            sampled_ligand_chains,
            sampled_ligand_chains_withoutpca,
            sampled_raw_chains,
        ) = self.sample_molecules_given_pocket(
            val_ligs=ligands,
            val_recs=pockets,
            n_chain_steps_in_one_molecule_to_save=args.n_chain_steps_in_one_molecule_to_save,
            save_holo_chains=args.save_holo_chains,
            n_samples_to_keep_chain=n_samples_to_keep_chain,
            sampling_steps=args.complex_sampling_steps,
            churn_step_ratio=args.churn_step_ratio,
            rho=args.rho,
            guidance=args.guidance,
            use_2nd_order_correction=args.use_2nd_order_correction,
            deterministic_Heun=args.deterministic_Heun,
            return_raw_chains=True,
        )

        center_before = pockets.get("center_before", None)
        if center_before is None:
            raise KeyError("Missing center_before in pockets; cannot map back to PDB frame.")

        if center_before.dim() == 1:
            center_before = center_before.unsqueeze(0).repeat(n_samples, 1)

        assert (pockets["node_size"] == pockets["node_size"][0]).all().item()

        rec_t = sampled_pockets["rec_coord"]["t"].view(n_samples, -1, 3)
        center_expand = center_before.view(center_before.shape[0], 1, 3).to(rec_t.device, rec_t.dtype)
        rec_phys = rec_t + center_expand
        B = rec_phys.shape[0]

        pockets_atom_type = pockets["atom_type"].view(B, -1)

        sampled_ligand_phys = []
        for b in range(B):
            mol_final = deepcopy(sampled_ligand[b])

            lig_pos_phys = mol_final.positions + center_before[b].to(
                mol_final.positions.device,
                mol_final.positions.dtype
            )
            mol_final.positions = lig_pos_phys

            rdm_final = deepcopy(mol_final.rdkit_mol)
            conf = rdm_final.GetConformer()

            if rdm_final.GetNumAtoms() != lig_pos_phys.shape[0]:
                raise ValueError(
                    f"Final ligand atom count != positions count at sample {b}: "
                    f"{rdm_final.GetNumAtoms()} vs {lig_pos_phys.shape[0]}"
                )

            for i in range(rdm_final.GetNumAtoms()):
                x, y, z = lig_pos_phys[i]
                conf.SetAtomPosition(i, (float(x), float(y), float(z)))

            mol_final.rdkit_mol = rdm_final
            sampled_ligand_phys.append(mol_final)

        sampled_ligand = sampled_ligand_phys

        base_template = deepcopy(pdb_struct)
        base_template = remove_all_nonstandard_residues(base_template)

        if pocket_ids is not None:
            template_residues = [
                base_template[0][x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                for x in pocket_ids
            ]
        else:
            template_residues = []
            for r in residues:
                chain_id = r.get_parent().id
                res_id = r.id
                template_residues.append(base_template[0][chain_id][res_id])

        template_pocket_atoms = list(iter_pocket_atoms_in_parse_order(
            template_residues,
            residue_list=residue_list,
            res_atom_name_vocab=res_atom_name_vocab,
        ))

        if len(template_pocket_atoms) != rec_phys.shape[1]:
            raise ValueError(
                f"Pocket atom mismatch: {len(template_pocket_atoms)} vs {rec_phys.shape[1]}"
            )

        sampled_pocket_structs = []
        sampled_holo_complexes = []

        for b in range(B):
            pocket_struct = deepcopy(base_template)

            if pocket_ids is not None:
                pocket_residues = [
                    pocket_struct[0][x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                    for x in pocket_ids
                ]
            else:
                pocket_residues = []
                for r in residues:
                    chain_id = r.get_parent().id
                    res_id = r.id
                    pocket_residues.append(pocket_struct[0][chain_id][res_id])

            pocket_atoms = list(iter_pocket_atoms_in_parse_order(
                pocket_residues,
                residue_list=residue_list,
                res_atom_name_vocab=res_atom_name_vocab,
            ))

            if len(pocket_atoms) != rec_phys.shape[1]:
                raise ValueError(
                    f"Pocket atom mismatch at sample {b}: {len(pocket_atoms)} vs {rec_phys.shape[1]}"
                )

            for i_atom, atom in enumerate(pocket_atoms):
                atom_type_expected = int(pockets_atom_type[b][i_atom].item())
                atom_type_actual = int(res_atom_name_vocab[atom[2]])
                if atom_type_actual != atom_type_expected:
                    raise ValueError(
                        f"Pocket atom type mismatch at sample {b}, atom {i_atom}: "
                        f"{atom_type_actual} vs {atom_type_expected}"
                    )
                atom[0].set_coord(rec_phys[b, i_atom].detach().cpu().numpy())

            sampled_pocket_structs.append(deepcopy(pocket_struct))

            mol_final = sampled_ligand[b]
            rdm_final = deepcopy(mol_final.rdkit_mol)

            holo_final = add_rdkit_mol_as_ligand(
                deepcopy(pocket_struct),
                rdm_final,
                chain_id="L",
                resname="LIG",
                resseq=1,
            )
            sampled_holo_complexes.append(holo_final)

        if sampled_ligand_chains_withoutpca is not None:
            if sampled_raw_chains is None or ("rec_coord" not in sampled_raw_chains):
                raise ValueError("Missing chain receptor coordinates for paired holo-chain writing.")

            CB = len(sampled_ligand_chains_withoutpca)
            sampled_holo_complexes_chains = [[] for _ in range(CB)]
            T = len(sampled_ligand_chains_withoutpca[0])

            rec_chain = sampled_raw_chains["rec_coord"]  # [T, N_total_keep, 3]
            if rec_chain.dim() != 3:
                raise ValueError(f"Unexpected rec_chain shape: {tuple(rec_chain.shape)}")

            rec_chain = rec_chain.view(T, CB, -1, 3).permute(1, 0, 2, 3).contiguous()  # [CB, T, N_rec, 3]

            center_chain = center_before[:CB].to(rec_chain.device, rec_chain.dtype).view(CB, 1, 1, 3)
            rec_chain_phys = rec_chain + center_chain

            for cb in range(CB):
                for t in range(T):
                    pocket_struct_t = deepcopy(sampled_pocket_structs[cb])
                    pocket_struct_t = self._overwrite_pocket_coords_in_structure(
                        pocket_struct=pocket_struct_t,
                        rec_phys_one=rec_chain_phys[cb, t],
                        atom_type_expected_one=pockets_atom_type[cb],
                        residues=residues,
                        pocket_ids=pocket_ids,
                    )

                    mol_t = sampled_ligand_chains_withoutpca[cb][t]
                    lig_t_pos_phys = mol_t.positions + center_before[cb].to(
                        mol_t.positions.device,
                        mol_t.positions.dtype
                    )

                    rdm_t = deepcopy(mol_t.rdkit_mol)
                    conf_t = rdm_t.GetConformer()

                    if rdm_t.GetNumAtoms() != lig_t_pos_phys.shape[0]:
                        raise ValueError(
                            f"Chain ligand atom count mismatch at b={cb}, t={t}: "
                            f"{rdm_t.GetNumAtoms()} vs {lig_t_pos_phys.shape[0]}"
                        )

                    for i in range(rdm_t.GetNumAtoms()):
                        x, y, z = lig_t_pos_phys[i]
                        conf_t.SetAtomPosition(i, (float(x), float(y), float(z)))

                    holo_t = add_rdkit_mol_as_ligand(
                        pocket_struct_t,
                        rdm_t,
                        chain_id="L",
                        resname="LIG",
                        resseq=1,
                    )
                    sampled_holo_complexes_chains[cb].append(holo_t)
        else:
            sampled_holo_complexes_chains = None

        return (
            sampled_ligand,
            sampled_pocket_structs,
            sampled_holo_complexes,
            sampled_ligand_chains,
            sampled_holo_complexes_chains,
        )

    def _get_pocket_residues_from_structure(self, structure, residues, pocket_ids):
        if pocket_ids is not None:
            return [
                structure[0][x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                for x in pocket_ids
            ]

        pocket_residues = []
        for r in residues:
            chain_id = r.get_parent().id
            res_id = r.id
            pocket_residues.append(structure[0][chain_id][res_id])
        return pocket_residues

    def _extract_pocket_only_structure(self, structure, residues, pocket_ids):
        pocket_struct = deepcopy(structure)
        model = pocket_struct[0]

        if pocket_ids is not None:
            keep_keys = {
                (x.split(':')[0], (' ', int(x.split(':')[1]), ' '))
                for x in pocket_ids
            }
        else:
            keep_keys = {
                (r.get_parent().id, r.id)
                for r in residues
            }

        for chain in list(model):
            for res in list(chain):
                if (chain.id, res.id) not in keep_keys:
                    chain.detach_child(res.id)
            if len(list(chain.get_residues())) == 0:
                model.detach_child(chain.id)

        return pocket_struct

    def _overwrite_pocket_coords_in_structure(
            self,
            pocket_struct,
            rec_phys_one,
            atom_type_expected_one,
            residues,
            pocket_ids,
    ):
        pocket_residues = self._get_pocket_residues_from_structure(
            pocket_struct, residues, pocket_ids
        )

        pocket_atoms = list(iter_pocket_atoms_in_parse_order(
            pocket_residues,
            residue_list=residue_list,
            res_atom_name_vocab=res_atom_name_vocab,
        ))

        if len(pocket_atoms) != rec_phys_one.shape[0]:
            raise ValueError(
                f"Pocket atom mismatch: {len(pocket_atoms)} vs {rec_phys_one.shape[0]}"
            )

        for i_atom, atom in enumerate(pocket_atoms):
            atom_type_expected = int(atom_type_expected_one[i_atom].item())
            atom_type_actual = int(res_atom_name_vocab[atom[2]])
            if atom_type_actual != atom_type_expected:
                raise ValueError(
                    f"Pocket atom type mismatch at atom {i_atom}: "
                    f"{atom_type_actual} vs {atom_type_expected}"
                )
            atom[0].set_coord(rec_phys_one[i_atom].detach().cpu().numpy())

        return pocket_struct
