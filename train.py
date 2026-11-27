import argparse
from argparse import Namespace
import warnings
import pytorch_lightning as pl
import yaml
import torch

import torch.multiprocessing as mp
mp.set_sharing_strategy("file_system")

import pathlib
from datetime import datetime
import os
from pathlib import Path
from pytorch_lightning.strategies import DDPStrategy
import copy

from diffusion.lightning_bridge import LightningBridge
from utils.constants import dataset_params
from callbacks.warmup import WarmupThenPlateauCallback
from utils.general_utils import (
    sanitize_resume_from_ckpt,
    merge_configs_safe,
    merge_args_and_yaml,
    resolve_output_dir, build_wandb_logger,
)


os.environ["DISPLAY"] = ":0"
os.environ["OMP_NUM_THREADS"] = os.getenv("OMP_NUM_THREADS", "1")
torch.set_float32_matmul_precision('high')


# torch.backends.cudnn.deterministic = True
# torch.use_deterministic_algorithms(True)


def _ns_get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_namespace(x):
    if isinstance(x, Namespace):
        return x
    if isinstance(x, dict):
        return Namespace(**{k: _to_namespace(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_to_namespace(v) for v in x]
    return x


def load_saved_args_from_ckpt(ckpt_path: str | Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    saved_args = _ns_get(hp, "args", hp)
    return _to_namespace(copy.deepcopy(saved_args))


def restore_wandb_run_id_from_ckpt(args, ckpt_path: Path | None):

    if ckpt_path is None:
        return args
    if getattr(args, "wandb", None) is None:
        return args
    if getattr(args.wandb, "mode", "disabled") == "disabled":
        return args
    if getattr(args.wandb, "run_id", None):
        return args

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})

    saved_args = _ns_get(hp, "args", hp)
    saved_wandb = _ns_get(saved_args, "wandb", None)
    saved_run_id = _ns_get(saved_wandb, "run_id", None)

    if saved_run_id is not None and str(saved_run_id).strip() != "":
        args.wandb.run_id = str(saved_run_id)
        if getattr(args.wandb, "resume", None) is None:
            args.wandb.resume = "allow"

    return args


def attach_multistage_model_cfgs(args, resume_ckpt_path: Path | None):
    resume_saved_args = None
    if resume_ckpt_path is not None:
        resume_saved_args = load_saved_args_from_ckpt(resume_ckpt_path)

    if resume_saved_args is not None:
        if hasattr(resume_saved_args, "model_stage1"):
            args.model_stage1 = copy.deepcopy(resume_saved_args.model_stage1)
        if hasattr(resume_saved_args, "model_stage2"):
            args.model_stage2 = copy.deepcopy(resume_saved_args.model_stage2)

    training_stage = args.general.training_stage

    if training_stage == 1:
        args.model_stage1 = copy.deepcopy(args.model)
        args.model_stage2 = copy.deepcopy(args.model)
        return args

    # stage2
    if not hasattr(args, "model_stage2"):
        args.model_stage2 = copy.deepcopy(args.model)

    if not hasattr(args, "model_stage1"):
        stage1_ckpt = getattr(args.general, "stage1_ckpt", None)
        if stage1_ckpt is None:
            raise ValueError(
                "For training_stage=2/3, please provide `general.stage1_ckpt` in the YAML."
            )
        stage1_saved_args = load_saved_args_from_ckpt(stage1_ckpt)
        args.model_stage1 = copy.deepcopy(stage1_saved_args.model)

    return args


def build_stage1_callbacks(args, pl_module, output_dir):
    callbacks = []

    callbacks.append(
        pl.callbacks.ModelCheckpoint(
            dirpath=output_dir / f"checkpoints_stage1/{args.general.dataset}",
            filename="{epoch}",
            monitor="val_epoch/epoch_loss",
            save_top_k=-1,
            save_last=True,
            mode="min",
            every_n_epochs=1,
            save_on_train_epoch_end=True,
        )
    )

    callbacks.append(
        pl.callbacks.EarlyStopping(
            monitor="val_epoch/epoch_loss",
            patience=args.general.EarlyStopping_patience,
            mode="min",
            min_delta=0.001,
            verbose=True,
        )
    )

    callbacks.append(pl.callbacks.LearningRateMonitor(logging_interval="step"))

    callbacks.append(
        WarmupThenPlateauCallback(
            warmup_steps=pl_module.args.general.warmup_steps,
            start_lr=1e-6,
            end_lr=pl_module.args.general.initial_lr,
            ReduceLROnPlateau_monitor="val_epoch/epoch_loss",
            ReduceLROnPlateau_check_val_every_n_epochs=pl_module.args.general.check_val_every_n_epochs,
            ReduceLROnPlateau_factor=pl_module.args.general.ReduceLROnPlateau_factor,
            ReduceLROnPlateau_patience=pl_module.args.general.ReduceLROnPlateau_patience,
            ReduceLROnPlateau_min_lr=pl_module.args.general.ReduceLROnPlateau_min_lr,
            ReduceLROnPlateau_threshold=0.001,
        )
    )
    return callbacks


def build_stage2_callbacks(args, pl_module, output_dir):
    callbacks = [
        pl.callbacks.ModelCheckpoint(
        dirpath=output_dir / f"checkpoints_stage2/{args.general.dataset}",
        filename="{epoch}",
        monitor="val/latent_epoch_loss",
        save_top_k=-1,
        save_last=True,
        mode="min",
        every_n_epochs=1,
        save_on_train_epoch_end=True,
        ),

        pl.callbacks.EarlyStopping(
        monitor="val/latent_epoch_loss",
        patience=args.general.EarlyStopping_patience,
        mode="min",
        min_delta=1e-4,
        verbose=True,
        ),

        pl.callbacks.LearningRateMonitor(logging_interval="step"),

        WarmupThenPlateauCallback(
            warmup_steps=pl_module.args.general.warmup_steps,
            start_lr=1e-6,
            end_lr=pl_module.args.general.initial_lr,
            ReduceLROnPlateau_monitor="val/latent_epoch_loss",
            ReduceLROnPlateau_check_val_every_n_epochs=pl_module.args.general.check_val_every_n_epochs,
            ReduceLROnPlateau_factor=pl_module.args.general.ReduceLROnPlateau_factor,
            ReduceLROnPlateau_patience=pl_module.args.general.ReduceLROnPlateau_patience,
            ReduceLROnPlateau_min_lr=pl_module.args.general.ReduceLROnPlateau_min_lr,
            ReduceLROnPlateau_threshold=0.001,
        )
    ]

    return callbacks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--resume', type=str, default=None)
    cli_args = p.parse_args()

    with open(cli_args.config, 'r') as f:
        config = yaml.safe_load(f)

    ckpt_path = None if cli_args.resume is None else Path(cli_args.resume)

    if ckpt_path is not None:
        raw_resume = torch.load(
            ckpt_path,
            weights_only=False,
            map_location=torch.device('cpu')
        )['hyper_parameters']

        resume_cfg = sanitize_resume_from_ckpt(raw_resume)

        config = merge_configs_safe(config, resume_cfg)

        args = merge_args_and_yaml(cli_args, config, overwrite_cli=True)

    else:

        args = merge_args_and_yaml(cli_args, config, overwrite_cli=False)


    args.resume = None if ckpt_path is None else str(ckpt_path)

    reuse_wandb_run_id_on_resume = bool(
        getattr(getattr(args, "wandb", None), "reuse_run_id_on_resume", False)
    )
    if reuse_wandb_run_id_on_resume:
        args = restore_wandb_run_id_from_ckpt(args, ckpt_path)

    args = attach_multistage_model_cfgs(args, ckpt_path)

    pl.seed_everything(args.general.seed, workers=True)

    use_gpu = args.general.gpus > 0 and torch.cuda.is_available()
    strategy = DDPStrategy(find_unused_parameters=False) if (use_gpu and args.general.gpus > 1) else 'auto'

    reuse_output_dir_on_resume = bool(
        getattr(args.general, "reuse_output_dir_on_resume", False)
    )

    output_dir = resolve_output_dir(
        dataset=args.general.dataset,
        ckpt_path=ckpt_path,
        reuse_output_dir_on_resume=reuse_output_dir_on_resume,
    )
    args.output_dir = str(output_dir)

    wandb_logger = build_wandb_logger(args, save_dir=output_dir)


    trainer_common_kwargs = dict(
        accelerator="gpu" if use_gpu else "cpu",
        strategy=strategy,
        devices=args.general.gpus if use_gpu else 1,
        max_epochs=args.general.n_epochs,
        check_val_every_n_epoch=args.general.check_val_every_n_epochs,
        enable_progress_bar=args.general.progress_bar,
        log_every_n_steps=args.general.log_every_steps if args.general.dataset != "debug" else 1,
        logger=wandb_logger if wandb_logger is not False else False,
        default_root_dir=str(output_dir),
        num_sanity_val_steps=0,
    )

    if args.general.training_stage == 1:
        pl_module = LightningBridge(
            args=args,
            dataset_infos=dataset_params[args.general.dataset]
        )

        trainer = pl.Trainer(
            callbacks=build_stage1_callbacks(args, pl_module, output_dir),
            gradient_clip_val=5.0,
            gradient_clip_algorithm="norm",
            accumulate_grad_batches=8,
            detect_anomaly=False,
            **trainer_common_kwargs,
        )

        print("Start training stage 1")
        trainer.fit(
            model=pl_module,
            ckpt_path=str(ckpt_path) if ckpt_path is not None else None
        )
        print("Finished stage 1")

    elif args.general.training_stage == 2:
        pl_module = LightningBridge(
            args=args,
            dataset_infos=dataset_params[args.general.dataset]
        )

        if ckpt_path is None:
            pl_module.load_from_stage1(args.general.stage1_ckpt)

        pl_module.set_stage(2)

        trainer = pl.Trainer(
            callbacks=build_stage2_callbacks(args, pl_module, output_dir),
            gradient_clip_val=5.0,
            gradient_clip_algorithm="norm",
            accumulate_grad_batches=4,
            **trainer_common_kwargs,
        )
        print("Start training stage 2")
        trainer.fit(
            model=pl_module,
            ckpt_path=str(ckpt_path) if ckpt_path is not None else None,
        )
        print("Finished stage 2")

    else:
        raise NotImplementedError(f"Unknown training_stage={args.general.training_stage}")
