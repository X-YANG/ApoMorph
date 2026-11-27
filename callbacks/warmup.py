import pytorch_lightning as pl
import torch


class WarmupThenPlateauCallback(pl.Callback):
    def __init__(
        self,
        warmup_steps,
        start_lr,
        end_lr,
        ReduceLROnPlateau_monitor,
        ReduceLROnPlateau_check_val_every_n_epochs,
        ReduceLROnPlateau_factor,
        ReduceLROnPlateau_patience,
        ReduceLROnPlateau_min_lr,
        ReduceLROnPlateau_threshold,
    ):
        super().__init__()
        self.warmup_steps = int(warmup_steps)
        self.start_lr = float(start_lr)
        self.end_lr = float(end_lr)


        self._loaded_start_lr = None
        self._loaded_end_lr = None



        self.plateau = None
        self.warmup_done = False
        self.current_step = 0

        self.ReduceLROnPlateau_monitor = ReduceLROnPlateau_monitor
        self.ReduceLROnPlateau_check_val_every_n_epochs = ReduceLROnPlateau_check_val_every_n_epochs
        self.ReduceLROnPlateau_factor = ReduceLROnPlateau_factor
        self.ReduceLROnPlateau_patience = ReduceLROnPlateau_patience
        self.ReduceLROnPlateau_min_lr = ReduceLROnPlateau_min_lr
        self.ReduceLROnPlateau_threshold = ReduceLROnPlateau_threshold

        self._loaded_plateau_state = None
        self._new_patience = None

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        state = checkpoint.get("warmup_then_plateau", {})
        self.current_step = int(state.get("warmup_current_step", 0))
        self.warmup_done = bool(state.get("warmup_done", False))
        self._loaded_plateau_state = state.get("plateau_state_dict", None)


        self._loaded_start_lr = state.get("start_lr", None)
        self._loaded_end_lr = state.get("end_lr", None)



        if hasattr(pl_module, "args") and hasattr(pl_module.args, "general"):
            self._new_patience = getattr(
                pl_module.args.general,
                "ReduceLROnPlateau_patience",
                None,
            )

    def on_fit_start(self, trainer, pl_module):
        optimizer = trainer.optimizers[0]



        override_lr_on_resume = False
        if hasattr(pl_module, "args") and hasattr(pl_module.args, "general"):
            override_lr_on_resume = bool(
                getattr(pl_module.args.general, "warmup_override_lr_on_resume", False)
            )

        if (self._loaded_start_lr is not None) and (not override_lr_on_resume):
            self.start_lr = float(self._loaded_start_lr)
        if (self._loaded_end_lr is not None) and (not override_lr_on_resume):
            self.end_lr = float(self._loaded_end_lr)



        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.ReduceLROnPlateau_factor,
            patience=self.ReduceLROnPlateau_patience,
            min_lr=self.ReduceLROnPlateau_min_lr,
            threshold=self.ReduceLROnPlateau_threshold,
        )

        if self._loaded_plateau_state is not None:
            self.plateau.load_state_dict(self._loaded_plateau_state)
            if trainer.is_global_zero:
                pl_module.print("[INFO] Restored ReduceLROnPlateau state.")

        if self._new_patience is not None:
            old_patience = self.plateau.patience
            self.plateau.patience = int(self._new_patience)
            if trainer.is_global_zero and old_patience != self._new_patience:
                pl_module.print(
                    f"[INFO] ReduceLROnPlateau patience changed from {old_patience} to {self._new_patience}"
                )

        if self.warmup_steps == 0:
            self.warmup_done = True
            for g in optimizer.param_groups:
                g["lr"] = self.end_lr
            if trainer.is_global_zero:
                pl_module.print(f"[Warmup Skipped] lr={self.end_lr:.6g}")

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.warmup_done and self.current_step < self.warmup_steps:
            ratio = self.current_step / max(1, self.warmup_steps)
            lr = self.start_lr + (self.end_lr - self.start_lr) * ratio

            for g in trainer.optimizers[0].param_groups:
                g["lr"] = lr

            self.current_step += 1

            if self.current_step >= self.warmup_steps:
                self.warmup_done = True
                for g in trainer.optimizers[0].param_groups:
                    g["lr"] = self.end_lr
                if trainer.is_global_zero:
                    pl_module.print(f"[Warmup Done] step={self.current_step}, lr={self.end_lr:.6g}")

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self.warmup_done:
            return

        metric = trainer.callback_metrics.get(self.ReduceLROnPlateau_monitor)
        if metric is None:
            if trainer.is_global_zero:
                pl_module.print(
                    f"[WARN] No {self.ReduceLROnPlateau_monitor} at epoch {trainer.current_epoch + 1}"
                )
            return

        metric_value = float(metric.detach().cpu()) if isinstance(metric, torch.Tensor) else float(metric)
        self.plateau.step(metric_value)

        lr = trainer.optimizers[0].param_groups[0]["lr"]
        if trainer.is_global_zero:
            pl_module.print(
                f"[Plateau Step] epoch={trainer.current_epoch + 1} "
                f"{self.ReduceLROnPlateau_monitor}={metric_value:.6f} lr={lr:.6g}"
            )

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["warmup_then_plateau"] = {
            "warmup_current_step": int(self.current_step),
            "warmup_done": bool(self.warmup_done),
            "plateau_state_dict": None if self.plateau is None else self.plateau.state_dict(),


            "start_lr": float(self.start_lr),
            "end_lr": float(self.end_lr),
        }

