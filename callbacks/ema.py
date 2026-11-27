import copy
import torch
import pytorch_lightning as pl


class Stage2EMACallback(pl.Callback):
    def __init__(self, decay=0.999, use_ema_weights_for_validation=True):
        super().__init__()
        self.decay = decay
        self.use_ema_weights_for_validation = use_ema_weights_for_validation

        self.ema_state = {}
        self.backup_state = {}

    def _get_target_module(self, pl_module):
        if getattr(pl_module, "training_stage", None) != 2:
            return None
        return getattr(pl_module, "latent_diffusion", None)

    @torch.no_grad()
    def _init_ema(self, module):
        self.ema_state = {
            k: v.detach().clone()
            for k, v in module.state_dict().items()
        }

    @torch.no_grad()
    def _update_ema(self, module):
        msd = module.state_dict()
        for k, v in msd.items():
            if k not in self.ema_state:
                self.ema_state[k] = v.detach().clone()
            else:
                self.ema_state[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def _store_current_weights(self, module):
        self.backup_state = {
            k: v.detach().clone()
            for k, v in module.state_dict().items()
        }

    @torch.no_grad()
    def _load_ema_weights(self, module):
        module.load_state_dict(self.ema_state, strict=True)

    @torch.no_grad()
    def _restore_weights(self, module):
        if len(self.backup_state) > 0:
            module.load_state_dict(self.backup_state, strict=True)
        self.backup_state = {}

    def on_fit_start(self, trainer, pl_module):
        module = self._get_target_module(pl_module)
        if module is None:
            return
        if len(self.ema_state) == 0:
            self._init_ema(module)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        module = self._get_target_module(pl_module)
        if module is None:
            return
        self._update_ema(module)

    def on_validation_epoch_start(self, trainer, pl_module):
        if not self.use_ema_weights_for_validation:
            return
        module = self._get_target_module(pl_module)
        if module is None or len(self.ema_state) == 0:
            return
        self._store_current_weights(module)
        self._load_ema_weights(module)

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self.use_ema_weights_for_validation:
            return
        module = self._get_target_module(pl_module)
        if module is None:
            return
        self._restore_weights(module)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["stage2_ema_state"] = self.ema_state
        checkpoint["stage2_ema_decay"] = self.decay

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        self.ema_state = checkpoint.get("stage2_ema_state", {})
        if "stage2_ema_decay" in checkpoint:
            self.decay = checkpoint["stage2_ema_decay"]
