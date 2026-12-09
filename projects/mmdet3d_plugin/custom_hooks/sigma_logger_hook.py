# projects/mmdet3d_plugin/hooks/sigma_logger_hook.py
from mmcv.runner import Hook, HOOKS
import torch.nn.functional as F

def _get_model(obj):
    return obj.module if hasattr(obj, 'module') else obj

def _read_sigma_from(model):
    if hasattr(model, 'trainable_sigma'):
        return float(model.trainable_sigma.detach().cpu())
    if hasattr(model, '_rho_sigma'):
        return float(F.softplus(model._rho_sigma).detach().cpu())
    return None

@HOOKS.register_module()
class SigmaLoggerHook(Hook):
    def __init__(self, every_n_epochs: int = 1, every_n_iters: int = None, log_ema: bool = True):
        self.every_n_epochs = int(every_n_epochs)
        self.every_n_iters = int(every_n_iters) if every_n_iters is not None else None
        self.log_ema = bool(log_ema)

    # ---- iter-level (runs each batch) ----
    def after_train_iter(self, runner):
        if self.every_n_iters is None:
            return
        # inner_iter = index within current epoch; fallback to global iter
        inner = getattr(runner, 'inner_iter', None)
        i = (inner if inner is not None else runner.iter)
        if (i + 1) % self.every_n_iters == 0:
            self._log_sigma(runner, gate_by_epoch=False)

    # ---- epoch-level (once per epoch) ----
    def after_train_epoch(self, runner):
        self._log_sigma(runner, gate_by_epoch=True)

    # MMEngine compatibility; harmless on MMCV
    def after_train(self, runner):
        self._log_sigma(runner, gate_by_epoch=True)

    # ---- impl ----
    def _log_sigma(self, runner, gate_by_epoch: bool):
        epoch = getattr(runner, 'epoch', None)
        if gate_by_epoch and epoch is not None and (epoch % self.every_n_epochs) != 0:
            return

        model = _get_model(runner.model)
        sigma = _read_sigma_from(model)

        msg = "[SigmaLoggerHook]"
        if epoch is not None:
            msg += f" epoch={epoch}"
        if sigma is not None:
            msg += f" | sigma(student)={sigma:.6f}"
        else:
            msg += " | sigma(student)=<not found>"

        if self.log_ema and hasattr(runner, 'model_ema') and runner.model_ema is not None:
            ema_model = _get_model(runner.model_ema)
            sigma_ema = _read_sigma_from(ema_model)
            if sigma_ema is not None:
                msg += f" | sigma(EMA)={sigma_ema:.6f}"

        # Optional: show LR of the group that actually updates sigma
        if hasattr(runner, 'optimizer') and runner.optimizer is not None:
            lrs = [g.get('lr', None) for g in runner.optimizer.param_groups]
            msg += f" | lrs={lrs}"

        runner.logger.info(msg)
