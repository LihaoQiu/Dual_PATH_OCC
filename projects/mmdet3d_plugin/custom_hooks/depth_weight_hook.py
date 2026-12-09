# projects/mmdet3d_plugin/hooks/depth_weight_hook.py
from mmcv.runner.hooks import HOOKS, Hook
import math

def _unwrap(m):  # handle DDP/FP16 wrappers
    return m.module if hasattr(m, "module") else m

@HOOKS.register_module()
class DepthWeightDecayHook(Hook):
    """
    Keep a fixed sigma; decay img_view_transformer.loss_depth_weight → 0.
    """
    def __init__(self, start_epoch=0, warmup_epochs=0, decay_epochs=8,
                 start_weight=1.0, end_weight=0.0, mode='cosine'):
        self.s = start_epoch
        self.warm = warmup_epochs
        self.decay = decay_epochs
        self.w0 = float(start_weight)
        self.w1 = float(end_weight)
        self.mode = mode

    def _sched(self, t, T):
        if self.mode == 'linear':
            return self.w0 + (self.w1 - self.w0) * (t / max(T, 1))
        # cosine
        return self.w1 + (self.w0 - self.w1) * (1 + math.cos(math.pi * t / max(T,1))) / 2

    def before_train_epoch(self, runner):
        m = _unwrap(runner.model)
        vt = getattr(m, 'img_view_transformer', None)
        if vt is None or not hasattr(vt, 'loss_depth_weight'):
            runner.logger.warning('[DepthWeightDecayHook] img_view_transformer.loss_depth_weight not found')
            return

        e = runner.epoch
        if e < self.s + self.warm:
            w = self.w0
        elif e < self.s + self.warm + self.decay:
            t = e - (self.s + self.warm)
            w = self._sched(t, self.decay)
        else:
            w = self.w1

        vt.loss_depth_weight = float(w)
        runner.logger.info(f'[DepthWeightDecayHook] epoch={e} depth_w={w:.6f}')
