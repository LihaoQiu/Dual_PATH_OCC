from mmcv.runner.hooks import HOOKS, Hook

@HOOKS.register_module()
class ParamFreezeExceptHook(Hook):
    def __init__(self, keep_substrings):
        self.keep_substrings = tuple(keep_substrings)

    def _apply_freeze(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        kept = []
        for name, p in model.named_parameters():
            keep = any(k in name for k in self.keep_substrings)
            p.requires_grad = keep
            if keep:
                kept.append(name)
        # Optional: trim optimizer groups so it literally updates only kept params
        if hasattr(runner, 'optimizer') and runner.optimizer is not None:
            for g in runner.optimizer.param_groups:
                g['params'] = [p for p in g['params'] if p.requires_grad]
        runner.logger.info(f'[ParamFreezeExceptHook] Active. Trainable params: {kept}')

    # MMCV entry point right before training starts
    def before_run(self, runner):
        self._apply_freeze(runner)

    # MMEngine entry point
    def before_train(self, runner):
        self._apply_freeze(runner)

    # Extra safety if you want to see it every epoch
    def before_train_epoch(self, runner):
        self._apply_freeze(runner)