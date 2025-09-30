_base_ = ['/home/qiul1/Dual_Group_OCC-master/projects/configs/flashocc/develop_grid_sample_actual_depth_net_offline_tuning.py']  # <-- point this to the config you pasted

# Load weights from your EMA checkpoint
load_from = './test/gaussian_depth_sigma150_push0/epoch_24_ema.pth'
work_dir = '/home/qiul1/Dual_Group_OCC-master/test/finetune_sigma'
runner = dict(type='EpochBasedRunner', max_epochs=10)

# Optimizer: base LR=0 for everyone, override LR for just the sigma param
# We optimize the *raw* parameter _rho_sigma (Softplus will make it positive)
# optimizer = dict(
#     type='AdamW',
#     lr=0.0,                 # default 0 for all params
#     weight_decay=0.0,
#     paramwise_cfg=dict(
#         custom_keys={
#             '_rho_sigma': dict(lr=1e-4, weight_decay=1e-2)  # only this gets a real LR
#         }
#     )
# )
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-2)

# (Optional but nice) Hard-freeze everything except _rho_sigma at runtime.
# This double-safety ensures grads/updates only flow to sigma.
custom_hooks = getattr(globals(), 'custom_hooks', []) + [
    dict(
        type='ParamFreezeExceptHook',
        keep_substrings=['_rho_sigma'],
        priority='VERY_HIGH'
    ),
    dict(
        type='SigmaLoggerHook',
        every_n_epochs=1,     # once per epoch
        every_n_iters=50,     # and every 50 iters within the epoch
        log_ema=True,
        priority='LOW',       # run after OptimizerHook so value reflects the step
    ),
]

# Keep the rest (runner, pipelines, hooks…) from your base config.
