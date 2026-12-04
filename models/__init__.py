"""Add model modules here.

Convention: each module exposes an `nn.Module` subclass referenced by Hydra's
`_target_` in `configs/model/<name>.yaml`. The Trainer assumes the model's
forward returns either a tensor (treated as raw loss) or a dict containing a
"loss" key. Override `Trainer._compute_loss` to customize this.
"""
