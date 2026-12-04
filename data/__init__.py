"""Add dataset modules here.

Convention: each module exposes a builder function or class returned via
Hydra's `_target_` in `configs/data/<name>.yaml`. The builder must return a
`(train_loader, val_loader)` tuple of `torch.utils.data.DataLoader` objects.
"""
