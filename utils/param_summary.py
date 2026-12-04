from typing import Any

import torch
from torchinfo import summary


def _try_extract_input_tensor(batch: Any) -> torch.Tensor | None:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, (list, tuple)) and len(batch) > 0 and isinstance(batch[0], torch.Tensor):
        return batch[0]
    return None


def print_param_table(
    model: torch.nn.Module,
    example_input: Any = None,
    input_shape: tuple | list | None = None,
    depth: int = 4,
    logger=None,
) -> None:
    """Print a per-module parameter table via torchinfo.summary.

    Resolution order for input shape:
      1. `input_shape` (explicit), passed as `input_size=...`.
      2. `example_input` if it's a tensor or (tensor, ...) tuple — passed as
         `input_data=...`. Forward will run.
      3. Neither — fall back to params-only mode (no shape inference).
    """
    cols_full = ("input_size", "output_size", "num_params", "params_percent", "trainable")
    cols_params = ("num_params", "params_percent", "trainable")

    if input_shape is not None:
        info = summary(model, input_size=tuple(input_shape), depth=depth, col_names=cols_full, verbose=0)
    elif example_input is not None:
        tensor_input = _try_extract_input_tensor(example_input)
        if tensor_input is not None:
            info = summary(model, input_data=tensor_input, depth=depth, col_names=cols_full, verbose=0)
        else:
            info = summary(model, depth=depth, col_names=cols_params, verbose=0)
    else:
        info = summary(model, depth=depth, col_names=cols_params, verbose=0)

    text = str(info)
    if logger is not None:
        logger.info("Parameter summary:\n" + text)
    else:
        print(text)
