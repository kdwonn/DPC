from accelerate.utils import set_seed as _accelerate_set_seed


def set_seed(seed: int, device_specific: bool = True) -> None:
    _accelerate_set_seed(seed, device_specific=device_specific)
