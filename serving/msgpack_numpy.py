"""msgpack codec with numpy support — wire format shared with RoboLab clients.

Arrays are encoded as ``{"__ndarray_class__": True, "as_npy": <np.save bytes>}``,
byte-compatible with the serializer embedded in RoboLab's GR00T policy client
(``policies/gr00t/client.py::_MsgSerializer``), so either side can be swapped
against the other during debugging. ``allow_pickle=False`` on both paths — only
plain ndarrays cross the wire.
"""

from __future__ import annotations

import io
from typing import Any

import msgpack
import numpy as np


def packb(data: Any) -> bytes:
    return msgpack.packb(data, default=_encode)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_decode)


def _encode(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    if isinstance(obj, np.generic):  # numpy scalar (e.g. np.float32) -> python
        return obj.item()
    return obj


def _decode(obj: Any) -> Any:
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj
