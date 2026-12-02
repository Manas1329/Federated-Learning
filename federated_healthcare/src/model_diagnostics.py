"""Stable parameter hashes and update statistics for federated rounds."""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch


def parameter_hash(parameters: Mapping[str, Any] | Sequence[Any]) -> str:
    """Hash ordered model parameter values, shapes, and dtypes."""
    digest = hashlib.sha256()
    items = parameters.items() if isinstance(parameters, Mapping) else enumerate(parameters)
    for _, value in items:
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
        else:
            array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def parameter_update_statistics(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> tuple[float, float, bool]:
    """Return L2 norm, maximum absolute delta, and whether parameters changed."""
    if before.keys() != after.keys():
        raise ValueError("Parameter keys changed during local training.")

    squared_norm = 0.0
    max_absolute_difference = 0.0
    changed = False
    for name in before:
        before_raw = before[name]
        after_raw = after[name]
        before_value = (
            before_raw.detach().cpu()
            if isinstance(before_raw, torch.Tensor)
            else torch.as_tensor(np.asarray(before_raw))
        ).to(torch.float64)
        after_value = (
            after_raw.detach().cpu()
            if isinstance(after_raw, torch.Tensor)
            else torch.as_tensor(np.asarray(after_raw))
        ).to(torch.float64)
        if before_value.shape != after_value.shape:
            raise ValueError(f"Parameter shape changed during training: {name}")
        difference = after_value - before_value
        if difference.numel():
            squared_norm += float(torch.sum(difference * difference).item())
            max_absolute_difference = max(
                max_absolute_difference,
                float(torch.max(torch.abs(difference)).item()),
            )
            changed = changed or bool(torch.any(difference != 0).item())
    return squared_norm ** 0.5, max_absolute_difference, changed
