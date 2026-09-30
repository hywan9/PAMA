"""Periodicity Anchored Masked Attention mask construction."""

from typing import List, Optional

import torch


def build_pama_indices(
    seq_len: int,
    local_window: int,
    dilation_levels: int,
    period: int,
    period_count: int,
    include_self: bool = True,
) -> List[List[int]]:
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if local_window < 0 or dilation_levels < 0 or period_count < 0:
        raise ValueError("local_window, dilation_levels and period_count must be >= 0")
    if period <= 0:
        raise ValueError(f"period must be positive, got {period}")

    indices = []
    for t in range(seq_len):
        visible = {t} if include_self else set()
        visible.update(t - i for i in range(1, local_window + 1) if t - i >= 0)
        visible.update(t - 2**k for k in range(1, dilation_levels + 1) if t - 2**k >= 0)
        visible.update(t - m * period for m in range(1, period_count + 1) if t - m * period >= 0)
        indices.append(sorted(visible))
    return indices


def build_pama_mask(
    seq_len: int,
    local_window: int,
    dilation_levels: int,
    period: int,
    period_count: int,
    device: Optional[torch.device] = None,
    include_self: bool = True,
) -> torch.Tensor:
    visible = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
    for query, keys in enumerate(build_pama_indices(
        seq_len, local_window, dilation_levels, period, period_count, include_self
    )):
        visible[query, torch.tensor(keys, dtype=torch.long, device=device)] = True
    visible &= torch.tril(torch.ones_like(visible))
    return ~visible
