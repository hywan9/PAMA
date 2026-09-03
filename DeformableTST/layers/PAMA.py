import math
from typing import List, Optional

import torch
import torch.nn as nn


def build_pama_indices(
    seq_len: int,
    local_window: int,
    dilation_levels: int,
    period: int,
    period_count: int,
    include_self: bool = True,
) -> List[List[int]]:
    """
    Build PAMA visible history indices for each position t in [0, seq_len).

    W(t) = W_local(t) U W_dilated(t) U W_periodic(t)
      - W_local(t)    = {t - i | 1 <= i <= local_window}
      - W_dilated(t)  = {t - 2^k | k = 1, ..., dilation_levels}
      - W_periodic(t) = {t - mP  | m = 1, ..., period_count}

    Notes:
      - strict causality: only indices <= t are kept.
      - out-of-bound indices are dropped automatically.
      - repeated indices are de-duplicated.
      - include_self=True adds t itself so every query always has at least one key.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if local_window < 0 or dilation_levels < 0 or period_count < 0:
        raise ValueError("local_window, dilation_levels, period_count must be >= 0")
    if period <= 0:
        raise ValueError(f"period must be positive, got {period}")

    all_indices: List[List[int]] = []
    for t in range(seq_len):
        visible = set()
        if include_self:
            visible.add(t)

        # local dense history
        for i in range(1, local_window + 1):
            idx = t - i
            if idx >= 0:
                visible.add(idx)

        # dilated multi-scale history
        for k in range(1, dilation_levels + 1):
            idx = t - (2**k)
            if idx >= 0:
                visible.add(idx)

        # periodic anchors
        for m in range(1, period_count + 1):
            idx = t - m * period
            if idx >= 0:
                visible.add(idx)

        all_indices.append(sorted(visible))
    return all_indices


def build_pama_mask(
    seq_len: int,
    local_window: int,
    dilation_levels: int,
    period: int,
    period_count: int,
    device: Optional[torch.device] = None,
    as_bias: bool = False,
    include_self: bool = True,
) -> torch.Tensor:
    """
    Build PAMA attention mask with shape [seq_len, seq_len].

    Return format:
      - as_bias=False: bool mask where True means "masked / not visible"
      - as_bias=True : float bias where 0 for visible, -inf for masked
    """
    indices = build_pama_indices(
        seq_len=seq_len,
        local_window=local_window,
        dilation_levels=dilation_levels,
        period=period,
        period_count=period_count,
        include_self=include_self,
    )

    visible = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
    for t, idx_list in enumerate(indices):
        if len(idx_list) > 0:
            visible[t, torch.tensor(idx_list, dtype=torch.long, device=device)] = True

    # strict causal safeguard (no future)
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    visible = visible & causal

    if not as_bias:
        return ~visible

    bias = torch.zeros(seq_len, seq_len, dtype=torch.float32, device=device)
    bias = bias.masked_fill(~visible, float("-inf"))
    return bias


class PAMAMaskBuilder(nn.Module):
    def __init__(
        self,
        local_window: int,
        dilation_levels: int,
        period: int,
        period_count: int,
        include_self: bool = True,
    ):
        super().__init__()
        self.local_window = local_window
        self.dilation_levels = dilation_levels
        self.period = period
        self.period_count = period_count
        self.include_self = include_self
        self._bool_cache = {}
        self._bias_cache = {}

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        as_bias: bool = False,
    ) -> torch.Tensor:
        cache_key = (seq_len, str(device))
        cache = self._bias_cache if as_bias else self._bool_cache
        if cache_key not in cache:
            cache[cache_key] = build_pama_mask(
                seq_len=seq_len,
                local_window=self.local_window,
                dilation_levels=self.dilation_levels,
                period=self.period,
                period_count=self.period_count,
                device=device,
                as_bias=as_bias,
                include_self=self.include_self,
            )
        return cache[cache_key]


class PAMAAttention(nn.Module):
    """
    Multi-head self-attention with PAMA mask.
    Input:  x [B, L, D]
    Output: y [B, L, D]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        local_window: int,
        dilation_levels: int,
        period: int,
        period_count: int,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})."
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

        self.mask_builder = PAMAMaskBuilder(
            local_window=local_window,
            dilation_levels=dilation_levels,
            period=period,
            period_count=period_count,
            include_self=True,
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        bsz, seq_len, _ = x.shape

        # [B, L, D] -> [B, H, L, Dh]
        q = (
            self.q_proj(x)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        # [B, H, L, L]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # bool mask [L, L], True means masked
        pama_mask = self.mask_builder(seq_len=seq_len, device=x.device, as_bias=False)
        attn_scores = attn_scores.masked_fill(
            pama_mask.unsqueeze(0).unsqueeze(0), float("-inf")
        )

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        # [B, H, L, Dh] -> [B, L, D]
        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.proj_dropout(self.o_proj(out))

        if return_attn:
            return out, attn_probs
        return out


class PAMATemporalBlock(nn.Module):
    """
    PatchTST/iTransformer-style Transformer block.
    Input:  x [B, L, D]
    Output: y [B, L, D]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        local_window: int,
        dilation_levels: int,
        period: int,
        period_count: int,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = PAMAAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            local_window=local_window,
            dilation_levels=dilation_levels,
            period=period,
            period_count=period_count,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class PAMATransformerBlock(PAMATemporalBlock):
    pass
