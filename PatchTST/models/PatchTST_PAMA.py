"""PatchTST with PAMA connectivity applied to every temporal self-attention layer."""

from typing import Optional

from torch import Tensor

from layers.PAMA import build_pama_mask
from models.PatchTST import Model as PatchTSTModel


class Model(PatchTSTModel):
    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        **kwargs,
    ):
        patch_num = int((configs.seq_len - configs.patch_len) / configs.stride + 1)
        if configs.padding_patch == 'end':
            patch_num += 1
        mask = build_pama_mask(
            seq_len=patch_num,
            local_window=configs.local_window,
            dilation_levels=configs.dilation_levels,
            period=configs.pama_period,
            period_count=configs.period_count,
        )
        kwargs.pop('attn_mask', None)
        super().__init__(
            configs,
            max_seq_len=max_seq_len,
            d_k=d_k,
            d_v=d_v,
            attn_mask=mask,
            **kwargs,
        )
