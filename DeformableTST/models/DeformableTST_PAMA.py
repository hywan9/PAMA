"""DeformableTST with a direct PAMA replacement at every temporal block.

Adapted from the MIT-licensed DeformableTST implementation by luodhhh (2024).

MIT License
Copyright (c) 2024 luodhhh
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: the above copyright
notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_

from layers.PAMA import PAMAMaskBuilder


class LayerNormProxy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class TransformerMLP(nn.Module):
    def __init__(self, channels, expansion, drop, local_kernel_size=None):
        super().__init__()
        hidden = channels * expansion
        self.chunk = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(drop, inplace=True),
            nn.Linear(hidden, channels),
            nn.Dropout(drop, inplace=True),
        )

    def forward(self, x):
        return self.chunk(x.transpose(1, 2)).transpose(1, 2)


class TransformerMLPWithConv(nn.Module):
    def __init__(self, channels, expansion, drop, local_kernel_size):
        super().__init__()
        hidden = channels * expansion
        self.linear1 = nn.Conv1d(channels, hidden, 1, 1, 0)
        self.drop1 = nn.Dropout(drop, inplace=True)
        self.act = nn.GELU()
        self.linear2 = nn.Conv1d(hidden, channels, 1, 1, 0)
        self.drop2 = nn.Dropout(drop, inplace=True)
        self.dwc = nn.Conv1d(hidden, hidden, local_kernel_size, 1, local_kernel_size // 2, groups=hidden)

    def forward(self, x):
        x = self.drop1(self.linear1(x))
        x = self.act(x + self.dwc(x))
        return self.drop2(self.linear2(x))


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True, subtract_last=False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise NotImplementedError(mode)

    def _get_statistics(self, x):
        dims = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = x.mean(dim=dims, keepdim=True).detach()
        self.stdev = torch.sqrt(x.var(dim=dims, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - (self.last if self.subtract_last else self.mean)
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        return x + (self.last if self.subtract_last else self.mean)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        return self.dropout(self.linear(self.flatten(x)))


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim) * init_values)

    def forward(self, x):
        return x * self.weight.view(-1, 1)


class DAttentionBaseline(nn.Module):
    """The original deformable attention used by DeformableTST."""

    def __init__(
        self, q_size, kv_size, n_heads, n_head_channels, n_groups,
        attn_drop, proj_drop, stride, offset_range_factor, use_pe, dwc_pe,
        no_off, fixed_pe, ksize, log_cpb,
    ):
        super().__init__()
        self.n_head_channels = n_head_channels
        self.scale = n_head_channels ** -0.5
        self.n_heads = n_heads
        self.q_size = q_size
        self.kv_size = q_size // stride
        self.nc = n_head_channels * n_heads
        self.use_pe = use_pe
        self.fixed_pe = fixed_pe
        self.log_cpb = log_cpb
        self.dwc_pe = dwc_pe
        self.no_off = no_off
        self.offset_range_factor = offset_range_factor
        self.n_groups = n_groups
        self.n_group_channels = self.nc // n_groups
        self.n_group_heads = n_heads // n_groups
        self.stride = stride
        self.ksize = ksize
        pad_size = ksize // 2 if ksize != stride else 0
        self.conv_offset = nn.Sequential(
            nn.Conv1d(self.n_group_channels, self.n_group_channels, ksize, stride, pad_size, groups=self.n_group_channels),
            LayerNormProxy(self.n_group_channels),
            nn.GELU(),
            nn.Conv1d(self.n_group_channels, 1, 1, 1, 0, bias=False),
        )
        if no_off:
            for parameter in self.conv_offset.parameters():
                parameter.requires_grad_(False)
        self.proj_q = nn.Conv1d(self.nc, self.nc, 1, 1, 0)
        self.proj_k = nn.Conv1d(self.nc, self.nc, 1, 1, 0)
        self.proj_v = nn.Conv1d(self.nc, self.nc, 1, 1, 0)
        self.proj_out = nn.Conv1d(self.nc, self.nc, 1, 1, 0)
        self.proj_drop = nn.Dropout(proj_drop, inplace=True)
        self.attn_drop = nn.Dropout(attn_drop, inplace=True)
        if use_pe and not no_off:
            if dwc_pe:
                self.rpe_table = nn.Conv1d(self.nc, self.nc, 3, 1, 1, groups=self.nc)
            elif fixed_pe:
                self.rpe_table = nn.Parameter(torch.zeros(self.n_heads, self.q_size, self.kv_size))
                trunc_normal_(self.rpe_table, std=0.01)
            elif log_cpb:
                self.rpe_table = nn.Sequential(nn.Linear(1, 32), nn.ReLU(inplace=True), nn.Linear(32, self.n_group_heads, bias=False))
            else:
                self.rpe_table = nn.Parameter(torch.zeros(self.n_heads, self.q_size * 2 - 1, 1))
                trunc_normal_(self.rpe_table, std=0.01)
        else:
            self.rpe_table = None

    @torch.no_grad()
    def _get_ref_points(self, length, batch, dtype, device):
        ref = torch.linspace(0.5, length - 0.5, length, dtype=dtype, device=device)
        ref = ref.div(length - 1.0).mul(2.0).sub(1.0)
        return ref[None, :, None, None].expand(batch * self.n_groups, -1, -1, -1)

    @torch.no_grad()
    def _get_q_grid(self, length, batch, dtype, device):
        ref = torch.arange(0, length, dtype=dtype, device=device)
        ref = ref.div(length - 1.0).mul(2.0).sub(1.0)
        return ref[None, :, None, None].expand(batch * self.n_groups, -1, -1, -1)

    def forward(self, x):
        batch, channels, length = x.shape
        dtype, device = x.dtype, x.device
        q = self.proj_q(x)
        q_offset = rearrange(q, "b (g c) n -> (b g) c n", g=self.n_groups, c=self.n_group_channels)
        offset = self.conv_offset(q_offset).contiguous()
        key_length = offset.shape[2]
        if self.offset_range_factor >= 0 and not self.no_off:
            offset = offset.tanh().mul(1.0 / (key_length - 1.0)).mul(self.offset_range_factor)
        offset = rearrange(offset, "b p n -> b n p")
        reference = self._get_ref_points(key_length, batch, dtype, device)
        offset = offset.unsqueeze(-2)
        if self.no_off:
            offset = offset.fill_(0.0)
        pos = offset + reference if self.offset_range_factor >= 0 else (offset + reference).clamp(-1.0, 1.0)
        if self.no_off:
            sampled = F.avg_pool1d(x, kernel_size=self.stride, stride=self.stride)
            if sampled.shape[-1] != key_length:
                raise RuntimeError(f"DeformableTST sampling mismatch: {sampled.shape[-1]} vs {key_length}")
        else:
            grid = pos.repeat(1, 1, 1, 2)
            grid[..., 1] = 0
            sampled = F.grid_sample(
                x.reshape(batch * self.n_groups, self.n_group_channels, length, 1),
                grid=grid, mode="bilinear", align_corners=True,
            )
        sampled = sampled.squeeze(-1).reshape(batch, channels, key_length)
        q = q.reshape(batch * self.n_heads, self.n_head_channels, length)
        k = self.proj_k(sampled).reshape(batch * self.n_heads, self.n_head_channels, key_length)
        v = self.proj_v(sampled).reshape(batch * self.n_heads, self.n_head_channels, key_length)
        attention = torch.einsum("bcm,bcn->bmn", q, k).mul(self.scale)
        if self.use_pe and not self.no_off:
            if self.dwc_pe:
                residual = self.rpe_table(q.reshape(batch, channels, length)).reshape(batch * self.n_heads, self.n_head_channels, length)
                attention = attention + 0.0
            elif self.fixed_pe:
                attention = attention + self.rpe_table[None].expand(batch, -1, -1, -1).reshape(batch * self.n_heads, length, key_length)
                residual = None
            elif self.log_cpb:
                grid = self._get_q_grid(length, batch, dtype, device)
                displacement = (grid.reshape(batch * self.n_groups, length, 1).unsqueeze(2) - pos.reshape(batch * self.n_groups, key_length, 1).unsqueeze(1)).mul(4.0)
                bias = self.rpe_table(torch.sign(displacement) * torch.log2(torch.abs(displacement) + 1.0) / math.log2(8.0))
                attention = attention + rearrange(bias, "b m n h -> (b h) m n", h=self.n_group_heads)
                residual = None
            else:
                residual = None
        else:
            residual = None
        attention = self.attn_drop(F.softmax(attention, dim=2))
        out = torch.einsum("bmn,bcn->bcm", attention, v).reshape(batch, channels, length)
        if self.use_pe and self.dwc_pe and not self.no_off:
            out = out + residual
        return self.proj_drop(self.proj_out(out)), pos.reshape(batch, self.n_groups, key_length, 1), reference.reshape(batch, self.n_groups, key_length, 1)


class PAMAAttention1D(nn.Module):
    """PAMA attention with the Conv1d interface required by a DeformableTST stage."""

    def __init__(self, channels, heads, attn_drop, proj_drop, local_window, dilation_levels, period, period_count):
        super().__init__()
        if channels % heads != 0:
            raise ValueError(f"stage channels ({channels}) must be divisible by heads ({heads}).")
        self.channels = channels
        self.heads = heads
        self.head_channels = channels // heads
        self.scale = self.head_channels ** -0.5
        self.proj_q = nn.Conv1d(channels, channels, 1, 1, 0)
        self.proj_k = nn.Conv1d(channels, channels, 1, 1, 0)
        self.proj_v = nn.Conv1d(channels, channels, 1, 1, 0)
        self.proj_out = nn.Conv1d(channels, channels, 1, 1, 0)
        self.attn_drop = nn.Dropout(attn_drop, inplace=True)
        self.proj_drop = nn.Dropout(proj_drop, inplace=True)
        self.mask_builder = PAMAMaskBuilder(local_window, dilation_levels, period, period_count, include_self=True)

    def forward(self, x):
        batch, channels, length = x.shape
        q = self.proj_q(x).reshape(batch, self.heads, self.head_channels, length).transpose(-1, -2)
        k = self.proj_k(x).reshape(batch, self.heads, self.head_channels, length).transpose(-1, -2)
        v = self.proj_v(x).reshape(batch, self.heads, self.head_channels, length).transpose(-1, -2)
        scores = torch.matmul(q, k.transpose(-2, -1)).mul(self.scale)
        mask = self.mask_builder(length, x.device, as_bias=False)
        scores = scores.masked_fill(mask.view(1, 1, length, length), float("-inf"))
        attention = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attention, v).transpose(-1, -2).reshape(batch, channels, length)
        return self.proj_drop(self.proj_out(out)), None, None


class Stage(nn.Module):
    def __init__(
        self, fmap_size, dim_embed, depths, drop_path_rate, layer_scale_value,
        use_pe, use_lpu, local_kernel_size, expansion, drop, use_dwc_mlp,
        heads, attn_drop, proj_drop, ksize, offset_stride, n_groups,
        offset_range_factor, no_off, dwc_pe, fixed_pe, log_cpb, use_pama,
        pama_kwargs,
    ):
        super().__init__()
        if dim_embed % heads != 0:
            raise ValueError(f"stage dimension {dim_embed} must be divisible by heads {heads}.")
        self.depths = depths
        self.use_lpu = bool(use_lpu)
        self.layer_norms = nn.ModuleList([LayerNormProxy(dim_embed) for _ in range(2 * depths)])
        self.local_perception_units = nn.ModuleList([
            nn.Conv1d(dim_embed, dim_embed, local_kernel_size, 1, local_kernel_size // 2, groups=dim_embed)
            if self.use_lpu else nn.Identity() for _ in range(depths)
        ])
        self.attns = nn.ModuleList()
        self.drop_path = nn.ModuleList()
        for i in range(depths):
            if use_pama:
                attention = PAMAAttention1D(dim_embed, heads, attn_drop, proj_drop, **pama_kwargs)
            else:
                attention = DAttentionBaseline(
                    fmap_size, fmap_size, heads, dim_embed // heads, n_groups,
                    attn_drop, proj_drop, offset_stride, offset_range_factor,
                    use_pe, dwc_pe, no_off, fixed_pe, ksize, log_cpb,
                )
            self.attns.append(attention)
            rate = drop_path_rate[i] if isinstance(drop_path_rate, (list, tuple)) else drop_path_rate
            self.drop_path.append(DropPath(rate) if rate > 0.0 else nn.Identity())
        mlp_fn = TransformerMLPWithConv if use_dwc_mlp else TransformerMLP
        self.mlps = nn.ModuleList([mlp_fn(dim_embed, expansion, drop, local_kernel_size) for _ in range(depths)])
        self.layer_scales = nn.ModuleList([
            LayerScale(dim_embed, layer_scale_value) if layer_scale_value > 0.0 else nn.Identity()
            for _ in range(2 * depths)
        ])

    def forward(self, x):
        for depth in range(self.depths):
            if self.use_lpu:
                residual = x
                x = self.local_perception_units[depth](x) + residual
            residual = x
            x, _, _ = self.attns[depth](self.layer_norms[2 * depth](x))
            x = self.drop_path[depth](self.layer_scales[2 * depth](x)) + residual
            residual = x
            x = self.mlps[depth](self.layer_norms[2 * depth + 1](x))
            x = self.drop_path[depth](self.layer_scales[2 * depth + 1](x)) + residual
        return x


class DeformableTSTCore(nn.Module):
    def __init__(self, configs, use_pama=False):
        super().__init__()
        n_vars = configs.n_vars
        seq_len = configs.seq_len
        pred_len = configs.pred_len
        stem_ratio = configs.stem_ratio
        down_ratio = configs.down_ratio
        dims = list(configs.dims)
        depths = list(configs.depths)
        heads = list(configs.heads)
        n_stage = len(depths)
        if not (len(dims) == len(heads) == n_stage):
            raise ValueError("dims, depths and heads must have the same length.")
        if stem_ratio <= 0 or down_ratio <= 0 or seq_len < stem_ratio:
            raise ValueError("stem_ratio and down_ratio must be positive and fit seq_len.")
        if stem_ratio != 1 and stem_ratio % 2:
            raise ValueError("stem_ratio must be 1 or an even integer for the convolutional stem.")
        use_pe = list(configs.use_pe)
        use_lpu = list(configs.use_lpu)
        use_dwc_mlp = list(configs.use_dwc_mlp)
        local_kernel = list(configs.local_kernel_size)
        layer_scale = list(configs.layer_scale_value)
        ksize = list(configs.ksize)
        offset_stride = list(configs.stride)
        n_groups = list(configs.n_groups)
        offset_range = list(configs.offset_range_factor)
        no_off = list(configs.no_off)
        dwc_pe = list(configs.dwc_pe)
        fixed_pe = list(configs.fixed_pe)
        log_cpb = list(configs.log_cpb)
        lists = [use_pe, use_lpu, use_dwc_mlp, local_kernel, layer_scale, ksize, offset_stride, n_groups, offset_range, no_off, dwc_pe, fixed_pe, log_cpb]
        if any(len(values) != n_stage for values in lists):
            raise ValueError("All per-stage argument lists must match depths length.")
        if any(depth <= 0 for depth in depths) or any(dim <= 0 for dim in dims):
            raise ValueError("dims and depths must be positive.")
        total_stride = stem_ratio * (down_ratio ** (n_stage - 1))
        if seq_len % total_stride != 0:
            raise ValueError(
                f"seq_len ({seq_len}) must be divisible by the total DeformableTST stride ({total_stride})."
            )
        if any(dim % head != 0 for dim, head in zip(dims, heads)):
            raise ValueError("Each dimension must be divisible by its head count.")
        if any(head % group != 0 or dim % group != 0 for dim, head, group in zip(dims, heads, n_groups)):
            raise ValueError("Each head/channel count must be divisible by its group count.")

        self.rev = bool(configs.revin)
        if self.rev:
            self.revin = RevIN(
                n_vars,
                affine=bool(configs.revin_affine),
                subtract_last=bool(configs.revin_subtract_last),
            )
        if stem_ratio > 1:
            stem = nn.Sequential(
                nn.Conv1d(1, dims[0] // 2, 3, 2, 1),
                LayerNormProxy(dims[0] // 2),
                nn.GELU(),
                nn.Conv1d(dims[0] // 2, dims[0], stem_ratio // 2, stem_ratio // 2),
                LayerNormProxy(dims[0]),
            )
        else:
            stem = nn.Sequential(nn.Conv1d(1, dims[0], 1), LayerNormProxy(dims[0]))
        self.downsample_layers = nn.ModuleList([stem])
        for i in range(n_stage - 1):
            self.downsample_layers.append(nn.Sequential(
                nn.Conv1d(dims[i], dims[i + 1], down_ratio, down_ratio),
                LayerNormProxy(dims[i + 1]),
            ))

        dpr = [x.item() for x in torch.linspace(0, configs.drop_path_rate, sum(depths))]
        fmap_size = seq_len // stem_ratio
        self.stages = nn.ModuleList()
        pama_kwargs = dict(
            local_window=configs.local_window,
            dilation_levels=configs.dilation_levels,
            period=configs.pama_period,
            period_count=configs.period_count,
        )
        for i in range(n_stage):
            stage_dpr = dpr[sum(depths[:i]):sum(depths[:i + 1])]
            self.stages.append(Stage(
                fmap_size, dims[i], depths[i], stage_dpr, layer_scale[i], use_pe[i],
                use_lpu[i], local_kernel[i], configs.expansion,
                configs.drop, use_dwc_mlp[i], heads[i],
                configs.attn_drop, configs.proj_drop,
                ksize[i], offset_stride[i], n_groups[i], offset_range[i], no_off[i],
                dwc_pe[i], fixed_pe[i], log_cpb[i], use_pama, pama_kwargs,
            ))
            fmap_size = fmap_size // down_ratio

        self.use_head_norm = bool(configs.use_head_norm)
        if self.use_head_norm:
            self.head_norm = LayerNormProxy(dims[-1])
        n_tokens = math.ceil(seq_len / total_stride)
        self.head = FlattenHead(n_vars, n_tokens * dims[-1], pred_len, configs.head_dropout)

    def forward(self, x):
        if self.rev:
            x = self.revin(x, "norm")
        batch, length, variables = x.shape
        x = x.permute(0, 2, 1).reshape(batch * variables, 1, length)
        x = self.downsample_layers[0](x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i < len(self.stages) - 1:
                x = self.downsample_layers[i + 1](x)
        _, channels, tokens = x.shape
        if self.use_head_norm:
            x = self.head_norm(x)
        x = x.reshape(batch, variables, channels, tokens)
        x = self.head(x).permute(0, 2, 1)
        if self.rev:
            x = self.revin(x, "denorm")
        return x


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.backbone = DeformableTSTCore(configs, use_pama=True)

    def forward(self, x):
        return self.backbone(x)
