"""TimeBridge with an attention-only PAMA replacement.

Adapted from the MIT-licensed implementation by Peiyuan Liu (2024).

MIT License
Copyright (c) 2024 Peiyuan Liu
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

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from layers.PAMA import PAMAMaskBuilder


class PatchEmbed(nn.Module):
    """TimeBridge's patch embedding without importing the upstream package."""

    def __init__(self, seq_len, num_p, d_model, dropout):
        super().__init__()
        if seq_len % num_p != 0:
            raise ValueError(
                f"TimeBridge requires seq_len ({seq_len}) divisible by num_p ({num_p})."
            )
        self.num_p = num_p
        self.patch = seq_len // num_p
        self.proj = nn.Sequential(
            nn.Linear(self.patch, d_model, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x, x_mark):
        x = torch.cat([x, x_mark], dim=-1).transpose(-1, -2)
        return self.proj(x.reshape(*x.shape[:-1], self.num_p, self.patch))


class TSMixer(nn.Module):
    """Upstream TSMixer, with an interchangeable attention operator."""

    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.attention = attention
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.n_heads = n_heads

    def forward(self, q, k, v, res=False, attn=None):
        batch, length, _ = q.shape
        source_length = k.shape[1]
        q = self.q_proj(q).reshape(batch, length, self.n_heads, -1)
        k = self.k_proj(k).reshape(batch, source_length, self.n_heads, -1)
        v = self.v_proj(v).reshape(batch, source_length, self.n_heads, -1)
        out, attn = self.attention(q, k, v, res=res, attn=attn)
        return self.out(out.reshape(batch, length, -1)), attn


class ResAttention(nn.Module):
    """Original dense attention used by TimeBridge."""

    def __init__(self, attention_dropout=0.1, scale=None):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, res=False, attn=None):
        _, _, _, embed_dim = queries.shape
        scale = self.scale or 1.0 / math.sqrt(embed_dim)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        attention = torch.softmax(scale * scores, dim=-1)
        attention = self.dropout(attention)
        values = torch.einsum("bhls,bshd->blhd", attention, values)
        return values.contiguous(), attention


class PAMAResAttention(ResAttention):
    """ResAttention with only its temporal connectivity changed to PAMA."""

    def __init__(
        self,
        attention_dropout,
        local_window,
        dilation_levels,
        period,
        period_count,
    ):
        super().__init__(attention_dropout=attention_dropout)
        self.mask_builder = PAMAMaskBuilder(
            local_window=local_window,
            dilation_levels=dilation_levels,
            period=period,
            period_count=period_count,
            include_self=True,
        )

    def forward(self, queries, keys, values, res=False, attn=None):
        _, length, _, embed_dim = queries.shape
        source_length = keys.shape[1]
        scale = self.scale or 1.0 / math.sqrt(embed_dim)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if length == source_length:
            mask = self.mask_builder(length, queries.device, as_bias=False)
            scores = scores.masked_fill(mask.view(1, 1, length, source_length), float("-inf"))
        else:
            # PatchSampling is intentionally not routed through this class, but
            # retaining dense cross-attention makes the adapter interface safe.
            pass
        attention = torch.softmax(scale * scores, dim=-1)
        attention = self.dropout(attention)
        values = torch.einsum("bhls,bshd->blhd", attention, values)
        return values.contiguous(), attention


def period_norm(x, period_len=6):
    if x.ndim == 3:
        x = x.unsqueeze(-2)
    batch, channels, patches, length = x.shape
    windows = [x[..., period_len - 1 - i : -i + length] for i in range(period_len)]
    windows = torch.stack(windows, dim=-1)
    mean = windows.mean(4)
    mean = F.pad(mean.reshape(batch * channels, patches, -1), mode="replicate", pad=(period_len - 1, 0))
    mean = mean.reshape(batch, channels, patches, -1)
    return (x - mean).squeeze(-2)


class IntAttention(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout, stable_len, activation="gelu", stable=True):
        super().__init__()
        self.stable = stable
        self.stable_len = stable_len
        self.attention = attention
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def temporal_attn(self, x):
        batch, channels, patches, dim = x.shape
        sequence = x.reshape(-1, patches, dim)
        qk = period_norm(sequence, self.stable_len) if self.stable else sequence
        output = self.attention(qk, qk, sequence)[0]
        return output.reshape(batch, channels, patches, dim)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        x = x + self.dropout(self.temporal_attn(x))
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))
        return self.norm2(x + y), None


class PatchSampling(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout, activation, in_p, out_p, stable=False, stable_len=8):
        super().__init__()
        self.in_p = in_p
        self.out_p = out_p
        self.stable = stable
        self.stable_len = stable_len
        self.attention = attention
        self.conv1 = nn.Conv1d(in_p, out_p, 1, 1, 0, bias=False)
        self.conv2 = nn.Conv1d(out_p + 1, out_p, 1, 1, 0, bias=False)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def down_attn(self, x):
        batch, channels, patches, dim = x.shape
        sequence = x.reshape(-1, patches, dim)
        sampled = self.conv1(sequence)
        sampled = self.conv2(torch.cat([sampled, sequence.mean(-2, keepdim=True)], dim=-2)) + sampled
        sampled = self.attention(sampled, sequence, sequence)[0] + self.dropout(sampled)
        return sampled.reshape(batch, channels, -1, dim)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        x = self.down_attn(x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))
        return self.norm2(x + y), None


class CointAttention(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout, activation, enc_in, stable_len=8, stable=True):
        super().__init__()
        self.stable = stable
        self.stable_len = stable_len
        self.attention1 = attention
        self.attention2 = copy.deepcopy(attention)
        self.num_rc = math.ceil((enc_in + 4) ** 0.5)
        self.pad_ch = nn.ConstantPad1d((0, self.num_rc ** 2 - (enc_in + 4)), 0)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        # Kept for state-dict/parameter compatibility with the upstream block;
        # the original forward path also leaves this normalization unused.
        self.norm0 = nn.LayerNorm(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def axial_attn(self, x):
        batch, channels, patches, dim = x.shape
        sequence = rearrange(x, "b c n d -> (b n) c d")
        sequence = self.pad_ch(sequence.transpose(-1, -2)).transpose(-1, -2)
        sequence = sequence.reshape(-1, self.num_rc, dim)
        sequence = self.attention1(sequence, sequence, sequence)[0]
        sequence = rearrange(sequence, "(b r) c d -> (b c) r d", r=self.num_rc)
        sequence = self.attention2(sequence, sequence, sequence)[0] + sequence
        sequence = rearrange(sequence, "(b n c) r d -> b (r c) n d", b=batch, n=patches)
        return sequence[:, :channels, ...]

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        x = x + self.dropout(self.axial_attn(x))
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))
        return self.norm2(x + y), None


class TSEncoder(nn.Module):
    def __init__(self, attn_layers):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attns = []
        for layer in self.attn_layers:
            x, attn = layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)
        return x, attns


class TimeBridgeCore(nn.Module):
    def __init__(self, configs, use_pama=False):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_in = configs.enc_in
        patch_len = configs.period
        if patch_len <= 0:
            raise ValueError(f"period must be positive, got {patch_len}.")
        if self.seq_len % patch_len != 0:
            raise ValueError(f"seq_len ({self.seq_len}) must be divisible by period ({patch_len}).")
        initial_num_p = self.seq_len // patch_len
        explicit_num_p = configs.num_p
        if explicit_num_p is None:
            output_num_p = initial_num_p
        else:
            output_num_p = int(explicit_num_p)
            if output_num_p <= 0 or output_num_p > initial_num_p:
                raise ValueError(
                    f"num_p ({output_num_p}) must be in [1, {initial_num_p}]."
                )
        num_p = initial_num_p

        d_model = configs.d_model
        n_heads = configs.n_heads
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by positive n_heads ({n_heads}).")
        dropout = configs.dropout
        attn_dropout = configs.attn_dropout
        pama_kwargs = dict(
            local_window=configs.local_window,
            dilation_levels=configs.dilation_levels,
            period=configs.pama_period,
            period_count=configs.period_count,
        )
        self.embedding = PatchEmbed(self.seq_len, num_p, d_model, dropout)

        def attention():
            if use_pama:
                return PAMAResAttention(attn_dropout, **pama_kwargs)
            return ResAttention(attn_dropout)

        ia_layers = configs.ia_layers
        pd_layers = configs.pd_layers
        ca_layers = configs.ca_layers
        stable_len = configs.stable_len
        activation = getattr(configs, "activation", "gelu")
        d_ff = configs.d_ff

        integrated = [
            IntAttention(
                TSMixer(attention(), d_model, n_heads), d_model, d_ff, dropout,
                stable_len, activation, stable=True,
            )
            for _ in range(ia_layers)
        ]
        downsampled = [
            PatchSampling(
                TSMixer(ResAttention(attn_dropout), d_model, n_heads),
                d_model, d_ff, dropout, activation,
                num_p if i == 0 else output_num_p,
                output_num_p,
                stable=False, stable_len=stable_len,
            )
            for i in range(pd_layers)
        ]
        cointegrated = [
            CointAttention(
                TSMixer(ResAttention(attn_dropout), d_model, n_heads),
                d_model, d_ff, dropout, activation,
                self.c_in, stable_len=stable_len, stable=False,
            )
            for _ in range(ca_layers)
        ]
        self.encoder = TSEncoder([*integrated, *downsampled, *cointegrated])
        out_p = num_p if pd_layers == 0 else output_num_p
        self.decoder = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(out_p * d_model, self.pred_len, bias=False),
        )

    def forecast(self, x_enc, x_mark_enc):
        if x_mark_enc is None:
            x_mark_enc = torch.zeros((*x_enc.shape[:-1], 4), dtype=x_enc.dtype, device=x_enc.device)
        mean = x_enc.mean(1, keepdim=True).detach()
        std = x_enc.std(1, keepdim=True).detach()
        x_enc = (x_enc - mean) / (std + 1e-5)
        x_enc = self.embedding(x_enc, x_mark_enc)
        enc_out = self.encoder(x_enc)[0][:, :self.c_in, ...]
        dec_out = self.decoder(enc_out).transpose(-1, -2)
        return dec_out * std + mean

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.forecast(x_enc, x_mark_enc)[:, -self.pred_len :, :]


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.backbone = TimeBridgeCore(configs, use_pama=True)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        return self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
