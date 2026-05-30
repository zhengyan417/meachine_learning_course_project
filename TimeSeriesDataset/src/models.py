"""Forecasting models: PatchTST, DLinear, NLinear, iTransformer — all with RevIN."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RevIN — Reversible Instance Normalization
# ---------------------------------------------------------------------------
class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def _get_stats(self, x: torch.Tensor):
        # x: [B, T, C]
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        std = torch.sqrt(var + self.eps)
        return mean, std

    def norm(self, x: torch.Tensor):
        mean, std = self._get_stats(x)
        self._mean = mean.detach()
        self._std = std.detach()
        y = (x - mean) / std
        if self.affine:
            y = y * self.weight + self.bias
        return y

    def denorm(self, y: torch.Tensor):
        if self.affine:
            y = (y - self.bias) / (self.weight + 1e-8)
        y = y * self._std + self._mean
        return y


# ---------------------------------------------------------------------------
# PatchTST: channel-independent Transformer over patches
# ---------------------------------------------------------------------------
class PatchTST(nn.Module):
    def __init__(
        self,
        c_in: int,
        seq_len: int,
        pred_len: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 16,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.2,
        head_dropout: float = 0.0,
    ):
        super().__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        # one extra padding patch at the end (replicate-pad)
        self.num_patches = (seq_len - patch_len) // stride + 1 + 1

        self.revin = RevIN(c_in)

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.flatten = nn.Flatten(start_dim=-2)
        self.head_dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        B, T, C = x.shape
        x = self.revin.norm(x)

        # Channel-independent: [B, T, C] -> [B*C, T]
        x = x.permute(0, 2, 1).reshape(B * C, T)

        # Replicate-pad the last element so we get the extra patch
        x = F.pad(x.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        # Unfold into patches
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # [B*C, num_patches, patch_len]
        if patches.size(1) != self.num_patches:
            # safety net: pad / truncate
            patches = patches[:, : self.num_patches, :]

        z = self.patch_embed(patches) + self.pos_embed
        z = self.drop(z)
        z = self.encoder(z)  # [B*C, num_patches, d_model]

        z = self.flatten(z)
        z = self.head_dropout(z)
        out = self.head(z)  # [B*C, pred_len]

        out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)  # [B, pred_len, C]
        out = self.revin.denorm(out)
        return out


# ---------------------------------------------------------------------------
# DLinear — series decomposition + linear projection per component
# ---------------------------------------------------------------------------
class _MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] - pad both ends to keep length
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, :1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        x_pad = x_pad.permute(0, 2, 1)  # [B, C, T+pad]
        out = self.avg(x_pad).permute(0, 2, 1)  # [B, T, C]
        return out


class _SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.ma = _MovingAvg(kernel_size)

    def forward(self, x: torch.Tensor):
        trend = self.ma(x)
        seasonal = x - trend
        return seasonal, trend


class DLinear(nn.Module):
    def __init__(self, c_in: int, seq_len: int, pred_len: int, kernel_size: int = 25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.decomp = _SeriesDecomp(kernel_size)
        self.revin = RevIN(c_in)
        # shared linear (channel-independent) for both components
        self.lin_seasonal = nn.Linear(seq_len, pred_len)
        self.lin_trend = nn.Linear(seq_len, pred_len)
        # Initialize trend with identity-like (predict mean of input)
        nn.init.constant_(self.lin_trend.weight, 1.0 / seq_len)
        nn.init.zeros_(self.lin_trend.bias)
        nn.init.zeros_(self.lin_seasonal.weight)
        nn.init.zeros_(self.lin_seasonal.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        x = self.revin.norm(x)
        seasonal, trend = self.decomp(x)  # [B, T, C]
        seasonal = seasonal.permute(0, 2, 1)  # [B, C, T]
        trend = trend.permute(0, 2, 1)
        s_out = self.lin_seasonal(seasonal)  # [B, C, pred_len]
        t_out = self.lin_trend(trend)
        out = (s_out + t_out).permute(0, 2, 1)  # [B, pred_len, C]
        out = self.revin.denorm(out)
        return out


# ---------------------------------------------------------------------------
# iTransformer — invert channels and time, treat each channel as a token
# ---------------------------------------------------------------------------
class iTransformer(nn.Module):
    def __init__(
        self,
        c_in: int,
        seq_len: int,
        pred_len: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.c_in = c_in
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.revin = RevIN(c_in)
        self.embed = nn.Linear(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        x = self.revin.norm(x)
        z = x.permute(0, 2, 1)  # [B, C, T]
        z = self.embed(z)  # [B, C, d_model] (each channel is a token)
        z = self.drop(z)
        z = self.encoder(z)  # [B, C, d_model]
        out = self.proj(z)  # [B, C, pred_len]
        out = out.permute(0, 2, 1)  # [B, pred_len, C]
        out = self.revin.denorm(out)
        return out


# ---------------------------------------------------------------------------
# Build helper
# ---------------------------------------------------------------------------
def build_model(name: str, c_in: int, seq_len: int, pred_len: int) -> nn.Module:
    name = name.lower()
    if name == "patchtst":
        # Smaller config to keep training fast (per-channel processing is expensive)
        drop = 0.3 if pred_len >= 720 else 0.2
        return PatchTST(c_in, seq_len, pred_len, patch_len=16, stride=8,
                        d_model=64, n_heads=8, n_layers=3, d_ff=128, dropout=drop)
    if name == "dlinear":
        return DLinear(c_in, seq_len, pred_len, kernel_size=25)
    if name == "itransformer":
        return iTransformer(c_in, seq_len, pred_len, d_model=256, n_heads=8, n_layers=3, d_ff=512, dropout=0.1)
    raise ValueError(f"unknown model: {name}")
