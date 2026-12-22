"""Backbones with configurable per-point input dimension.
Sequence input x: (B, T, K, F+1), last channel = validity flag.  Set input x: (B, N, F)."""
import math
import torch
import torch.nn as nn
from .baselines import PCT


def masked_max(h, m, dim):
    return h.masked_fill(~m.unsqueeze(-1), -1e4).max(dim)[0]


def masked_mean(h, m, dim):
    w = m.float().unsqueeze(-1)
    return (h * w).sum(dim) / w.sum(dim).clamp_min(1.0)


def ensure_step(st):
    empty = ~st.any(1, keepdim=True)
    first = torch.zeros_like(st); first[:, 0] = True
    return st | (empty & first)


class SetEncoder(nn.Module):
    def __init__(self, cin, d):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cin, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, d), nn.LayerNorm(d), nn.GELU())
        self.out = nn.Linear(2 * d, d)

    def forward(self, x, m):
        h = self.mlp(x)
        return self.out(torch.cat([masked_max(h, m, 2), masked_mean(h, m, 2)], -1)) * m.any(-1, keepdim=True).float()


class PNGRU(nn.Module):
    """Per-step PointNet set encoder + 2-layer bidirectional GRU (best simple model in v2)."""

    def __init__(self, num_classes=8, in_dim=5, d=128):
        super().__init__()
        self.enc = SetEncoder(in_dim, d)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.3), nn.Linear(2 * d, num_classes))

    def forward(self, x, return_feat=False):
        m = x[..., -1] > 0.5
        h, _ = self.gru(self.enc(x[..., :-1], m))
        f = masked_mean(h, ensure_step(m.any(-1)), 1)
        out = self.head(f)
        return (out, f) if return_feat else out


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=256):
        super().__init__()
        pe = torch.zeros(max_len, d); pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, h):
        return h + self.pe[: h.shape[1]].unsqueeze(0).to(h.dtype)


class TempTrans(nn.Module):
    """Per-step set encoder + Transformer encoder."""

    def __init__(self, num_classes=8, in_dim=5, d=128, layers=2, heads=4):
        super().__init__()
        self.enc = SetEncoder(in_dim, d); self.pos = PositionalEncoding(d)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True), layers,
                                        enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, num_classes))

    def forward(self, x, return_feat=False):
        m = x[..., -1] > 0.5; st = ensure_step(m.any(-1))
        h = self.tf(self.pos(self.enc(x[..., :-1], m)), src_key_padding_mask=~st)
        f = masked_mean(h, st, 1)
        out = self.head(f)
        return (out, f) if return_feat else out


def PCT4D(num_classes=8, in_dim=5):
    """PCT (offset attention) on all points of the window with extra per-point channels."""
    return PCT(num_classes, in_dim=in_dim)
