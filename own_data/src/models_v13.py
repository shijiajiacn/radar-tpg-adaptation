"""v13 baseline backbones re-implemented from the published descriptions of two radar point-cloud gesture recognizers.
Neither paper gives a complete specification; every detail marked ASSUMED below is our choice, documented in
00_START_HERE_v13.md and to be stated in the paper. Both models use the same training recipe, inputs (spatial reference,
5 per-point features x, y, z, v, t) and adaptation code as PN-GRU / PCT-4D, so that only the network differs.

mmTPG-R  (after "mm-TPG", Sensors 2023; bibliographic data to be verified via Crossref): per-frame point clouds mapped to 2D images, a ResNet18
         per frame (FC removed, 512-d output), a GRU over frames, dropout 0.5 and one fully connected output layer.
         Published: ResNet18 without its FC layer, GRU, dropout 0.5, FC output. ASSUMED: image = front view (lateral x by
         height z) of each 2-frame step of the 'seq' tensor, 32 x 32 cells over +/-1.5 m around the spatial reference,
         3 channels (log(1 + count), mean radial velocity, mean boresight offset); ResNet18 from torchvision, random
         initialisation (no pretraining is available offline), standard stem; GRU 1 layer, 128 hidden units,
         unidirectional, last valid step.
Tesla-R  (after "Tesla-Rapture", arXiv:2109.06448): point transformer net (3 x 3), temporal k-NN
         graph (k = 32; frame coordinate scaled by alpha = 10; a point connects only to points of its own or earlier
         frames), one TeslaConv layer (message M(h_i, h_j - h_i), 8-head self-attention over the incoming messages,
         max aggregation), a 1024-d point-wise MLP, global max pooling and an MLP head 512-256-c.
         Published: all of the above. ASSUMED: 32 frames per window (frame = floor(32 t)); min-max normalisation of
         x, y, z, v for the graph per WINDOW (the paper normalises per batch, which would make a window's prediction
         depend on the other windows of its batch; not usable for streaming evaluation); node features x, y, z, v; message MLP 8 -> 64 -> 64 (ReLU);
         message width f_o = 64; BatchNorm + ReLU + dropout 0.5 in the head, BatchNorm + ReLU in the 1024 MLP.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .models.baselines import STN


class MMTPGR(nn.Module):
    G, HALF = 32, 0.5                     # 32 x 32 cells over +/-0.5 normalised units (= +/-1.5 m, SCALE = 3 m)

    def __init__(self, num_classes=8, in_dim=5, hidden=128):
        super().__init__()
        assert in_dim == 5
        r = torchvision.models.resnet18(weights=None)
        r.fc = nn.Identity()
        self.cnn = r
        self.gru = nn.GRU(512, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(hidden, num_classes)

    def images(self, x):
        """x: (B, T, K, 6) -> (B*T, 3, G, G)."""
        B, T, K, _ = x.shape
        G = self.G
        p = x.reshape(B * T, K, 6).float()
        valid = p[..., 5] > 0.5
        col = ((p[..., 0] + self.HALF) / (2 * self.HALF) * G).floor().long()
        row = ((self.HALF - p[..., 2]) / (2 * self.HALF) * G).floor().long()
        ok = valid & (col >= 0) & (col < G) & (row >= 0) & (row < G)
        idx = (row.clamp(0, G - 1) * G + col.clamp(0, G - 1))
        w = ok.float()
        img = torch.zeros(B * T, 3, G * G, device=x.device)
        cnt = torch.zeros(B * T, G * G, device=x.device).scatter_add_(1, idx, w)
        sv = torch.zeros(B * T, G * G, device=x.device).scatter_add_(1, idx, w * p[..., 3])
        sy = torch.zeros(B * T, G * G, device=x.device).scatter_add_(1, idx, w * p[..., 1])
        img[:, 0] = torch.log1p(cnt)
        img[:, 1] = sv / cnt.clamp_min(1.0)
        img[:, 2] = sy / cnt.clamp_min(1.0)
        return img.reshape(B * T, 3, G, G)

    def forward(self, x, return_feat=False):
        B, T = x.shape[:2]
        f = self.cnn(self.images(x)).reshape(B, T, -1)
        h, _ = self.gru(f)
        steps = (x[..., 5] > 0.5).any(-1)                                    # (B, T) steps with points
        last = torch.where(steps.any(1), T - 1 - steps.flip(1).float().argmax(1), torch.full_like(steps[:, 0], T - 1, dtype=torch.long))
        feat = h[torch.arange(B, device=x.device), last]
        logits = self.out(self.drop(feat))
        return (logits, feat) if return_feat else logits


class TeslaConv(nn.Module):
    def __init__(self, cin, fo=64, heads=8):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * cin, fo), nn.ReLU(True), nn.Linear(fo, fo))
        self.q, self.k, self.v = nn.Linear(fo, fo), nn.Linear(fo, fo), nn.Linear(fo, fo)
        self.o = nn.Linear(fo, fo)
        self.heads, self.fo = heads, fo

    def forward(self, h, nbr, nmask):
        """h: (B, N, C); nbr: (B, N, k) neighbour indices; nmask: (B, N, k) valid neighbours."""
        B, N, k = nbr.shape
        hj = torch.gather(h.unsqueeze(1).expand(B, N, N, h.shape[-1]), 2, nbr.unsqueeze(-1).expand(B, N, k, h.shape[-1]))
        hi = h.unsqueeze(2).expand_as(hj)
        m = self.msg(torch.cat([hi, hj - hi], -1))                        # (B, N, k, fo)
        H, d = self.heads, self.fo // self.heads
        q, kk, v = (t(m).reshape(B, N, k, H, d).transpose(2, 3) for t in (self.q, self.k, self.v))   # (B, N, H, k, d)
        att = (q @ kk.transpose(-1, -2)) / d ** 0.5                       # (B, N, H, k, k)
        att = att.masked_fill(~nmask[:, :, None, None, :], -1e4).softmax(-1)
        a = (att @ v).transpose(2, 3).reshape(B, N, k, self.fo)
        a = self.o(a).masked_fill(~nmask.unsqueeze(-1), -1e4)
        return a.max(2)[0]                                                # max aggregation over incoming messages


class TeslaR(nn.Module):
    FRAMES, K, ALPHA = 32, 32, 10.0

    def __init__(self, num_classes=8, in_dim=5):
        super().__init__()
        assert in_dim == 5
        self.stn = STN(3)
        self.conv = TeslaConv(4)
        self.mlp = nn.Sequential(nn.Conv1d(64, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(True))
        self.head = nn.Sequential(nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.5),
                                  nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.5))
        self.out = nn.Linear(256, num_classes)

    def graph(self, feat, fr):
        """Temporal k-NN: distances over per-window min-max normalised features + alpha * normalised frame; only same/earlier frames."""
        B, N, _ = feat.shape
        lo = feat.amin(1, keepdim=True); hi = feat.amax(1, keepdim=True)          # per window (see module docstring)
        z = (feat - lo) / (hi - lo).clamp_min(1e-6)
        z = torch.cat([z, self.ALPHA * fr.unsqueeze(-1) / (self.FRAMES - 1)], -1)
        d = torch.cdist(z, z)                                             # (B, N, N)
        allowed = fr.unsqueeze(1) <= fr.unsqueeze(2)                      # [b, i, j]: frame_j <= frame_i
        d = d.masked_fill(~allowed, float("inf"))
        k = min(self.K, N)
        dist, nbr = d.topk(k, dim=-1, largest=False)
        return nbr, torch.isfinite(dist)

    def forward(self, x, return_feat=False):
        x = x.float()
        xyz, v, t = x[..., :3], x[..., 3:4], x[..., 4]
        xyz = torch.bmm(xyz, self.stn(xyz.transpose(1, 2)))
        fr = (t * self.FRAMES).floor().clamp(0, self.FRAMES - 1)
        h0 = torch.cat([xyz, v], -1)
        with torch.no_grad():
            nbr, nmask = self.graph(h0.detach(), fr)
        h = self.conv(h0, nbr, nmask)                                     # (B, N, 64)
        g = self.mlp(h.transpose(1, 2)).max(-1)[0]
        feat = self.head(g)
        logits = self.out(feat)
        return (logits, feat) if return_feat else logits
