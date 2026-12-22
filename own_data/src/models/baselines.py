"""Baselines, re-implemented in pure PyTorch following the original papers' classification networks.
Sizes of sampling layers are adapted to N = 200 input points (documented in IMPLEMENTATION_NOTES.md).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from .ops import knn, index_points, farthest_point_sample, ball_query


# ----------------------------------------------------------------------------- PointNet
class STN(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(nn.Conv1d(k, 64, 1), nn.BatchNorm1d(64), nn.ReLU(True),
                                  nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(True),
                                  nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(True))
        self.fc = nn.Sequential(nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(True),
                                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Linear(256, k * k))
        nn.init.zeros_(self.fc[-1].weight); nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x):
        t = self.fc(self.conv(x).max(-1)[0]).view(-1, self.k, self.k)
        return t + torch.eye(self.k, device=x.device, dtype=t.dtype)


class PointNet(nn.Module):
    """Qi et al., CVPR 2017 (classification network with input and feature transforms)."""

    def __init__(self, num_classes=8):
        super().__init__()
        self.stn3, self.stn64 = STN(3), STN(64)
        self.conv1 = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(True),
                                   nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(True))
        self.conv2 = nn.Sequential(nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(True),
                                   nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(True),
                                   nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(True))
        self.fc = nn.Sequential(nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(True),
                                nn.Linear(512, 256), nn.Dropout(0.3), nn.BatchNorm1d(256), nn.ReLU(True))
        self.out = nn.Linear(256, num_classes)
        self.reg = None  # feature-transform regularizer, read by the trainer

    def forward(self, xyz, return_feat=False):
        x = xyz.transpose(1, 2)
        x = torch.bmm(self.stn3(x).transpose(1, 2), x)
        x = self.conv1(x)
        t = self.stn64(x)
        x = torch.bmm(t.transpose(1, 2), x)
        I = torch.eye(64, device=x.device, dtype=t.dtype)
        self.reg = ((torch.bmm(t, t.transpose(1, 2)) - I) ** 2).sum((1, 2)).mean()
        h = self.fc(self.conv2(x).max(-1)[0])
        logits = self.out(h)
        return (logits, h) if return_feat else logits


# ----------------------------------------------------------------------------- PointNet++ (SSG)
class SetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, cin, mlp, group_all=False):
        super().__init__()
        self.npoint, self.radius, self.nsample, self.group_all = npoint, radius, nsample, group_all
        layers, c = [], cin + 3
        for co in mlp:
            layers += [nn.Conv2d(c, co, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(True)]
            c = co
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, feat):
        # xyz (B,N,3), feat (B,N,C) or None
        if self.group_all:
            new_xyz = xyz.new_zeros(xyz.shape[0], 1, 3)
            g_xyz = xyz.unsqueeze(1)
            g = g_xyz if feat is None else torch.cat([g_xyz, feat.unsqueeze(1)], -1)
        else:
            fps = farthest_point_sample(xyz, self.npoint)
            new_xyz = index_points(xyz, fps)
            idx = ball_query(self.radius, self.nsample, xyz, new_xyz)
            g_xyz = index_points(xyz, idx) - new_xyz.unsqueeze(2)
            g = g_xyz if feat is None else torch.cat([g_xyz, index_points(feat, idx)], -1)
        out = self.mlp(g.permute(0, 3, 1, 2)).max(-1)[0]          # (B,C',S)
        return new_xyz, out.transpose(1, 2)


class PointNet2(nn.Module):
    """Qi et al., NeurIPS 2017, single-scale grouping classification network."""

    def __init__(self, num_classes=8):
        super().__init__()
        self.sa1 = SetAbstraction(128, 0.2, 32, 0, [64, 64, 128])
        self.sa2 = SetAbstraction(32, 0.4, 64, 128, [128, 128, 256])
        self.sa3 = SetAbstraction(None, None, None, 256, [256, 512, 1024], group_all=True)
        self.fc = nn.Sequential(nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.4),
                                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.4))
        self.out = nn.Linear(256, num_classes)

    def forward(self, xyz, return_feat=False):
        l1x, l1f = self.sa1(xyz, None)
        l2x, l2f = self.sa2(l1x, l1f)
        _, l3f = self.sa3(l2x, l2f)
        h = self.fc(l3f.squeeze(1))
        logits = self.out(h)
        return (logits, h) if return_feat else logits


# ----------------------------------------------------------------------------- DGCNN
def edge_feature(x, k):
    xt = x.transpose(1, 2).contiguous()
    idx = knn(xt, k, include_self=True)
    nb = index_points(xt, idx)
    c = xt.unsqueeze(2).expand_as(nb)
    return torch.cat([nb - c, c], -1).permute(0, 3, 1, 2)


class DGCNN(nn.Module):
    """Wang et al., ACM TOG 2019 (classification network, k = 20)."""

    def __init__(self, num_classes=8, k=20, emb=1024):
        super().__init__()
        self.k = k
        def ec(ci, co):
            return nn.Sequential(nn.Conv2d(2 * ci, co, 1, bias=False), nn.BatchNorm2d(co), nn.LeakyReLU(0.2))
        self.e1, self.e2, self.e3, self.e4 = ec(3, 64), ec(64, 64), ec(64, 128), ec(128, 256)
        self.conv5 = nn.Sequential(nn.Conv1d(512, emb, 1, bias=False), nn.BatchNorm1d(emb), nn.LeakyReLU(0.2))
        self.fc = nn.Sequential(nn.Linear(2 * emb, 512, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(0.5),
                                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2), nn.Dropout(0.5))
        self.out = nn.Linear(256, num_classes)

    def forward(self, xyz, return_feat=False):
        x = xyz.transpose(1, 2)
        x1 = self.e1(edge_feature(x, self.k)).max(-1)[0]
        x2 = self.e2(edge_feature(x1, self.k)).max(-1)[0]
        x3 = self.e3(edge_feature(x2, self.k)).max(-1)[0]
        x4 = self.e4(edge_feature(x3, self.k)).max(-1)[0]
        x = self.conv5(torch.cat([x1, x2, x3, x4], 1))
        h = self.fc(torch.cat([x.max(-1)[0], x.mean(-1)], 1))
        logits = self.out(h)
        return (logits, h) if return_feat else logits


# ----------------------------------------------------------------------------- PCT (naive/simple PCT)
class OffsetAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.q = nn.Conv1d(c, c // 4, 1, bias=False)
        self.k = nn.Conv1d(c, c // 4, 1, bias=False)
        self.q.weight = self.k.weight  # shared, as in PCT
        self.v = nn.Conv1d(c, c, 1)
        self.trans = nn.Conv1d(c, c, 1)
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x):
        q = self.q(x).transpose(1, 2)
        e = torch.bmm(q, self.k(x))
        a = torch.softmax(e, dim=-1)
        a = a / (1e-9 + a.sum(dim=1, keepdim=True))
        r = torch.bmm(self.v(x), a)
        return x + F.relu(self.bn(self.trans(x - r)))


class PCT(nn.Module):
    """Guo et al., Computational Visual Media 2021 ('SPCT' variant: point embedding + 4 offset-attention layers)."""

    def __init__(self, num_classes=8, c=128, in_dim=3):
        super().__init__()
        self.emb = nn.Sequential(nn.Conv1d(in_dim, c, 1, bias=False), nn.BatchNorm1d(c), nn.ReLU(True),
                                 nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c), nn.ReLU(True))
        self.sa = nn.ModuleList([OffsetAttention(c) for _ in range(4)])
        self.fuse = nn.Sequential(nn.Conv1d(4 * c, 1024, 1, bias=False), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2))
        self.fc = nn.Sequential(nn.Linear(2048, 512, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(0.5),
                                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2), nn.Dropout(0.5))
        self.out = nn.Linear(256, num_classes)

    def forward(self, xyz, return_feat=False):
        x = self.emb(xyz.transpose(1, 2))
        feats = []
        for layer in self.sa:
            x = layer(x); feats.append(x)
        x = self.fuse(torch.cat(feats, 1))
        h = self.fc(torch.cat([x.max(-1)[0], x.mean(-1)], 1))
        logits = self.out(h)
        return (logits, h) if return_feat else logits


# ----------------------------------------------------------------------------- 2D CNNs on projections
class CNN2D(nn.Module):
    """ResNet18 / VGG16-BN (torchvision, trained from scratch) on 3-view 64x64 occupancy projections."""

    def __init__(self, arch="resnet18", num_classes=8):
        super().__init__()
        if arch == "resnet18":
            net = torchvision.models.resnet18(weights=None, num_classes=num_classes)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
        elif arch == "vgg16":
            net = torchvision.models.vgg16_bn(weights=None, num_classes=num_classes)
            feat_dim = net.classifier[-1].in_features
            net.classifier[-1] = nn.Identity()
        else:
            raise ValueError(arch)
        self.net, self.out = net, nn.Linear(feat_dim, num_classes)

    def forward(self, img, return_feat=False):
        h = self.net(img)
        logits = self.out(h)
        return (logits, h) if return_feat else logits
