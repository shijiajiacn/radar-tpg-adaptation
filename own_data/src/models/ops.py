"""Pure-PyTorch point cloud operators (no custom CUDA extensions, so everything runs anywhere).
Conventions: points (B, N, 3); features channel-first (B, C, N) unless stated."""
import torch


def square_distance(a, b):
    """a: (B,N,C), b: (B,M,C) -> (B,N,M) squared Euclidean distances, computed in fp32."""
    a = a.float(); b = b.float()
    d = -2.0 * torch.matmul(a, b.transpose(1, 2))
    d += (a ** 2).sum(-1, keepdim=True)
    d += (b ** 2).sum(-1).unsqueeze(1)
    return d.clamp_min_(0.0)


def knn(x, k, include_self=True):
    """x: (B,N,C) -> indices (B,N,k) of nearest neighbours in the same set."""
    d = square_distance(x, x)
    k_eff = min(k + (0 if include_self else 1), x.shape[1])
    idx = d.topk(k_eff, dim=-1, largest=False)[1]
    return idx if include_self else idx[:, :, 1:]


def index_points(x, idx):
    """x: (B,N,C); idx: (B,...) long -> (B,...,C)."""
    B = x.shape[0]
    flat = idx.reshape(B, -1)
    out = torch.gather(x, 1, flat.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    return out.reshape(*idx.shape, x.shape[-1])


def farthest_point_sample(xyz, npoint):
    """xyz: (B,N,3) -> (B,npoint) indices. Deterministic start at point 0."""
    B, N, _ = xyz.shape
    npoint = min(npoint, N)
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((B, N), 1e10, device=xyz.device)
    farthest = torch.zeros(B, dtype=torch.long, device=xyz.device)
    bidx = torch.arange(B, device=xyz.device)
    xyz = xyz.float()
    for i in range(npoint):
        centroids[:, i] = farthest
        c = xyz[bidx, farthest].unsqueeze(1)
        dist = ((xyz - c) ** 2).sum(-1)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(-1)
    return centroids


def ball_query(radius, nsample, xyz, new_xyz):
    """Indices (B,S,nsample) of up to nsample points of xyz within radius of each new_xyz point.
    Missing slots are filled with the nearest in-ball point (the query itself if it belongs to xyz),
    as in the PointNet++ reference implementation. If a ball is empty, the nearest point is used."""
    d = square_distance(new_xyz, xyz)                                  # (B,S,N)
    N = xyz.shape[1]
    ns = min(nsample, N)
    dist, idx = d.topk(ns, dim=-1, largest=False)                     # nearest first
    outside = dist > radius ** 2
    first = idx[:, :, :1].expand_as(idx)
    return torch.where(outside, first, idx)
