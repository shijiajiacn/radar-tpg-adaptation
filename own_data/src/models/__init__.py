"""Backbone registry (v4). Every backbone takes per-point features [x, y, z, v, t] (+ validity flag for sequences)."""
from .backbones import PNGRU, TempTrans, PCT4D
from ..data import FEAT_DIM

BACKBONES = {"PN-GRU": (PNGRU, "seq"), "PCT-4D": (PCT4D, "pts"), "TempTrans": (TempTrans, "seq")}


def build_model(backbone, num_classes=8):
    ctor, mode = BACKBONES[backbone]
    return ctor(num_classes, in_dim=FEAT_DIM), mode
