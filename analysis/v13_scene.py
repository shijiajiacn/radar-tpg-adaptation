"""Per-scene TC-SHOT - SHOT for v13 parts (secondary): mean over cells and 5 seeds per target scene; and gain without each scene."""
import sys, numpy as np
sys.path.insert(0, ".")
from src import aggregate_v13 as A
C = [(b, r) for b in A.BACKBONES for r in A.REFS]
sets = {"2-s windows": (A.w_path, C), **{f"SNR loss {d} dB": (A.s_path(d), C) for d in A.DROPS},
        **{b: (A.b_path, [(b, r) for r in A.REFS]) for b in A.BASE}}
for name, (pf, cells) in sets.items():
    d = A.unit(pf, "tcshot", cells) - A.unit(pf, "shot", cells)
    sc = d.reshape(4, 5).mean(1) * 100
    wo = [np.delete(d.reshape(4, 5), i, 0).mean() * 100 for i in range(4)]
    print(f"{name}: per scene H1-H4 TC-SHOT - SHOT = " + ", ".join(f"{x:+.2f}" for x in sc) +
          " | without H1..H4: " + ", ".join(f"{x:+.2f}" for x in wo))
    neg = [-x for x in sc if x < 0]
    if neg:
        print(f"  largest per-scene deficit of TC-SHOT (magnitude, pp): {max(neg):.2f}")
