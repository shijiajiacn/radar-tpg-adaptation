"""v9b unit check. Run inside ../radar_gesture_pantomime (after the check stage copied src/*v9b*.py there).
1. users per environment and the overlap between environments (only industrial-restaurant may overlap);
2. --disjoint-users 1 for every outer environment and seed: test set unchanged, train/val are subsets of the v9 split,
   no test-environment user left, every class still in train;
3. nested selection splits of the v9 Pantomime study: for outer = industrial / restaurant no inner split has a user on
   both sides (so the v9 selections can be reused); overlaps for outer = office / open are reported (known caveat)."""
import argparse, itertools, sys
import numpy as np

sys.path.insert(0, ".")
from src import v8, v9, v9b  # noqa: F401,E402
from src import data as D  # noqa: E402
from src import train as T  # noqa: E402

DATA = "data/pantomime_v9.npz"
ENVS = ["office", "open", "industrial", "restaurant"]
EXPECT_USERS = [26, 16, 4, 4]


def ns(**kw):
    base = dict(protocol="outer", outer=0, val_group=-1, seed=0, limit=0, train_scene=-1, disjoint_users=0, data=DATA)
    base.update(kw); return argparse.Namespace(**base)


def main():
    rec = D.Recordings(DATA)
    users = v9b.users_of(DATA)
    G = rec.group
    U = [set(users[G == g].tolist()) for g in range(4)]
    print("1. users per environment:", {ENVS[g]: len(U[g]) for g in range(4)})
    assert [len(u) for u in U] == EXPECT_USERS, f"user counts differ from the v9 summary: {[len(u) for u in U]}"
    for g, h in itertools.combinations(range(4), 2):
        sh = sorted(U[g] & U[h])
        print(f"   shared {ENVS[g]}-{ENVS[h]}: {sh}")
        if sh and (g, h) != (2, 3):
            raise SystemExit(f"UNIT CHECK V9B FAILED: unexpected shared users {ENVS[g]}-{ENVS[h]} {sh}")
    removed = {}
    for f, s in itertools.product(range(4), range(5)):
        tr0, va0, te0 = T.splits(rec, ns(outer=f, seed=s))
        tr1, va1, te1 = T.splits(rec, ns(outer=f, seed=s, disjoint_users=1))
        assert np.array_equal(te0, te1), "test set changed"
        assert set(tr1) <= set(tr0) and set(va1) <= set(va0)
        tu = set(users[te1].tolist())
        assert not (set(users[tr1].tolist()) | set(users[va1].tolist())) & tu, "shared user left"
        assert len(set(rec.label[tr1].tolist())) == D.NUM_CLASSES, "a class vanished from training"
        removed[(f, s)] = (len(tr0) - len(tr1), len(va0) - len(va1), len(tr1), len(va1))
    for f in range(4):
        r = [removed[(f, s)] for s in range(5)]
        print(f"2. outer {ENVS[f]}: removed train+val per seed {[a + b for a, b, _, _ in r]}; kept train/val {r[0][2]}/{r[0][3]}")
        if f in (0, 1) and any(a + b for a, b, _, _ in r):
            raise SystemExit("UNIT CHECK V9B FAILED: recordings removed for office/open")
        if f in (2, 3) and any(a + b == 0 for a, b, _, _ in r):
            raise SystemExit("UNIT CHECK V9B FAILED: nothing removed for industrial/restaurant")
    for f in range(4):
        for g in range(4):
            if g == f:
                continue
            tr, va = D.split_inner(rec, f, g)
            sh = sorted(set(users[tr].tolist()) & set(users[va].tolist()))
            if f in (2, 3) and sh:
                raise SystemExit(f"UNIT CHECK V9B FAILED: inner split outer {ENVS[f]} val {ENVS[g]} shares {sh}")
            if sh:
                print(f"3. caveat (selection only): inner split outer {ENVS[f]} / val {ENVS[g]} shares users {sh}")
    print("3. inner splits for outer industrial / restaurant are subject-disjoint -> v9 selections reusable")
    print("UNIT CHECK V9B PASSED")


if __name__ == "__main__":
    main()
