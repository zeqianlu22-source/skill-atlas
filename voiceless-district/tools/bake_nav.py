"""导航烘焙：0.25 m 可行走栅格(街面/地下两层) → 稀疏路点图。车道不可走，斑马线边带过街标记。"""

import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.physics.world import World
from engine.game_const import CROSS

W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets/world")
info = json.load(open(W + "/city.json"))
w = World(info)
H = 0.25
X0, Z0, NX, NZ = -72.0, -112.0, 632, 896
gx, gz = X0 + (np.arange(NX) + 0.5) * H, Z0 + (np.arange(NZ) + 0.5) * H
XX, ZZ = np.meshgrid(gx, gz)
R = 0.34


def layer(yref):
    h = np.concatenate([w.ground(np.stack([XX[i], np.full(NX, yref), ZZ[i]], 1), 0.5) for i in range(NZ)]).reshape(NZ, NX)
    ok = h > -50
    road = np.abs(h) < 0.01
    cw = np.zeros_like(ok)
    for ax, c, hw, lo, hi in CROSS:
        cw |= (
            ((np.abs(ZZ - c) < hw - 0.25) & (XX > lo - 0.3) & (XX < hi + 0.3))
            if ax == "x"
            else ((np.abs(XX - c) < hw - 0.25) & (ZZ > lo - 0.3) & (ZZ < hi + 0.3))
        )
    ok &= ~road | cw
    for c in info["colliders"]:
        x, z, hx, hz, yaw, y0, y1 = c
        r = np.hypot(hx, hz) + R + 0.1
        i0, i1 = np.searchsorted(gx, [x - r, x + r])
        j0, j1 = np.searchsorted(gz, [z - r, z + r])
        if i0 >= i1 or j0 >= j1:
            continue
        dx, dz = XX[j0:j1, i0:i1] - x, ZZ[j0:j1, i0:i1] - z
        cs, sn = np.cos(yaw), np.sin(yaw)
        ex, ez = np.maximum(np.abs(dx * cs - dz * sn) - hx, 0), np.maximum(np.abs(dx * sn + dz * cs) - hz, 0)
        hh = h[j0:j1, i0:i1]
        ok[j0:j1, i0:i1] &= ~((np.hypot(ex, ez) < R) & (y0 < hh + 1.6) & (y1 > hh + 0.34))
    return h, ok


h0, o0 = layer(0.4)
h1, o1 = layer(-3.2)
o1 &= h1 < -1.0
hh, ok = np.stack([h0, h1]), np.stack([o0, o1])


def cell(x, z):
    return int((x - X0) / H), int((z - Z0) / H)


def walk(a, b):
    """栅格直线可行走测试；a,b=(层,x,z)。跨层仅允许在高度连续处切换"""
    n = max(int(np.hypot(b[1] - a[1], b[2] - a[2]) / 0.12), 1)
    l = a[0]
    ph = None
    for k in range(n + 1):
        t = k / n
        i, j = cell(a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
        if not (0 <= i < NX and 0 <= j < NZ):
            return False
        c = [q for q in (l, 1 - l) if ok[q, j, i] and (ph is None or abs(hh[q, j, i] - ph) < 0.32)]
        if not c:
            return False
        l = c[0]
        ph = hh[l, j, i]
    return l == b[0] or abs(hh[b[0], j, i] - ph) < 0.3


# 路点：活动点附近 + 泊松圆盘
from scipy.ndimage import distance_transform_edt as edt

D = np.stack([edt(o) * H for o in ok])
rng = np.random.default_rng(4)
P = []


def snap(x, z, l):
    i, j = cell(x, z)
    r = 10
    best = None
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if 0 <= j + dj < NZ and 0 <= i + di < NX and ok[l, j + dj, i + di]:
                d = np.hypot(di, dj) - min(D[l, j + dj, i + di], 0.3) * 1.5
                if best is None or d < best[0]:
                    best = (d, gx[i + di], gz[j + dj])
    return best and (l, best[1], best[2])


ent = []
for s in info["spots"]:
    l = 1 if s["p"][1] < -1 else 0
    f = np.array([np.sin(s["yaw"]), np.cos(s["yaw"])])
    q = np.array([s["p"][0], s["p"][2]])
    c = [snap(*(q + f * k), l) for k in ((0.55, 0.3, 0, -0.5) if s["kind"] in ("sit", "sitfloor") else (0,))]
    c = [x for x in c if x]
    c = min(c, key=lambda x: np.hypot(x[1] - q[0], x[2] - q[1])) if c else None
    if c is None:
        print("孤立活动点", s["name"], s["p"])
        c = (l, *q)
    ent.append(c)
    P.append(c)
for ax, c, hw, lo, hi in CROSS:
    for e in (lo - 0.8, hi + 0.8):
        for o in (-0.8, 0.8):
            p = snap(*((e, c + o) if ax == "x" else (c + o, e)), 0)
            p and P.append(p)
for d in [(-9.4 - 1.3, 28.4), (-10.7, 33), (-10.7, 37.4)]:
    P.append((0, *d))
for d in [(-10.7, 38.8), (-5, 40), (0, 40), (6, 40), (11.6, 40)]:
    P.append((1, *d))
for d in [(13.6, 40), (17, 40), (20.4, 40), (21.8, 40)]:
    P.append((0, *d))
ROOM = [z[1:] for z in info["zones"][:7]]  # 室内加密
for l, gap in ((0, 2.6), (1, 2.6), (0, 1.25)):
    m = ok[l] & (D[l] > (0.15 if gap < 2 else 0.30))
    if gap < 2:
        m &= np.any(
            [
                (XX > min(x0, x1) - 0.5) & (XX < max(x0, x1) + 0.5) & (ZZ > min(z0, z1) - 0.5) & (ZZ < max(z0, z1) + 0.5)
                for x0, z0, x1, z1 in ROOM
            ],
            0,
        )
    js, is_ = np.nonzero(m)
    pr = D[l][js, is_]
    od = np.argsort(-np.minimum(pr, 1.2) + rng.random(len(js)) * 0.5)
    for k in od:
        x, z = gx[is_[k]], gz[js[k]]
        if abs(hh[l, js[k], is_[k]]) < 0.01:
            continue
        if all(q[0] != l or (q[1] - x) ** 2 + (q[2] - z) ** 2 > gap * gap for q in P):
            P.append((l, x, z))
P = [tuple(map(float, p)) for p in P]
A = np.array(P)
E = []


def crossing(a, b):
    m = ((a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
    for k, (ax, c, hw, lo, hi) in enumerate(CROSS):
        u, v = (m[0], m[1]) if ax == "x" else (m[1], m[0])
        if abs(v - c) < hw and lo < u < hi:
            return k
    return -1


for i in range(len(P)):
    d = np.hypot(A[:, 1] - A[i, 1], A[:, 2] - A[i, 2])
    far = 16.5 if abs(A[i, 1]) < 12 or abs(A[i, 2]) < 9 else 6.0
    near = [j for j in np.argsort(d) if j > i and d[j] < far]
    n = 0
    for j in near:
        cr = crossing(P[i], P[j])
        if d[j] > 6.0 and cr < 0:
            continue
        if cr >= 0:  # 过街边必须横贯道路两侧
            ax, c, hw, lo, hi = CROSS[cr]
            u = 1 if ax == "x" else 2
            if not (min(P[i][u], P[j][u]) < lo and max(P[i][u], P[j][u]) > hi and abs(P[i][3 - u] - P[j][3 - u]) < 1.0):
                continue
        if walk((int(P[i][0]), *P[i][1:]), (int(P[j][0]), *P[j][1:])):
            E.append((i, j, cr))
            n += 1
E = np.array(E)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

nc, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(P), len(P))), False)
big = np.bincount(lab).argmax()
print("路点", len(P), "边", len(E), "过街边", (E[:, 2] >= 0).sum(), "连通块", nc, np.sort(np.bincount(lab))[::-1][:6])
for s, i in zip(info["spots"], range(len(ent))):
    if lab[i] != big:
        print("不连通:", s["name"], np.round(s["p"], 1), np.round(P[i], 1))
keep = lab == big
keep[: len(ent)] = True
idx = np.cumsum(keep) - 1
E = E[keep[E[:, 0]] & keep[E[:, 1]]]
np.savez_compressed(
    W + "/nav.npz",
    nodes=A[keep],
    edges=np.stack([idx[E[:, 0]], idx[E[:, 1]], E[:, 2]], 1).astype("i2"),
    spot=np.arange(len(ent)),
    linked=(lab == big)[: len(ent)],
    ok=np.packbits(ok),
    h=(np.maximum(hh, -20) * 100).astype("i2"),
    shape=ok.shape,
    org=[X0, Z0, H],
)
from PIL import Image

im = np.zeros((NZ, NX, 3), "u1")
im[ok[0]] = 90
im[ok[1] & ~ok[0]] = (60, 60, 160)
for i, j, c in np.stack([idx[E[:, 0]], idx[E[:, 1]], E[:, 2]], 1):
    a, b = A[keep][i], A[keep][j]
    for t in np.linspace(0, 1, 40):
        q = cell(a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
        im[q[1], q[0]] = (255, 90, 0) if c >= 0 else (0, 200, 120)
Image.fromarray(im).save(sys.argv[1] if len(sys.argv) > 1 else "/tmp/nav.png")
