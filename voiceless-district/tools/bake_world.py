"""离线烘焙：
  1) 雨水遮挡高度图（正交俯视深度，判断哪里能淋到雨）
  2) 体素全局光照：把城市体素化，numpy 光线步进 + 多次反弹，得到两套 L1 球谐辐照度体积
     gi  = 仅间接光（直接光由运行时的动态光源计算）；full = 全部光照（供倒影、雨丝、雾使用）
运行: python tools/bake_world.py"""

import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter
from PIL import Image
import moderngl

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "world")
C = json.load(open(W + "/city.json"))
names = C["mats"]["names"]
Z = np.load(W + "/city.npz")
VO = 0.5
LO = np.array([-72.0, -4.0, -116.0])
DIM = np.array([316, 76, 464])  # 体素
GO = 2.0
GD = np.array([79, 15, 116])  # 探针格
HM_LO, HM_SZ, HM_N = np.array([-90.0, -120.0]), np.array([180.0, 240.0]), (720, 960)


def heightmap():
    ctx = moderngl.create_context(standalone=True, backend="egl", require=330)
    m = Z["m"]
    f = Z["f"]
    ch = Z["chunks"]
    keep = np.concatenate([np.arange(int(c[0]), int(c[0] + c[1])) for c in ch if c[2] == 0])
    idx = f.reshape(-1)[keep].reshape(-1, 3)
    thin = np.isin(m[idx[:, 0]], [names.index(k) for k in ("mark", "poster", "glow", "rubber")])
    idx = idx[~thin]
    pr = ctx.program(
        vertex_shader="#version 330\nin vec3 p;uniform vec4 b;out float h;void main(){h=p.y;gl_Position=vec4((p.xz-b.xy)/b.zw*2.-1.,-p.y/400.,1);}",
        fragment_shader="#version 330\nin float h;out vec4 o;void main(){o=vec4(h);}",
    )
    pr["b"].value = (*HM_LO, *HM_SZ)
    fb = ctx.framebuffer([ctx.texture(HM_N, 1, dtype="f4")], ctx.depth_renderbuffer(HM_N))
    fb.use()
    fb.clear(-10)
    ctx.enable(moderngl.DEPTH_TEST)
    va = ctx.vertex_array(pr, [(ctx.buffer(Z["p"].tobytes()), "3f", "p")], ctx.buffer(idx.astype("u4").tobytes()))
    va.render()
    h = np.frombuffer(fb.read(components=1, dtype="f4"), "f4").reshape(HM_N[1], HM_N[0])
    return h.astype("f2")


def lin_c(c):
    return (c[:, :3] / 255.0) ** 2


def voxelize():
    """按面积在三角形上撒点，累积反照率/发光/法线"""
    P, Fc, m, c, t = Z["p"], Z["f"].astype(np.int64), Z["m"], Z["c"], Z["t"]
    rng = np.random.default_rng(1)
    mat = m[Fc[:, 0]]
    cen = P[Fc].mean(1)
    ok = np.all((cen > LO - 30) & (cen < LO + DIM * VO + 30), 1) & (mat != names.index("rubber")) & (mat != names.index("mark"))
    Fc, mat = Fc[ok], mat[ok]
    A = P[Fc]
    e = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    ar = np.linalg.norm(e, axis=1) / 2
    nn = e / np.maximum(ar[:, None] * 2, 1e-9)
    n = np.minimum(np.ceil(ar / (VO * VO) * 5) + 1, 60000).astype(int)
    ti = np.repeat(np.arange(len(Fc)), n)
    u, v = rng.random(len(ti)), rng.random(len(ti))
    s = u + v > 1
    u[s], v[s] = 1 - u[s], 1 - v[s]
    w0 = 1 - u - v
    pt = A[ti, 0] * w0[:, None] + A[ti, 1] * u[:, None] + A[ti, 2] * v[:, None]
    uv = t[Fc[ti, 0]] * w0[:, None] + t[Fc[ti, 1]] * u[:, None] + t[Fc[ti, 2]] * v[:, None]
    wt = ar[ti] / n[ti]
    mt = mat[ti]
    cc = c[Fc[ti, 0]].astype(float)
    i3 = np.floor((pt - nn[ti] * 0.02 - LO) / VO).astype(int)
    ok = np.all((i3 >= 0) & (i3 < DIM), 1)
    pt, uv, wt, mt, cc, i3, nn2 = pt[ok], uv[ok], wt[ok], mt[ok], cc[ok], i3[ok], nn[ti][ok]
    names_ = np.array(names)
    tiles = json.load(open(W + "/tiles.json"))
    TA = Image.open(W + "/tileA.webp").convert("RGB")
    ta = np.asarray(TA.resize((1, len(tiles)), Image.BOX)).reshape(-1, 3) / 255.0
    ta = ta**2.2
    rows = C["mats"]["rows"]
    kind = np.array([r[0] for r in rows])
    base = np.array([ta[r[1]] for r in rows])
    alb = base[mt] * lin_c(cc)
    em = np.zeros_like(alb)
    es = np.zeros_like(alb)
    k = kind[mt]
    q = k == 4
    em[q] = lin_c(cc[q]) * (cc[q, 3:4] / 255) * 14
    q = k == 1
    lit = cc[q, 1] / 255
    pal = np.array([(1.0, 0.62, 0.30), (0.75, 0.85, 1.0), (1.0, 0.45, 0.75), (0.4, 0.9, 1.0)])[
        np.where(cc[q, 0] < 150, 0, np.where(cc[q, 0] < 215, 1, np.where(cc[q, 0] < 235, 2, 3)))
    ]
    shop = names_[mt[q]] == "win_shop"
    em[q] = pal * (lit * np.where(shop, 1.4, 0.42))[:, None]
    alb[q] = 0.03
    SA = [
        np.asarray(Image.open(f"{W}/sign{i}.webp").convert("RGB").resize((512, 512), Image.BOX)) / 255.0
        for i in range(json.load(open(W + "/signs.json"))["n"])
    ]
    q = np.nonzero(k == 2)[0]
    ly = cc[q, 0].astype(int)
    x = np.clip((uv[q, 0] * 512).astype(int), 0, 511)
    y = np.clip(((1 - uv[q, 1]) * 512).astype(int), 0, 511)
    es[q] = np.array(SA)[ly, y, x] ** 2.2 * (cc[q, 3:4] / 255 * 4) * 6
    alb[q] = 0.05
    adc = np.array(
        [
            (1, 0.3, 0.75),
            (0.45, 0.7, 1),
            (0.8, 0.3, 1),
            (1, 0.75, 0.2),
            (1, 0.5, 0.2),
            (0.4, 0.6, 1),
            (0.2, 0.85, 1),
            (0.3, 0.8, 1),
        ]
    )
    q = k == 3
    es[q] = adc[cc[q, 0].astype(int) % 8] * (cc[q, 3:4] / 255) * 4.5
    alb[q] = 0.05
    key = np.ravel_multi_index(i3.T, DIM)
    N = int(np.prod(DIM))
    uq, inv = np.unique(key, return_inverse=True)
    acc = lambda x: np.stack([np.bincount(inv, x[:, j] * wt, len(uq)) for j in range(3)], 1)
    sw = np.bincount(inv, wt, len(uq))
    cov = np.minimum(sw / (VO * VO), 1)
    al, e1, e2, no = acc(alb) / sw[:, None], acc(em) / (VO * VO), acc(es) / (VO * VO), acc(nn2)
    no /= np.maximum(np.linalg.norm(no, axis=1, keepdims=True), 1e-9)
    occ = np.zeros(N, np.int32)
    solid = cov > 0.30
    occ[uq[solid]] = np.nonzero(solid)[0] + 1
    big = (e1.max(1) > 0.02) | (e2.max(1) > 0.02)
    extra = big & ~solid
    occ[uq[extra]] = np.nonzero(extra)[0] + 1
    ctr = LO + (np.stack(np.unravel_index(uq, DIM), 1) + 0.5) * VO
    return occ.reshape(DIM), dict(alb=np.clip(al, 0, 0.8), e=e1, es=e2, n=no, p=ctr)


def dirs(n):
    i = np.arange(n) + 0.5
    ph = np.pi * (1 + 5**0.5) * i
    y = 1 - 2 * i / n
    r = np.sqrt(1 - y * y)
    return np.stack([np.cos(ph) * r, y, np.sin(ph) * r], 1)


def _march(o, d, maxd):
    """返回命中的表面体素编号(0=未命中)"""
    n = len(o)
    hit = np.zeros(n, np.int32)
    act = np.arange(n)
    p = (o - LO) / VO
    st = 0.8
    for s in range(int(maxd / VO / st)):
        q = p[act] + d[act] * (st * (s + 1))
        i = q.astype(np.int32)
        inb = np.all((q >= 0) & (i < DIM), 1)
        act, i = act[inb], i[inb]
        if len(act) == 0:
            break
        h = OCC[i[:, 0], i[:, 1], i[:, 2]]
        g = h > 0
        hit[act[g]] = h[g]
        act = act[~g]
    return hit


def gather(job):
    idx, ND, seed = job
    rng = np.random.default_rng(seed)
    D = dirs(ND)
    out = np.zeros((len(idx), 2, 3, 4), "f4")
    for a in range(0, len(idx), 1500):
        k = idx[a : a + 1500]
        o = PR[k]
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        DD = D @ q
        oo = np.repeat(o + rng.uniform(-0.5, 0.5, o.shape), ND, 0)
        dd = np.tile(DD, (len(k), 1))
        h = _march(oo, dd, 46)
        up = np.clip(dd[:, 1:2], 0, 1)
        sky = np.array([0.012, 0.016, 0.030]) * (0.35 + up) + np.array([0.030, 0.014, 0.030]) * (1 - up) ** 3 * (
            dd[:, 1:2] > -0.05
        )
        facing = (SURF["n"][h - 1] * dd).sum(1) < 0.25  # 只有朝向射线的一面才看得到出射光
        for s, B in enumerate((RAD[0], RAD[1])):
            L = np.where((h > 0)[:, None], B[h - 1] * np.where(facing, 1, 0.35)[:, None], sky).reshape(len(k), ND, 3)
            c0 = L.mean(1)
            c1 = np.einsum("ndc,di->nci", L, DD) / ND * 2.0
            out[a : a + len(k), s, :, 0] = c0
            out[a : a + len(k), s, :, 1:] = c1
    return out


def irr_at(vol, p, n):
    g = np.clip((p + n * 0.9 - GLO) / GO - 0.5, 0, GD - 1.001)
    i = g.astype(int)
    f = g - i
    r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]) * np.abs(1 - dz - f[:, 2])
                r = r + vol[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz] * w[:, None, None]
    return np.maximum(r[..., 0] + np.einsum("nci,ni->nc", r[..., 1:], n), 0)


def direct_lights(surf):
    """非招牌光源对体素表面的直接照明，以及对探针的 SH 投影"""
    E = np.zeros((len(surf["p"]), 3))
    SH = np.zeros((len(PR), 3, 4))
    L = np.array(C["lights"])
    for l in L:
        p, R, col, kind, d, c0, c1, sg = l[:3], l[3], l[4:7], l[7], l[8:11], l[11], l[12], l[14]
        for tgt in (0, 1):
            if sg and tgt == 1:
                continue
            if sg:
                continue
            Q = surf["p"] if tgt == 0 else PR
            k = np.nonzero(np.abs(Q - p).max(1) < R)[0]
            v = Q[k] - p
            r = np.linalg.norm(v, axis=1)
            ok = r < R
            k, v, r = k[ok], v[ok] / np.maximum(r[ok], 0.2)[:, None], r[ok]
            at = np.clip(1 - (r / R) ** 4, 0, 1) ** 2 / (r * r + 0.35)
            if kind > 0.5:
                at = at * np.clip((v @ d - c0) / max(c1 - c0, 1e-3), 0, 1) ** 2
            if tgt == 0:
                at = at * np.clip(-(surf["n"][k] * v).sum(1), 0, 1)
            g = at > 1e-4
            k, v, r, at = k[g], v[g], r[g], at[g]
            if len(k) == 0:
                continue
            sh = np.ones(len(k))
            o = np.repeat(p[None], len(k), 0) + v * 0.45
            n = (r / (VO * 0.8)).astype(int)
            q0 = (o - LO) / VO
            for s in range(1, int(R / VO / 0.8)):
                a = s * 0.8 * VO < r - 1.3
                if not a.any():
                    break
                i = np.clip((q0[a] + v[a] * s * 0.8).astype(int), 0, DIM - 1)
                h = OCC[i[:, 0], i[:, 1], i[:, 2]] > 0
                ii = np.nonzero(a)[0][h]
                sh[ii] = 0
            e = (at * sh)[:, None] * col / np.pi
            if tgt == 0:
                np.add.at(E, k, e)
            else:
                SH[k, :, 0] += e * 0.25
                SH[k, :, 1:] += -(e[:, :, None] * v[:, None, :]) * 0.5
    return E, SH


if __name__ == "__main__":
    t0 = time.time()
    hm = heightmap()
    print(f"高度图 {time.time()-t0:.1f}s", flush=True)
    OCC, SURF = voxelize()
    print("体素表面", len(SURF["p"]), f"{time.time()-t0:.1f}s", flush=True)
    GLO = LO.copy()
    PR = GLO + (np.stack(np.meshgrid(*[np.arange(n) for n in GD], indexing="ij"), -1).reshape(-1, 3) + 0.5) * GO
    # 位于实体内部的探针（周围体素大多被占）标记为无效
    E, SHd = direct_lights(SURF)
    print(f"直接光 {time.time()-t0:.1f}s", flush=True)
    # 有招牌灯的招牌发光：在间接体积中不直接计入，只计其反弹
    volI = volF = None
    bounce = SURF["alb"] * E
    for it in range(3):
        emitF = SURF["e"] + SURF["es"]
        RAD = (SURF["e"] + bounce, emitF + bounce)
        jobs = [(k, 40 if it < 2 else 72, i + 97 * it) for i, k in enumerate(np.array_split(np.arange(len(PR)), 24))]
        with Pool(4) as pool:
            out = np.concatenate(pool.map(gather, jobs))
        out = out.reshape(*GD, 2, 3, 4)
        for s in range(2):  # 轻微降噪
            for ch in range(3):
                for c in range(4):
                    out[..., s, ch, c] = gaussian_filter(out[..., s, ch, c], 0.55)
        volI, volF = out[..., 0, :, :], out[..., 1, :, :]
        bounce = SURF["alb"] * (E + irr_at(volF, SURF["p"], SURF["n"]))
        print(f"反弹 {it+1} {time.time()-t0:.1f}s", flush=True)
    volF = volF + SHd.reshape(*GD, 3, 4)
    # 存为 (z,y,x,4) 三通道
    pk = lambda v: np.transpose(v, (2, 1, 0, 3, 4)).astype("f2")
    np.savez_compressed(W + "/bake.npz", hm=hm, hm_lo=HM_LO, hm_sz=HM_SZ, gi=pk(volI), full=pk(volF), glo=GLO, gsz=GD * GO)
    print(
        "完成",
        f"{time.time()-t0:.1f}s",
        os.path.getsize(W + "/bake.npz") // 1024,
        "KB",
        "平均",
        volI[..., 0].mean(),
        volF[..., 0].mean(),
    )
