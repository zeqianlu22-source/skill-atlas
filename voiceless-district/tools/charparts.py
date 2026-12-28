"""赛博朋克人物零件的程序化建模：贴合身体表面的外壳(wrap)、管线、硬表面件、机械义肢、衣摆、发型。

所有零件都返回统一的 Part 字典：v(顶点,米) f(三角) uv(每顶点) W(骨骼权重) mat(材质名)。
"""
import numpy as np
from human import BI, BONES, quads_to_tris, vnormals

TAU = np.pi * 2


T_, H_, AL, AR, LL, LR = range(6)                                  # 躯干 头 左臂 右臂 左腿 右腿


def bone_group(n):
    if n in ("neck", "head", "jaw", "eyeL", "eyeR"): return H_
    if n[:-1] in ("uarm", "larm", "ftwist", "hand") or n[:-2] in ("thumb", "index", "middle", "ring", "pinky"): return AL if n[-1] == "L" else AR
    if n[:-1] in ("thigh", "calf", "foot", "toe"): return LL if n[-1] == "L" else LR
    return T_


def norm(a):
    a = np.asarray(a, float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class Surface:
    """可做射线查询的参考表面（身体 + 已穿衣物）。"""

    def __init__(self, parts):
        vs, fs, ws, o = [], [], [], 0
        for p in parts:
            vs.append(p["v"]); fs.append(p["f"] + o); ws.append(p["W"]); o += len(p["v"])
        self.v = np.concatenate(vs); self.f = np.concatenate(fs); self.W = np.concatenate(ws)
        dom = self.W.argmax(1)[self.f]
        g = np.array([bone_group(n) for n in BONES])[dom]           # 每个面所属的身体分区
        self.grp = np.where((g[:, 1] == g[:, 2]), g[:, 1], g[:, 0]); self.cen = self.v[self.f].mean(1)

    allow = None                                                     # 当前允许命中的分区集合

    def region(self, lo, hi):
        m = ((self.cen > lo) & (self.cen < hi)).all(1)
        if self.allow is not None:
            m &= np.isin(self.grp, list(self.allow))
        return self.f[m]

    def cast(self, O, D, faces, far=1.0):
        """从 O 沿 D 求最近交点；返回 t, 命中三角形索引, 重心坐标"""
        a = self.v[faces[:, 0]]; e1 = self.v[faces[:, 1]] - a; e2 = self.v[faces[:, 2]] - a
        T = np.full(len(O), np.inf); H = np.full(len(O), -1); B = np.zeros((len(O), 3))
        for s in range(0, len(O), 256):
            o, d = O[s:s + 256, None], D[s:s + 256, None]
            p = np.cross(d, e2[None]); det = (p * e1[None]).sum(-1)
            inv = 1 / np.where(np.abs(det) < 1e-12, 1e-12, det)
            q = o - a[None]; u = (q * p).sum(-1) * inv
            r = np.cross(q, e1[None]); w = (d * r).sum(-1) * inv
            t = (e2[None] * r).sum(-1) * inv
            ok = (u >= -1e-4) & (w >= -1e-4) & (u + w <= 1 + 1e-4) & (t > 0) & (t < far)
            t = np.where(ok, t, np.inf); k = t.argmin(1); i = np.arange(len(k))
            hit = np.isfinite(t[i, k]); j = np.nonzero(hit)[0] + s
            T[j] = t[i, k][hit]; H[j] = k[hit]
            uu, ww = u[i, k][hit], w[i, k][hit]
            B[j] = np.stack([1 - uu - ww, uu, ww], 1)
        return T, H, B

    def nearest_W(self, pts, k=3):
        from scipy.spatial import cKDTree
        if not hasattr(self, "_kd"):
            self._kd = cKDTree(self.v)
        d, i = self._kd.query(pts, k=k)
        w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True)
        return (self.W[i] * w[..., None]).sum(1)


def grid_faces(nu, nv, closed=False):
    i, j = np.meshgrid(np.arange(nu if closed else nu - 1), np.arange(nv - 1), indexing="ij")
    a = i * nv + j; b = ((i + 1) % nu) * nv + j
    return quads_to_tris(np.stack([a, b, b + 1, a + 1], -1).reshape(-1, 4))


def bone_W(n, bone):
    W = np.zeros((n, len(BONES)))
    if isinstance(bone, dict):
        for b, w in bone.items():
            W[:, BI[b]] = w
    else:
        W[:, BI[bone]] = 1
    return W


def frame(axis, ref):
    a = norm(axis); r = norm(ref - a * np.dot(ref, a)); s = np.cross(a, r)
    return a, r, s


def wrap(S, p0, axis, ref, th, t, off, thick, mat, R=0.45, box=0.6, uvs=8.0, bevel=0.35, smooth=2, shape=None,
         W=None, push=0.0, close=False, minr=0.0, flat=0.0, allow=(T_, H_)):
    """在轴线周围按 (θ,t) 网格投射到表面，挤出一层带倒角的壳。
    th, t：角度/高度采样；shape(θn,tn)→(θ,t) 可变形轮廓；flat：半径向均值靠拢的比例（更硬朗）。"""
    a, r, s = frame(axis, np.asarray(ref, float))
    p0 = np.asarray(p0, float)
    nth, nt = len(th), len(t)
    TH, T = np.meshgrid(th, t, indexing="ij")
    if shape is not None:
        TH, T = shape(TH, T)
    d = np.cos(TH)[..., None] * r + np.sin(TH)[..., None] * s
    c = p0 + T[..., None] * a
    O = (c + d * R).reshape(-1, 3); D = -d.reshape(-1, 3)
    lo = O.min(0) - 0.05; hi = O.max(0) + 0.05
    old, S.allow = S.allow, allow
    F = S.region(np.minimum(lo, c.reshape(-1, 3).min(0) - box * .2), np.maximum(hi, c.reshape(-1, 3).max(0) + box * .2)); S.allow = old
    tt, H, B = S.cast(O, D, F, R)
    rho = np.where(np.isfinite(tt), R - tt, np.nan).reshape(nth, nt)
    if np.isnan(rho).any():                                   # 未命中处用邻域填补
        m = np.nanmean(rho) if np.isfinite(rho).any() else 0.1
        for _ in range(40):
            nan = np.isnan(rho)
            if not nan.any():
                break
            pad = np.pad(rho, 1, constant_values=np.nan)
            st = np.stack([pad[2:, 1:-1], pad[:-2, 1:-1], pad[1:-1, 2:], pad[1:-1, :-2]])
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    f = np.nanmean(st, 0)
            rho = np.where(nan, f, rho)
        rho = np.where(np.isnan(rho), m, rho)
    base = rho.copy()
    for _ in range(smooth):                                   # 取"平滑后与原值的最大值"，保证不会陷进身体
        p = np.pad(rho, 1, mode="wrap" if close else "edge")
        if close:
            p[:, 0] = p[:, 1]; p[:, -1] = p[:, -2]
        rho = np.maximum(base, (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] + 2 * p[1:-1, 1:-1]) / 6)
    if flat:
        rho = np.maximum(base, rho * (1 - flat) + rho.max() * flat)
    rho = np.maximum(rho, minr) + off + push
    out = c + d * (rho + thick)[..., None]
    inn = c + d * (rho)[..., None]
    if W is None:
        Wg = np.zeros((nth * nt, len(BONES))); ok = H >= 0
        Wg[ok] = (S.W[F[H[ok]]] * B[ok][..., None]).sum(1)
        if (~ok).any():
            Wg[~ok] = S.nearest_W(inn.reshape(-1, 3)[~ok])
    else:
        Wg = bone_W(nth * nt, W)
    arc = TH * rho.mean()
    uvg = np.stack([arc, T], -1) * uvs
    # 外表面 + 倒角边 + 侧壁
    ring_u = [] if close else [0, nth - 1]
    v = [out.reshape(-1, 3)]; f = [grid_faces(nth, nt, close)]; uv = [uvg.reshape(-1, 2)]; ww = [Wg]
    o = nth * nt
    idx = np.arange(nth * nt).reshape(nth, nt)
    if close:
        loops = [np.r_[idx[:, 0], idx[0, 0]][::-1], np.r_[idx[:, -1], idx[0, -1]]]
    else:
        loops = [np.concatenate([idx[:, 0][::-1], idx[0, 1:], idx[1:, -1], idx[-1, :-1][::-1]])]
        loops[0] = np.r_[loops[0], loops[0][0]]
    P, I, C = out.reshape(-1, 3), inn.reshape(-1, 3), c.reshape(-1, 3)
    for L in loops:
        L = np.asarray(L)
        cen = P[L].mean(0)
        up = norm(P[L] - I[L]) if thick > 1e-6 else norm(P[L] - C[L])
        mid = P[L] + norm(P[L] - cen - up * ((P[L] - cen) * up).sum(1, keepdims=True)) * thick * bevel - up * thick * bevel
        low = I[L] + (mid - P[L]) + up * thick * bevel - up * 0.004
        for A0, A1 in ((P[L], mid), (mid, low)):
            n = len(L); vv = np.concatenate([A0, A1]); q = np.arange(n - 1)
            ff = quads_to_tris(np.stack([q, q + n, q + n + 1, q + 1], -1))
            v.append(vv); f.append(ff + o); uv.append(np.r_[uvg.reshape(-1, 2)[L], uvg.reshape(-1, 2)[L] + .03]); ww.append(np.r_[Wg[L], Wg[L]]); o += 2 * n
    f = np.concatenate(f)
    v = np.concatenate(v)
    # 统一朝外
    m = len(grid_faces(nth, nt, close))
    fn = np.cross(v[f[:m, 1]] - v[f[:m, 0]], v[f[:m, 2]] - v[f[:m, 0]])
    if (fn * d.reshape(-1, 3)[f[:m, 0]]).sum() < 0:
        f = f[:, [0, 2, 1]]
    return dict(v=v, f=f, uv=np.concatenate(uv), W=np.concatenate(ww), mat=mat)


def tube(path, rad, mat, S=None, W=None, n=8, uvs=8.0, cap=True):
    """沿折线扫出圆管；rad 可为标量或逐点数组"""
    P = np.asarray(path, float); m = len(P)
    rad = np.broadcast_to(np.asarray(rad, float), (m,))
    T = norm(np.gradient(P, axis=0))
    u = np.cross(T[0], [0, 1, 0.13]); u = norm(u)
    U = []
    for i in range(m):
        u = norm(u - T[i] * np.dot(u, T[i])); U.append(u)
    U = np.array(U); V = np.cross(T, U)
    an = np.linspace(0, TAU, n + 1)
    v = P[:, None] + rad[:, None, None] * (np.cos(an)[None, :, None] * U[:, None] + np.sin(an)[None, :, None] * V[:, None])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(an[None] * rad.mean(), L[:, None]), -1) * uvs
    f = grid_faces(m, n + 1)[:, [0, 2, 1]]
    v = v.reshape(-1, 3); uv = uv.reshape(-1, 2)
    if cap:
        o = len(v); v = np.r_[v, P[[0, -1]]]; uv = np.r_[uv, [[0, 0], [0, 0]]]
        k = np.arange(n); e = (m - 1) * (n + 1)
        f = np.r_[f, np.stack([np.full(n, o), k, k + 1], 1), np.stack([np.full(n, o + 1), e + k + 1, e + k], 1)]
    f = orient(v, f, P, L)
    if W is None:
        WW = S.nearest_W(P, 1); ww = np.repeat(WW, n + 1, 0)
        if cap:
            ww = np.r_[ww, WW[[0, -1]]]
    else:
        ww = bone_W(len(v), W)
    return dict(v=v, f=f, uv=uv, W=ww, mat=mat)


def orient(v, f, P, L=None):
    c = v[f].mean(1); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    d = c - P[np.linalg.norm(c[:, None] - P[None], axis=-1).argmin(1)]
    if (n * d).sum() < 0:
        return f[:, [0, 2, 1]]
    return f


def lathe(profile, center, axis, mat, W, n=20, ref=(0.31, 0.2, 0.93), uvs=8.0):
    """旋转体：profile [(半径, 沿轴偏移)...]"""
    a, r, s = frame(np.asarray(axis, float), np.asarray(ref, float))
    pr = np.asarray(profile, float); an = np.linspace(0, TAU, n + 1)
    # 为硬边复制轮廓点
    q = np.repeat(pr, 2, 0)[1:-1]
    v = np.asarray(center)[None, None] + q[:, None, 1:2] * a + q[:, None, 0:1] * (np.cos(an)[None, :, None] * r + np.sin(an)[None, :, None] * s)
    f = []
    for k in range(0, len(q) - 1, 2):
        i = np.arange(n); b = k * (n + 1)
        f.append(quads_to_tris(np.stack([b + i, b + n + 1 + i, b + n + 2 + i, b + i + 1], 1)))
    uv = np.stack(np.broadcast_arrays(an[None] * pr[:, 0].max(), (q[:, 1] + q[:, 0])[:, None]), -1) * uvs
    v = v.reshape(-1, 3); f = np.concatenate(f)
    vol = np.einsum("ij,ij->", v[f[:, 0]] - np.asarray(center), np.cross(v[f[:, 1]] - np.asarray(center), v[f[:, 2]] - np.asarray(center)))
    if vol < 0:
        f = f[:, [0, 2, 1]]
    return dict(v=v, f=f, uv=uv.reshape(-1, 2), W=bone_W(len(v), W), mat=mat)


def rbox(center, size, mat, W, R=None, bevel=0.15, uvs=8.0, S=None):
    """倒角盒：每个面内缩，棱边与角用斜面连接"""
    h = np.asarray(size, float) / 2; b = min(h) * 2 * bevel
    vs, fs, uvv = [], [], []
    def quad(p):
        o = len(vs); vs.extend(p); fs.extend([[o, o + 1, o + 2], [o, o + 2, o + 3]])
        p = np.array(p); e = norm(p[1] - p[0]); g = norm(np.cross(np.cross(p[1] - p[0], p[2] - p[0]), e))
        uvv.extend([[np.dot(x, e), np.dot(x, g)] for x in p])
    def tri(p):
        o = len(vs); vs.extend(p); fs.append([o, o + 1, o + 2]); uvv.extend([[0, 0], [.01, 0], [0, .01]])
    def P(sx, sy, sz, ax):
        q = np.array([sx * (h[0] - b), sy * (h[1] - b), sz * (h[2] - b)]); q[ax] = (sx, sy, sz)[ax] * h[ax]; return q
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for sg in (-1, 1):
            c = []
            for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                s = [0, 0, 0]; s[ax] = sg; s[u] = su; s[w] = sw; c.append(P(*s, ax))
            quad(c if sg > 0 else c[::-1])
        for su in (-1, 1):
            for sw in (-1, 1):
                pts = []
                for sa, k in ((-1, u), (1, u), (1, w), (-1, w)):
                    s = [0, 0, 0]; s[ax] = sa; s[u] = su; s[w] = sw; pts.append(P(*s, k))
                n = np.cross(pts[1] - pts[0], pts[2] - pts[0]); out = np.zeros(3); out[u] = su; out[w] = sw
                quad(pts if np.dot(n, out) > 0 else pts[::-1])
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                t = [P(sx, sy, sz, k) for k in range(3)]
                n = np.cross(t[1] - t[0], t[2] - t[0])
                tri(t if np.dot(n, [sx, sy, sz]) > 0 else t[::-1])
    v = np.array(vs)
    if R is not None:
        v = v @ np.asarray(R, float)                          # R 的行向量为局部 x,y,z 轴
    v = v + np.asarray(center)
    ww = bone_W(len(v), W) if W is not None else np.repeat(S.nearest_W(np.asarray(center)[None]), len(v), 0)
    return dict(v=v, f=np.array(fs), uv=np.array(uvv) * uvs, W=ww, mat=mat)


def merge(parts, mat=None):
    v, f, uv, W, o = [], [], [], [], 0
    for p in parts:
        v.append(p["v"]); f.append(p["f"] + o); uv.append(p["uv"]); W.append(p["W"]); o += len(p["v"])
    return dict(v=np.concatenate(v), f=np.concatenate(f), uv=np.concatenate(uv), W=np.concatenate(W), mat=mat or parts[0]["mat"])


def mirror(p):
    """左右镜像（含骨骼左右对调）"""
    q = dict(p); v = p["v"].copy(); v[:, 0] *= -1
    perm = [BI[n[:-1] + {"L": "R", "R": "L"}[n[-1]]] if (n[-1] in "LR" and n[:-1] + {"L": "R", "R": "L"}[n[-1]] in BI) else i for i, n in enumerate(BONES)]
    q["v"] = v; q["f"] = p["f"][:, [0, 2, 1]]; q["W"] = p["W"][:, perm]
    return q


# ------------------------------------------------------------------ 具体零件
class Kit:
    """针对一名具体人物（关节位置 J、表面 S）的零件工厂。"""

    def __init__(self, J, S, H, body_v):
        self.J = {n: J[i] for i, n in enumerate(BONES)}
        self.S = S; self.H = H; S.allow = {T_, H_, LL, LR}
        self.bv = body_v
        h = self.J["head"]
        head = body_v[body_v[:, 1] > h[1] + 0.02]
        self.top = body_v[:, 1].max()
        self.hc = np.array([0, (self.J["eyeL"][1]), self.J["head"][2] + 0.01])     # 头部中心（眼睛高度）
        self.face_z = body_v[(np.abs(body_v[:, 0]) < .01) & (np.abs(body_v[:, 1] - self.hc[1]) < .02)][:, 2].max()
        self.hs = (self.top - self.J["neck"][1]) / 0.30                              # 头部尺度

    # ---- 头部
    def visor(self, mat, frame_mat, w=1.25, h=0.045, y=0.0, off=0.012, tilt=0.0):
        th = np.linspace(-w, w, 41); t = np.linspace(-h / 2, h / 2, 7)
        sh = lambda T, Y: (T, Y * (1.0 - 0.45 * (np.abs(T) / w) ** 2) + tilt * np.abs(T))
        c = self.hc + [0, y, 0]
        a = wrap(self.S, c, [0, 1, 0], [0, 0, 1], th, t, off, .006, mat, R=.25, W="head", smooth=8, shape=sh, flat=.12)
        out = [a]
        for s in (-1, 1):
            t2 = np.array([s * h / 2 + d for d in (-.0035, 0, .0035)])
            sh2 = lambda T, Y, s=s: (T, (s * h / 2) * (1.0 - 0.45 * (np.abs(T) / w) ** 2) + tilt * np.abs(T) + (Y - s * h / 2))
            out.append(wrap(self.S, c, [0, 1, 0], [0, 0, 1], th, t2, off + .003, .007, frame_mat, R=.25, W="head", smooth=8, shape=sh2, flat=.12))
        for s in (-1, 1):
            e = self.ear(s)
            out.append(rbox(e + [s * .006, .015, .012], [.014, .042, .05], frame_mat, "head", bevel=.2))
            out.append(lathe([(0, .008), (.008, .008), (.010, .004), (.010, 0)], e + [s * .012, .018, .012], [s, 0, 0], mat, "head", 14))
        return out

    def ear(self, s):
        m = (self.bv[:, 1] > self.hc[1] - .05) & (self.bv[:, 1] < self.hc[1] + .02) & (self.bv[:, 0] * s > 0) & (np.abs(self.bv[:, 2] - self.hc[2]) < .05)
        q = self.bv[m]; i = np.abs(q[:, 0]).argmax()
        return np.array([q[i, 0], self.hc[1] - .015, self.hc[2]])

    def goggles(self, mat, frame_mat, up=False):
        out = []; y = .062 if up else 0
        for s in (-1, 1):
            e = self.J["eyeL" if s > 0 else "eyeR"] + [s * .004, y, .034 - (.012 if up else 0)]
            ax = norm([s * .22, .45 if up else 0, 1])
            out.append(lathe([(.030, -.022), (.031, .004), (.027, .010), (.024, .010), (.024, .006)], e, ax, frame_mat, "head", 22))
            out.append(lathe([(0, .009), (.014, .0085), (.024, .006)], e, ax, mat, "head", 22))
            for k in range(5):
                a = k / 5 * TAU
                f1, r1, s1 = frame(ax, np.array([0, 1., 0])); q = e + (r1 * np.cos(a) + s1 * np.sin(a)) * .029 + ax * .008
                out.append(lathe([(0, .003), (.003, .003), (.003, 0)], q, ax, frame_mat, "head", 8))
        c = self.hc + [0, y, 0]
        out.append(wrap(self.S, c, [0, 1, 0], [0, 0, 1], np.linspace(.75, TAU - .75, 40), np.linspace(-.012, .012, 3), .003, .004, "fabric_dark", R=.25, W="head", smooth=6))
        return out

    def monocle(self, mat, frame_mat, s=1):
        e = self.J["eyeL" if s > 0 else "eyeR"] + [s * .003, .001, .030]
        ax = norm([s * .18, 0, 1]); out = [lathe([(.026, -.014), (.028, .010), (.024, .015), (.020, .015), (.018, .008)], e, ax, frame_mat, "head", 24),
                                          lathe([(0, .012), (.010, .011), (.019, .008)], e, ax, mat, "head", 24)]
        er = self.ear(s)
        out += [tube(np.array([e + [s * .024, 0, -.005], e + [s * .040, .012, -.03], er + [s * .008, .03, .02], er + [s * .008, .02, -.01]]), .0045, frame_mat, W="head"),
                rbox(er + [s * .010, .012, 0], [.016, .05, .035], frame_mat, "head"),
                lathe([(0, .005), (.006, .005), (.007, 0)], er + [s * .018, .02, 0], [s, 0, 0], mat, "head", 12)]
        return out

    def respirator(self, mat, glow, tubes=False):
        y = self.hc[1] - .078 * self.hs; c = np.array([0, y, self.hc[2]])
        sh = lambda T, Y: (T, Y * (1 - .35 * (np.abs(T) / 1.15) ** 1.5) + .020 * (np.abs(T) / 1.15) ** 2)
        out = [wrap(self.S, c, [0, 1, 0], [0, 0, 1], np.linspace(-1.15, 1.15, 33), np.linspace(-.046, .034, 11), .007, .007, mat, R=.25, W={"head": .55, "jaw": .45}, smooth=14, shape=sh, flat=.05)]
        fz = out[0]["v"][:, 2].max()
        out.append(rbox([0, y - .012, fz - .004], [.036, .034, .022], "metal_dark", {"head": .55, "jaw": .45}, bevel=.25))
        for k in range(4):
            out.append(rbox([0, y - .024 + k * .008, fz + .008], [.026, .003, .003], glow, {"head": .55, "jaw": .45}))
        for s in (-1, 1):
            q = np.array([s * .046 * self.hs, y - .016, fz - .030]); ax = norm([s * .75, -.12, .75])
            out.append(lathe([(.020, -.012), (.024, .0), (.024, .018), (.020, .023), (.012, .023), (.012, .019), (0, .019)], q, ax, "metal_dark", {"head": .55, "jaw": .45}, 22))
            out.append(lathe([(.0245, .006), (.0256, .007), (.0256, .010), (.0245, .011)], q, ax, glow, {"head": .55, "jaw": .45}, 22))
            if tubes:
                b = self.J["clav" + ("L" if s > 0 else "R")] + [s * .05, -.02, -.10]
                e0 = q + ax * .02
                pts = np.array([e0, e0 + [s * .03, -.03, .0], [s * .10, (e0[1] + b[1]) / 2 - .03, e0[2] - .05], b])
                out.append(tube(spline(pts, 18), .009, "rubber", W="chest"))
        out.append(wrap(self.S, c + [0, .012, 0], [0, 1, 0], [0, 0, 1], np.linspace(1.1, TAU - 1.1, 30), np.linspace(-.008, .008, 3), .003, .003, "fabric_dark", R=.25, W="head", smooth=6))
        return out

    def halfmask(self, mat, glow):
        """贴合下半脸的金属下颌甲"""
        y = self.hc[1] - .082 * self.hs; c = np.array([0, y, self.hc[2]])
        sh = lambda T, Y: (T, Y * (1 - .25 * (np.abs(T) / 1.5) ** 2) + .034 * (np.abs(T) / 1.5) ** 2)
        J = {"head": .5, "jaw": .5}
        out = [wrap(self.S, c, [0, 1, 0], [0, 0, 1], np.linspace(-1.5, 1.5, 45), np.linspace(-.045, .036, 12), .004, .004, mat, R=.25, W=J, smooth=6, shape=sh)]
        for s in (-1, 1):
            for k in range(3):
                th = s * (.55 + k * .18)
                out.append(wrap(self.S, c, [0, 1, 0], [0, 0, 1], np.linspace(th - .03, th + .03, 3), np.linspace(-.02, .022, 5), .008, .002, glow, R=.25, W=J, smooth=6, shape=sh))
        return out

    def neck_mask(self, glow, mat="metal_dark"):
        """声纹面具：全城居民喉部的发声植入体（剧情设定核心道具）"""
        n = self.J["neck"]; ax = norm(self.J["head"] - n); c = n + ax * .026
        W = {"neck": .75, "chest": .25}
        out = [wrap(self.S, c, ax, [0, 0, 1], np.linspace(-.95, .95, 25), np.linspace(-.012, .012, 5), .002, .004, mat, R=.2, smooth=4, W=W,
                    shape=lambda T, Y: (T, Y * (1 - .5 * np.abs(T) / .95)))]
        out.append(wrap(self.S, c, ax, [0, 0, 1], np.linspace(-.42, .42, 13), np.linspace(-.003, .003, 3), .006, .0018, glow, R=.2, smooth=4, W=W))
        return out

    def implant(self, glow, mat="metal", s=1):
        """太阳穴/颧骨植入线"""
        out = []
        for k, (y, a0, a1, h) in enumerate(((.028, .75, 1.35, .0028), (.018, .85, 1.45, .0022), (-.020, .72, 1.25, .0026))):
            out.append(wrap(self.S, self.hc + [0, y, 0], [0, 1, 0], [0, 0, 1], s * np.linspace(a0, a1, 14), np.linspace(-h, h, 3), .0006, .0015, glow if k != 1 else mat, R=.25, W="head", smooth=2))
        out.append(lathe([(0, .004), (.007, .004), (.009, .002), (.009, -.004)], self.ear(s) + [s * -.012, .045, .03], [s, .1, .3], mat, "head", 16))
        return out

    def headphones(self, mat, glow):
        out = []
        for s in (-1, 1):
            e = self.ear(s)
            out.append(lathe([(.030, -.012), (.036, -.004), (.037, .012), (.033, .020), (.020, .022), (0, .021)], e + [s * .002, 0, 0], [s, .06, 0], mat, "head", 26))
            out.append(lathe([(.0372, .003), (.0385, .005), (.0385, .009), (.0372, .011)], e + [s * .002, 0, 0], [s, .06, 0], glow, "head", 26))
            out.append(lathe([(.022, .0225), (.022, .0235), (.017, .0235), (.017, .0225)], e + [s * .002, 0, 0], [s, .06, 0], glow, "head", 26))
        a = np.linspace(-1.42, 1.42, 25); r = self.top - self.hc[1] + .028; w = abs(self.ear(1)[0]) + .018
        pts = np.stack([np.sin(a) * w, self.hc[1] + np.cos(a) * r - .004, np.full_like(a, self.hc[2])], 1)
        t = tube(pts, .009, mat, W="head", n=10); t["v"][:, 2] = self.hc[2] + (t["v"][:, 2] - self.hc[2]) * 1.9
        out.append(t)
        return out

    def mohawk(self, mat, h=.13, fwd=.95, back=1.9, n=46, layers=5, width=.016, seed=0):
        """沿头顶正中生成多层发束；发束为渐细弯曲的条带"""
        rng = np.random.default_rng(seed); V, F, U, o = [], [], [], 0
        ang = np.linspace(-fwd, back, n)
        O = self.hc + np.stack([np.zeros(n), np.cos(ang), -np.sin(ang)], 1) * .3
        t, H, B = self.S.cast(O, -(O - self.hc), self.S.region(self.hc - .2, self.hc + .25), 1.)
        r = np.where(np.isfinite(t), (1 - t) * .3, .11)
        for L in range(layers):
            x0 = (L / (layers - 1) - .5) * 2 * width
            for i in range(n):
                a = ang[i] + rng.normal(0, .02); d = np.array([0, np.cos(a), -np.sin(a)])
                hh = h * (0.55 + .45 * np.sin(np.pi * np.clip((i + 1) / (n + 1), 0, 1)) ** .7) * rng.uniform(.8, 1.12) * (1 - .18 * abs(x0) / width)
                p = self.hc + d * (r[i] - .006); p[0] += x0
                side = norm([.25 * rng.normal(), -d[2] * 0 + np.sin(a) * 1.0, np.cos(a)]); lean = norm([x0 / width * .35 + rng.normal(0, .10), 0, -.25 + rng.normal(0, .1)])
                m = 6; w = .013 * rng.uniform(.8, 1.3)
                for k in range(m):
                    q = k / (m - 1); c = p + d * hh * q + lean * hh * .28 * q ** 2
                    ww = w * (1 - q ** 1.6) + .0006
                    V += [c - side * ww, c + side * ww]; U += [[.1 + .8 * rng.random() * 0 + (i % 7) / 9, .04 + .92 * q], [.18 + (i % 7) / 9, .04 + .92 * q]]
                for k in range(m - 1):
                    b = o + 2 * k; F += [[b, b + 1, b + 3], [b, b + 3, b + 2]]
                o += 2 * m
        return [dict(v=np.array(V), f=np.array(F), uv=np.array(U), W=bone_W(len(V), "head"), mat=mat)]

    def scalp_cards(self, mat, L=.05, dens=260, seed=1, spike=0.0, hairline=.35, up=0.6):
        """短寸/刺猬头：在头皮上撒发束"""
        rng = np.random.default_rng(seed); V, F, U, o = [], [], [], 0
        F0 = self.S.region(self.hc - .2, self.hc + .25)
        for _ in range(dens):
            y = rng.uniform(.02, 1); a = rng.uniform(0, TAU); s = np.sqrt(1 - y * y); d = np.array([np.sin(a) * s, y, np.cos(a) * s])
            if d[2] > hairline + .5 * y or (abs(d[0]) > .72 and y < .25 and d[2] > -.2):
                continue
            c = self.hc + [0, .02, -.005]
            t, H, B = self.S.cast((c + d * .3)[None], -d[None] * .3, F0, 1.)
            if not np.isfinite(t[0]):
                continue
            p = c + d * .3 * (1 - t[0]) - d * .004
            g = norm(d * (1 - .4 * (1 - spike)) + np.array([rng.normal(0, .25), up, -.35 + rng.normal(0, .2)]) * (.9 if spike < .5 else .35))
            side = norm(np.cross(g, d + [.01, 0, 0.02])); l = L * rng.uniform(.7, 1.3); w = .010 * rng.uniform(.8, 1.4)
            for k in range(4):
                q = k / 3; cc = p + g * l * q + d * l * .25 * np.sin(q * np.pi) - np.array([0, 1, 0]) * l * .25 * q * q * (1 - spike)
                ww = w * (1 - q ** 1.8) + .0005; V += [cc - side * ww, cc + side * ww]; u0 = rng.random() * .8; U += [[u0, .04 + q * .9], [u0 + .1, .04 + q * .9]]
            for k in range(3):
                b = o + 2 * k; F += [[b, b + 1, b + 3], [b, b + 3, b + 2]]
            o += 8
        return [dict(v=np.array(V), f=np.array(F), uv=np.array(U), W=bone_W(len(V), "head"), mat=mat)]

    def cap(self, mat, trim, hard=False, brim=True):
        """棒球帽 / 安全帽"""
        th = np.linspace(0, TAU, 33)[:-1]; out = []; c = self.hc + [0, .035, -.004]
        n = 9; V = []; r0 = None
        F0 = self.S.region(self.hc - .2, self.hc + .25)
        for k in range(n):
            el = k / (n - 1) * np.pi / 2 * .985
            d = np.stack([np.sin(th) * np.cos(el), np.full_like(th, np.sin(el)), np.cos(th) * np.cos(el)], 1)
            t, _, _ = self.S.cast(c + d * .3, -d * .3, F0, 1.); r = np.where(np.isfinite(t), (1 - t) * .3, .1)
            r = np.maximum(r, .09 * self.hs); r = r * (.45 if hard else .92) + r.max() * (.55 if hard else .08)
            V.append(c + d * (r + (.016 if hard else (.010 if brim else .005)))[:, None])
        V = np.array(V).transpose(1, 0, 2); v = V.reshape(-1, 3); f = grid_faces(32, n, True)
        f = orient(v, f, c[None]); uv = np.stack(np.meshgrid(th * .8, np.linspace(0, 1, n), indexing="ij"), -1).reshape(-1, 2)
        out.append(dict(v=v, f=f, uv=uv, W=bone_W(len(v), "head"), mat=mat))
        if not brim:
            out.append(tube(np.r_[V[:, 0], V[:1, 0]], .0022, trim, W="head", n=6)); return out
        # 帽檐
        a = np.linspace(-1.05, 1.05, 19); e = V[:, 0]; rr = np.linalg.norm((e - c)[:, [0, 2]], axis=1); R0 = np.interp(a % TAU, th, rr, period=TAU)
        L = .075 * (np.cos(a / 1.05 * np.pi / 2) ** .55)
        q = []
        for k in range(5):
            s = k / 4; R = R0 - .004 + L * s; q.append(np.stack([np.sin(a) * R, np.full_like(a, .002) - .014 * s - .010 * (a / 1.05) ** 2 * s * 1.5, np.cos(a) * R], 1) + c)
        top = np.array(q).transpose(1, 0, 2); bot = top - [0, .0045, 0]
        for g, flip in ((top, 0), (bot, 1)):
            vv = g.reshape(-1, 3); ff = grid_faces(19, 5); nn = np.cross(vv[ff[:, 1]] - vv[ff[:, 0]], vv[ff[:, 2]] - vv[ff[:, 0]])[:, 1].sum()
            if (nn < 0) != bool(flip): ff = ff[:, [0, 2, 1]]
            out.append(dict(v=vv, f=ff, uv=np.stack(np.meshgrid(a, np.arange(5) * .1, indexing="ij"), -1).reshape(-1, 2), W=bone_W(len(vv), "head"), mat=trim))
        out.append(tube(np.r_[top[:, -1]] - [0, .002, 0], .0035, trim, W="head", n=6))
        return out

    # ---- 躯干
    def torso_axis(self):
        a = self.J["spine1"]; b = self.J["neck"]
        return a, norm(b - a), np.linalg.norm(b - a)

    def vest(self, mat, plate, glow, pouch="fabric_dark"):
        p, ax, L = self.torso_axis(); out = []
        out.append(wrap(self.S, p, ax, [0, 0, 1], np.linspace(0, TAU, 49)[:-1], np.linspace(.02, L * .62, 14), .006, .010, mat, smooth=16, close=True, uvs=6))
        # 胸甲/背甲
        for c, sg in ((0, 1), (np.pi, 1)):
            for s in (-1, 1):
                sh = lambda T, Y, s=s: (T, Y + .02 * np.abs(np.sin(T)))
                out.append(wrap(self.S, p, ax, [0, 0, 1], c + s * np.linspace(.05, .78, 11), np.linspace(L * .45, L * .80, 9), .020, .012, plate, smooth=22, shape=sh, flat=.10, uvs=2.4))
            for k in range(3):
                out.append(wrap(self.S, p, ax, [0, 0, 1], c + np.linspace(-.62, .62, 13), np.linspace(L * (.06 + .125 * k), L * (.165 + .125 * k), 5), .017, .010, plate, smooth=18, flat=.05, uvs=2.4))
        out.append(wrap(self.S, p, ax, [0, 0, 1], np.linspace(-.03, .03, 3), np.linspace(L * .47, L * .76, 7), .034, .002, glow, smooth=22, flat=.10))
        # 肩带
        for s in (-1, 1):
            c = self.J["clav" + ("L" if s > 0 else "R")]; x = s * .085
            pts = self._over_shoulder(x)
            out.append(strap(pts, .045, .008, mat, self.S))
        # 弹匣包
        for s in (-1, 1):
            for k in range(2):
                a = s * (.35 + .55 * k); q = self.surf(p + ax * L * .10, ax, a) ; d = np.array([np.sin(a), 0, np.cos(a)])
                out.append(rbox(q + d * .030, [.062, .085, .035], pouch, "spine1", R=np.array([np.cross([0, 1, 0], d), [0, 1, 0], d]), bevel=.18))
        return out

    def surf(self, c, ax, a, R=.45):
        ax, r, s = frame(np.asarray(ax, float), np.array([0, 0, 1.])); d = np.cos(a) * r + np.sin(a) * s
        F = self.S.region(c - .5, c + .5)
        t, _, _ = self.S.cast((c + d * R)[None], -d[None], F, R)
        return c + d * (R - (t[0] if np.isfinite(t[0]) else R * .7))

    def _over_shoulder(self, x, front=.11, back=.11):
        """从胸前越过肩到背后的表面路径"""
        c = np.array([x, self.J["chest"][1] + .05, self.J["chest"][2] + .01]); a = np.linspace(-1.75, 1.75, 23)
        d = np.stack([np.zeros_like(a), np.cos(a), np.sin(a)], 1); F = self.S.region(c - .4, c + .4)
        t, _, _ = self.S.cast(c + d * .4, -d, F, .4); r = np.where(np.isfinite(t), .4 - t, np.nan)
        r = np.interp(np.arange(len(r)), np.nonzero(np.isfinite(r))[0], r[np.isfinite(r)])
        r = np.convolve(np.pad(r, 2, mode="edge"), np.ones(5) / 5, "valid")
        return c + d * (r + .012)[:, None]

    def shoulder_pad(self, mat, glow, s=1, size=1.0):
        n = "L" if s > 0 else "R"; sh = self.J["uarm" + n]; el = self.J["larm" + n]; ax = norm(el - sh)
        up = norm(np.array([s * .35, 1, 0])); out = []
        for k, (t0, t1, o) in enumerate(((-.075, .045, .020), (.03, .095, .013), (.085, .14, .008))):
            out.append(wrap(self.S, sh, ax, up, np.linspace(-1.25 + k * .12, 1.25 - k * .12, 17), np.linspace(t0, t1, 7) * size, o, .009, mat, R=.22, smooth=20, W={"uarm" + n: .62, "clav" + n: .38}, flat=.35, uvs=2.6, allow=(T_, AL if s > 0 else AR)))
        out.append(wrap(self.S, sh, ax, up, np.linspace(-.9, .9, 13), np.linspace(.010, .018, 3) * size, .032, .002, glow, R=.22, smooth=20, W={"uarm" + n: .62, "clav" + n: .38}, flat=.35, allow=(T_, AL if s > 0 else AR)))
        return out

    def collar(self, mat, trim, h=.095, flare=.028, gap=.42):
        n = self.J["neck"]; ax = norm(self.J["head"] - n + [0, .02, 0]); c = n - ax * .02
        th = np.linspace(gap, TAU - gap, 33); t = np.linspace(0, h, 7)
        F0 = wrap(self.S, c, ax, [0, 0, 1], th, t, .010, .005, mat, R=.25, W={"chest": .6, "neck": .4}, smooth=30, minr=.062)
        # 上沿外翻
        a, r, s = frame(ax, np.array([0, 0, 1.])); y = (F0["v"] - c) @ a; rad = (F0["v"] - c) - np.outer(y, a)
        F0["v"] += norm(rad) * (flare * np.clip(y / h, 0, 1) ** 1.5)[:, None]
        out = [F0]
        m = np.abs(y - h) < .002
        ring = wrap(self.S, c, ax, [0, 0, 1], th, np.linspace(h - .004, h + .002, 3), .010 + flare, .006, trim, R=.25, W={"chest": .6, "neck": .4}, smooth=30, minr=.062)
        out.append(ring)
        return out

    def scarf(self, mat):
        """三圈缠绕的围巾：接缝藏在颈后，截面压扁并带褶皱，前方垂下一端"""
        n = self.J["neck"]; ax = norm(self.J["head"] - n); out = []
        for k in range(3):
            c = n + ax * (-.016 + k * .021); a = np.linspace(np.pi - .12, 3 * np.pi + .12, 56); q = []
            for t in a:
                q.append(self.surf(c, ax, t, .25) + np.array([np.sin(t), 0, np.cos(t)]) * (.013 - .002 * k) + ax * .009 * np.sin(t * 2 + k * 2.1))
            q = np.array(q); q[:, :] = np.array([np.convolve(np.pad(q[:, j], 3, mode="edge"), np.ones(7) / 7, "valid") for j in range(3)]).T
            t = tube(q, .017, mat, W={"neck": .5, "chest": .5}, n=14, cap=False)
            v = t["v"].reshape(56, 15, 3); d = v - q[:, None]; u = (d * ax).sum(-1, keepdims=True) * ax; r = d - u
            fold = 1 + .16 * np.sin(np.linspace(0, 2 * np.pi, 15)[None, :, None] * 5 + a[:, None, None] * 3 + k)
            t["v"] = (q[:, None] + u * 1.35 * fold + r * .62 * fold).reshape(-1, 3); out.append(t)
        # 垂下的一端
        p0 = self.surf(n - [0, .02, 0], ax, .5, .3); L = 16; ys = np.linspace(0, .26, L); P = []
        for y in ys:
            s = self.surf(np.array([n[0], n[1] - .02 - y, n[2] - .02]), [0, 1, 0], .42, .4); P.append(s + np.array([.3, 0, .9]) * (.012 + .010 * np.exp(-y * 14)))
        out.append(strap(np.array(P), .085, .012, mat, self.S))
        return out

    def hood(self, mat):
        """落在背后的兜帽"""
        n = self.J["neck"]; c = n + np.array([0, .0, -.055]); a = np.linspace(-2.2, 2.2, 25); b = np.linspace(0, 1, 7); V = []
        for t in a:
            for s in b:
                r = .085 + .045 * np.sin(s * np.pi); y = .055 - .15 * s + .03 * np.cos(t); V.append(c + [np.sin(t) * r * 1.12, y, -np.cos(t) * r * .9 + .02 - .03 * s])
        v = np.array(V); f = grid_faces(25, 7); f = orient(v, f, c[None])
        return [dict(v=v, f=f, uv=np.stack(np.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2), W=bone_W(len(v), {"chest": .8, "neck": .2}), mat=mat)]

    def belt(self, mat, buckle, pouches=2):
        c = self.J["hips"] + [0, .045, 0]; out = [wrap(self.S, c, [0, 1, 0], [0, 0, 1], np.linspace(0, TAU, 49)[:-1], np.linspace(-.02, .02, 4), .004, .006, mat, smooth=10, close=True, W={"hips": .8, "spine1": .2}, allow=(T_, LL, LR))]
        q = self.surf(c, [0, 1, 0], 0); out.append(rbox(q + [0, 0, .014], [.058, .040, .012], buckle, "hips"))
        for k in range(pouches):
            for s in (-1, 1):
                a = s * (1.15 + .55 * k); d = np.array([np.sin(a), 0, np.cos(a)]); q = self.surf(c, [0, 1, 0], a)
                out.append(rbox(q + d * .026 - [0, .03, 0], [.075, .095, .042], "fabric_dark", "hips", R=np.array([np.cross([0, 1, 0], d), [0, 1, 0], d]), bevel=.2))
        return out

    def backpack(self, mat, glow, style=0):
        q = self.surf(self.J["chest"] - [0, .06, 0], [0, 1, 0], np.pi); c = q + [0, 0, -.085]; out = []
        if style == 0:      # 科技硬壳
            out += [rbox(c, [.29, .38, .13], mat, "chest", bevel=.22), rbox(c + [0, .02, -.075], [.21, .26, .04], "metal_dark", "chest", bevel=.3)]
            for k in range(5): out.append(rbox(c + [0, -.07 + .042 * k, -.097], [.13, .010, .006], glow, "chest"))
            for s in (-1, 1):
                out.append(lathe([(0, .10), (.022, .10), (.026, .09), (.026, -.09), (.022, -.10), (0, -.10)], c + [s * .165, -.02, .01], [0, 1, 0], "metal", "chest", 16))
                out.append(tube(spline(np.array([c + [s * .165, .09, .01], c + [s * .17, .15, .0], c + [s * .08, .20, -.02], c + [s * .05, .17, -.05]]), 12), .007, "rubber", W="chest"))
        else:               # 外卖/通勤包
            out += [rbox(c + [0, -.03, -.06], [.36, .38, .26], mat, "chest", bevel=.08), rbox(c + [0, .165, -.06], [.37, .02, .27], glow, "chest")]
            for s in (-1, 1): out.append(rbox(c + [s * .182, -.03, -.06], [.005, .30, .02], glow, "chest"))
        for s in (-1, 1):
            out.append(strap(self._over_shoulder(s * .095)[2:-1], .036, .008, "fabric_dark", self.S))
        return out

    def satchel(self, mat, trim):
        c = self.J["hips"] + [0, -.02, 0]; q = self.surf(c, [0, 1, 0], 1.45); out = [rbox(q + [.055, -.05, 0], [.085, .20, .27], mat, "hips", bevel=.2), rbox(q + [.099, -.02, 0], [.006, .016, .16], trim, "hips", bevel=.2)]
        a = np.linspace(0, 1, 26); A = q + [.03, .06, 0]; B = self.J["clavR"] + [-.06, .03, 0]; P, ax, L = self.torso_axis()
        pts = []
        for t in np.linspace(0, TAU, 45):          # 斜挎带：倾斜平面与躯干的截线
            pass
        n = norm(np.cross(B - A, [0, 0, 1])); mid = (A + B) / 2 + [0, 0, 0]; mid = np.array([0, (A[1] + B[1]) / 2, self.J["spine2"][2] + .01])
        r = norm(B - A); F = self.S.region(mid - .5, mid + .5)
        an = np.linspace(-np.pi / 2 + .12, np.pi / 2 - .02, 24)
        for sg in (1, -1):
            d = np.sin(an)[:, None] * r + np.cos(an)[:, None] * np.array([0, 0, sg]); t, _, _ = self.S.cast(mid + d * .6, -d, F, .6)
            rr = np.where(np.isfinite(t), .6 - t, np.nan); ok = np.isfinite(rr)
            if ok.sum() < 5: continue
            rr = np.interp(np.arange(24), np.nonzero(ok)[0], rr[ok]); rr = np.convolve(np.pad(rr, 2, mode="edge"), np.ones(5) / 5, "valid")
            out.append(strap(mid + d * (rr + .008)[:, None], .034, .005, "fabric_dark", self.S))
        return out

    def apron(self, mat, trim):
        p, ax, L = self.torso_axis(); c = self.J["hips"]
        top = wrap(self.S, p, ax, [0, 0, 1], np.linspace(-1, 1, 21), np.linspace(-.02, L * .72, 14), .009, .003, mat, smooth=26, uvs=3,
                   shape=lambda T, Y: (T * (1.12 - .55 * np.clip(Y / (L * .72), 0, 1) ** 1.6), Y))
        out = [top, wrap(self.S, c + [0, .06, 0], [0, 1, 0], [0, 0, 1], np.linspace(0, TAU, 41)[:-1], np.linspace(-.014, .014, 3), .012, .004, trim, smooth=10, close=True, W={"hips": .6, "spine1": .4}, allow=(T_, LL, LR))]
        for s in (-1, 1): out.append(strap(self._over_shoulder(s * .075)[1:-1], .026, .004, trim, self.S))
        k = self.J["calfL"][1] + .06; y0 = c[1] + .07
        out.append(self.skirt(mat, y0, k, 1.02, 0.05, arc=1.25, off=.018))
        return out

    def skirt(self, mat, y0, y1, flare=1.15, drape=.02, arc=None, off=.014, gap=0.0, uvs=3.0, nt=13, center=0.0, folds=9):
        """衣摆：从髋部向下的裙片。arc=None 为整圈（可在正面留 gap 开口），否则为以 center 为中心的半角。"""
        hip = self.J["hips"]; c = np.array([0, 0, hip[2] + .005]); n = 49
        th = np.linspace(gap, TAU - gap, n) if arc is None else center + np.linspace(-arc, arc, n)
        F = self.S.region(np.array([-.5, y1 - .1, -.5]), np.array([.5, y0 + .1, .5]))
        d = np.stack([np.sin(th), np.zeros(n), np.cos(th)], 1); ys = np.linspace(y0, y1, nt); R = np.zeros((n, nt))
        for j, y in enumerate(ys):
            O = c + [0, y, 0] + d * .5; t, _, _ = self.S.cast(O, -d, F, .5); R[:, j] = np.where(np.isfinite(t), .5 - t, np.nan)
        # 臀部以下不跟随两腿之间的凹陷：取凸包式最大值
        up = R[:, ys > self.J["thighL"][1] - .06]
        r0 = np.nanmax(np.where(np.isnan(up), 0, up), 1); r0 = np.where(r0 <= 0, np.nanmean(R), r0)
        r0 = smooth1(r0, 4, arc is None and gap == 0)
        V = np.zeros((n, nt, 3))
        for j, y in enumerate(ys):
            s = (y0 - y) / (y0 - y1)
            own = np.where(np.isnan(R[:, j]), 0, R[:, j]); base = own if y > self.J["thighL"][1] + .02 else np.maximum(r0 * (1 + (flare - 1) * s), 0)
            r = np.maximum(base, own * (.96 if s > .4 else 1)) + off * min(1, .35 + 2.6 * s) + drape * s * (.5 + .5 * np.cos(th * folds + 1.3 * np.sin(th * 2)))
            V[:, j] = c + d * r[:, None]; V[:, j, 1] = y
        for _ in range(2):
            V[:, 1:-1] = (V[:, :-2] + 2 * V[:, 1:-1] + V[:, 2:]) / 4
        # 权重：上缘跟随髋部，向下过渡到六根衣摆骨
        W = np.zeros((n * nt, len(BONES))); s = np.clip((y0 - ys) / max(.12, .35 * (y0 - y1)), 0, 1)
        dirs = {"skirtFL": .55, "skirtSL": np.pi / 2, "skirtBL": np.pi - .55, "skirtBR": np.pi + .55, "skirtSR": 3 * np.pi / 2, "skirtFR": TAU - .55}
        A = np.stack([np.clip(1 - np.abs((th - a + np.pi) % TAU - np.pi) / 1.12, 0, 1) for a in dirs.values()], 1) + 1e-6; A /= A.sum(1, keepdims=True)
        for q, b in enumerate(dirs):
            W[:, BI[b]] = (A[:, q:q + 1] * s[None]).reshape(-1)
        W[:, BI["hips"]] = np.repeat((1 - s)[None], n, 0).reshape(-1)
        v = V.reshape(-1, 3); f = grid_faces(n, nt); f = orient(v, f, c[None] + np.stack([np.zeros(nt), ys, np.zeros(nt)], 1))
        uv = np.stack(np.meshgrid(th * .18, ys, indexing="ij"), -1).reshape(-1, 2) * uvs
        # 双面：内衬
        vi = v + (c + np.c_[np.zeros(len(v)), v[:, 1], np.zeros(len(v))] - v) * .004 / .15
        return dict(v=np.r_[v, vi], f=np.r_[f, f[:, [0, 2, 1]] + len(v)], uv=np.r_[uv, uv], W=np.r_[W, W], mat=mat)

    # ---- 四肢
    def limb(self, bones, mat, th=(0, TAU), t=(0, 1), off=.004, thick=.006, ref=(0, 0, 1), W=None, nth=17, nt=7, close=False, smooth=6, R=.2, flat=.0, shape=None, uvs=3.2):
        a, b = self.J[bones[0]], self.J[bones[1]]; L = np.linalg.norm(b - a)
        T = np.linspace(th[0], th[1], nth + 1)[:-1] if close else np.linspace(th[0], th[1], nth)
        return wrap(self.S, a, b - a, ref, T, np.linspace(t[0] * L, t[1] * L, nt), off, thick, mat, R=R, smooth=smooth, close=close, W=W or bones[0], flat=flat, shape=shape, uvs=uvs,
                    allow=(bone_group(bones[1]),))

    def cyberarm(self, s, plate, glow, joint="metal_dark", full=True):
        n = "L" if s > 0 else "R"; ref = (0, 0, 1); out = []
        el = self.J["larm" + n]; sh = self.J["uarm" + n]; wr = self.J["hand" + n]
        if full:
            for c in (np.pi / 2 * s, -np.pi / 2 * s):
                out.append(self.limb(("uarm" + n, "larm" + n), plate, (c - 1.25, c + 1.25), (.10, .55), .005, .007, ref, smooth=8, flat=.12))
                out.append(self.limb(("uarm" + n, "larm" + n), plate, (c - 1.05, c + 1.05), (.60, .84), .004, .007, ref, smooth=8, flat=.12))
            out.append(self.limb(("uarm" + n, "larm" + n), glow, (0, TAU), (.565, .585), .004, .003, ref, close=True, nt=3))
            ax = norm(el - sh); out += self.joint_disc(sh + ax * .02, np.array([s * .6, .6, 0]), .040, .052, "clav" + n if False else "uarm" + n, plate, glow)
        z = np.array([0, 0, 1.]); ea = norm(np.cross(norm(el - sh) + norm(wr - el), z))
        for k in (-1, 1):
            out.append(lathe([(.030, -.004), (.034, .004), (.030, .012), (.018, .014), (.018, .010), (0, .010)], el + ea * k * .030, ea * k, joint, {"uarm" + n: .5, "larm" + n: .5}, 22))
            out.append(lathe([(0, .0125), (.012, .0125), (.013, .010)], el + ea * k * .030, ea * k, glow, {"uarm" + n: .5, "larm" + n: .5}, 18))
        for c, w in ((np.pi / 2 * s, 1.15), (-np.pi / 2 * s, 1.15)):
            sp = lambda T, Y: (T, Y)
            out.append(self.limb(("larm" + n, "hand" + n), plate, (c - w, c + w), (.16, .56), .006, .008, ref, W={"larm" + n: 1}, smooth=8, flat=.10))
            out.append(self.limb(("larm" + n, "hand" + n), plate, (c - w * .9, c + w * .9), (.60, .90), .005, .007, ref, W={"ftwist" + n: 1}, smooth=8, flat=.10))
        for c in (0, np.pi):
            out.append(self.limb(("larm" + n, "hand" + n), glow, (c - .10, c + .10), (.20, .52), .004, .003, ref, W={"larm" + n: 1}, nth=3))
        out.append(self.limb(("larm" + n, "hand" + n), joint, (0, TAU), (.93, 1.02), .003, .006, ref, W={"ftwist" + n: .6, "hand" + n: .4}, close=True, nt=4))
        out.append(self.limb(("larm" + n, "hand" + n), glow, (0, TAU), (.965, .980), .008, .003, ref, W={"ftwist" + n: .6, "hand" + n: .4}, close=True, nt=3))
        # 手背甲片与指节
        m = self.J["middle1" + n]; hd = norm(m - wr); back = norm(np.cross(hd, z)) * (1 if s < 0 else -1)
        if back[1] < 0: back = -back
        c = wr * .45 + m * .55
        q = self.surf_dir(c, back)
        out.append(rbox(q + back * .003, [.055, .010, .060], plate, "hand" + n, R=np.array([z, back, hd]), bevel=.3))
        out.append(rbox(q + back * .0085, [.006, .003, .046], glow, "hand" + n, R=np.array([z, back, hd])))
        for fn in ("thumb", "index", "middle", "ring", "pinky"):
            for k in (1, 2, 3):
                p = self.J[f"{fn}{k}{n}"]; nx = self.J[f"{fn}{k+1}{n}"] if k < 3 else p + (p - self.J[f"{fn}{k-1}{n}"]) * .8
                d = norm(nx - p); L = np.linalg.norm(nx - p); bk = norm(back - d * np.dot(back, d)); rad = {"thumb": .0105, "pinky": .0078}.get(fn, .0092)
                out.append(tube(np.array([p + d * L * .18, p + d * L * .35, p + d * L * .65, p + d * L * .85]), np.array([rad * .95, rad * 1.18, rad * 1.12, rad * .9]), plate, W=f"{fn}{k}{n}", n=10))
        return out

    def surf_dir(self, c, d, R=.12):
        old, self.S.allow = self.S.allow, {AL, AR}; F = self.S.region(c - .2, c + .2); self.S.allow = old; t, _, _ = self.S.cast((c + d * R)[None], -d[None], F, R)
        return c + d * (R - (t[0] if np.isfinite(t[0]) else R * .85))

    def joint_disc(self, c, ax, r, h, W, mat, glow):
        ax = norm(ax); q = c + ax * h * .55
        return [lathe([(r * 1.05, -.012), (r * 1.1, .004), (r * .92, .014), (r * .55, .016), (r * .55, .011), (0, .011)], q, ax, mat, W, 26),
                lathe([(r * .54, .0125), (r * .40, .0135), (r * .40, .011)], q, ax, glow, W, 26)]

    def cyberleg(self, s, plate, glow, joint="metal_dark"):
        n = "L" if s > 0 else "R"; ref = (0, 0, 1); out = []; kn = self.J["calf" + n]
        for c, w in ((0, 1.35), (np.pi, 1.2)):
            out.append(self.limb(("thigh" + n, "calf" + n), plate, (c - w, c + w), (.30, .62), .006, .009, ref, smooth=10, flat=.1, nth=21))
            out.append(self.limb(("thigh" + n, "calf" + n), plate, (c - w * .9, c + w * .9), (.66, .88), .005, .008, ref, smooth=10, flat=.1, nth=21))
            out.append(self.limb(("calf" + n, "foot" + n), plate, (c - w, c + w), (.14, .52), .006, .009, ref, smooth=10, flat=.1, nth=21))
            out.append(self.limb(("calf" + n, "foot" + n), plate, (c - w * .9, c + w * .9), (.56, .86), .006, .008, ref, smooth=10, flat=.1, nth=21))
        for c in (np.pi / 2, -np.pi / 2):
            out.append(self.limb(("calf" + n, "foot" + n), glow, (c - .07, c + .07), (.16, .80), .006, .003, ref, nth=3))
        for k in (-1, 1):
            q = kn + [k * .050, 0, 0]
            out.append(lathe([(.044, -.006), (.047, .006), (.040, .014), (.022, .016), (.022, .011), (0, .011)], q, [k, 0, 0], joint, {"thigh" + n: .5, "calf" + n: .5}, 24))
            out.append(lathe([(0, .0135), (.014, .0135), (.015, .011)], q, [k, 0, 0], glow, {"thigh" + n: .5, "calf" + n: .5}, 20))
        out.append(self.limb(("thigh" + n, "calf" + n), joint, (-.75, .75), (.93, 1.07), .010, .012, ref, W={"thigh" + n: .5, "calf" + n: .5}, smooth=12, flat=.3, nth=11))
        return out

    def kneepads(self, mat, glow=None):
        out = []
        for n in "LR":
            sh = lambda T, Y: (T, Y)
            out.append(self.limb(("thigh" + n, "calf" + n), mat, (-.95, .95), (.88, 1.10), .010, .012, (0, 0, 1), W={"thigh" + n: .45, "calf" + n: .55}, smooth=16, flat=.35, nth=15))
            if glow: out.append(self.limb(("thigh" + n, "calf" + n), glow, (-.6, .6), (.985, .995), .024, .002, (0, 0, 1), W={"thigh" + n: .45, "calf" + n: .55}, smooth=16, flat=.35, nth=9, nt=3))
        return out

    def bracer(self, s, mat, glow, screen=True):
        """手腕终端"""
        n = "L" if s > 0 else "R"; out = [self.limb(("larm" + n, "hand" + n), mat, (0, TAU), (.62, .92), .004, .006, (0, 0, 1), W={"ftwist" + n: 1}, close=True, smooth=10)]
        a, b = self.J["larm" + n], self.J["hand" + n]; d = norm(b - a); up = norm(np.cross(d, [0, 0, 1])); up = up if up[1] > 0 else -up
        q = self.surf_dir(a + (b - a) * .77, up); R = np.array([norm(np.cross(up, d)), up, d])
        out.append(rbox(q + up * .010, [.046, .014, .066], "metal_dark", "ftwist" + n, R=R, bevel=.25))
        if screen: out.append(rbox(q + up * .0185, [.036, .003, .054], glow, "ftwist" + n, R=R))
        return out

    def stripes(self, glow, where):
        """衣物上的发光滚边"""
        out = []
        if "arm" in where:
            for n, s in (("L", 1), ("R", -1)):
                c = -np.pi / 2 * s
                out.append(self.limb(("uarm" + n, "larm" + n), glow, (c - .035, c + .035), (.08, .92), .003, .002, (0, 0, 1), nth=3, nt=12, W=None))
                out[-1]["W"] = self.S.nearest_W(out[-1]["v"])
                out.append(self.limb(("larm" + n, "hand" + n), glow, (c - .035, c + .035), (.08, .86), .003, .002, (0, 0, 1), nth=3, nt=12))
                out[-1]["W"] = self.S.nearest_W(out[-1]["v"])
        if "leg" in where:
            for n, s in (("L", 1), ("R", -1)):
                c = -np.pi / 2 * s
                for b in (("thigh" + n, "calf" + n), ("calf" + n, "foot" + n)):
                    out.append(self.limb(b, glow, (c - .025, c + .025), (.12 if b[0][0] == "t" else .02, .97 if b[0][0] == "t" else .82), .003, .002, (0, 0, 1), nth=3, nt=14))
                    out[-1]["W"] = self.S.nearest_W(out[-1]["v"])
        p, ax, L = self.torso_axis()
        if "chest" in where:
            out.append(wrap(self.S, p, ax, [0, 0, 1], np.linspace(0, TAU, 49)[:-1], np.linspace(L * .555, L * .572, 3), .003, .002, glow, smooth=4, close=True))
        if "spine" in where:
            for k in range(7):
                out.append(wrap(self.S, p, ax, [0, 0, 1], np.pi + np.linspace(-.12, .12, 5), np.linspace(L * (.10 + .11 * k), L * (.16 + .11 * k), 3), .004, .004, glow, smooth=4))
        if "zip" in where:
            out.append(wrap(self.S, p, ax, [0, 0, 1], np.linspace(-.02, .02, 3), np.linspace(.0, L * .80, 22), .003, .002, glow, smooth=2))
        if "hem" in where:
            out.append(wrap(self.S, self.J["hips"], [0, 1, 0], [0, 0, 1], np.linspace(0, TAU, 49)[:-1], np.linspace(-.012, -.004, 3), .004, .002, glow, smooth=4, close=True, allow=(T_, LL, LR)))
        return out


def smooth1(a, k, wrapd):
    for _ in range(k):
        p = np.pad(a, 1, mode="wrap" if wrapd else "edge"); a = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return a


def spline(P, n):
    from scipy.interpolate import CubicSpline
    P = np.asarray(P, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return CubicSpline(t, P)(np.linspace(0, t[-1], n))


def strap(pts, width, thick, mat, S):
    """扁平带子：沿路径，宽度方向取 路径切线 × 指向躯干中心 """
    P = np.asarray(pts); T = norm(np.gradient(P, axis=0)); c = P.mean(0) - [0, .05, 0]
    n = norm(P - c); n = norm(n - T * (n * T).sum(1, keepdims=True)); s = np.cross(T, n); m = len(P)
    prof = np.array([[-.5, 0], [-.5, .7], [-.42, 1], [.42, 1], [.5, .7], [.5, 0]])
    v = P[:, None] + s[:, None] * prof[None, :, :1] * width + n[:, None] * (prof[None, :, 1:] * thick - .002)
    f = grid_faces(m, 6); v = v.reshape(-1, 3); f = orient(v, f, P - n * .02)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(prof[None, :, 0] * width, L[:, None]), -1).reshape(-1, 2) * 8
    return dict(v=v, f=f, uv=uv, W=np.repeat(S.nearest_W(P), 6, 0), mat=mat)
