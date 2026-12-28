"""城市建模工具：按材质累积三角网格，支持局部坐标系、圆角盒、管线、旋转体、放样。

顶点：位置 f4×3 | 法线 i1×3 + 材质 u1 | UV f4×2 | 颜色 u1×4，共 28 字节。
标准材质的 UV 以「米」为单位，平铺密度由材质表决定。
"""

import numpy as np

VDT = np.dtype([("p", "f4", 3), ("n", "i1", 3), ("m", "u1"), ("t", "f4", 2), ("c", "u1", 4)])
TAU = np.pi * 2


def norm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def lin(c):
    """#rrggbb -> 线性 RGB"""
    if isinstance(c, str):
        c = [int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        return np.array(c) ** 2.2
    return np.asarray(c, float)


def rotY(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotX(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rotZ(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# 单位盒 6 面（法线、四角、UV 轴）
_BF = []
for ax in range(3):
    for sg in (-1, 1):
        n = np.zeros(3)
        n[ax] = sg
        u = np.array([0, 0, -sg]) if ax == 0 else (np.array([1, 0, 0]) if ax == 1 else np.array([sg, 0, 0]))
        v = np.cross(n, u) if ax != 1 else np.cross(n, u)
        q = np.array([n - u - v, n + u - v, n + u + v, n - u + v]) * 0.5
        _BF.append((n.astype(float), q.astype(float), u.astype(float), v.astype(float)))
FACE = {"x": 0, "X": 1, "y": 2, "Y": 3, "z": 4, "Z": 5}


class Mesh:
    """网格累积器"""

    def __init__(self, mats):
        self.mats = mats  # 材质名 -> 序号
        self.V, self.F, self.n = [], [], 0
        self.stack = [(np.eye(3), np.zeros(3))]
        self.colliders, self.lights, self.emit = [], [], []
        self.solid = True

    # ---- 坐标系
    @property
    def R(self):
        return self.stack[-1][0]

    @property
    def T(self):
        return self.stack[-1][1]

    def push(self, pos=(0, 0, 0), yaw=0.0, R=None):
        r = rotY(yaw) if R is None else R
        self.stack.append((self.R @ r, self.R @ np.asarray(pos, float) + self.T))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.stack.pop()

    def w(self, p):
        return np.asarray(p, float) @ self.R.T + self.T

    def d(self, v):
        return np.asarray(v, float) @ self.R.T

    # ---- 底层
    def add(self, p, n, uv, f, mat, col=(1, 1, 1), a=1.0, raw=None):
        k = len(p)
        v = np.zeros(k, VDT)
        v["p"] = self.w(p)
        v["n"] = np.round(norm(self.d(n)) * 127)
        v["t"] = uv
        v["m"] = self.mats[mat]
        if raw is not None:
            v["c"] = raw
        else:
            c = lin(col) if isinstance(col, str) else np.asarray(col, float)
            v["c"][:, :3] = np.clip(np.sqrt(np.clip(c, 0, 1)) * 255 + 0.5, 0, 255)
            v["c"][:, 3] = np.clip(np.asarray(a) * 255, 0, 255)
        self.V.append(v)
        self.F.append(np.asarray(f, np.int64) + self.n)
        self.n += k

    def quad(self, p, mat, col=(1, 1, 1), a=1.0, uv=None, raw=None, two=False):
        """四点逆时针"""
        p = np.asarray(p, float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if uv is None:
            u = norm(p[1] - p[0])
            v = norm(np.cross(n, u))
            uv = np.stack([p @ u, p @ v], -1)
        self.add(p, np.repeat(n[None], 4, 0), uv, [[0, 1, 2], [0, 2, 3]], mat, col, a, raw)
        if two:
            self.add(p, np.repeat(-n[None], 4, 0), uv, [[0, 2, 1], [0, 3, 2]], mat, col, a, raw)

    def rect(self, c, r, u, w, h, mat, col=(1, 1, 1), a=1.0, uv=None, raw=None, two=False):
        """中心 c、右 r、上 u 的矩形，朝向 r×u"""
        c, r, u = np.asarray(c, float), np.asarray(r, float) * w / 2, np.asarray(u, float) * h / 2
        self.quad([c - r - u, c + r - u, c + r + u, c - r + u], mat, col, a, uv, raw, two)

    def box(self, lo, hi, mat, col=(1, 1, 1), a=1.0, faces="xXyYzZ", col_solid=None, raw=None):
        lo, hi = np.minimum(lo, hi).astype(float), np.maximum(lo, hi).astype(float)
        s = hi - lo
        c = (lo + hi) / 2
        P, N, U, F = [], [], [], []
        for k, ch in enumerate(faces):
            n, q, u, v = _BF[FACE[ch]]
            p = q * s + c
            P.append(p)
            N.append(np.repeat(n[None], 4, 0))
            U.append(np.stack([p @ u, p @ v], -1))
            F += [[4 * k, 4 * k + 1, 4 * k + 2], [4 * k, 4 * k + 2, 4 * k + 3]]
        self.add(np.concatenate(P), np.concatenate(N), np.concatenate(U), F, mat, col, a, raw)
        if col_solid:
            self.collide(lo, hi)

    def cbox(self, c, s, mat, col=(1, 1, 1), a=1.0, faces="xXyYzZ", solid=False, raw=None):
        c, s = np.asarray(c, float), np.asarray(s, float) / 2
        self.box(c - s, c + s, mat, col, a, faces, solid, raw)

    def bbox(self, lo, hi, mat, col=(1, 1, 1), b=0.02, a=1.0, solid=False):
        """倒角盒：边缘会捕捉高光"""
        lo, hi = np.minimum(lo, hi).astype(float), np.maximum(lo, hi).astype(float)
        c = (lo + hi) / 2
        h = (hi - lo) / 2
        b = min(b, h.min() * 0.9)
        P, N, U, F = [], [], [], []
        o = 0

        def face(p, n):
            nonlocal o
            p = np.asarray(p)
            n = norm(n)
            if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), n) < 0:
                p = p[::-1]
            k = len(p)
            ax = np.argmax(np.abs(n))
            uu = np.array([0, 0, 1.0]) if ax == 0 else np.array([1.0, 0, 0])
            vv = np.array([0, 1.0, 0]) if ax != 1 else np.array([0, 0, 1.0])
            P.append(p + c)
            N.append(np.repeat(n[None], k, 0))
            U.append(np.stack([(p + c) @ uu, (p + c) @ vv], -1))
            F.extend([[o, o + i, o + i + 1] for i in range(1, k - 1)])
            o += k

        i = h - b
        for ax in range(3):
            u, v = (ax + 1) % 3, (ax + 2) % 3
            for s in (-1, 1):
                q = np.zeros((4, 3))
                q[:, ax] = s * h[ax]
                q[:, u] = [-i[u], i[u], i[u], -i[u]]
                q[:, v] = [-i[v], -i[v], i[v], i[v]]
                n = np.zeros(3)
                n[ax] = s
                face(q, n)
            for s in (-1, 1):
                for t in (-1, 1):
                    q = np.zeros((4, 3))
                    q[:, ax] = [-i[ax], i[ax], i[ax], -i[ax]]
                    q[:2, u] = s * h[u]
                    q[:2, v] = t * i[v]
                    q[2:, u] = s * i[u]
                    q[2:, v] = t * h[v]
                    n = np.zeros(3)
                    n[u] = s
                    n[v] = t
                    face(q, n)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    face(
                        [[sx * h[0], sy * i[1], sz * i[2]], [sx * i[0], sy * h[1], sz * i[2]], [sx * i[0], sy * i[1], sz * h[2]]],
                        [sx, sy, sz],
                    )
        self.add(np.concatenate(P), np.concatenate(N), np.concatenate(U), F, mat, col, a)
        if solid:
            self.collide(lo, hi)

    def tube(self, pts, r, mat, col=(1, 1, 1), n=8, a=1.0, cap=True, uvs=1.0, close=False):
        """沿折线的圆管（平滑法线）"""
        pts = np.asarray(pts, float)
        L = len(pts)
        t = np.gradient(pts, axis=0) if L > 2 else np.repeat((pts[1] - pts[0])[None], 2, 0)
        t = norm(t)
        up = np.array([0, 1.0, 0]) if abs(t[0][1]) < 0.9 else np.array([1.0, 0, 0])
        X = np.zeros((L, 3))
        X[0] = norm(np.cross(up, t[0]))
        for i in range(1, L):
            X[i] = norm(X[i - 1] - t[i] * np.dot(X[i - 1], t[i]))
        Y = np.cross(t, X)
        th = np.linspace(0, TAU, n + 1)
        r = np.broadcast_to(np.asarray(r, float), (L,))
        N = X[:, None] * np.cos(th)[None, :, None] + Y[:, None] * np.sin(th)[None, :, None]
        P = pts[:, None] + N * r[:, None, None]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        uv = np.stack(np.broadcast_arrays(th[None] * r.max(), s[:, None]), -1) * uvs
        i, j = np.meshgrid(np.arange(L - 1), np.arange(n), indexing="ij")
        q = (i * (n + 1) + j).reshape(-1)
        F = np.concatenate([np.stack([q, q + 1, q + n + 2], 1), np.stack([q, q + n + 2, q + n + 1], 1)])
        self.add(P.reshape(-1, 3), N.reshape(-1, 3), uv.reshape(-1, 2), F, mat, col, a)
        if cap:
            for k, sg in ((0, -1), (L - 1, 1)):
                pp = P[k, :-1]
                nn = np.repeat((t[k] * sg)[None], n, 0)
                ff = np.array([[0, i, i + 1] for i in range(1, n - 1)])
                self.add(pp, nn, np.zeros((n, 2)), ff if sg > 0 else ff[:, ::-1], mat, col, a)

    def cyl(self, p0, p1, r, mat, col=(1, 1, 1), n=10, a=1.0, cap=True):
        self.tube([p0, p1], r, mat, col, n, a, cap)

    def lathe(self, prof, c, mat, col=(1, 1, 1), n=20, axis=(0, 1, 0), a=1.0, smooth=False, uvs=1.0):
        """轮廓 [(半径, 沿轴距离)...] 绕轴旋转。默认逐段平面法线，smooth 时平滑"""
        axis = norm(axis)
        x = norm(np.cross(axis, [0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.cross(axis, [1.0, 0, 0]))
        y = np.cross(axis, x)
        th = np.linspace(0, TAU, n + 1)
        D = x[None] * np.cos(th)[:, None] + y[None] * np.sin(th)[:, None]
        pr = np.asarray(prof, float)
        c = np.asarray(c, float)
        nn = np.stack([pr[1:, 1] - pr[:-1, 1], -(pr[1:, 0] - pr[:-1, 0])], 1)
        nn = norm(nn)
        if smooth:
            vn = np.zeros_like(pr)
            vn[:-1] += nn
            vn[1:] += nn
            vn = norm(vn)
        for k in range(len(pr) - 1):
            P, N, U = [], [], []
            for e in (k, k + 1):
                m = vn[e] if smooth else nn[k]
                P.append(c + axis * pr[e, 1] + D * pr[e, 0])
                N.append(D * m[0] + axis * m[1])
                U.append(np.stack([th * max(pr[k, 0], pr[k + 1, 0]), np.full(n + 1, pr[e, 1] + pr[e, 0])], 1) * uvs)
            i = np.arange(n)
            F = np.concatenate([np.stack([i, i + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + n + 1], 1)])
            self.add(np.concatenate(P), np.concatenate(N), np.concatenate(U), F, mat, col, a)

    def loft(self, G, mat, col=(1, 1, 1), a=1.0, smooth=True, closeu=False, uvs=1.0, flip=False):
        """网格面 G[nu,nv,3]"""
        G = np.asarray(G, float)
        nu, nv = G.shape[:2]
        du = np.gradient(G, axis=0)
        dv = np.gradient(G, axis=1)
        N = np.cross(du, dv) * (-1 if flip else 1)
        su = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, nv // 2], axis=0), axis=1))]
        sv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[nu // 2], axis=0), axis=1))]
        uv = np.stack(np.meshgrid(su, sv, indexing="ij"), -1) * uvs
        i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
        q = (i * nv + j).reshape(-1)
        F = np.concatenate([np.stack([q, q + nv, q + nv + 1], 1), np.stack([q, q + nv + 1, q + 1], 1)])
        F = F[:, ::-1] if flip else F
        if smooth:
            self.add(G.reshape(-1, 3), N.reshape(-1, 3), uv.reshape(-1, 2), F, mat, col, a)
        else:
            p = G.reshape(-1, 3)[F]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            self.add(
                p.reshape(-1, 3),
                np.repeat(n, 3, 0),
                uv.reshape(-1, 2)[F].reshape(-1, 2),
                np.arange(len(F) * 3).reshape(-1, 3),
                mat,
                col,
                a,
            )

    def cable(self, a, b, sag=0.5, r=0.012, mat="rubber", col=(0.02, 0.02, 0.022), n=10, seg=4):
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.linspace(0, 1, n)[:, None]
        p = a + (b - a) * t
        p[:, 1] -= (4 * sag * t * (1 - t))[:, 0]
        self.tube(p, r, mat, col, seg, cap=False)
        return p

    # ---- 碰撞/灯光/发射器
    def collide(self, lo, hi, kind="box"):
        """世界轴对齐包围；局部旋转 90° 的整数倍时精确，否则输出 OBB"""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = (lo + hi) / 2
        h = np.abs(hi - lo) / 2
        wc = self.w(c)
        yaw = np.arctan2(self.R[0, 2], self.R[0, 0])
        self.colliders.append(
            [float(wc[0]), float(wc[2]), float(h[0]), float(h[2]), float(yaw), float(wc[1] - h[1]), float(wc[1] + h[1])]
        )

    def light(self, p, col, power, radius, kind=0, dir=(0, -1, 0), cone=(0.0, 0.0), flick=0, sign=False, shadow=False):
        """kind 0 点光，1 聚光；sign=True 表示对应的发光面已在体素中参与发光"""
        c = lin(col) if isinstance(col, str) else np.asarray(col, float)
        d = norm(self.d(dir))
        self.lights.append(
            [
                *map(float, self.w(p)),
                float(radius),
                *map(float, c * power),
                float(kind),
                *map(float, d),
                float(cone[0]),
                float(cone[1]),
                float(flick),
                float(sign),
                float(shadow),
            ]
        )

    def emitter(self, kind, p, size=1.0, col=(1, 1, 1), rate=1.0):
        self.emit.append(
            dict(kind=kind, p=[float(x) for x in self.w(p)], size=float(size), col=[float(x) for x in col], rate=float(rate))
        )

    def data(self):
        return (np.concatenate(self.V) if self.V else np.zeros(0, VDT)), (
            np.concatenate(self.F) if self.F else np.zeros((0, 3), int)
        )
