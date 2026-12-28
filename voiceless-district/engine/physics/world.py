"""静态世界碰撞：有向盒 + 空间网格、地面高度（含楼梯坡道、多层）、视线检测"""

import math
import numpy as np

CELL = 4.0


class World:
    """静态碰撞世界"""

    def __init__(self, info):
        self.G = np.array(info["ground"], float)
        C = np.array(info["colliders"], float)
        self.C = C
        self.cs, self.sn = np.cos(C[:, 4]), np.sin(C[:, 4])
        r = np.hypot(C[:, 2], C[:, 3]) + 0.5
        self.grid = {}
        for i, c in enumerate(C):
            for gx in range(int((c[0] - r[i]) // CELL), int((c[0] + r[i]) // CELL) + 1):
                for gz in range(int((c[1] - r[i]) // CELL), int((c[1] + r[i]) // CELL) + 1):
                    self.grid.setdefault((gx, gz), []).append(i)

    def ground(self, p, up=0.55):
        """N×3 位置 → 脚下地面高度：取不高于 y+up 的最高面"""
        p = np.atleast_2d(p)
        G = self.G
        x, y, z = p[:, 0:1], p[:, 1:2], p[:, 2:3]
        t = np.where(
            G[:, 6] == 1, (x - G[:, 0]) / (G[:, 2] - G[:, 0]), np.where(G[:, 6] == 2, (z - G[:, 1]) / (G[:, 3] - G[:, 1]), 0.0)
        )
        h = G[:, 4] + (G[:, 5] - G[:, 4]) * np.clip(t, 0, 1)
        ok = (x >= G[:, 0]) & (x <= G[:, 2]) & (z >= G[:, 1]) & (z <= G[:, 3]) & (h <= y + up)
        return np.where(ok, h, -99.0).max(1)

    def ground1(self, x, y, z, up=0.55):
        best = -99.0
        for x0, z0, x1, z1, a, b, ax in self.G:
            if x0 <= x <= x1 and z0 <= z <= z1:
                h = a if ax == 0 else a + (b - a) * ((x - x0) / (x1 - x0) if ax == 1 else (z - z0) / (z1 - z0))
                if best < h <= y + up:
                    best = h
        return best

    def push(self, x, z, y, r, step=0.34, head=1.6, extra=()):
        """圆柱体与附近有向盒求穿透并推出；返回修正后坐标与是否接触"""
        hit = False
        for _ in range(4):
            moved = False
            for c, cs, sn in [
                (self.C[i], self.cs[i], self.sn[i]) for i in self.grid.get((int(x // CELL), int(z // CELL)), ())
            ] + list(extra):
                if c[5] > y + head or c[6] < y + step:
                    continue
                dx, dz = x - c[0], z - c[1]
                lx, lz = dx * cs - dz * sn, dx * sn + dz * cs
                hx, hz = c[2], c[3]
                qx, qz = min(max(lx, -hx), hx), min(max(lz, -hz), hz)
                ex, ez = lx - qx, lz - qz
                d2 = ex * ex + ez * ez
                if d2 >= r * r:
                    continue
                if d2 > 1e-10:
                    d = math.sqrt(d2)
                    k = (r - d) / d
                    ox, oz = ex * k, ez * k
                else:
                    a, b = hx + r - abs(lx), hz + r - abs(lz)
                    ox, oz = (math.copysign(a, lx), 0.0) if a < b else (0.0, math.copysign(b, lz))
                x += ox * cs + oz * sn
                z += -ox * sn + oz * cs
                moved = hit = True
            if not moved:
                break
        return x, z, hit

    def los(self, a, b, skip=0.25):
        """两点间是否无遮挡（盒体裁剪测试）"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        C = self.C
        L = np.hypot(d[0], d[2])
        near = np.nonzero(
            np.hypot(C[:, 0] - (a[0] + b[0]) / 2, C[:, 1] - (a[2] + b[2]) / 2) < L / 2 + np.hypot(C[:, 2], C[:, 3]) + 0.1
        )[0]
        for i in near:
            c, cs, sn = C[i], self.cs[i], self.sn[i]
            o = np.array([(a[0] - c[0]) * cs - (a[2] - c[1]) * sn, a[1], (a[0] - c[0]) * sn + (a[2] - c[1]) * cs])
            v = np.array([d[0] * cs - d[2] * sn, d[1], d[0] * sn + d[2] * cs])
            lo, hi = np.array([-c[2], c[5], -c[3]]), np.array([c[2], c[6], c[3]])
            v = np.where(np.abs(v) < 1e-9, 1e-9, v)
            t0, t1 = (lo - o) / v, (hi - o) / v
            n, f = np.minimum(t0, t1).max(), np.maximum(t0, t1).min()
            if n < f and f > 0.02 and n < 1 - skip / max(np.linalg.norm(d), 0.3):
                return False
        return True


def obb(x, z, hx, hz, yaw, y0=0.0, y1=2.0):
    return (np.array([x, z, hx, hz, yaw, y0, y1]), math.cos(yaw), math.sin(yaw))
