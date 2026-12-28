"""把模拟状态翻译成渲染场景：人物与道具、全息、车流、蒸汽/烟/水滴、手势特效、环境灯光变化"""

import math
import numpy as np
from engine.core.mathx import trs, norm, rot_y
from engine.gfx.renderer import CharDraw
from game.things import LAMPS

CY, MG, GR, AM = np.array((0.10, 0.85, 1.0)), np.array((1.0, 0.16, 0.70)), np.array((0.2, 1.0, 0.55)), np.array((1.0, 0.62, 0.18))


def basis(fwd):
    f = norm(fwd)
    r = norm(np.cross(f, (0, 1, 0)))
    return r, np.cross(r, f)


class Stage:
    """把模拟状态写成渲染器需要的场景描述"""

    def __init__(self, rend, info, crowd, traffic):
        self.r, self.info, self.cr, self.tr = rend, info, crowd, traffic
        self.meshes = [rend.assets.char(c) for c in crowd.ids]
        self.em = [dict(e, p=np.array(e["p"], float), lit=None) for e in info["emitters"]]
        self.vend = [q for q in info["spots"] if q["name"] == "vending"]
        self.vglow = np.zeros(len(self.vend))
        self.shard_fx = None
        self.power = 1.0
        self.ting = True
        self.duet = 0.0
        self.smokes = []

    def _light_at(self, p):
        """完整辐照度的彩色采样（粒子着色用）"""
        self.r._irr(p)
        a = self.r.assets
        L = getattr(self, "_full", None)
        if L is None:
            L = self._full = np.load(__import__("engine.gfx.assets", fromlist=["W"]).W + "/bake.npz")["full"][..., 0]
        g = np.clip((p - a.gi_lo) / a.gi_sz * np.array(L.shape[2::-1]), 0, np.array(L.shape[2::-1]) - 1).astype(int)
        return np.asarray(L[g[2], g[1], g[0]], float)

    def compose(self, sc, cam, t, dt, player=None, talk=None):
        cr, eye = self.cr, cam.eye
        sc.time, sc.dt = t, dt
        sc.chars, sc.models, sc.lights, sc.sprites, sc.holos, sc.lines = [], [], [], [], [], []
        sc.key = None
        r = cr.rig
        P = r.pos
        D = np.linalg.norm(P + (0, 1, 0) - eye, axis=1)
        front = (P + (0, 1, 0) - eye) @ cam.fwd > -2.5
        order = np.argsort(D)
        q = self.r.q
        tele = max(1.0, 1.05 / cam.fov)
        for i in order:
            n = cr.n[i]
            if n.id == "ting":
                continue
            if D[i] > 90 or (not front[i] and D[i] > 14) or len(sc.chars) >= 40:
                continue
            d = D[i] / tele
            lod = 0 if d < 6.5 else 1 if d < 17 else 2
            sc.chars.append(
                CharDraw(self.meshes[i], P[i].copy(), r.bones[i], r.morph[i], lod, 0.0 if self._roofed(P[i]) else 0.6, D[i] < 40)
            )
            if D[i] < 45:
                for name, side, mode, k in cr.act[i].props:
                    M = r.prop(i, side, mode)
                    M[:3, :3] *= k
                    sc.models.append(
                        (
                            name,
                            M,
                            (
                                (0.10, 0.12, 0.16)
                                if name != "umbrella"
                                else [(0.05, 0.06, 0.10), (0.30, 0.03, 0.10), (0.04, 0.16, 0.22), (0.24, 0.20, 0.05)][i % 4]
                            ),
                            cr.n[i].glow,
                        )
                    )
                    if name == "phone":
                        sc.lights.append([*M[:3, 3] + M[:3, 2] * 0.06, 1.3, 0.25, 0.55, 0.8, 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])
                    if name == "paperlamp":
                        sc.lights.append([*M[:3, 3] - (0, 0.22, 0), 3.4, 2.6, 1.3, 0.45, 0.0, 0, -1, 0, -1, 0, 1.0, 0.0, 0.0])
                self._fx(sc, i, cr.act[i], t, dt, D[i])
        self._ting(sc, t, D, talk)
        self.tr.draw(sc, eye, self.info["rail"])
        self.tr.signal_sprites(sc, self.info["signals"])
        self._emit(sc, eye, t)
        self._props(sc, eye, t, dt)
        if self.shard_fx:
            self._shard(sc, cam, t, dt)
        return sc

    def _roofed(self, p):
        a = self.r.assets
        x, z, w, h = a.hm_box
        i, j = int((p[2] - z) / h * a.hm.shape[0]), int((p[0] - x) / w * a.hm.shape[1])
        return p[1] < -1 or (0 <= i < a.hm.shape[0] and 0 <= j < a.hm.shape[1] and a.hm[i, j] > p[1] + 1.9)

    # ---------------------------------------------------------------- 手势与活动特效
    def _fx(self, sc, i, a, t, dt, d):
        r = self.cr.rig
        c = np.array(self.cr.n[i].glow)
        for fx in a.fx:
            k, e = fx[0], fx[1]
            if k == "smoke":
                h = r.head(i)
                f = np.array([math.sin(r.yaw[i]), 0, math.cos(r.yaw[i])])
                tip = r.prop(i, 1, "cig")[:3, 3]
                sc.sprites.append([*tip, 0.05 + 0.03 * fx[2], 1.0, 0.35, 0.08, 1.0, 0, 0, fx[2], 1.0])
                for j in range(3):
                    u = (t * 0.45 + j / 3 + i * 0.17) % 1
                    sc.sprites.append(
                        [
                            *(tip + (0.05 * math.sin(t + j) * u, 0.08 + u * 0.55, 0)),
                            0.05 + u * 0.14,
                            0.22,
                            0.23,
                            0.27,
                            0.0,
                            j * 2 + t * 0.3,
                            i + j,
                            0.30 * (1 - u) * min(1, u * 6),
                            1.3,
                        ]
                    )
                if e > 0.02:
                    for j in range(5):
                        u = (t * 0.55 + j / 5) % 1
                        sc.sprites.append(
                            [
                                *(h + f * (0.10 + u * 0.65) + (0, -0.03 + 0.22 * u * u, 0)),
                                0.06 + u * 0.24,
                                0.30,
                                0.31,
                                0.35,
                                0.0,
                                j * 1.7 + u * 2,
                                j * 3.1,
                                0.55 * e * (1 - u) * min(1, u * 8),
                                1.0,
                            ]
                        )
            elif k == "wrist" and e > 0.05:
                self._holo_panel(sc, r.P[i, r.hand[0]] + (0, 0.16, 0), r.head(i) - r.P[i, r.hand[0]], 0.17 * e, c, t, e, 3)
                sc.lights.append([*r.P[i, r.hand[0]] + (0, 0.15, 0), 1.6, *(c * 1.4 * e), 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])
            elif k == "panel" and e > 0.05:
                y = r.yaw[i]
                f = np.array([math.sin(y), 0, math.cos(y)])
                o = r.pos[i] + f * 0.62 + (0, 1.28, 0)
                self._holo_panel(sc, o, -f + (0, 0.15, 0), 0.30 * e, c, t, e, 6)
                sc.lights.append([*o, 2.0, *(c * 1.2 * e), 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])
            elif k == "scan" and e > 0.05 and self.r is not None:
                p0 = r.P[i, r.hand[1]]
                g = np.array(
                    sc.scan
                    if getattr(sc, "scan", None) is not None
                    else p0 + np.array([math.sin(r.yaw[i]), 0, math.cos(r.yaw[i])])
                )
                rr, uu = basis(g - p0)
                w = 0.34
                y = g + uu * (fx[2] * 0.32 - 0.1)
                for j in range(15):
                    q = y + rr * (w * (j / 7 - 1))
                    sc.lines += [[*p0, *c, 0.05 * e], [*q, *c, 0.55 * e]]
                sc.lines += [[*(y - rr * w), *c, 0.9 * e], [*(y + rr * w), *c, 0.9 * e]]
                sc.sprites.append([*p0, 0.22, *c, 1.0, 0, 0, 0.8 * e, 1.0])
            elif k == "servo" and e > 0.05:
                q = r.P[i, r.hand[1] - 2 if False else r.hand[1]]
                sc.sprites.append([*q, 0.14, *(c * 0.7), 1.0, t * 2, 0, 0.35 * e * (0.6 + 0.4 * math.sin(t * 21)), 1.0])
            elif k == "mask" and e > 0.05:
                q = r.head(i) + np.array([math.sin(r.yaw[i]), 0, math.cos(r.yaw[i])]) * 0.05 - (0, 0.16, 0)
                sc.sprites.append([*q, 0.16, *c, 1.0, 0, 0, 0.4 * e, 1.0])
            elif k == "glow":
                sc.sprites.append([*r.head(i), 0.5, *(c * 0.5), 1.0, 0, 0, 0.3 * e, 1.0])

    def _holo_panel(self, sc, o, nrm, w, c, t, a, rows):
        """悬浮全息面板：线框 + 跳动数据条"""
        rr, uu = basis(-np.asarray(nrm, float))
        h = w * 0.7
        v = [o - rr * w - uu * h, o + rr * w - uu * h, o + rr * w + uu * h, o - rr * w + uu * h]
        L = sc.lines
        for j in range(4):
            L += [[*v[j], *c, 0.9 * a], [*v[(j + 1) % 4], *c, 0.9 * a]]
        for j in range(rows * 2):
            y = -h * 0.75 + 1.5 * h * j / (rows * 2 - 1)
            x = w * (0.25 + 0.6 * abs(math.sin(j * 2.3 + math.floor(t * 5 + j) * 1.7)))
            q = o + uu * y - rr * w * 0.85
            L += [[*q, *c, 0.6 * a], [*(q + rr * x * 1.4), *c, 0.15 * a]]
        for j in range(24):
            a0, a1 = j / 24 * 6.283 + t, (j + 0.6) / 24 * 6.283 + t
            b = o + rr * w * 0.55 + uu * h * 0.2
            L += [
                [*(b + (rr * math.cos(a0) + uu * math.sin(a0)) * w * 0.30), *MG, 0.7 * a],
                [*(b + (rr * math.cos(a1) + uu * math.sin(a1)) * w * 0.30), *MG, 0.7 * a],
            ]
        sc.sprites.append([*o, w * 1.7, *(c * 0.25), 1.0, 0, 0, 0.35 * a, 1.0])

    def _ting(self, sc, t, D, talk):
        """广场全息台：「听」与环形声波"""
        i = self.cr.by["ting"].i
        r = self.cr.rig
        p = r.pos[i]
        near = D[i] < 75
        if not near:
            return
        dip = self.power
        col = (np.array([0.10, 0.62, 0.85]) * 1.05 if not self.duet else np.array([0.35, 0.60, 0.95]) * 1.2) * dip
        if self.ting:
            sc.holos.append(
                (CharDraw(self.meshes[i], p.copy(), r.bones[i], r.morph[i], 0 if D[i] < 14 else 1, 0.0, False), col, 1.0)
            )
            sc.sprites.append([*(p + (0, 0.95, 0)), 1.7, *(CY * 0.16 * dip), 1.0, 0, 0, 0.7, 1.4])
        sc.lights.append(
            [
                p[0],
                p[1] + 1.3,
                p[2],
                9.0,
                *(np.array([0.35, 2.2, 3.0]) * dip * (1 if self.ting else 0.3)),
                0.0,
                0,
                -1,
                0,
                -1,
                0,
                0.0,
                0.0,
                0.0,
            ]
        )
        for k in range(4):
            R = 1.05 + k * 0.22
            y = p[1] + 0.03 + (0.05 * k if self.ting else 0)
            a = (0.6 - k * 0.12) * dip
            for j in range(48):
                f = lambda j: (
                    lambda b: p
                    + np.array(
                        [
                            math.cos(b) * R,
                            y
                            - p[1]
                            + 0.06
                            * math.sin(b * (5 + k * 2) + t * (1.5 + k))
                            * (0.3 + (sc.pulse if hasattr(sc, "pulse") else 0) * 1.4),
                            math.sin(b) * R,
                        ]
                    )
                )(j / 48 * 6.28318)
                sc.lines += [[*f(j), *CY, a], [*f(j + 1), *CY, a]]
        if self.ting:
            for j in range(26):
                u = (t * 0.16 + j * 0.381966) % 1
                b = j * 2.39996
                R = 0.5 + 0.55 * ((j * 0.618) % 1)
                sc.sprites.append(
                    [
                        p[0] + math.cos(b + t * 0.1) * R,
                        p[1] + u * 2.6,
                        p[2] + math.sin(b + t * 0.1) * R,
                        0.022,
                        *(CY * 0.8),
                        2.0,
                        0,
                        0,
                        0.8 * math.sin(u * math.pi) * dip,
                        1.0,
                    ]
                )

    # ---------------------------------------------------------------- 环境粒子
    def _emit(self, sc, eye, t):
        wx, wz = sc.wind
        for k, e in enumerate(self.em):
            d = math.dist(eye, e["p"])
            if d > 48:
                continue
            if e["lit"] is None:
                L = self._light_at(e["p"] + (0, 0.8, 0))
                e["lit"] = np.minimum(L * 0.55 + 0.012, 0.9) * np.array(e["col"])
            if e["kind"] == "steam":
                z = e["size"]
                n = 9 if d < 24 else 5
                for j in range(n):
                    v = (t * 0.16 * e["rate"] + j / n + k * 0.37) % 1
                    h = v * 2.5 * z
                    sc.sprites.append(
                        [
                            e["p"][0] + wx * h * 0.7 + 0.22 * z * math.sin(v * 5 + j * 2 + k),
                            e["p"][1] + 0.1 + h,
                            e["p"][2] + wz * h * 0.7 + 0.22 * z * math.cos(v * 4 + j),
                            (0.22 + v * 0.75) * z,
                            *e["lit"],
                            0.0,
                            j * 2.1 + t * 0.12,
                            j * 1.7 + k,
                            0.62 * math.sin(math.pi * v**0.55) * (1 - v * 0.45),
                            1.15,
                        ]
                    )
            elif e["kind"] == "drip":
                for j in range(3):
                    v = (t * 0.7 + j / 3) % 1
                    sc.sprites.append(
                        [e["p"][0] + 0.2 * j, e["p"][1] - v * v * 3, e["p"][2], 0.014, 0.5, 0.6, 0.7, 2.0, 0, 0, 0.7, 3.0]
                    )
            elif e["kind"] == "lamp" and d < 34:
                sc.sprites.append([*e["p"], 0.5 * e["size"], *(np.array(e["col"]) * 0.5), 1.0, 0, 0, 0.5, 1.0])

    def _props(self, sc, eye, t, dt):
        """高架桥下的纸灯、售货机掉落时的高亮"""
        if math.dist(eye, (-9.6, 1, -79.4)) < 60:
            for k, p in enumerate(LAMPS):
                sc.models.append(("paperlamp", trs((p[0], p[1] + 0.62, p[2]), k * 0.9, 0.82), (0.5, 0.3, 0.1), (1.0, 0.55, 0.18)))
                sc.sprites.append(
                    [p[0], p[1] + 0.28, p[2], 0.34, 1.0, 0.55, 0.18, 1.0, 0, 0, 0.45 + 0.1 * math.sin(t * 7 + k * 3), 1.0]
                )
            for k in (1, 4, 7, 10):
                sc.lights.append(
                    [LAMPS[k][0], 0.55, LAMPS[k][2] + 0.1, 3.2, 1.9, 0.95, 0.30, 0.0, 0, -1, 0, -1, 0, 1.0, 0.0, 0.0]
                )
        for k in np.nonzero(self.vglow > 0.01)[0]:
            q = self.vend[k]
            f = np.array([math.sin(q["yaw"]), 0, math.cos(q["yaw"])])
            p = np.array(q["p"]) + f * 0.4 + (0, 0.5, 0)
            sc.sprites.append([*p, 1.3, 1.0, 0.7, 0.3, 1.0, 0, 0, self.vglow[k], 1.0])
            sc.lights.append([*p, 3.0, *(np.array([3.0, 2.0, 0.9]) * self.vglow[k]), 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])
        self.vglow *= math.exp(-dt * 1.4)

    def _shard(self, sc, cam, t, dt):
        """获得声片：芯片在画面右侧空处展开成声波环，不压住正在说话的人"""
        f = self.shard_fx
        f["t"] += dt
        u = f["t"] / f["d"]
        if u >= 1:
            self.shard_fx = None
            return
        e = min(1, u * 6) * min(1, (1 - u) * 4)
        r, up = basis(cam.fwd)
        w = 1.15 * math.tan(cam.fov / 2) * 1.78  # 该距离处画面的半宽
        o = cam.eye + cam.fwd * 1.15 + up * 0.02 * w * math.sin(t * 1.5) + r * 0.27 * w
        a = t * 1.6
        M = trs(
            o,
            R=np.stack([r * math.cos(a) + cam.fwd * math.sin(a), up, cam.fwd * math.cos(a) - r * math.sin(a)], 1) * (1.6 * w * e),
        )
        sc.models.append(("chip", M, (0.05, 0.08, 0.1), (0.2, 0.9, 1.0)))
        sc.sprites.append([*o, 0.36 * w * e, *(CY * 0.5), 1.0, 0, 0, 0.7 * e, 1.0])
        lv = f.get("lv", 0.5)
        for j in range(3):
            R = (0.13 + 0.035 * j) * w * (1 + 0.10 * math.sin(t * 3 + j))
            c = np.array((CY, MG, CY)[j]) * 5
            for i in range(60):
                g = lambda i: (
                    lambda b: o
                    + (r * math.cos(b) + up * math.sin(b))
                    * (R + 0.018 * w * (0.2 + lv) * math.sin(b * (7 + 4 * j) + t * (6 - 3 * j)))
                )(i / 60 * 6.28318)
                sc.lines += [[*g(i), *c, 0.8 * e], [*g(i + 1), *c, 0.8 * e]]
