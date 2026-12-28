"""交通：红绿灯相位、车流(跟驰/停车/礼让)、空轨列车、低空飞车与无人机，以及它们的灯光"""

import math, random
import numpy as np
from engine.core.mathx import trs, rot_y
from engine.physics.world import obb

GREEN, YEL, RED = 16.0, 3.0, 2.0
HALF = GREEN + YEL + RED
CYCLE = HALF * 2
SIZE = dict(
    sedan=(0.98, 2.35),
    sport=(1.0, 2.25),
    van=(1.02, 2.5),
    taxi=(0.98, 2.35),
    police=(1.0, 2.4),
    truck=(1.25, 3.6),
    bike=(0.32, 1.05),
    av=(1.3, 3.2),
)
# 车道：轴, 横向坐标, 方向, 半程长度, 停止线[(位置, 信号组)]
LANES = [
    ("z", 1.75, -1, 160, [(10.2, 0), (64.6, 3), (-59.4, 2)]),
    ("z", 5.25, -1, 160, [(10.2, 0), (64.6, 3), (-59.4, 2)]),
    ("z", -1.75, 1, 160, [(-10.2, 0), (-64.6, 2), (59.4, 3)]),
    ("z", -5.25, 1, 160, [(-10.2, 0), (-64.6, 2), (59.4, 3)]),
    ("x", 2.5, 1, 100, [(-12.2, 1)]),
    ("x", -2.5, -1, 100, [(12.2, 1)]),
]
CGROUP = [0, 0, 1, 1, 3, 2]  # 斑马线编号 → 被横穿道路的信号组
COL = ["#7a0a18", "#10141c", "#c8ccd4", "#0a2a4a", "#3a1050", "#d0a010", "#0c3a2c", "#50545c", "#a03a08", "#1a1a1e"]
lin = lambda h: tuple(((int(h[i : i + 2], 16) / 255) ** 2.2) for i in (1, 3, 5))


class Car:
    """一辆行驶中的车"""

    def __init__(self, kind, lane, u, col, glow, rnd):
        self.kind, self.lane, self.u, self.col, self.glow = kind, lane, u, col, glow
        self.v = 8.0
        self.vmax = rnd.uniform(8.5, 11.5) * (0.8 if kind in ("truck", "van") else 1.15 if kind in ("sport", "bike") else 1.0)
        self.brake = 0.0
        self.wait = 0.0
        self.horn = 0.0
        self.off = rnd.uniform(-0.2, 0.2)
        self.hx, self.hz = SIZE[kind]
        self.id = rnd.random()
        self.pitch = 0.0
        self.blocker = False

    def place(self):
        ax, off, d = LANES[self.lane][:3]
        o = off + self.off
        if ax == "z":
            self.p = (o, self.u * d)
            self.yaw = 0.0 if d > 0 else math.pi
        else:
            self.p = (self.u * d, o)
            self.yaw = math.pi / 2 if d > 0 else -math.pi / 2
        return self


class Traffic:
    """红绿灯、车流与空中交通"""

    def __init__(self, seed=3, n=11):
        self.rnd = r = random.Random(seed)
        self.t = r.uniform(0, 8)
        self.cars = []
        kinds = [
            "taxi",
            "sedan",
            "sport",
            "van",
            "bike",
            "truck",
            "police",
            "sedan",
            "taxi",
            "bike",
            "sport",
            "van",
            "sedan",
            "bike",
        ]
        for i in range(n):
            k = kinds[i % len(kinds)]
            ln = [0, 2, 1, 3, 4, 5][i % 6]
            col = lin("#c89010") if k == "taxi" else lin("#c8ccd4") if k == "police" else lin(r.choice(COL))
            self.cars.append(
                Car(
                    k,
                    ln,
                    -140 + (i // 6) * 105 + r.uniform(0, 40),
                    col,
                    lin(r.choice(["#ff2070", "#20e0ff", "#a040ff", "#ffb020", "#30ff90"])),
                    r,
                ).place()
            )
        self.air = [
            dict(
                kind="av" if i % 3 else "drone",
                y=r.uniform(20, 44) if i % 3 else r.uniform(9, 15),
                x=r.choice([-3, 3, 0, -46, 30]),
                ax=r.choice("zzx"),
                v=r.uniform(12, 24) * r.choice([-1, 1]) * (1 if i % 3 else 0.3),
                u=r.uniform(-200, 200),
                col=lin(r.choice(COL)),
                glow=lin(r.choice(["#ff2070", "#20e0ff", "#ffb020"])),
                ph=r.random() * 9,
            )
            for i in range(8)
        ]
        self.train_t = 18.0
        self.train_u = None
        self.events = []
        self.box = []

    # 信号组：0 主街路口, 1 横街路口, 2/3 路段斑马线 → (绿, 黄, 剩余红灯时间)
    def phase(self, g):
        return (self.t + (0, HALF, 9.0, 27.0)[g]) % CYCLE

    def light(self, g):
        u, gr = self.phase(g), GREEN if g < 2 else 22.0
        return "g" if u < gr else "y" if u < gr + YEL else "r"

    def walk_left(self, cross):
        """横穿 cross 号斑马线的剩余安全时间；禁行时为负"""
        g = CGROUP[cross]
        u = self.phase(g)
        a = (GREEN if g < 2 else 22.0) + YEL + 1.0
        return CYCLE - 0.6 - u if u > a else -1.0

    def update(self, dt, peds, player=None):
        """peds: M×2 街面行人坐标；player: (x,z) 或 None"""
        self.t += dt
        self.events.clear()
        self.box = []
        for c in self.cars:
            ax, off, d, end, stops = LANES[c.lane]
            fr = c.u + c.hz
            gap, dv = 60.0, 0.0
            for o in self.cars:
                if o is not c and o.lane == c.lane:
                    g = o.u - o.hz - fr
                    if -2 < g < gap:
                        gap, dv = g, c.v - o.v
            for st, g in stops:
                li = self.light(g)
                q = st * d - fr
                if -0.5 < q < gap and (li == "r" or (li == "y" and q > c.v * c.v / 9)):
                    gap, dv = q, c.v
            c.blocker = False
            P = peds
            lat, lon = (P[:, 0] - off, P[:, 1] * d) if ax == "z" else (P[:, 1] - off, P[:, 0] * d)
            w = c.hx + 0.75
            m = (np.abs(lat) < w) & (lon > fr - 0.4) & (lon < fr + 22)
            if m.any():
                q = float((lon[m] - fr).min()) - 1.1
                if q < gap:
                    gap, dv, c.blocker = max(q, 0.02), c.v, True
            a0 = 2.2
            b0 = 3.4
            ss = 1.3 + max(0.0, c.v * 1.05 + c.v * dv / (2 * math.sqrt(a0 * b0)))
            ac = a0 * (1 - (c.v / c.vmax) ** 4 - (ss / max(gap, 0.15)) ** 2)
            ac = max(ac, -9.0)
            c.v = max(0.0, c.v + ac * dt)
            c.v = 0.0 if gap < 0.25 else c.v
            c.u += c.v * dt
            c.brake += ((1.0 if ac < -0.6 or c.v < 0.3 else 0.0) - c.brake) * min(1, dt * 10)
            c.pitch += (max(-0.02, min(0.03, -ac * 0.006)) - c.pitch) * min(1, dt * 5)
            c.wait = c.wait + dt if c.blocker and c.v < 0.3 else 0.0
            if c.wait > 2.5 and c.horn <= 0:
                self.events.append(("horn", c.p, c.kind))
                c.horn = 6.0
            c.horn -= dt
            if c.u > end and all(o is c or o.lane != c.lane or o.u > -end + 14 for o in self.cars):
                c.u = -end
                c.v = c.vmax * 0.8
            elif c.u > end + 8:
                c.v = 0.0
            c.place()
            self.box.append(obb(c.p[0], c.p[1], c.hx, c.hz, c.yaw, 0.0, 1.7 if c.kind != "truck" else 3.2))
        for a in self.air:
            a["u"] = (a["u"] + a["v"] * dt + 260) % 520 - 260
        self.train_t -= dt
        if self.train_t < 0 and self.train_u is None:
            self.train_u = -230.0
            self.events.append(("train", (-9.9, 0.0), ""))
        if self.train_u is not None:
            self.train_u += 21 * dt
            if self.train_u > 230:
                self.train_u = None
                self.train_t = self.rnd.uniform(28, 55)

    def draw(self, sc, eye, rail):
        t = self.t
        for c in self.cars:
            R = rot_y(c.yaw) @ np.array(
                [[1, 0, 0], [0, math.cos(c.pitch), -math.sin(c.pitch)], [0, math.sin(c.pitch), math.cos(c.pitch)]]
            )
            sc.models.append((c.kind, trs((c.p[0], 0.02, c.p[1]), R=R), c.col, c.glow))
            d = math.hypot(c.p[0] - eye[0], c.p[1] - eye[2])
            f = np.array([math.sin(c.yaw), 0, math.cos(c.yaw)])
            r = np.array([f[2], 0, -f[0]])
            p = np.array([c.p[0], 0.72, c.p[1]])
            if d < 95:
                h = p + f * (c.hz + 0.12)
                w = np.array([1.0, 0.93, 0.80]) * (34 if c.kind != "bike" else 20)
                dr = f * 0.985 + np.array([0, -0.17, 0])
                sc.lights.append([*h, 17.0, *w, 1.0, *dr, 0.80, 0.94, 0.0, 0.0, 0.0])
                b = p - f * (c.hz + 0.25)
                sc.lights.append(
                    [*b, 4.2, *(np.array([1.0, 0.06, 0.05]) * (1.0 + 2.6 * c.brake)), 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0]
                )
                if d < 60:
                    sc.lights.append([p[0], 0.22, p[2], 2.6, *(np.array(c.glow) * 1.6), 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])
            for k in ((-1, 1) if c.kind != "bike" else (0,)):
                q = p + f * (c.hz + 0.05) + r * k * c.hx * 0.72
                facing = float(np.dot(eye[[0, 2]] - q[[0, 2]], f[[0, 2]])) / max(d, 1)
                if facing > 0.1:
                    sc.sprites.append([*q, 0.42 + d * 0.010, 0.95, 0.90, 0.80, 1.0, 0, 0, min(facing, 1) * 0.75, 1.0])
                q = p - f * (c.hz + 0.05) + r * k * c.hx * 0.74
                if facing < -0.1:
                    sc.sprites.append(
                        [*q, 0.30 + d * 0.006, 1.0, 0.05, 0.06, 1.0, 0, 0, min(-facing, 1) * (0.35 + 0.5 * c.brake), 1.0]
                    )
            if c.kind == "police" and d < 90:
                k = int(t * 5) % 2
                q = p + np.array([0, 0.95, 0])
                cc = (1.0, 0.05, 0.08) if k else (0.08, 0.2, 1.0)
                sc.sprites.append([*(q + r * (0.4 if k else -0.4)), 0.9, *cc, 1.0, 0, 0, 0.9, 1.0])
                sc.lights.append([*q, 9.0, *(np.array(cc) * 9), 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])
        for a in self.air:
            z = a["ax"] == "z"
            p = np.array([a["x"], a["y"] + math.sin(t * 0.5 + a["ph"]) * 0.5, a["u"]] if z else [a["u"], a["y"], a["x"]])
            yw = (0 if a["v"] > 0 else math.pi) if z else math.copysign(math.pi / 2, a["v"])
            sc.models.append((a["kind"], trs(p, yw), a["col"], a["glow"]))
            bl = (t * 1.3 + a["ph"]) % 1 < 0.18
            sc.sprites.append(
                [
                    *(p - [0, 0.5, 0]),
                    1.6 if a["kind"] == "av" else 0.5,
                    *(a["glow"] if not bl else (1, 1, 1)),
                    1.0,
                    0,
                    0,
                    0.8,
                    1.0,
                ]
            )
        if self.train_u is not None:
            sc.models.append(("train", trs((rail[0], rail[1], self.train_u), 0.0), (0.12, 0.14, 0.18), (0.1, 0.7, 1.0)))
            sc.lights.append([rail[0], rail[1] - 1.5, self.train_u, 26.0, 6.0, 7.0, 9.0, 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])

    def signal_sprites(self, sc, signals):
        for g in signals:
            k = g["group"]
            p = np.array(g["head"])
            li = self.light(k)
            col, dy = dict(g=((0.05, 1.0, 0.45), -0.32), y=((1.0, 0.65, 0.05), 0.0), r=((1.0, 0.06, 0.06), 0.32))[li]
            f = np.array([0, 0, math.copysign(1, p[0])]) if k != 1 else np.array([-math.copysign(1, p[2]), 0, 0.0])
            q = p + (0, dy, 0) + f * 0.19
            sc.sprites.append([*q, 0.42, *col, 1.0, 0, 0, 1.0, 1.0])
            sc.lights.append([*(q + f * 0.3), 7.0, *(np.array(col) * 3.0), 0.0, 0, -1, 0, -1, 0, 0.0, 0.0, 0.0])
            w = self.walk_left(CGROUP.index(k))
            on = w > 0 and (w > 8 or (self.t * 2) % 1 < 0.6)
            q = np.array(g["ped"]) + np.array([math.sin(g["yaw"]), 0, math.cos(g["yaw"])]) * 0.02 + (0, -0.13 if on else 0.13, 0)
            sc.sprites.append([*q, 0.2, *((0.1, 1.0, 0.5) if on else (1.0, 0.08, 0.06)), 1.0, 0, 0, 0.9, 1.0])
