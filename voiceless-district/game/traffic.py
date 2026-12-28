"""交通：红绿灯相位、车流(跟驰/停车/礼让)、空轨列车、低空飞车与无人机，以及它们的灯光"""
import math, random
import numpy as np
from engine.core.mathx import trs, rot_y
from engine.physics.world import obb

GREEN, YEL, RED = 16., 3., 2.; HALF = GREEN + YEL + RED; CYCLE = HALF * 2
SIZE = dict(sedan=(.98, 2.35), sport=(1.0, 2.25), van=(1.02, 2.5), taxi=(.98, 2.35), police=(1.0, 2.4), truck=(1.25, 3.6), bike=(.32, 1.05), av=(1.3, 3.2))
# 车道：轴, 横向坐标, 方向, 半程长度, 停止线[(位置, 信号组)]
LANES = [("z", 1.75, -1, 160, [(10.2, 0), (64.6, 3), (-59.4, 2)]), ("z", 5.25, -1, 160, [(10.2, 0), (64.6, 3), (-59.4, 2)]), ("z", -1.75, 1, 160, [(-10.2, 0), (-64.6, 2), (59.4, 3)]), ("z", -5.25, 1, 160, [(-10.2, 0), (-64.6, 2), (59.4, 3)]), ("x", 2.5, 1, 100, [(-12.2, 1)]), ("x", -2.5, -1, 100, [(12.2, 1)])]
CGROUP = [0, 0, 1, 1, 3, 2]                                       # 斑马线编号 → 被横穿道路的信号组
COL = ["#7a0a18", "#10141c", "#c8ccd4", "#0a2a4a", "#3a1050", "#d0a010", "#0c3a2c", "#50545c", "#a03a08", "#1a1a1e"]
lin = lambda h: tuple(((int(h[i:i + 2], 16) / 255) ** 2.2) for i in (1, 3, 5))


class Car:
    def __init__(s, kind, lane, u, col, glow, rnd): s.kind, s.lane, s.u, s.col, s.glow = kind, lane, u, col, glow; s.v = 8.; s.vmax = rnd.uniform(8.5, 11.5) * (.8 if kind in ("truck", "van") else 1.15 if kind in ("sport", "bike") else 1.); s.brake = 0.; s.wait = 0.; s.horn = 0.; s.off = rnd.uniform(-.2, .2); s.hx, s.hz = SIZE[kind]; s.id = rnd.random(); s.pitch = 0.; s.blocker = False

    def place(s):
        ax, off, d = LANES[s.lane][:3]; o = off + s.off
        if ax == "z": s.p = (o, s.u * d); s.yaw = 0. if d > 0 else math.pi
        else: s.p = (s.u * d, o); s.yaw = math.pi / 2 if d > 0 else -math.pi / 2
        return s


class Traffic:
    def __init__(s, seed=3, n=11):
        s.rnd = r = random.Random(seed); s.t = r.uniform(0, 8); s.cars = []; kinds = ["taxi", "sedan", "sport", "van", "bike", "truck", "police", "sedan", "taxi", "bike", "sport", "van", "sedan", "bike"]
        for i in range(n): k = kinds[i % len(kinds)]; ln = [0, 2, 1, 3, 4, 5][i % 6]; col = lin("#c89010") if k == "taxi" else lin("#c8ccd4") if k == "police" else lin(r.choice(COL)); s.cars.append(Car(k, ln, -140 + (i // 6) * 105 + r.uniform(0, 40), col, lin(r.choice(["#ff2070", "#20e0ff", "#a040ff", "#ffb020", "#30ff90"])), r).place())
        s.air = [dict(kind="av" if i % 3 else "drone", y=r.uniform(20, 44) if i % 3 else r.uniform(9, 15), x=r.choice([-3, 3, 0, -46, 30]), ax=r.choice("zzx"), v=r.uniform(12, 24) * r.choice([-1, 1]) * (1 if i % 3 else .3), u=r.uniform(-200, 200), col=lin(r.choice(COL)), glow=lin(r.choice(["#ff2070", "#20e0ff", "#ffb020"])), ph=r.random() * 9) for i in range(8)]; s.train_t = 18.; s.train_u = None; s.events = []; s.box = []

    # 信号组：0 主街路口, 1 横街路口, 2/3 路段斑马线 → (绿, 黄, 剩余红灯时间)
    def phase(s, g): return (s.t + (0, HALF, 9., 27.)[g]) % CYCLE
    def light(s, g): u, gr = s.phase(g), GREEN if g < 2 else 22.; return "g" if u < gr else "y" if u < gr + YEL else "r"
    def walk_left(s, cross):
        """横穿 cross 号斑马线的剩余安全时间；禁行时为负"""
        g = CGROUP[cross]; u = s.phase(g); a = (GREEN if g < 2 else 22.) + YEL + 1.; return CYCLE - .6 - u if u > a else -1.

    def update(s, dt, peds, player=None):
        """peds: M×2 街面行人坐标；player: (x,z) 或 None"""
        s.t += dt; s.events.clear(); s.box = []
        for c in s.cars:
            ax, off, d, end, stops = LANES[c.lane]; fr = c.u + c.hz; gap, dv = 60., 0.
            for o in s.cars:
                if o is not c and o.lane == c.lane:
                    g = o.u - o.hz - fr
                    if -2 < g < gap: gap, dv = g, c.v - o.v
            for st, g in stops:
                li = s.light(g)
                q = st * d - fr
                if -.5 < q < gap and (li == "r" or (li == "y" and q > c.v * c.v / 9)): gap, dv = q, c.v
            c.blocker = False; P = peds; lat, lon = (P[:, 0] - off, P[:, 1] * d) if ax == "z" else (P[:, 1] - off, P[:, 0] * d)
            w = c.hx + .75; m = (np.abs(lat) < w) & (lon > fr - .4) & (lon < fr + 22)
            if m.any():
                q = float((lon[m] - fr).min()) - 1.1
                if q < gap: gap, dv, c.blocker = max(q, .02), c.v, True
            a0 = 2.2; b0 = 3.4; ss = 1.3 + max(0., c.v * 1.05 + c.v * dv / (2 * math.sqrt(a0 * b0))); ac = a0 * (1 - (c.v / c.vmax) ** 4 - (ss / max(gap, .15)) ** 2); ac = max(ac, -9.); c.v = max(0., c.v + ac * dt); c.v = 0. if gap < .25 else c.v; c.u += c.v * dt; c.brake += ((1. if ac < -.6 or c.v < .3 else 0.) - c.brake) * min(1, dt * 10); c.pitch += (max(-.02, min(.03, -ac * .006)) - c.pitch) * min(1, dt * 5)
            c.wait = c.wait + dt if c.blocker and c.v < .3 else 0.
            if c.wait > 2.5 and c.horn <= 0: s.events.append(("horn", c.p, c.kind)); c.horn = 6.
            c.horn -= dt
            if c.u > end and all(o is c or o.lane != c.lane or o.u > -end + 14 for o in s.cars): c.u = -end; c.v = c.vmax * .8
            elif c.u > end + 8: c.v = 0.
            c.place(); s.box.append(obb(c.p[0], c.p[1], c.hx, c.hz, c.yaw, 0., 1.7 if c.kind != "truck" else 3.2))
        for a in s.air: a["u"] = (a["u"] + a["v"] * dt + 260) % 520 - 260
        s.train_t -= dt
        if s.train_t < 0 and s.train_u is None: s.train_u = -230.; s.events.append(("train", (-9.9, 0.), ""))
        if s.train_u is not None:
            s.train_u += 21 * dt
            if s.train_u > 230: s.train_u = None; s.train_t = s.rnd.uniform(28, 55)

    def draw(s, sc, eye, rail):
        t = s.t
        for c in s.cars:
            R = rot_y(c.yaw) @ np.array([[1, 0, 0], [0, math.cos(c.pitch), -math.sin(c.pitch)], [0, math.sin(c.pitch), math.cos(c.pitch)]]); sc.models.append((c.kind, trs((c.p[0], .02, c.p[1]), R=R), c.col, c.glow)); d = math.hypot(c.p[0] - eye[0], c.p[1] - eye[2]); f = np.array([math.sin(c.yaw), 0, math.cos(c.yaw)]); r = np.array([f[2], 0, -f[0]]); p = np.array([c.p[0], .72, c.p[1]])
            if d < 95:
                h = p + f * (c.hz + .12); w = np.array([1., .93, .80]) * (34 if c.kind != "bike" else 20); dr = f * .985 + np.array([0, -.17, 0]); sc.lights.append([*h, 17., *w, 1., *dr, .80, .94, 0., 0., 0.])
                b = p - f * (c.hz + .25); sc.lights.append([*b, 4.2, *(np.array([1., .06, .05]) * (1.0 + 2.6 * c.brake)), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
                if d < 60: sc.lights.append([p[0], .22, p[2], 2.6, *(np.array(c.glow) * 1.6), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
            for k in ((-1, 1) if c.kind != "bike" else (0,)):
                q = p + f * (c.hz + .05) + r * k * c.hx * .72; facing = float(np.dot(eye[[0, 2]] - q[[0, 2]], f[[0, 2]])) / max(d, 1)
                if facing > .1: sc.sprites.append([*q, .42 + d * .010, .95, .90, .80, 1., 0, 0, min(facing, 1) * .75, 1.])
                q = p - f * (c.hz + .05) + r * k * c.hx * .74
                if facing < -.1: sc.sprites.append([*q, .30 + d * .006, 1., .05, .06, 1., 0, 0, min(-facing, 1) * (.35 + .5 * c.brake), 1.])
            if c.kind == "police" and d < 90: k = int(t * 5) % 2; q = p + np.array([0, .95, 0]); cc = (1., .05, .08) if k else (.08, .2, 1.); sc.sprites.append([*(q + r * (.4 if k else -.4)), .9, *cc, 1., 0, 0, .9, 1.]); sc.lights.append([*q, 9., *(np.array(cc) * 9), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
        for a in s.air:
            z = a["ax"] == "z"; p = np.array([a["x"], a["y"] + math.sin(t * .5 + a["ph"]) * .5, a["u"]] if z else [a["u"], a["y"], a["x"]]); yw = (0 if a["v"] > 0 else math.pi) if z else math.copysign(math.pi / 2, a["v"]); sc.models.append((a["kind"], trs(p, yw), a["col"], a["glow"])); bl = (t * 1.3 + a["ph"]) % 1 < .18; sc.sprites.append([*(p - [0, .5, 0]), 1.6 if a["kind"] == "av" else .5, *(a["glow"] if not bl else (1, 1, 1)), 1., 0, 0, .8, 1.])
        if s.train_u is not None:
            sc.models.append(("train", trs((rail[0], rail[1], s.train_u), 0.), (.12, .14, .18), (.1, .7, 1.))); sc.lights.append([rail[0], rail[1] - 1.5, s.train_u, 26., 6., 7., 9., 0., 0, -1, 0, -1, 0, 0., 0., 0.])

    def signal_sprites(s, sc, signals):
        for g in signals:
            k = g["group"]; p = np.array(g["head"]); li = s.light(k); col, dy = dict(g=((.05, 1., .45), -.32), y=((1., .65, .05), 0.), r=((1., .06, .06), .32))[li]; f = np.array([0, 0, math.copysign(1, p[0])]) if k != 1 else np.array([-math.copysign(1, p[2]), 0, 0.]); q = p + (0, dy, 0) + f * .19; sc.sprites.append([*q, .42, *col, 1., 0, 0, 1., 1.]); sc.lights.append([*(q + f * .3), 7., *(np.array(col) * 3.), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
            w = s.walk_left(CGROUP.index(k)); on = w > 0 and (w > 8 or (s.t * 2) % 1 < .6); q = np.array(g["ped"]) + np.array([math.sin(g["yaw"]), 0, math.cos(g["yaw"])]) * .02 + (0, -.13 if on else .13, 0); sc.sprites.append([*q, .2, *((.1, 1., .5) if on else (1., .08, .06)), 1., 0, 0, .9, 1.])
