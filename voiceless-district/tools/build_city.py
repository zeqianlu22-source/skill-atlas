"""生成第七区「失声区」的全部静态几何、灯光、碰撞体、发射器与落脚点。
坐标：x 东，y 上，z 南（北为 -z），单位米。输出 assets/world/{city.npz, city.json, models.npz}"""

import json, os, sys, time
import numpy as np
from meshkit import *
from citykit import *
import citymodels as CM

b = Mesh(MATS)
G = Mesh(MATS)  # 不透明 / 玻璃
R = np.random.default_rng(2091)
SPOTS, GROUND, ZONES, ROOFS = [], [], [], []


def spot(m, name, p, yaw, kind="stand", h=0.0):
    """供 NPC 使用的落脚点；yaw 为面朝方向（局部 +Z 朝向的世界角度）"""
    w = m.w(p)
    base = np.arctan2(m.R[0, 2], m.R[2, 2])
    SPOTS.append(dict(name=name, p=[round(float(x), 3) for x in w], yaw=round(float(base + yaw), 4), kind=kind, h=h))


def glassq(p, col=(0.6, 0.8, 0.85), a=0.10):
    G.push((0, 0, 0))
    G.stack[-1] = b.stack[-1]
    G.quad(p, "carglass", col, a, two=False)
    G.stack.pop()


# ================================================================ 地面
def ground(x0, z0, x1, z1, y, mat, tint=(1, 1, 1), walk=True, kind="flat", y1=None):
    nx, nz = max(1, int(np.ceil((x1 - x0) / 20))), max(1, int(np.ceil((z1 - z0) / 20)))
    for i in range(nx):
        for j in range(nz):
            a, c = x0 + (x1 - x0) * i / nx, x0 + (x1 - x0) * (i + 1) / nx
            d, e = z0 + (z1 - z0) * j / nz, z0 + (z1 - z0) * (j + 1) / nz
            p = np.array([(a, y, e), (c, y, e), (c, y, d), (a, y, d)])
            b.quad(p, mat, tint, uv=p[:, [0, 2]] * [1, -1])
    if walk:
        GROUND.append([x0, z0, x1, z1, y, y, 0])


def kerb(x0, z0, x1, z1):
    """路缘石：沿 x 或 z 方向的一条"""
    L = max(abs(x1 - x0), abs(z1 - z0))
    n = int(np.ceil(L / 2.0))
    for i in range(n):
        a, c = np.array([x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n]), np.array(
            [x0 + (x1 - x0) * (i + 1) / n, z0 + (z1 - z0) * (i + 1) / n]
        )
        lo = np.minimum(a, c)
        hi = np.maximum(a, c)
        ax = 0 if abs(x1 - x0) < 1e-6 else 1
        lo[ax] -= 0.10
        hi[ax] += 0.10
        lo[1 - ax] += 0.006
        hi[1 - ax] -= 0.006
        b.bbox((lo[0], -0.05, lo[1]), (hi[0], 0.158, hi[1]), "concrete", (0.52, 0.52, 0.53), 0.03)


MAINL, CROSSL = 170, 110
ground(-7, -MAINL, 7, MAINL, 0, "asphalt")
ground(-CROSSL, -5, -7, 5, 0, "asphalt")
ground(7, -5, CROSSL, 5, 0, "asphalt")
# 人行道（西侧南段为地下通道楼梯留洞：x -12..-9.4, z 28..38）
P = "pave"
H = 0.15
for z0, z1 in ((-MAINL, -84), (-84, -74), (-74, -5), (5, 28), (38, 74), (74, MAINL)):
    ground(-12.5, z0, -7, z1, H, P)
ground(-9.4, 28, -7, 38, H, P)
ground(-12.5, 28, -12.0, 38, H, P)
for z0, z1 in ((-MAINL, -84), (-84, -74), (-74, -5), (5, 9), (52, 74), (74, MAINL)):
    ground(7, z0, 12.5, z1, H, P)
ground(7, 9, 12.5, 52, H, P)
for x0, x1 in ((-CROSSL, -12.5), (12.5, CROSSL)):
    ground(x0, -9, x1, -5, H, P)
    ground(x0, 5, x1, 9, H, P)
S = "slab"
ground(-50, -74, -42, -9, H, S)
ground(-50, 9, -42, 74, H, S)
ground(-42, -74, -12.5, -66, H, S)
ground(-42, 66, -12.5, 74, H, S)
ground(12.5, 9, 56, 38, H, S, (1.1, 1.1, 1.15))
ground(12.5, 42, 56, 52, H, S, (1.1, 1.1, 1.15))
ground(21, 38, 56, 42, H, S, (1.1, 1.1, 1.15))  # 广场，东侧出口楼梯洞 x 12.5..21 z 38..42
ground(-60, -84, -12.5, -74, H, "concrete", (0.5, 0.5, 0.5))
ground(12.5, -84, 60, -66, H, "concrete", (0.5, 0.5, 0.5))  # 高架桥下
for sx in (-1, 1):
    for z0, z1 in ((-MAINL, -9), (9, MAINL)):
        kerb(sx * 7, z0, sx * 7, z1)
    for z in (-5, 5):
        kerb(sx * 11, z, sx * CROSSL, z)
    for sz in (-1, 1):  # 路口圆角
        c = np.array([sx * 11, sz * 9])
        th = np.linspace(0, np.pi / 2, 7)
        q = [c - [sx * 4 * np.cos(t), sz * 4 * np.sin(t)] for t in th]
        for u, v in zip(q[:-1], q[1:]):
            b.quad(
                [(u[0], 0.152, u[1]), (v[0], 0.152, v[1]), (c[0], 0.152, c[1]), (c[0], 0.152, c[1])][
                    :: (1 if sx * sz > 0 else -1)
                ],
                "pave",
                uv=[[u[0], -u[1]], [v[0], -v[1]], [c[0], -c[1]], [c[0], -c[1]]][:: (1 if sx * sz > 0 else -1)],
            )
            b.tube([(u[0], 0.07, u[1]), (v[0], 0.07, v[1])], 0.10, "concrete", (0.5, 0.5, 0.5), 6)


# ---- 标线
def mark(x0, z0, x1, z1, col=(0.75, 0.75, 0.72), a=1.0):
    p = np.array([(x0, 0.006, z1), (x1, 0.006, z1), (x1, 0.006, z0), (x0, 0.006, z0)])
    b.quad(p, "mark", col, a, uv=p[:, [0, 2]])


def crosswalk_x(z, w=4.0):  # 横穿主街
    for i in range(14):
        x = -6.65 + i * 1.0
        mark(x, z - w / 2, x + 0.52, z + w / 2)


def crosswalk_z(x, w=4.0):  # 横穿横街
    for i in range(10):
        z = -4.75 + i * 1.0
        mark(x - w / 2, z, x + w / 2, z + 0.52)


CW = dict(x=[-7.2, 7.2, 62, -62], z=[-9.3, 9.3])
for z in (-7.4, 7.4, 62, -62):
    crosswalk_x(z, 3.4)
for x in (-9.4, 9.4):
    crosswalk_z(x, 3.4)
for s in (-1, 1):
    for z in np.arange(12, 168, 6.0):
        if abs(abs(z) - 62) > 5:
            [mark(x - 0.06, s * z - 1.4, x + 0.06, s * z + 1.4) for x in (-3.5, 3.5)]
    for z0, z1 in ((11, 58.5), (65.5, 168)):
        lo, hi = sorted((s * z0, s * z1))
        [mark(x - 0.06, lo, x + 0.06, hi, (0.75, 0.50, 0.06)) for x in (-0.14, 0.14)]
        [mark(x - 0.06, lo, x + 0.06, hi, (0.6, 0.6, 0.58)) for x in (-6.6, 6.6)]
    for x in np.arange(14, 108, 6.0):
        mark(s * x - 1.4, -0.06, s * x + 1.4, 0.06)
    mark(0.2 if s > 0 else -6.6, s * 10.2 - 0.15, 6.6 if s > 0 else -0.2, s * 10.2 + 0.15)
    mark(0.2 if s < 0 else -6.6, s * 59.4 - 0.15, 6.6 if s < 0 else -0.2, s * 59.4 + 0.15)
    mark(0.2 if s > 0 else -6.6, s * 64.6 - 0.15, 6.6 if s > 0 else -0.2, s * 64.6 + 0.15)
    mark(s * 12.2 - 0.15, -4.7 if s > 0 else 0.1, s * 12.2 + 0.15, -0.1 if s > 0 else 4.7)
for x, z in ((-2, -20), (3.4, 24), (-4, 47), (2, -44), (4.5, -86), (-3, 84), (1.5, 100), (-24, 1.5), (30, -2)):
    b.push((x, 0, z))
    manhole(b, abs(z) < 90 and x != 30)
    b.stack.pop()
for x, z in ((-46, -30), (-46, 28), (-46, -58), (-30, 70), (24, 30)):
    b.push((x, H, z))
    manhole(b, True)
    b.stack.pop()


# ================================================================ 建筑
YAW = dict(N=np.pi, S=0.0, E=np.pi / 2, W=-np.pi / 2)
DOORS = []


def sideframe(x0, z0, x1, z1, s):
    return {
        "S": ((x0, 0, z1), x1 - x0, z1 - z0),
        "N": ((x1, 0, z0), x1 - x0, z1 - z0),
        "E": ((x1, 0, z1), z1 - z0, x1 - x0),
        "W": ((x0, 0, z0), z1 - z0, x1 - x0),
    }[s]


STY = dict(tenement=facade_tenement, glass=facade_glass, mega=facade_mega, capsule=facade_capsule, indus=facade_indus)


def lot(x0, z0, x1, z1, h, style, sides, fronts=None, room=None, gh=4.2, seed=0, base=H, roof=True, **kw):
    """一栋楼：sides 为需要做立面的方向；fronts[side] = [(宽度权重, 店面类型, 招牌, 霓虹色)]；room = (side, u0, u1, depth, 室内函数)"""
    r = np.random.default_rng(int(abs(x0 * 13 + z0 * 7)) + seed)
    wall = {"tenement": kw.get("wall", "plaster"), "brick": "brick"}.get(style, "greeble")
    f = STY[style]
    # 主体
    for s in "NSEW":
        o, w, D = sideframe(x0, z0, x1, z1, s)
        b.push((o[0], base, o[2]), YAW[s])
        if s in sides:
            f(b, w, gh, h, r, plain=False, **{k: v for k, v in kw.items() if k != "extras"})
            fr = (fronts or {}).get(s)
            if fr is None:
                fr = [
                    (1, r.choice(["wall", "shutter", "door", "grille", "glass"]), None, None) for _ in range(max(1, int(w / 5)))
                ]
            tot = sum(q[0] for q in fr)
            x = 0
            for wt, kind, sg, gl in fr:
                ww = w * wt / tot
                if kind != "room":
                    shopfront(b, x, x + ww, gh, kind, r, sg, gl)
                elif sg:
                    sc = min(1, (ww - 0.3) / SG[sg]["w"])
                    sign_flat(b, sg, x + ww / 2, 3.42 + SG[sg]["h"] * sc / 2, 0.0, sc)
                if kind == "door":
                    DOORS.append(b.w((x + ww / 2, 0, 0.4)).tolist())
                x += ww
            b.box((-0.02, gh - 0.10, 0.0), (w + 0.02, gh + 0.14, 0.16), "concrete", (0.3, 0.3, 0.31), faces="yYZxX")
        else:
            b.quad(
                [(0, 0, 0), (w, 0, 0), (w, h, 0), (0, h, 0)],
                wall if style in ("tenement", "indus") else "precast",
                (0.32, 0.32, 0.33),
            )
        b.stack.pop()
    b.box((x0 + 0.02, h + base - 0.4, z0 + 0.02), (x1 - 0.02, h + base, z1 - 0.02), "concrete", (0.25, 0.25, 0.25), faces="Y")
    if roof:
        for s in sides:
            o, w, D = sideframe(x0, z0, x1, z1, s)
            b.push((o[0], base, o[2]), YAW[s])
            b.box((0, h - 0.1, -0.25), (w, h + 1.0, 0.06), "concrete", (0.32, 0.32, 0.33), faces="xXYzZ")
            b.stack.pop()
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        b.push((0, base + h, 0))
        for _ in range(3):
            px, pz = r.uniform(x0 + 2, x1 - 2), r.uniform(z0 + 2, z1 - 2)
            q = r.random()
            (
                b.bbox((px - 1, 0, pz - 0.8), (px + 1, 1.6, pz + 0.8), "rust", (0.5, 0.5, 0.5))
                if q < 0.4
                else (
                    b.lathe([(1.2, 0.8), (1.25, 0.85), (1.25, 2.8), (0, 3.5)], (px, 0, pz), "rust", (0.45, 0.4, 0.36), 14)
                    if q < 0.7
                    else b.tube([(px, 0, pz), (px, r.uniform(5, 11), pz)], 0.06, "metal", (0.2, 0.2, 0.2), 6)
                )
            )
        px, pz = x0 + 1 if x0 > 0 else x1 - 1, cz
        b.tube([(px, 0, pz), (px, 8, pz)], 0.07, "metal", (0.2, 0.2, 0.2), 6)
        b.cbox((px, 8.1, pz), (0.22, 0.22, 0.22), "glow", RD, 1.0)
        b.stack.pop()
    # 碰撞与室内
    if room:
        s, u0, u1, dep, fn = room
        o, w, D = sideframe(x0, z0, x1, z1, s)
        b.push((o[0], base, o[2]), YAW[s])
        if u0 > 0.05:
            b.collide((0, 0, -D), (u0, h, 0))
        if u1 < w - 0.05:
            b.collide((u1, 0, -D), (w, h, 0))
        b.collide((u0, 0, -D), (u1, h, -dep))
        p0, p1 = b.w((u0, 0, 0)), b.w((u1, 0, -dep))
        GROUND.append([min(p0[0], p1[0]), min(p0[2], p1[2]), max(p0[0], p1[0]), max(p0[2], p1[2]), base, base, 0])
        ROOFS.append([min(p0[0], p1[0]), min(p0[2], p1[2]), max(p0[0], p1[0]), max(p0[2], p1[2]), base + gh])
        fn(b, u0, u1, dep, gh, r)
        b.stack.pop()
        assert len(b.stack) == 1, fn.__name__
    else:
        b.push(((x0 + x1) / 2, base, (z0 + z1) / 2))
        b.collide((-(x1 - x0) / 2, 0, -(z1 - z0) / 2), ((x1 - x0) / 2, h, (z1 - z0) / 2))
        b.stack.pop()


def shell(b, u0, u1, dep, h, wall, floor, tint=(0.6, 0.6, 0.6), ftint=(0.7, 0.7, 0.7), ceil=(0.12, 0.12, 0.13), top=3.4):
    """室内盒体"""
    b.quad(
        [(u0, 0.012, 0), (u1, 0.012, 0), (u1, 0.012, -dep), (u0, 0.012, -dep)],
        floor,
        ftint,
        uv=np.array([(u0, 0), (u1, 0), (u1, dep), (u0, dep)]),
    )
    b.quad([(u0, top, -dep), (u1, top, -dep), (u1, top, 0), (u0, top, 0)], "panel", ceil)
    b.quad([(u0, 0, -dep), (u1, 0, -dep), (u1, top, -dep), (u0, top, -dep)], wall, tint)
    b.quad([(u0, 0, 0), (u0, 0, -dep), (u0, top, -dep), (u0, top, 0)], wall, tint)
    b.quad([(u1, 0, -dep), (u1, 0, 0), (u1, top, 0), (u1, top, -dep)], wall, tint)
    b.box((u0, top, -0.3), (u1, h, 0), "panel", (0.16, 0.16, 0.18), faces="yZ")


def bottles(b, x0, x1, y, z, r, n):
    pal = ["#204a18", "#5a2a08", "#183a5a", "#6a6a60", "#501020", "#806010"]
    for i in range(n):
        x = x0 + (x1 - x0) * (i + 0.5) / n + r.normal(0, 0.01)
        hh = r.uniform(0.22, 0.34)
        rr = r.uniform(0.028, 0.042)
        b.lathe(
            [(rr, 0), (rr, hh * 0.6), (rr * 0.35, hh * 0.76), (rr * 0.35, hh), (0, hh)],
            (x, y, z),
            "carglass",
            lin(pal[r.integers(6)]) * 1.5,
            8,
        )
        r.random() < 0.6 and b.lathe([(rr * 1.02, hh * 0.15), (rr * 1.02, hh * 0.45)], (x, y, z), "plain", (0.5, 0.42, 0.25), 8)


def r_noodle(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "ceramic", "checker", (0.62, 0.60, 0.52))
    m = (u0 + u1) / 2
    w = u1 - u0
    b.bbox((u0 + 0.3, 0, -1.55), (u1 - 1.3, 1.02, -0.95), "wood", (0.55, 0.42, 0.34), 0.03, solid=True)
    b.bbox((u0 + 0.2, 1.02, -1.62), (u1 - 1.2, 1.08, -0.80), "wood", (0.8, 0.6, 0.45), 0.015)
    b.box((u0 + 0.3, 0.15, -0.945), (u1 - 1.3, 0.20, -0.93), "glow", AM, a=0.4)
    for i in range(6):
        x = u0 + 0.75 + i * (w - 2.2) / 5
        b.push((x, 0.0, -0.35))
        stool(b)
        b.stack.pop()
        spot(b, f"noodle_seat{i}", (x, 0, -0.35), np.pi, "sit", 0.46)
    for i in range(5):
        x = u0 + 0.8 + i * 1.05
        b.lathe(
            [(0.04, 0), (0.095, 0.07), (0.092, 0.07), (0.04, 0.012), (0, 0.012)],
            (x, 1.08, -1.05),
            "plastic",
            (0.75, 0.72, 0.66),
            16,
        )
        b.lathe([(0, 0.055), (0.088, 0.055)], (x, 1.08, -1.05), "lacquer", (0.35, 0.12, 0.02), 14)
        b.cyl((x + 0.13, 1.09, -1.12), (x + 0.12, 1.09, -0.90), 0.004, "wood", (0.6, 0.3, 0.2), 4)
    b.bbox((u0 + 0.2, 0, -dep + 0.1), (u1 - 0.4, 0.92, -dep + 0.85), "metal", (0.55, 0.55, 0.56), 0.02, solid=True)
    for i, c in enumerate(((0.32, 0.10, 0.02), (0.42, 0.30, 0.12), (0.5, 0.45, 0.3))):
        x = u0 + 1.0 + i * 1.25
        b.lathe(
            [(0.30, 0), (0.32, 0.42), (0.34, 0.42), (0.31, 0.38), (0, 0.38)],
            (x, 0.92, -dep + 0.48),
            "metal",
            (0.6, 0.6, 0.62),
            22,
        )
        b.lathe([(0, 0.381), (0.31, 0.381)], (x, 0.92, -dep + 0.48), "lacquer", c, 20)
        b.emitter("steam", (x, 1.35, -dep + 0.5), 0.8)
    for y in (1.75, 2.2):
        b.box((u0 + 0.2, y, -dep + 0.02), (u1 - 0.3, y + 0.03, -dep + 0.32), "wood", (0.6, 0.5, 0.4))
        [
            b.lathe(
                [(0.05, 0), (0.08, 0.06), (0.07, 0.12), (0, 0.12)],
                (u0 + 0.4 + i * 0.28, y + 0.03, -dep + 0.18),
                "plastic",
                lin(["#c8c0b0", "#304a78", "#a03828"][r.integers(3)]),
                12,
            )
            for i in range(int((w - 0.8) / 0.28))
        ]
    signquad(b, "s_menu", (u1 - 0.012, 1.9, -dep * 0.5), (0, 0, 1), (0, 1, 0))
    b.light((u1 - 0.6, 1.9, -dep * 0.5), AM, 2.5, 4)
    for i in range(3):
        x = u0 + 1.0 + i * (w - 2) / 2
        b.tube([(x, 3.4, -1.1), (x, 2.45, -1.1)], 0.008, "rubber", (0.02, 0.02, 0.02), 4)
        b.lathe([(0.03, 0.12), (0.16, 0), (0.15, 0), (0.03, 0.10)], (x, 2.33, -1.1), "lacquer", (0.4, 0.03, 0.02), 16)
        b.lathe([(0, -0.02), (0.05, 0.01), (0.03, 0.06)], (x, 2.33, -1.1), "glow", WARM, 10, a=1.0)
        b.light((x, 2.2, -1.05), WARM, 6.6, 7)
    b.cbox((m, 3.36, -dep + 1.2), (w * 0.7, 0.05, 0.12), "glow", WARM, 0.7)
    b.light((m, 2.9, -dep + 1.2), WARM, 6.3, 7)
    for i in range(int(w / 0.8)):
        x = u0 + 0.4 + i * 0.8
        b.quad(
            [(x, 2.55, 0.05), (x + 0.72, 2.55, 0.05), (x + 0.72, 3.15, 0.05), (x, 3.15, 0.05)], "fabric", lin("#8a2018"), two=True
        )
    spot(b, "noodle_cook", (m - 0.6, 0, -2.2), 0, "work")
    spot(b, "noodle_wash", (u1 - 0.9, 0, -2.3), 0.35, "work")
    ZONES.append(["听雨面馆", *b.w((u0, 0, 0.8))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_bar(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "brick", "wood", (0.35, 0.32, 0.34), (0.35, 0.28, 0.25), (0.05, 0.05, 0.06))
    w = u1 - u0
    b.box((u0, 0, -0.25), (u0 + 5.5, 3.4, 0), "brick", (0.35, 0.32, 0.34))
    b.collide((u0, 0, -0.25), (u0 + 5.5, 3.4, 0))
    b.box((u0 + 8.3, 0, -0.25), (u1, 0.8, 0), "brick", (0.35, 0.32, 0.34))
    b.collide((u0 + 8.3, 0, -0.25), (u1, 3.4, 0))
    glassq([(u0 + 8.3, 0.8, -0.1), (u1, 0.8, -0.1), (u1, 3.0, -0.1), (u0 + 8.3, 3.0, -0.1)])
    b.box((u0 + 8.3, 3.0, -0.25), (u1, 3.4, 0), "brick", (0.35, 0.32, 0.34))
    [b.box((x - 0.04, 0.8, -0.15), (x + 0.04, 3.0, -0.05), "metal", (0.08, 0.08, 0.09)) for x in np.linspace(u0 + 8.3, u1, 5)]
    for x in (u0 + 5.5, u0 + 8.3):
        b.box((x - 0.06, 0, -0.28), (x + 0.06, 2.7, 0.04), "metal", (0.07, 0.07, 0.08))
    b.box((u0 + 5.4, 2.7, -0.28), (u0 + 8.4, 3.4, 0.02), "metal", (0.07, 0.07, 0.08))
    b.box((u0 + 5.6, 2.66, 0.02), (u0 + 8.2, 2.69, 0.04), "glow", CY, a=0.5)
    # 吧台沿右墙
    bx = u1 - 2.2
    b.bbox((bx, 0, -dep + 0.8), (bx + 0.6, 1.08, -2.0), "wood", (0.22, 0.14, 0.12), 0.03, solid=True)
    b.bbox((bx - 0.08, 1.08, -dep + 0.7), (bx + 0.7, 1.14, -1.9), "lacquer", (0.03, 0.03, 0.035), 0.015)
    b.box((bx - 0.015, 0.10, -dep + 0.8), (bx - 0.002, 0.15, -2.0), "glow", CY, a=0.6)
    b.box((bx - 0.07, 1.04, -dep + 0.8), (bx - 0.055, 1.06, -2.0), "glow", MG, a=0.6)
    for i in range(5):
        z = -2.6 - i * 1.15
        b.push((bx - 0.55, 0, z))
        stool(b, (0.02, 0.02, 0.025), 0.72)
        b.stack.pop()
        spot(b, f"bar_seat{i}", (bx - 0.55, 0, z), np.pi / 2, "sit", 0.72)
        b.lathe(
            [(0.028, 0), (0.034, 0.09), (0.030, 0.09), (0.026, 0.01), (0, 0.01)],
            (bx + 0.15, 1.14, z + 0.2),
            "carglass",
            (0.3, 0.3, 0.3),
            12,
        )
        b.lathe([(0, 0.06), (0.030, 0.06)], (bx + 0.15, 1.14, z + 0.2), "glow", [OR, CY, MG, AM, GR][i], 12, a=0.2)
    for y in (1.25, 1.7, 2.15):
        b.box((u1 - 0.38, y, -dep + 0.8), (u1 - 0.02, y + 0.03, -2.0), "darkglass", (0.05, 0.05, 0.06))
        b.box((u1 - 0.36, y - 0.02, -dep + 0.8), (u1 - 0.34, y - 0.0, -2.0), "glow", CY if y != 1.7 else MG, a=0.5)
        b.push((u1 - 0.2, y + 0.03, -dep + 0.9), -np.pi / 2)
        bottles(b, 0, dep - 3.1, 0, 0, r, 34)
        b.stack.pop()
    b.light((u1 - 0.7, 1.9, -3.2), CY, 7, 5)
    b.light((u1 - 0.7, 1.9, -6.2), MG, 7, 5)
    spot(b, "bar_tender", (u1 - 1.05, 0, -4.4), -np.pi / 2, "work")
    # 小舞台与萨克斯手
    b.bbox((u0 + 0.6, 0, -dep + 0.3), (u0 + 4.2, 0.28, -dep + 2.6), "wood", (0.2, 0.13, 0.11), 0.03, solid=True)
    b.box((u0 + 0.6, 0.12, -dep + 2.601), (u0 + 4.2, 0.16, -dep + 2.615), "glow", MG, a=0.5)
    b.cyl((u0 + 3.6, 0.28, -dep + 2.2), (u0 + 3.6, 1.65, -dep + 2.2), 0.012, "metal", (0.4, 0.4, 0.4), 8)
    b.lathe(
        [(0, 0.10), (0.035, 0.07), (0.035, 0), (0.015, -0.05), (0, -0.05)],
        (u0 + 3.6, 1.68, -dep + 2.22),
        "metal",
        (0.5, 0.5, 0.52),
        14,
        (0, 0.4, 1),
    )
    spot(b, "bar_stage", (u0 + 2.4, 0.28, -dep + 1.5), 0.2, "work")
    b.light((u0 + 2.4, 3.2, -dep + 2.6), "#ffc8ec", 11, 8, 1, (0, -1, -0.45), (np.cos(np.radians(34)), np.cos(np.radians(14))))
    sign_flat(b, "h_music", u0 + 2.4, 2.75, -dep, 0.62, light=0.9)
    for i, (x, z) in enumerate(((u0 + 1.7, -3.0), (u0 + 4.3, -4.0), (u0 + 7.6, -5.8))):
        b.push((x, 0, z))
        table(b, 0.8, 0.74, (0.05, 0.05, 0.055))
        b.lathe([(0.03, 0), (0.04, 0.02), (0.04, 0.10), (0, 0.10)], (0, 0.74, 0), "glow", AM, 10, a=0.35)
        b.light((0, 1.1, 0), AM, 2.2, 3.5)
        b.stack.pop()
        for k, (dx, a) in enumerate(((-0.75, np.pi / 2), (0.75, -np.pi / 2))):
            b.push((x + dx, 0, z))
            stool(b, (0.12, 0.02, 0.03), 0.48)
            b.stack.pop()
            spot(b, f"bar_table{i}{'ab'[k]}", (x + dx, 0, z), a, "sit", 0.48)
    sign_flat(b, "led_2", u0 + 7.5, 2.9, -dep, 0.8, light=0.6)
    screen(b, 2, u0 + 6.6, 1.75, -dep, 1.6, 1.6, 0.35, 0.08, 0.5, (1, 0.3, 0.8))
    b.cbox((u0 + w * 0.4, 3.36, -dep * 0.5), (0.1, 0.05, dep * 0.7), "glow", BL, 0.4)
    b.light((u0 + w * 0.4, 2.9, -dep * 0.5), BL, 9, 9)
    ZONES.append(["蓝时酒吧", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_clinic(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "ceramic", "checker", (0.55, 0.62, 0.62), (0.8, 0.85, 0.85), (0.35, 0.37, 0.38))
    w = u1 - u0
    m = (u0 + u1) / 2
    b.box((u0, 0, -0.2), (u0 + 1.8, 3.4, 0), "ceramic", (0.3, 0.4, 0.4))
    b.collide((u0, 0, -0.2), (u0 + 1.8, 3.4, 0))
    b.box((u1 - 1.8, 0, -0.2), (u1, 3.4, 0), "ceramic", (0.3, 0.4, 0.4))
    b.collide((u1 - 1.8, 0, -0.2), (u1, 3.4, 0))
    [
        b.quad(
            [(x, 0.15, 0.03), (x + 0.28, 0.15, 0.03), (x + 0.28, 2.5, 0.03), (x, 2.5, 0.03)],
            "plastic",
            (0.25, 0.5, 0.5),
            two=True,
        )
        for x in (u0 + 1.85, u1 - 2.15)
    ]
    b.push((m, 0, -dep * 0.55))
    b.bbox((-0.36, 0.42, -0.95), (0.36, 0.56, 0.75), "rubber", (0.05, 0.10, 0.10), 0.05)
    b.push((0, 0.56, -0.9), R=rotX(-0.6))
    b.bbox((-0.34, 0, -0.02), (0.34, 0.85, 0.12), "rubber", (0.05, 0.10, 0.10), 0.05)
    b.stack.pop()
    b.lathe([(0.34, 0), (0.34, 0.06), (0.12, 0.12), (0.10, 0.42)], (0, 0, 0), "metal", (0.4, 0.4, 0.42), 18)
    b.collide((-0.4, 0, -1.2), (0.4, 1, 0.8))
    [b.bbox((s * 0.36, 0.62, -0.7), (s * 0.46, 0.70, -0.1), "metal", (0.4, 0.4, 0.42), 0.02) for s in (-1, 1)]
    b.tube([(0.9, 3.4, -0.2), (0.9, 2.7, -0.2), (0.35, 2.45, 0), (0.1, 2.3, 0)], 0.03, "metal", (0.6, 0.6, 0.62), 8)
    b.lathe([(0, 0), (0.30, 0), (0.32, 0.05), (0.10, 0.12), (0, 0.12)], (0, 2.2, 0), "plastic", (0.7, 0.72, 0.72), 22)
    b.lathe([(0, -0.004), (0.26, -0.004)][::-1], (0, 2.2, 0), "glow", COOL, 22, a=1.0)
    b.light((0, 2.1, 0), COOL, 26, 7, 1, (0, -1, 0), (np.cos(np.radians(62)), np.cos(np.radians(25))))
    b.tube([(-1.0, 0, -0.6), (-1.0, 1.4, -0.6), (-0.7, 1.8, -0.5), (-0.4, 1.5, -0.3)], 0.035, "metal", (0.55, 0.56, 0.58), 8)
    [b.tube([(-0.4, 1.5, -0.3), (-0.4 + dx, 1.35, -0.2)], 0.006, "metal", (0.7, 0.7, 0.72), 5) for dx in (-0.04, 0, 0.04)]
    b.stack.pop()
    spot(b, "clinic_chair", (m, 0, -dep * 0.55 + 0.2), 0, "sit", 0.56)
    signquad(b, "s_clinic", (m - 0.2, 1.75, -dep + 0.02), (1, 0, 0), (0, 1, 0), 1.9, 1.3)
    b.light((m, 1.7, -dep + 0.8), "#30e8d0", 6, 5)
    b.bbox((u0 + 0.1, 0, -dep + 0.1), (u0 + 0.8, 0.9, -1.4), "metal", (0.5, 0.52, 0.53), 0.02, solid=True)
    for i in range(9):
        z = -1.7 - i * 0.48
        k = i % 3
        b.push((u0 + 0.45, 0.9, z))
        (
            b.bbox((-0.15, 0, -0.1), (0.15, 0.10, 0.1), "plastic", (0.6, 0.62, 0.62), 0.01)
            if k == 0
            else (
                b.lathe([(0.05, 0), (0.05, 0.16), (0.03, 0.2), (0, 0.2)], (0, 0, 0), "carglass", (0.1, 0.3, 0.25), 10)
                if k == 1
                else b.tube([(-0.2, 0.05, 0), (0.05, 0.06, 0.02), (0.22, 0.05, 0.0)], 0.035, "metal", (0.6, 0.6, 0.62), 8)
            )
        )
        b.stack.pop()
    for y in (1.6, 2.1):
        b.box((u0 + 0.02, y, -dep + 0.3), (u0 + 0.35, y + 0.03, -1.4), "metal", (0.5, 0.5, 0.5))
        [
            (
                b.push((u0 + 0.18, y + 0.03, -1.8 - i * 0.5)),
                b.tube(
                    [(0, 0.05, -0.18), (0, 0.06, 0), (0.02, 0.05, 0.16)], [0.04, 0.035, 0.028], "metal", (0.35, 0.36, 0.38), 8
                ),
                b.stack.pop(),
            )
            for i in range(int((dep - 2) / 0.5))
        ]
    b.cbox((m, 3.36, -dep * 0.5), (0.16, 0.05, dep * 0.7), "glow", COOL, 0.9)
    b.light((m, 2.9, -dep * 0.4), COOL, 14, 9)
    spot(b, "clinic_doc", (m + 1.25, 0, -dep * 0.55), -np.pi / 2 - 0.3, "work")
    [
        (
            b.push((u1 - 0.45, 0, -1.6 - i * 0.75)),
            stool(b, (0.1, 0.3, 0.3), 0.46),
            b.stack.pop(),
            spot(b, f"clinic_wait{i}", (u1 - 0.45, 0, -1.6 - i * 0.75), -np.pi / 2, "sit", 0.46),
        )
        for i in range(3)
    ]
    ZONES.append(["老K义体诊所", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_mart(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "plain", "ceramic", (0.62, 0.66, 0.62), (0.8, 0.8, 0.8), (0.5, 0.5, 0.5))
    w = u1 - u0
    b.box((u0 + 3.2, 0, -0.2), (u1, 0.5, 0), "metal", (0.3, 0.5, 0.4))
    b.collide((u0 + 3.2, 0, -0.2), (u1, 3, 0))
    glassq([(u0 + 3.2, 0.5, -0.1), (u1, 0.5, -0.1), (u1, 2.9, -0.1), (u0 + 3.2, 2.9, -0.1)])
    b.box((u0, 2.9, -0.2), (u1, 3.4, 0), "plain", (0.05, 0.35, 0.2))
    [b.box((x - 0.03, 0.5, -0.13), (x + 0.03, 2.9, -0.07), "metal", (0.5, 0.5, 0.5)) for x in np.linspace(u0 + 3.2, u1, 4)]
    pal = [lin(c) * 0.9 for c in ("#e03020", "#f0c020", "#30a050", "#2070d0", "#f07020", "#d050a0", "#f0f0e8", "#7040b0")]

    def shelf(x0, x1, z, two=True):
        b.box((x0, 0, z - 0.22), (x1, 0.12, z + 0.22), "metal", (0.3, 0.3, 0.3))
        b.box((x0, 0.12, z - 0.02), (x1, 1.65, z + 0.02), "metal", (0.6, 0.6, 0.6))
        b.collide((x0, 0, z - 0.24), (x1, 1.6, z + 0.24))
        for y in (0.14, 0.55, 0.96, 1.37):
            b.box((x0, y - 0.02, z - 0.22), (x1, y, z + 0.22), "metal", (0.62, 0.62, 0.62))
            b.box((x0, y - 0.03, z + 0.22), (x1, y + 0.015, z + 0.225), "plain", (0.7, 0.1, 0.05))
            for sd in ((-1, 1) if two else (1,)):
                x = x0 + 0.04
                while x < x1 - 0.1:
                    ww = r.uniform(0.07, 0.16)
                    c = pal[r.integers(8)]
                    hh = r.uniform(0.18, 0.33)
                    n = r.integers(1, 4)
                    [
                        b.box(
                            (x + k * ww, y, z + sd * 0.04),
                            (x + k * ww + ww * 0.92, y + hh, z + sd * 0.19),
                            "lacquer",
                            c * r.uniform(0.8, 1.1),
                            faces="xXYzZ",
                        )
                        for k in range(n)
                        if x + (k + 1) * ww < x1
                    ]
                    x += n * ww + 0.01

    for z in (-2.2, -4.0, -5.8):
        shelf(u0 + 1.4, u1 - 2.4, z)
    b.push((u0 + 0.03, 0, 0))
    b.stack.pop()
    b.bbox((u1 - 2.0, 0, -4.2), (u1 - 1.3, 0.95, -1.2), "plain", (0.1, 0.4, 0.25), 0.03, solid=True)
    b.bbox((u1 - 2.05, 0.95, -4.25), (u1 - 1.25, 1.0, -1.15), "plain", (0.7, 0.7, 0.68), 0.01)
    b.bbox((u1 - 1.8, 1.0, -2.6), (u1 - 1.5, 1.35, -2.3), "plastic", (0.05, 0.05, 0.06), 0.02)
    b.box((u1 - 1.83, 1.05, -2.58), (u1 - 1.805, 1.32, -2.32), "glow", GR, a=0.2)
    spot(b, "mart_clerk", (u1 - 0.8, 0, -2.7), -np.pi / 2, "work")
    spot(b, "mart_buy", (u1 - 2.6, 0, -2.7), np.pi / 2, "stand")
    spot(b, "mart_shelf", (u0 + 2.6, 0, -3.1), np.pi, "look")
    for i in range(int((w - 2) / 1.0)):  # 后墙冷柜
        x = u0 + 0.3 + i * 1.0
        b.box((x, 0, -dep + 0.02), (x + 0.96, 2.2, -dep + 0.10), "plain", (0.7, 0.75, 0.75))
        [
            b.box((x + 0.04, y, -dep + 0.10), (x + 0.92, y + 0.02, -dep + 0.5), "metal", (0.6, 0.6, 0.6))
            for y in (0.3, 0.72, 1.14, 1.56)
        ]
        [
            (b.push((x + 0.08, y + 0.02, -dep + 0.32)), bottles(b, 0, 0.82, 0, 0, r, 7), b.stack.pop())
            for y in (0.3, 0.72, 1.14, 1.56)
        ]
        b.box((x, 2.1, -dep + 0.1), (x + 0.96, 2.2, -dep + 0.55), "glow", COOL, a=0.5)
        b.box((x - 0.02, 0, -dep + 0.1), (x + 0.02, 2.2, -dep + 0.56), "metal", (0.4, 0.4, 0.4))
    b.collide((u0, 0, -dep), (u1, 2, -dep + 0.56))
    [b.cbox((x, 3.36, -dep * 0.5), (0.14, 0.05, dep * 0.8), "glow", "#eaf6ff", 0.9) for x in (u0 + 1.8, u0 + w * 0.55, u1 - 1.4)]
    [b.light((x, 2.9, z), "#eaf6ff", 13, 8) for x, z in ((u0 + 2.4, -2.2), (u1 - 2.4, -2.2), (u0 + w / 2, -5.8))]
    ZONES.append(["方圆便利", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_garage(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "corrugated", "concrete", (0.35, 0.35, 0.37), (0.5, 0.5, 0.5), (0.08, 0.08, 0.09))
    m = (u0 + u1) / 2
    b.push((m - 1.6, 0.55, -dep * 0.55), 0.25)
    CM.car(b, "sport", "#fcec0c")
    b.collide((-1, -0.5, -2.3), (1, 1.2, 2.3))
    [
        b.bbox((x - 0.12, -0.55, z - 0.5), (x + 0.12, -0.02, z + 0.5), "rust", (0.6, 0.45, 0.1), 0.02)
        for x in (-0.8, 0.8)
        for z in (-1.3, 1.3)
    ]
    b.stack.pop()
    b.push((u1 - 1.7, 0, -2.8), 0.7)
    CM.bike(b, "#ff2438", lin("#c01020"))
    b.collide((-0.3, 0, -1), (0.3, 1.1, 1))
    b.stack.pop()
    b.bbox((u0 + 0.1, 0, -dep + 0.1), (u1 - 0.3, 0.9, -dep + 0.8), "rust", (0.45, 0.2, 0.12), 0.02, solid=True)
    for i in range(int((u1 - u0 - 1) / 0.5)):
        x = u0 + 0.4 + i * 0.5
        q = r.random()
        (
            b.cbox((x, 1.7 + r.uniform(-0.2, 0.3), -dep + 0.05), (0.05, r.uniform(0.2, 0.4), 0.03), "metal", (0.5, 0.5, 0.52))
            if q < 0.6
            else b.lathe(
                [(0.12, 0), (0.16, 0.02), (0.16, 0.06), (0.12, 0.08)],
                (x, 1.9, -dep + 0.03),
                "rubber",
                (0.02, 0.02, 0.02),
                14,
                (0, 0, 1),
            )
        )
        q < 0.4 and b.bbox((x - 0.12, 0.9, -dep + 0.3), (x + 0.12, 1.12, -dep + 0.6), "metal", (0.4, 0.1, 0.08), 0.01)
    for k in range(3):
        b.lathe(
            [(0.22, 0), (0.33, 0.02), (0.34, 0.10), (0.33, 0.2), (0.22, 0.22), (0.22, 0)],
            (u0 + 0.6, k * 0.22, -1.0),
            "rubber",
            (0.02, 0.02, 0.022),
            20,
        )
    b.collide((u0 + 0.25, 0, -1.35), (u0 + 0.95, 0.7, -0.65))
    [b.cbox((x, 3.36, -dep * 0.5), (0.12, 0.05, dep * 0.7), "glow", COOL, 0.9) for x in (m - 3, m + 2.4)]
    [b.light((x, 2.95, -dep * 0.5), COOL, 16, 9) for x in (m - 3, m + 2.4)]
    sign_flat(b, "logo", u1 - 2, 2.3, -dep, 0.001, light=0)
    screen(b, 3, u1 - 2.2, 2.2, -dep, 1.8, 1.0, 0.35, 0.06, 0.6, (1, 0.8, 0.2))
    spot(b, "garage_work", (m + 0.6, 0, -2.2), -1.9, "work")
    spot(b, "garage_bench", (m + 1, 0, -dep + 1.3), np.pi, "work")
    ZONES.append(["周野改装", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_tattoo(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "plaster", "wood", (0.20, 0.14, 0.26), (0.3, 0.26, 0.3), (0.05, 0.05, 0.06))
    m = (u0 + u1) / 2
    b.box((u0, 0, -0.15), (u0 + 1.4, 3.4, 0), "concrete", (0.15, 0.13, 0.18))
    b.collide((u0, 0, -0.15), (u0 + 1.4, 3.4, 0))
    b.push((m + 0.4, 0, -dep * 0.6), 0.3)
    b.bbox((-0.33, 0.5, -0.95), (0.33, 0.64, 0.9), "rubber", (0.12, 0.02, 0.16), 0.05)
    b.lathe([(0.3, 0), (0.3, 0.05), (0.08, 0.1), (0.08, 0.5)], (0, 0, 0), "metal", (0.3, 0.3, 0.32), 16)
    b.collide((-0.35, 0, -1), (0.35, 0.7, 0.95))
    b.stack.pop()
    for i in range(14):
        x, y = u0 + 0.5 + (i % 7) * (u1 - u0 - 1) / 6, 1.35 + (i // 7) * 0.75
        posterq(b, x, y, -dep + 0.01, r, sc=0.55)
    tubeneon(
        b,
        [
            (u0 + 0.4, 2.75, -dep + 0.06),
            (u0 + 1.6, 3.05, -dep + 0.06),
            (m, 2.7, -dep + 0.06),
            (u1 - 1.4, 3.05, -dep + 0.06),
            (u1 - 0.4, 2.75, -dep + 0.06),
        ],
        VT,
        0.02,
        0.8,
    )
    b.light((m, 2.6, -dep + 0.8), VT, 12, 7)
    b.light((m, 2.4, -1.0), MG, 6, 5)
    b.bbox((u1 - 0.7, 0, -dep + 0.2), (u1 - 0.1, 0.9, -1.2), "metal", (0.15, 0.15, 0.17), 0.02, solid=True)
    bottles_z = [
        b.lathe(
            [(0.02, 0), (0.02, 0.09), (0.01, 0.12), (0, 0.12)],
            (u1 - 0.4, 0.9, -1.5 - i * 0.12),
            "glow",
            [VT, MG, CY, YL][i % 4],
            8,
            a=0.10,
        )
        for i in range(16)
    ]
    spot(b, "tattoo_work", (m - 0.35, 0, -dep * 0.55), np.pi / 2 + 0.2, "work")
    ZONES.append(["SUA INK", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_pawn(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "wood", "checker", (0.3, 0.22, 0.18), (0.5, 0.45, 0.4), (0.06, 0.05, 0.05))
    m = (u0 + u1) / 2
    b.bbox((u0, 0, -2.6), (u1, 1.05, -2.0), "wood", (0.3, 0.2, 0.16), 0.02, solid=True)
    b.collide((u0, 0, -2.6), (u1, 3.4, -2.0))
    b.bbox((u0, 1.05, -2.65), (u1, 1.1, -1.92), "lacquer", (0.08, 0.03, 0.02), 0.01)
    for x in np.arange(u0, u1 + 0.01, 0.16):
        b.cyl((x, 1.1, -2.3), (x, 3.4, -2.3), 0.009, "metal", (0.6, 0.45, 0.18), 6, cap=False) if abs(x - m) > 0.5 else None
    for y in (1.85, 2.6):
        b.box((u0, y - 0.012, -2.32), (u1, y + 0.012, -2.28), "metal", (0.6, 0.45, 0.18))
    for i in range(3):
        for j in range(int((u1 - u0 - 0.4) / 0.55)):
            x = u0 + 0.35 + j * 0.55
            y = 0.9 + i * 0.75
            b.box((x - 0.26, y, -dep + 0.02), (x + 0.26, y + 0.02, -dep + 0.4), "wood", (0.4, 0.3, 0.22))
            q = r.integers(4)
            b.push((x, y + 0.02, -dep + 0.22))
            (
                b.bbox((-0.15, 0, -0.1), (0.15, 0.22, 0.1), "metal", (0.5, 0.4, 0.2), 0.02)
                if q == 0
                else (
                    b.tube(
                        [(-0.14, 0.07, 0), (0, 0.10, 0), (0.16, 0.07, 0.02)], [0.05, 0.045, 0.03], "metal", (0.5, 0.5, 0.52), 10
                    )
                    if q == 1
                    else (
                        b.lathe(
                            [(0.08, 0), (0.10, 0.08), (0.05, 0.2), (0.07, 0.3), (0, 0.3)],
                            (0, 0, 0),
                            "lacquer",
                            (0.05, 0.15, 0.25),
                            14,
                        )
                        if q == 2
                        else b.lathe(
                            [(0, 0), (0.12, 0.02), (0.12, 0.05), (0, 0.07)],
                            (0, 0.12, 0),
                            "metal",
                            (0.7, 0.6, 0.3),
                            18,
                            (0, 0.2, 1),
                        )
                    )
                )
            )
            b.stack.pop()
    signquad(b, "s_pawn", (u1 - 0.012, 1.9, -1.0), (0, 0, 1), (0, 1, 0))
    b.light((m, 2.7, -3.2), AM, 9, 6)
    b.light((m, 2.6, -1.0), YL, 6, 5)
    b.lathe([(0, 0), (0.08, 0.02), (0.06, 0.10)], (m, 2.9, -1.2), "glow", AM, 14, a=0.8)
    spot(b, "pawn_owner", (m, 0, -3.1), 0, "work")
    ZONES.append(["莫记当铺", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


# ---- 主街西侧
lot(
    -30,
    -66,
    -12.5,
    -48,
    88,
    "glass",
    "ENS",
    {"E": [(3, "glass", None, None), (3, "glass", "h_miyin", CY), (3, "glass", None, None)]},
    strip=CY,
)
lot(
    -30,
    -48,
    -12.5,
    -30,
    47,
    "mega",
    "E",
    {"E": [(5, "glass", "h_arcade", GR), (2, "door", None, None), (5, "grille", "h_cyber", None), (4, "glass", "h_wash", None)]},
    strip=MG,
)
lot(
    -30,
    -30,
    -12.5,
    -9,
    33,
    "tenement",
    "ES",
    {
        "E": [
            (5.2, "glass", None, None),
            (2.4, "door", None, None),
            (4.8, "shutter", "h_curry", None),
            (8.6, "room", "h_mart", None),
        ],
        "S": [(4, "shutter", None, None), (2, "door", None, None), (4, "glass", "h_school", None), (7.5, "glass", None, None)],
    },
    room=("E", 12.4, 21, 8.0, r_mart),
    wall="ceramic",
    tint=(0.62, 0.66, 0.62),
)
lot(
    -30,
    9,
    -12.5,
    28,
    29,
    "tenement",
    "EN",
    {
        "E": [(6, "glass", "h_theater", RD), (2.2, "door", None, None), (4, "grille", "h_tool", None), (4, "glass", None, None)],
        "N": [(6, "glass", None, None), (3, "door", None, None), (5, "shutter", "h_wash", None)],
    },
    wall="brick",
    tint=(0.8, 0.8, 0.8),
)
lot(
    -30,
    28,
    -12.5,
    48,
    41,
    "capsule",
    "E",
    {"E": [(4, "wall", None, None), (4, "glass", "h_hotel", CY), (4, "shutter", None, None), (4, "glass", None, None)]},
)
lot(
    -30,
    48,
    -12.5,
    66,
    102,
    "glass",
    "ES",
    {"E": [(5, "glass", "h_bank", AM), (5, "glass", None, None), (5, "glass", None, None)]},
    strip=AM,
    lit=0.45,
)
lot(-30, 74, -12.5, 112, 39, "tenement", "EN", None, wall="concrete", tint=(0.6, 0.58, 0.55))
lot(
    -30,
    -112,
    -12.5,
    -84,
    36,
    "mega",
    "ES",
    {"E": [(5, "glass", "h_police", BL), (3, "door", None, None), (5, "wall", None, None), (5, "shutter", None, None)]},
    strip=BL,
)
# 哑巷东侧（面朝西）
lot(
    -42,
    -66,
    -30,
    -54,
    19,
    "tenement",
    "WN",
    {"W": [(4, "shutter", None, None), (2, "door", None, None), (4, "grille", None, None)]},
    wall="plaster",
    tint=(0.55, 0.62, 0.60),
)
lot(
    -42,
    -54,
    -30,
    -42,
    26,
    "tenement",
    "W",
    {"W": [(5, "glass", "h_music", None), (2, "door", None, None), (4, "shutter", None, None)]},
    wall="brick",
    tint=(0.75, 0.75, 0.75),
)
lot(
    -42,
    -42,
    -30,
    -30,
    16,
    "indus",
    "W",
    {"W": [(4, "shutter", None, None), (4, "grille", "h_tool", None), (3, "wall", None, None)]},
    tint=(0.45, 0.5, 0.55),
)
lot(
    -42,
    -30,
    -30,
    -20,
    23,
    "capsule",
    "W",
    {"W": [(4, "glass", None, MG), (3, "door", None, None), (3, "shutter", None, None)]},
    tint=(0.5, 0.42, 0.36),
)
lot(
    -42,
    -20,
    -30,
    -9,
    28,
    "tenement",
    "WS",
    {
        "W": [(4, "wall", None, None), (3, "glass", None, None), (4, "shutter", None, None)],
        "S": [(4, "glass", "h_silent", None), (3, "door", None, None), (4, "wall", None, None)],
    },
    wall="ceramic",
    tint=(0.55, 0.60, 0.64),
)
lot(
    -42,
    9,
    -30,
    20,
    24,
    "tenement",
    "WN",
    {"W": [(4, "shutter", None, None), (2.5, "door", None, None), (4, "glass", None, None)]},
    wall="plaster",
    tint=(0.66, 0.58, 0.50),
)
lot(
    -42,
    20,
    -30,
    32,
    18,
    "tenement",
    "W",
    {"W": [(2, "wall", None, None), (7.6, "room", "h_clinic", None), (2.4, "door", None, None)]},
    room=("W", 2.0, 9.6, 7.0, r_clinic),
    wall="ceramic",
    tint=(0.50, 0.66, 0.66),
)
lot(
    -42,
    32,
    -30,
    44,
    27,
    "mega",
    "W",
    {"W": [(4, "grille", None, None), (4, "glass", None, None), (4, "shutter", None, None)]},
    strip=OR,
)
lot(
    -42,
    44,
    -30,
    56,
    21,
    "tenement",
    "W",
    {"W": [(5, "shutter", None, None), (2, "door", None, None), (5, "glass", None, None)]},
    wall="concrete",
    tint=(0.6, 0.6, 0.58),
)
lot(-42, 56, -30, 66, 17, "indus", "WS", {"W": [(5, "wall", None, None), (5, "shutter", None, None)]}, tint=(0.5, 0.4, 0.34))
# 哑巷西侧（面朝东）
lot(
    -64,
    -74,
    -50,
    -60,
    24,
    "tenement",
    "E",
    {"E": [(5, "shutter", None, None), (2, "door", None, None), (5, "grille", None, None)]},
    wall="plaster",
    tint=(0.62, 0.56, 0.60),
)
lot(
    -64,
    -60,
    -50,
    -46,
    31,
    "mega",
    "E",
    {"E": [(4, "glass", None, None), (4, "shutter", None, None), (3, "door", None, None)]},
    strip=VT,
)
lot(
    -64,
    -46,
    -50,
    -34,
    20,
    "tenement",
    "E",
    {"E": [(4, "wall", None, None), (5, "room", "h_pawn", None), (3, "shutter", None, None)]},
    room=("E", 4.0, 9.0, 4.6, r_pawn),
    wall="brick",
    tint=(0.7, 0.68, 0.66),
)
lot(
    -64,
    -34,
    -50,
    -22,
    27,
    "capsule",
    "E",
    {"E": [(4, "glass", None, None), (3, "door", None, None), (4, "glass", None, None)]},
    tint=(0.46, 0.50, 0.54),
)
lot(
    -64,
    -22,
    -50,
    -9,
    22,
    "tenement",
    "ES",
    {
        "E": [(1.6, "wall", None, None), (9.4, "room", "h_noodle", None), (2, "door", None, None)],
        "S": [(5, "glass", "h_curry", None), (3, "door", None, None), (5, "shutter", None, None)],
    },
    room=("E", 1.6, 11.0, 5.0, r_noodle),
    wall="plaster",
    tint=(0.70, 0.60, 0.48),
)
lot(
    -64,
    9,
    -50,
    22,
    30,
    "tenement",
    "EN",
    {"E": [(4, "grille", None, None), (2.4, "door", None, None), (5, "glass", "h_fortune", None)]},
    wall="concrete",
    tint=(0.6, 0.6, 0.62),
)
lot(
    -64,
    22,
    -50,
    36,
    21,
    "tenement",
    "E",
    {"E": [(4, "shutter", None, None), (5.6, "room", "h_tattoo", None), (4.4, "glass", None, None)]},
    room=("E", 4.0, 9.6, 5.6, r_tattoo),
    wall="brick",
    tint=(0.55, 0.5, 0.6),
)
lot(
    -64,
    36,
    -50,
    50,
    34,
    "mega",
    "E",
    {"E": [(4, "glass", None, None), (3, "door", None, None), (5, "shutter", None, None)]},
    strip=GR,
)
lot(-64, 50, -50, 62, 18, "indus", "E", {"E": [(5, "shutter", None, None), (5, "wall", None, None)]}, tint=(0.42, 0.46, 0.50))
lot(
    -64,
    62,
    -50,
    74,
    25,
    "tenement",
    "E",
    {"E": [(5, "glass", None, None), (2, "door", None, None), (4, "shutter", None, None)]},
    wall="plaster",
    tint=(0.5, 0.58, 0.54),
)
lot(-88, -30, -64, -9, 52, "glass", "S", strip=RD)
lot(-88, 9, -64, 30, 44, "mega", "N", strip=AM)
# 主街东侧
lot(
    12.5,
    -66,
    32,
    -46,
    20,
    "indus",
    "WN",
    {"W": [(3, "wall", None, None), (12, "room", "h_garage", None), (2.4, "door", None, None), (2.6, "shutter", None, None)]},
    room=("W", 3.0, 15.0, 9.0, r_garage),
    tint=(0.42, 0.40, 0.36),
)
lot(
    12.5,
    -46,
    32,
    -28,
    43,
    "tenement",
    "W",
    {"W": [(5, "glass", "h_curry", None), (2.2, "door", None, None), (4, "shutter", None, None), (5, "glass", "h_music", None)]},
    wall="concrete",
    tint=(0.62, 0.60, 0.58),
)
lot(
    12.5,
    -28,
    32,
    -9,
    62,
    "mega",
    "WS",
    {
        "W": [(6, "glass", "h_cyber", None), (3, "door", None, None), (6, "glass", None, None)],
        "S": [(6, "glass", None, None), (6, "glass", "h_tool", None), (3, "door", None, None)],
    },
    strip=CY,
)
lot(
    32,
    -30,
    56,
    -9,
    27,
    "tenement",
    "S",
    {"S": [(5, "shutter", None, None), (3, "door", None, None), (5, "grille", "h_wash", None), (5, "glass", None, None)]},
    wall="brick",
    tint=(0.8, 0.8, 0.8),
)
lot(56, -30, 82, -9, 94, "glass", "SW", strip=MG)
lot(
    56,
    9,
    80,
    52,
    58,
    "glass",
    "WN",
    {
        "W": [
            (5, "glass", None, None),
            (6, "glass", "h_theater", RD),
            (5, "glass", None, None),
            (5, "glass", None, None),
            (6, "glass", None, None),
            (4, "door", None, None),
        ]
    },
    strip=VT,
    lit=0.6,
)
lot(
    12.5,
    52,
    56,
    72,
    35,
    "tenement",
    "NW",
    {
        "N": [
            (4, "glass", "h_music", None),
            (3, "door", None, None),
            (6, "shutter", None, None),
            (3.5, "wall", None, None),
            (14, "room", "h_blue", None),
            (3, "door", None, None),
            (5, "glass", None, None),
            (5, "grille", None, None),
        ],
        "W": [(5, "glass", "h_noise", None), (3, "door", None, None), (6, "shutter", None, None), (5, "glass", None, None)],
    },
    room=("N", 16.5, 30.5, 9.5, r_bar),
    wall="brick",
    tint=(0.55, 0.55, 0.62),
)
lot(12.5, 72, 34, 112, 74, "glass", "W", strip=GR)
lot(12.5, -112, 34, -84, 26, "indus", "WS", tint=(0.4, 0.42, 0.45))
lot(34, -112, 60, -84, 48, "mega", "S", strip=OR)
lot(-60, -112, -30, -84, 40, "capsule", "S")
lot(32, -66, 60, -30, 38, "tenement", "N", wall="concrete", tint=(0.5, 0.5, 0.5))
