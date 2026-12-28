"""生成第七区「失声区」的全部静态几何、灯光、碰撞体、发射器与落脚点。
坐标：x 东，y 上，z 南（北为 -z），单位米。输出 assets/world/{city.npz, city.json, models.npz}"""
import json, os, sys, time
import numpy as np
from meshkit import *
from citykit import *
import citymodels as CM

b = Mesh(MATS); G = Mesh(MATS)                       # 不透明 / 玻璃
R = np.random.default_rng(2091)
SPOTS, GROUND, ZONES, ROOFS = [], [], [], []


def spot(m, name, p, yaw, kind="stand", h=0.0):
    """供 NPC 使用的落脚点；yaw 为面朝方向（局部 +Z 朝向的世界角度）"""
    w = m.w(p); base = np.arctan2(m.R[0, 2], m.R[2, 2]); SPOTS.append(dict(name=name, p=[round(float(x), 3) for x in w], yaw=round(float(base + yaw), 4), kind=kind, h=h))


def glassq(p, col=(.6, .8, .85), a=.10): G.push((0, 0, 0)); G.stack[-1] = b.stack[-1]; G.quad(p, "carglass", col, a, two=False); G.stack.pop()


# ================================================================ 地面
def ground(x0, z0, x1, z1, y, mat, tint=(1, 1, 1), walk=True, kind="flat", y1=None):
    nx, nz = max(1, int(np.ceil((x1 - x0) / 20))), max(1, int(np.ceil((z1 - z0) / 20)))
    for i in range(nx):
        for j in range(nz):
            a, c = x0 + (x1 - x0) * i / nx, x0 + (x1 - x0) * (i + 1) / nx; d, e = z0 + (z1 - z0) * j / nz, z0 + (z1 - z0) * (j + 1) / nz; p = np.array([(a, y, e), (c, y, e), (c, y, d), (a, y, d)]); b.quad(p, mat, tint, uv=p[:, [0, 2]] * [1, -1])
    if walk: GROUND.append([x0, z0, x1, z1, y, y, 0])


def kerb(x0, z0, x1, z1):
    """路缘石：沿 x 或 z 方向的一条"""
    L = max(abs(x1 - x0), abs(z1 - z0)); n = int(np.ceil(L / 2.0))
    for i in range(n):
        a, c = np.array([x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n]), np.array([x0 + (x1 - x0) * (i + 1) / n, z0 + (z1 - z0) * (i + 1) / n]); lo = np.minimum(a, c); hi = np.maximum(a, c); ax = 0 if abs(x1 - x0) < 1e-6 else 1; lo[ax] -= .10; hi[ax] += .10; lo[1 - ax] += .006; hi[1 - ax] -= .006; b.bbox((lo[0], -.05, lo[1]), (hi[0], .158, hi[1]), "concrete", (.52, .52, .53), .03)


MAINL, CROSSL = 170, 110
ground(-7, -MAINL, 7, MAINL, 0, "asphalt"); ground(-CROSSL, -5, -7, 5, 0, "asphalt"); ground(7, -5, CROSSL, 5, 0, "asphalt")
# 人行道（西侧南段为地下通道楼梯留洞：x -12..-9.4, z 28..38）
P = "pave"; H = .15
for z0, z1 in ((-MAINL, -84), (-84, -74), (-74, -5), (5, 28), (38, 74), (74, MAINL)): ground(-12.5, z0, -7, z1, H, P)
ground(-9.4, 28, -7, 38, H, P); ground(-12.5, 28, -12.0, 38, H, P)
for z0, z1 in ((-MAINL, -84), (-84, -74), (-74, -5), (5, 9), (52, 74), (74, MAINL)): ground(7, z0, 12.5, z1, H, P)
ground(7, 9, 12.5, 52, H, P)
for x0, x1 in ((-CROSSL, -12.5), (12.5, CROSSL)): ground(x0, -9, x1, -5, H, P); ground(x0, 5, x1, 9, H, P)
S = "slab"
ground(-50, -74, -42, -9, H, S); ground(-50, 9, -42, 74, H, S); ground(-42, -74, -12.5, -66, H, S); ground(-42, 66, -12.5, 74, H, S)
ground(12.5, 9, 56, 38, H, S, (1.1, 1.1, 1.15)); ground(12.5, 42, 56, 52, H, S, (1.1, 1.1, 1.15)); ground(21, 38, 56, 42, H, S, (1.1, 1.1, 1.15))      # 广场，东侧出口楼梯洞 x 12.5..21 z 38..42
ground(-60, -84, -12.5, -74, H, "concrete", (.5, .5, .5)); ground(12.5, -84, 60, -66, H, "concrete", (.5, .5, .5))                       # 高架桥下
for sx in (-1, 1):
    for z0, z1 in ((-MAINL, -9), (9, MAINL)): kerb(sx * 7, z0, sx * 7, z1)
    for z in (-5, 5): kerb(sx * 11, z, sx * CROSSL, z)
    for sz in (-1, 1):                       # 路口圆角
        c = np.array([sx * 11, sz * 9]); th = np.linspace(0, np.pi / 2, 7); q = [c - [sx * 4 * np.cos(t), sz * 4 * np.sin(t)] for t in th]
        for u, v in zip(q[:-1], q[1:]): b.quad([(u[0], .152, u[1]), (v[0], .152, v[1]), (c[0], .152, c[1]), (c[0], .152, c[1])][::(1 if sx * sz > 0 else -1)], "pave", uv=[[u[0], -u[1]], [v[0], -v[1]], [c[0], -c[1]], [c[0], -c[1]]][::(1 if sx * sz > 0 else -1)]); b.tube([(u[0], .07, u[1]), (v[0], .07, v[1])], .10, "concrete", (.5, .5, .5), 6)


# ---- 标线
def mark(x0, z0, x1, z1, col=(.75, .75, .72), a=1.): p = np.array([(x0, .006, z1), (x1, .006, z1), (x1, .006, z0), (x0, .006, z0)]); b.quad(p, "mark", col, a, uv=p[:, [0, 2]])
def crosswalk_x(z, w=4.0):                    # 横穿主街
    for i in range(14): x = -6.65 + i * 1.0; mark(x, z - w / 2, x + .52, z + w / 2)
def crosswalk_z(x, w=4.0):                    # 横穿横街
    for i in range(10): z = -4.75 + i * 1.0; mark(x - w / 2, z, x + w / 2, z + .52)
CW = dict(x=[-7.2, 7.2, 62, -62], z=[-9.3, 9.3])
for z in (-7.4, 7.4, 62, -62): crosswalk_x(z, 3.4)
for x in (-9.4, 9.4): crosswalk_z(x, 3.4)
for s in (-1, 1):
    for z in np.arange(12, 168, 6.0):
        if abs(abs(z) - 62) > 5: [mark(x - .06, s * z - 1.4, x + .06, s * z + 1.4) for x in (-3.5, 3.5)]
    for z0, z1 in ((11, 58.5), (65.5, 168)): lo, hi = sorted((s * z0, s * z1)); [mark(x - .06, lo, x + .06, hi, (.75, .50, .06)) for x in (-.14, .14)]; [mark(x - .06, lo, x + .06, hi, (.6, .6, .58)) for x in (-6.6, 6.6)]
    for x in np.arange(14, 108, 6.0): mark(s * x - 1.4, -.06, s * x + 1.4, .06)
    mark(.2 if s > 0 else -6.6, s * 10.2 - .15, 6.6 if s > 0 else -.2, s * 10.2 + .15); mark(.2 if s < 0 else -6.6, s * 59.4 - .15, 6.6 if s < 0 else -.2, s * 59.4 + .15); mark(.2 if s > 0 else -6.6, s * 64.6 - .15, 6.6 if s > 0 else -.2, s * 64.6 + .15); mark(s * 12.2 - .15, -4.7 if s > 0 else .1, s * 12.2 + .15, -.1 if s > 0 else 4.7)
for x, z in ((-2, -20), (3.4, 24), (-4, 47), (2, -44), (4.5, -86), (-3, 84), (1.5, 100), (-24, 1.5), (30, -2)): b.push((x, 0, z)); manhole(b, abs(z) < 90 and x != 30); b.stack.pop()
for x, z in ((-46, -30), (-46, 28), (-46, -58), (-30, 70), (24, 30)): b.push((x, H, z)); manhole(b, True); b.stack.pop()


# ================================================================ 建筑
YAW = dict(N=np.pi, S=0., E=np.pi / 2, W=-np.pi / 2); DOORS = []


def sideframe(x0, z0, x1, z1, s): return {"S": ((x0, 0, z1), x1 - x0, z1 - z0), "N": ((x1, 0, z0), x1 - x0, z1 - z0), "E": ((x1, 0, z1), z1 - z0, x1 - x0), "W": ((x0, 0, z0), z1 - z0, x1 - x0)}[s]


STY = dict(tenement=facade_tenement, glass=facade_glass, mega=facade_mega, capsule=facade_capsule, indus=facade_indus)


def lot(x0, z0, x1, z1, h, style, sides, fronts=None, room=None, gh=4.2, seed=0, base=H, roof=True, **kw):
    """一栋楼：sides 为需要做立面的方向；fronts[side] = [(宽度权重, 店面类型, 招牌, 霓虹色)]；room = (side, u0, u1, depth, 室内函数)"""
    r = np.random.default_rng(int(abs(x0 * 13 + z0 * 7)) + seed); wall = {"tenement": kw.get("wall", "plaster"), "brick": "brick"}.get(style, "greeble"); f = STY[style]
    # 主体
    for s in "NSEW":
        o, w, D = sideframe(x0, z0, x1, z1, s); b.push((o[0], base, o[2]), YAW[s])
        if s in sides:
            f(b, w, gh, h, r, plain=False, **{k: v for k, v in kw.items() if k != "extras"}); fr = (fronts or {}).get(s)
            if fr is None: fr = [(1, r.choice(["wall", "shutter", "door", "grille", "glass"]), None, None) for _ in range(max(1, int(w / 5)))]
            tot = sum(q[0] for q in fr); x = 0
            for wt, kind, sg, gl in fr:
                ww = w * wt / tot
                if kind != "room": shopfront(b, x, x + ww, gh, kind, r, sg, gl)
                elif sg: sc = min(1, (ww - .3) / SG[sg]["w"]); sign_flat(b, sg, x + ww / 2, 3.42 + SG[sg]["h"] * sc / 2, .0, sc)
                if kind == "door": DOORS.append(b.w((x + ww / 2, 0, .4)).tolist())
                x += ww
            b.box((-.02, gh - .10, .0), (w + .02, gh + .14, .16), "concrete", (.3, .3, .31), faces="yYZxX")
        else: b.quad([(0, 0, 0), (w, 0, 0), (w, h, 0), (0, h, 0)], wall if style in ("tenement", "indus") else "precast", (.32, .32, .33))
        b.stack.pop()
    b.box((x0 + .02, h + base - .4, z0 + .02), (x1 - .02, h + base, z1 - .02), "concrete", (.25, .25, .25), faces="Y")
    if roof:
        for s in sides:
            o, w, D = sideframe(x0, z0, x1, z1, s); b.push((o[0], base, o[2]), YAW[s]); b.box((0, h - .1, -.25), (w, h + 1.0, .06), "concrete", (.32, .32, .33), faces="xXYzZ"); b.stack.pop()
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; b.push((0, base + h, 0))
        for _ in range(3): px, pz = r.uniform(x0 + 2, x1 - 2), r.uniform(z0 + 2, z1 - 2); q = r.random(); (b.bbox((px - 1, 0, pz - .8), (px + 1, 1.6, pz + .8), "rust", (.5, .5, .5)) if q < .4 else b.lathe([(1.2, .8), (1.25, .85), (1.25, 2.8), (0, 3.5)], (px, 0, pz), "rust", (.45, .4, .36), 14) if q < .7 else b.tube([(px, 0, pz), (px, r.uniform(5, 11), pz)], .06, "metal", (.2, .2, .2), 6))
        px, pz = x0 + 1 if x0 > 0 else x1 - 1, cz; b.tube([(px, 0, pz), (px, 8, pz)], .07, "metal", (.2, .2, .2), 6); b.cbox((px, 8.1, pz), (.22, .22, .22), "glow", RD, 1.); b.stack.pop()
    # 碰撞与室内
    if room:
        s, u0, u1, dep, fn = room; o, w, D = sideframe(x0, z0, x1, z1, s); b.push((o[0], base, o[2]), YAW[s])
        if u0 > .05: b.collide((0, 0, -D), (u0, h, 0))
        if u1 < w - .05: b.collide((u1, 0, -D), (w, h, 0))
        b.collide((u0, 0, -D), (u1, h, -dep)); p0, p1 = b.w((u0, 0, 0)), b.w((u1, 0, -dep)); GROUND.append([min(p0[0], p1[0]), min(p0[2], p1[2]), max(p0[0], p1[0]), max(p0[2], p1[2]), base, base, 0]); ROOFS.append([min(p0[0], p1[0]), min(p0[2], p1[2]), max(p0[0], p1[0]), max(p0[2], p1[2]), base + gh]); fn(b, u0, u1, dep, gh, r); b.stack.pop(); assert len(b.stack) == 1, fn.__name__
    else: b.push(((x0 + x1) / 2, base, (z0 + z1) / 2)); b.collide((-(x1 - x0) / 2, 0, -(z1 - z0) / 2), ((x1 - x0) / 2, h, (z1 - z0) / 2)); b.stack.pop()


def shell(b, u0, u1, dep, h, wall, floor, tint=(.6, .6, .6), ftint=(.7, .7, .7), ceil=(.12, .12, .13), top=3.4):
    """室内盒体"""
    b.quad([(u0, .012, 0), (u1, .012, 0), (u1, .012, -dep), (u0, .012, -dep)], floor, ftint, uv=np.array([(u0, 0), (u1, 0), (u1, dep), (u0, dep)])); b.quad([(u0, top, -dep), (u1, top, -dep), (u1, top, 0), (u0, top, 0)], "panel", ceil)
    b.quad([(u0, 0, -dep), (u1, 0, -dep), (u1, top, -dep), (u0, top, -dep)], wall, tint); b.quad([(u0, 0, 0), (u0, 0, -dep), (u0, top, -dep), (u0, top, 0)], wall, tint); b.quad([(u1, 0, -dep), (u1, 0, 0), (u1, top, 0), (u1, top, -dep)], wall, tint); b.box((u0, top, -.3), (u1, h, 0), "panel", (.16, .16, .18), faces="yZ")


def bottles(b, x0, x1, y, z, r, n):
    pal = ["#204a18", "#5a2a08", "#183a5a", "#6a6a60", "#501020", "#806010"]
    for i in range(n): x = x0 + (x1 - x0) * (i + .5) / n + r.normal(0, .01); hh = r.uniform(.22, .34); rr = r.uniform(.028, .042); b.lathe([(rr, 0), (rr, hh * .6), (rr * .35, hh * .76), (rr * .35, hh), (0, hh)], (x, y, z), "carglass", lin(pal[r.integers(6)]) * 1.5, 8); r.random() < .6 and b.lathe([(rr * 1.02, hh * .15), (rr * 1.02, hh * .45)], (x, y, z), "plain", (.5, .42, .25), 8)


def r_noodle(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "ceramic", "checker", (.62, .60, .52)); m = (u0 + u1) / 2; w = u1 - u0
    b.bbox((u0 + .3, 0, -1.55), (u1 - 1.3, 1.02, -.95), "wood", (.55, .42, .34), .03, solid=True); b.bbox((u0 + .2, 1.02, -1.62), (u1 - 1.2, 1.08, -.80), "wood", (.8, .6, .45), .015); b.box((u0 + .3, .15, -.945), (u1 - 1.3, .20, -.93), "glow", AM, a=.4)
    for i in range(6): x = u0 + .75 + i * (w - 2.2) / 5; b.push((x, .0, -.35)); stool(b); b.stack.pop(); spot(b, f"noodle_seat{i}", (x, 0, -.35), np.pi, "sit", .46)
    for i in range(5): x = u0 + .8 + i * 1.05; b.lathe([(.04, 0), (.095, .07), (.092, .07), (.04, .012), (0, .012)], (x, 1.08, -1.05), "plastic", (.75, .72, .66), 16); b.lathe([(0, .055), (.088, .055)], (x, 1.08, -1.05), "lacquer", (.35, .12, .02), 14); b.cyl((x + .13, 1.09, -1.12), (x + .12, 1.09, -.90), .004, "wood", (.6, .3, .2), 4)
    b.bbox((u0 + .2, 0, -dep + .1), (u1 - .4, .92, -dep + .85), "metal", (.55, .55, .56), .02, solid=True)
    for i, c in enumerate(((.32, .10, .02), (.42, .30, .12), (.5, .45, .3))): x = u0 + 1. + i * 1.25; b.lathe([(.30, 0), (.32, .42), (.34, .42), (.31, .38), (0, .38)], (x, .92, -dep + .48), "metal", (.6, .6, .62), 22); b.lathe([(0, .381), (.31, .381)], (x, .92, -dep + .48), "lacquer", c, 20); b.emitter("steam", (x, 1.35, -dep + .5), .8)
    for y in (1.75, 2.2): b.box((u0 + .2, y, -dep + .02), (u1 - .3, y + .03, -dep + .32), "wood", (.6, .5, .4)); [b.lathe([(.05, 0), (.08, .06), (.07, .12), (0, .12)], (u0 + .4 + i * .28, y + .03, -dep + .18), "plastic", lin(["#c8c0b0", "#304a78", "#a03828"][r.integers(3)]), 12) for i in range(int((w - .8) / .28))]
    signquad(b, "s_menu", (u1 - .012, 1.9, -dep * .5), (0, 0, 1), (0, 1, 0)); b.light((u1 - .6, 1.9, -dep * .5), AM, 2.5, 4); 
    for i in range(3): x = u0 + 1. + i * (w - 2) / 2; b.tube([(x, 3.4, -1.1), (x, 2.45, -1.1)], .008, "rubber", (.02, .02, .02), 4); b.lathe([(.03, .12), (.16, 0), (.15, 0), (.03, .10)], (x, 2.33, -1.1), "lacquer", (.4, .03, .02), 16); b.lathe([(0, -.02), (.05, .01), (.03, .06)], (x, 2.33, -1.1), "glow", WARM, 10, a=1.); b.light((x, 2.2, -1.05), WARM, 11, 7)
    b.cbox((m, 3.36, -dep + 1.2), (w * .7, .05, .12), "glow", WARM, .7); b.light((m, 2.9, -dep + 1.2), WARM, 9, 7)
    for i in range(int(w / .8)): x = u0 + .4 + i * .8; b.quad([(x, 2.55, .05), (x + .72, 2.55, .05), (x + .72, 3.15, .05), (x, 3.15, .05)], "fabric", lin("#8a2018"), two=True)
    spot(b, "noodle_cook", (m - .6, 0, -2.2), 0, "work"); spot(b, "noodle_wash", (u1 - .9, 0, -2.3), 0.35, "work"); ZONES.append(["听雨面馆", *b.w((u0, 0, .8))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_bar(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "brick", "wood", (.35, .32, .34), (.35, .28, .25), (.05, .05, .06)); w = u1 - u0
    b.box((u0, 0, -.25), (u0 + 5.5, 3.4, 0), "brick", (.35, .32, .34)); b.collide((u0, 0, -.25), (u0 + 5.5, 3.4, 0)); b.box((u0 + 8.3, 0, -.25), (u1, .8, 0), "brick", (.35, .32, .34)); b.collide((u0 + 8.3, 0, -.25), (u1, 3.4, 0)); glassq([(u0 + 8.3, .8, -.1), (u1, .8, -.1), (u1, 3.0, -.1), (u0 + 8.3, 3.0, -.1)]); b.box((u0 + 8.3, 3.0, -.25), (u1, 3.4, 0), "brick", (.35, .32, .34)); [b.box((x - .04, .8, -.15), (x + .04, 3.0, -.05), "metal", (.08, .08, .09)) for x in np.linspace(u0 + 8.3, u1, 5)]
    for x in (u0 + 5.5, u0 + 8.3): b.box((x - .06, 0, -.28), (x + .06, 2.7, .04), "metal", (.07, .07, .08))
    b.box((u0 + 5.4, 2.7, -.28), (u0 + 8.4, 3.4, .02), "metal", (.07, .07, .08)); b.box((u0 + 5.6, 2.66, .02), (u0 + 8.2, 2.69, .04), "glow", CY, a=.5)
    # 吧台沿右墙
    bx = u1 - 2.2; b.bbox((bx, 0, -dep + .8), (bx + .6, 1.08, -2.0), "wood", (.22, .14, .12), .03, solid=True); b.bbox((bx - .08, 1.08, -dep + .7), (bx + .7, 1.14, -1.9), "lacquer", (.03, .03, .035), .015); b.box((bx - .015, .10, -dep + .8), (bx - .002, .15, -2.), "glow", CY, a=.6); b.box((bx - .07, 1.04, -dep + .8), (bx - .055, 1.06, -2.), "glow", MG, a=.6)
    for i in range(5): z = -2.6 - i * 1.15; b.push((bx - .55, 0, z)); stool(b, (.02, .02, .025), .72); b.stack.pop(); spot(b, f"bar_seat{i}", (bx - .55, 0, z), np.pi / 2, "sit", .72); b.lathe([(.028, 0), (.034, .09), (.030, .09), (.026, .01), (0, .01)], (bx + .15, 1.14, z + .2), "carglass", (.3, .3, .3), 12); b.lathe([(0, .06), (.030, .06)], (bx + .15, 1.14, z + .2), "glow", [OR, CY, MG, AM, GR][i], 12, a=.2)
    for y in (1.25, 1.7, 2.15): b.box((u1 - .38, y, -dep + .8), (u1 - .02, y + .03, -2.), "darkglass", (.05, .05, .06)); b.box((u1 - .36, y - .02, -dep + .8), (u1 - .34, y - .0, -2.), "glow", CY if y != 1.7 else MG, a=.5); b.push((u1 - .2, y + .03, -dep + .9), -np.pi / 2); bottles(b, 0, dep - 3.1, 0, 0, r, 34); b.stack.pop()
    b.light((u1 - .7, 1.9, -3.2), CY, 7, 5); b.light((u1 - .7, 1.9, -6.2), MG, 7, 5); spot(b, "bar_tender", (u1 - 1.05, 0, -4.4), -np.pi / 2, "work")
    # 小舞台与萨克斯手
    b.bbox((u0 + .6, 0, -dep + .3), (u0 + 4.2, .28, -dep + 2.6), "wood", (.2, .13, .11), .03, solid=True); b.box((u0 + .6, .12, -dep + 2.601), (u0 + 4.2, .16, -dep + 2.615), "glow", MG, a=.5); b.cyl((u0 + 3.6, .28, -dep + 2.2), (u0 + 3.6, 1.65, -dep + 2.2), .012, "metal", (.4, .4, .4), 8); b.lathe([(0, .10), (.035, .07), (.035, 0), (.015, -.05), (0, -.05)], (u0 + 3.6, 1.68, -dep + 2.22), "metal", (.5, .5, .52), 14, (0, .4, 1))
    spot(b, "bar_stage", (u0 + 2.4, .28, -dep + 1.5), 0.2, "work"); b.light((u0 + 2.4, 3.2, -dep + 2.6), "#ff60d0", 26, 8, 1, (0, -1, -.45), (np.cos(np.radians(34)), np.cos(np.radians(14)))); sign_flat(b, "h_music", u0 + 2.4, 2.75, -dep, .62, light=.9)
    for i, (x, z) in enumerate(((u0 + 1.7, -3.0), (u0 + 4.3, -4.0), (u0 + 7.6, -5.8))):
        b.push((x, 0, z)); table(b, .8, .74, (.05, .05, .055)); b.lathe([(.03, 0), (.04, .02), (.04, .10), (0, .10)], (0, .74, 0), "glow", AM, 10, a=.35); b.light((0, 1.1, 0), AM, 2.2, 3.5); b.stack.pop()
        for k, (dx, a) in enumerate(((-.75, np.pi / 2), (.75, -np.pi / 2))): b.push((x + dx, 0, z)); stool(b, (.12, .02, .03), .48); b.stack.pop(); spot(b, f"bar_table{i}{'ab'[k]}", (x + dx, 0, z), a, "sit", .48)
    sign_flat(b, "led_2", u0 + 7.5, 2.9, -dep, .8, light=.6); screen(b, 2, u0 + 6.6, 1.75, -dep, 1.6, 1.6, .35, .08, .5, (1, .3, .8)); b.cbox((u0 + w * .4, 3.36, -dep * .5), (.1, .05, dep * .7), "glow", BL, .4); b.light((u0 + w * .4, 2.9, -dep * .5), BL, 9, 9); ZONES.append(["蓝时酒吧", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_clinic(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "ceramic", "checker", (.55, .62, .62), (.8, .85, .85), (.35, .37, .38)); w = u1 - u0; m = (u0 + u1) / 2
    b.box((u0, 0, -.2), (u0 + 1.8, 3.4, 0), "ceramic", (.3, .4, .4)); b.collide((u0, 0, -.2), (u0 + 1.8, 3.4, 0)); b.box((u1 - 1.8, 0, -.2), (u1, 3.4, 0), "ceramic", (.3, .4, .4)); b.collide((u1 - 1.8, 0, -.2), (u1, 3.4, 0)); [b.quad([(x, .15, .03), (x + .28, .15, .03), (x + .28, 2.5, .03), (x, 2.5, .03)], "plastic", (.25, .5, .5), two=True) for x in (u0 + 1.85, u1 - 2.15)]
    b.push((m, 0, -dep * .55)); b.bbox((-.36, .42, -.95), (.36, .56, .75), "rubber", (.05, .10, .10), .05); b.push((0, .56, -.9), R=rotX(-.6)); b.bbox((-.34, 0, -.02), (.34, .85, .12), "rubber", (.05, .10, .10), .05); b.stack.pop(); b.lathe([(.34, 0), (.34, .06), (.12, .12), (.10, .42)], (0, 0, 0), "metal", (.4, .4, .42), 18); b.collide((-.4, 0, -1.2), (.4, 1, .8)); [b.bbox((s * .36, .62, -.7), (s * .46, .70, -.1), "metal", (.4, .4, .42), .02) for s in (-1, 1)]
    b.tube([(.9, 3.4, -.2), (.9, 2.7, -.2), (.35, 2.45, 0), (.1, 2.3, 0)], .03, "metal", (.6, .6, .62), 8); b.lathe([(0, 0), (.30, 0), (.32, .05), (.10, .12), (0, .12)], (0, 2.2, 0), "plastic", (.7, .72, .72), 22); b.lathe([(0, -.004), (.26, -.004)][::-1], (0, 2.2, 0), "glow", COOL, 22, a=1.); b.light((0, 2.1, 0), COOL, 26, 7, 1, (0, -1, 0), (np.cos(np.radians(62)), np.cos(np.radians(25))))
    b.tube([(-1.0, 0, -.6), (-1., 1.4, -.6), (-.7, 1.8, -.5), (-.4, 1.5, -.3)], .035, "metal", (.55, .56, .58), 8); [b.tube([(-.4, 1.5, -.3), (-.4 + dx, 1.35, -.2)], .006, "metal", (.7, .7, .72), 5) for dx in (-.04, 0, .04)]; b.stack.pop(); spot(b, "clinic_chair", (m, 0, -dep * .55 + .2), 0, "sit", .56)
    signquad(b, "s_clinic", (m - .2, 1.75, -dep + .02), (1, 0, 0), (0, 1, 0), 1.9, 1.3); b.light((m, 1.7, -dep + .8), "#30e8d0", 6, 5); b.bbox((u0 + .1, 0, -dep + .1), (u0 + .8, .9, -1.4), "metal", (.5, .52, .53), .02, solid=True)
    for i in range(9): z = -1.7 - i * .48; k = i % 3; b.push((u0 + .45, .9, z)); (b.bbox((-.15, 0, -.1), (.15, .10, .1), "plastic", (.6, .62, .62), .01) if k == 0 else b.lathe([(.05, 0), (.05, .16), (.03, .2), (0, .2)], (0, 0, 0), "carglass", (.1, .3, .25), 10) if k == 1 else b.tube([(-.2, .05, 0), (.05, .06, .02), (.22, .05, .0)], .035, "metal", (.6, .6, .62), 8)); b.stack.pop()
    for y in (1.6, 2.1): b.box((u0 + .02, y, -dep + .3), (u0 + .35, y + .03, -1.4), "metal", (.5, .5, .5)); [(b.push((u0 + .18, y + .03, -1.8 - i * .5)), b.tube([(0, .05, -.18), (0, .06, 0), (.02, .05, .16)], [.04, .035, .028], "metal", (.35, .36, .38), 8), b.stack.pop()) for i in range(int((dep - 2) / .5))]
    b.cbox((m, 3.36, -dep * .5), (.16, .05, dep * .7), "glow", COOL, .9); b.light((m, 2.9, -dep * .4), COOL, 14, 9); spot(b, "clinic_doc", (m + 1.25, 0, -dep * .55), -np.pi / 2 - .3, "work"); [(b.push((u1 - .45, 0, -1.6 - i * .75)), stool(b, (.1, .3, .3), .46), b.stack.pop(), spot(b, f"clinic_wait{i}", (u1 - .45, 0, -1.6 - i * .75), -np.pi / 2, "sit", .46)) for i in range(3)]; ZONES.append(["老K义体诊所", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_mart(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "plain", "ceramic", (.62, .66, .62), (.8, .8, .8), (.5, .5, .5)); w = u1 - u0
    b.box((u0 + 3.2, 0, -.2), (u1, .5, 0), "metal", (.3, .5, .4)); b.collide((u0 + 3.2, 0, -.2), (u1, 3, 0)); glassq([(u0 + 3.2, .5, -.1), (u1, .5, -.1), (u1, 2.9, -.1), (u0 + 3.2, 2.9, -.1)]); b.box((u0, 2.9, -.2), (u1, 3.4, 0), "plain", (.05, .35, .2)); [b.box((x - .03, .5, -.13), (x + .03, 2.9, -.07), "metal", (.5, .5, .5)) for x in np.linspace(u0 + 3.2, u1, 4)]
    pal = [lin(c) * .9 for c in ("#e03020", "#f0c020", "#30a050", "#2070d0", "#f07020", "#d050a0", "#f0f0e8", "#7040b0")]
    def shelf(x0, x1, z, two=True):
        b.box((x0, 0, z - .22), (x1, .12, z + .22), "metal", (.3, .3, .3)); b.box((x0, .12, z - .02), (x1, 1.65, z + .02), "metal", (.6, .6, .6)); b.collide((x0, 0, z - .24), (x1, 1.6, z + .24))
        for y in (.14, .55, .96, 1.37):
            b.box((x0, y - .02, z - .22), (x1, y, z + .22), "metal", (.62, .62, .62)); b.box((x0, y - .03, z + .22), (x1, y + .015, z + .225), "plain", (.7, .1, .05))
            for sd in ((-1, 1) if two else (1,)):
                x = x0 + .04
                while x < x1 - .1: ww = r.uniform(.07, .16); c = pal[r.integers(8)]; hh = r.uniform(.18, .33); n = r.integers(1, 4); [b.box((x + k * ww, y, z + sd * .04), (x + k * ww + ww * .92, y + hh, z + sd * .19), "lacquer", c * r.uniform(.8, 1.1), faces="xXYzZ") for k in range(n) if x + (k + 1) * ww < x1]; x += n * ww + .01
    for z in (-2.2, -4.0, -5.8): shelf(u0 + 1.4, u1 - 2.4, z)
    b.push((u0 + .03, 0, 0)); b.stack.pop(); b.bbox((u1 - 2.0, 0, -4.2), (u1 - 1.3, .95, -1.2), "plain", (.1, .4, .25), .03, solid=True); b.bbox((u1 - 2.05, .95, -4.25), (u1 - 1.25, 1.0, -1.15), "plain", (.7, .7, .68), .01); b.bbox((u1 - 1.8, 1.0, -2.6), (u1 - 1.5, 1.35, -2.3), "plastic", (.05, .05, .06), .02); b.box((u1 - 1.83, 1.05, -2.58), (u1 - 1.805, 1.32, -2.32), "glow", GR, a=.2); spot(b, "mart_clerk", (u1 - .8, 0, -2.7), -np.pi / 2, "work"); spot(b, "mart_buy", (u1 - 2.6, 0, -2.7), np.pi / 2, "stand"); spot(b, "mart_shelf", (u0 + 2.6, 0, -3.1), np.pi, "look")
    for i in range(int((w - 2) / 1.0)):       # 后墙冷柜
        x = u0 + .3 + i * 1.0; b.box((x, 0, -dep + .02), (x + .96, 2.2, -dep + .10), "plain", (.7, .75, .75)); [b.box((x + .04, y, -dep + .10), (x + .92, y + .02, -dep + .5), "metal", (.6, .6, .6)) for y in (.3, .72, 1.14, 1.56)]; [(b.push((x + .08, y + .02, -dep + .32)), bottles(b, 0, .82, 0, 0, r, 7), b.stack.pop()) for y in (.3, .72, 1.14, 1.56)]; b.box((x, 2.1, -dep + .1), (x + .96, 2.2, -dep + .55), "glow", COOL, a=.5); b.box((x - .02, 0, -dep + .1), (x + .02, 2.2, -dep + .56), "metal", (.4, .4, .4))
    b.collide((u0, 0, -dep), (u1, 2, -dep + .56)); [b.cbox((x, 3.36, -dep * .5), (.14, .05, dep * .8), "glow", "#eaf6ff", .9) for x in (u0 + 1.8, u0 + w * .55, u1 - 1.4)]; [b.light((x, 2.9, z), "#eaf6ff", 13, 8) for x, z in ((u0 + 2.4, -2.2), (u1 - 2.4, -2.2), (u0 + w / 2, -5.8))]; ZONES.append(["方圆便利", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_garage(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "corrugated", "concrete", (.35, .35, .37), (.5, .5, .5), (.08, .08, .09)); m = (u0 + u1) / 2
    b.push((m - 1.6, .55, -dep * .55), .25); CM.car(b, "sport", "#fcec0c"); b.collide((-1, -.5, -2.3), (1, 1.2, 2.3)); [b.bbox((x - .12, -.55, z - .5), (x + .12, -.02, z + .5), "rust", (.6, .45, .1), .02) for x in (-.8, .8) for z in (-1.3, 1.3)]; b.stack.pop()
    b.push((u1 - 1.7, 0, -2.8), .7); CM.bike(b, "#ff2438", lin("#c01020")); b.collide((-.3, 0, -1), (.3, 1.1, 1)); b.stack.pop(); b.bbox((u0 + .1, 0, -dep + .1), (u1 - .3, .9, -dep + .8), "rust", (.45, .2, .12), .02, solid=True)
    for i in range(int((u1 - u0 - 1) / .5)): x = u0 + .4 + i * .5; q = r.random(); (b.cbox((x, 1.7 + r.uniform(-.2, .3), -dep + .05), (.05, r.uniform(.2, .4), .03), "metal", (.5, .5, .52)) if q < .6 else b.lathe([(.12, 0), (.16, .02), (.16, .06), (.12, .08)], (x, 1.9, -dep + .03), "rubber", (.02, .02, .02), 14, (0, 0, 1))); q < .4 and b.bbox((x - .12, .9, -dep + .3), (x + .12, 1.12, -dep + .6), "metal", (.4, .1, .08), .01)
    for k in range(3): b.lathe([(.22, 0), (.33, .02), (.34, .10), (.33, .2), (.22, .22), (.22, 0)], (u0 + .6, k * .22, -1.0), "rubber", (.02, .02, .022), 20)
    b.collide((u0 + .25, 0, -1.35), (u0 + .95, .7, -.65)); [b.cbox((x, 3.36, -dep * .5), (.12, .05, dep * .7), "glow", COOL, .9) for x in (m - 3, m + 2.4)]; [b.light((x, 2.95, -dep * .5), COOL, 16, 9) for x in (m - 3, m + 2.4)]; sign_flat(b, "logo", u1 - 2, 2.3, -dep, .001, light=0); screen(b, 3, u1 - 2.2, 2.2, -dep, 1.8, 1.0, .35, .06, .6, (1, .8, .2)); spot(b, "garage_work", (m + .6, 0, -2.2), -1.9, "work"); spot(b, "garage_bench", (m + 1, 0, -dep + 1.3), np.pi, "work"); ZONES.append(["周野改装", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_tattoo(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "plaster", "wood", (.20, .14, .26), (.3, .26, .3), (.05, .05, .06)); m = (u0 + u1) / 2; b.box((u0, 0, -.15), (u0 + 1.4, 3.4, 0), "concrete", (.15, .13, .18)); b.collide((u0, 0, -.15), (u0 + 1.4, 3.4, 0))
    b.push((m + .4, 0, -dep * .6), .3); b.bbox((-.33, .5, -.95), (.33, .64, .9), "rubber", (.12, .02, .16), .05); b.lathe([(.3, 0), (.3, .05), (.08, .1), (.08, .5)], (0, 0, 0), "metal", (.3, .3, .32), 16); b.collide((-.35, 0, -1), (.35, .7, .95)); b.stack.pop()
    for i in range(14): x, y = u0 + .5 + (i % 7) * (u1 - u0 - 1) / 6, 1.35 + (i // 7) * .75; posterq(b, x, y, -dep + .01, r, sc=.55)
    tubeneon(b, [(u0 + .4, 2.75, -dep + .06), (u0 + 1.6, 3.05, -dep + .06), (m, 2.7, -dep + .06), (u1 - 1.4, 3.05, -dep + .06), (u1 - .4, 2.75, -dep + .06)], VT, .02, .8); b.light((m, 2.6, -dep + .8), VT, 12, 7); b.light((m, 2.4, -1.0), MG, 6, 5); b.bbox((u1 - .7, 0, -dep + .2), (u1 - .1, .9, -1.2), "metal", (.15, .15, .17), .02, solid=True); bottles_z = [b.lathe([(.02, 0), (.02, .09), (.01, .12), (0, .12)], (u1 - .4, .9, -1.5 - i * .12), "glow", [VT, MG, CY, YL][i % 4], 8, a=.10) for i in range(16)]
    spot(b, "tattoo_work", (m - .35, 0, -dep * .55), np.pi / 2 + .2, "work"); ZONES.append(["SUA INK", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


def r_pawn(b, u0, u1, dep, h, r):
    shell(b, u0, u1, dep, h, "wood", "checker", (.3, .22, .18), (.5, .45, .4), (.06, .05, .05)); m = (u0 + u1) / 2; b.bbox((u0, 0, -2.6), (u1, 1.05, -2.0), "wood", (.3, .2, .16), .02, solid=True); b.collide((u0, 0, -2.6), (u1, 3.4, -2.0)); b.bbox((u0, 1.05, -2.65), (u1, 1.1, -1.92), "lacquer", (.08, .03, .02), .01)
    for x in np.arange(u0, u1 + .01, .16): b.cyl((x, 1.1, -2.3), (x, 3.4, -2.3), .009, "metal", (.6, .45, .18), 6, cap=False) if abs(x - m) > .5 else None
    for y in (1.85, 2.6): b.box((u0, y - .012, -2.32), (u1, y + .012, -2.28), "metal", (.6, .45, .18))
    for i in range(3):
        for j in range(int((u1 - u0 - .4) / .55)): x = u0 + .35 + j * .55; y = .9 + i * .75; b.box((x - .26, y, -dep + .02), (x + .26, y + .02, -dep + .4), "wood", (.4, .3, .22)); q = r.integers(4); b.push((x, y + .02, -dep + .22)); (b.bbox((-.15, 0, -.1), (.15, .22, .1), "metal", (.5, .4, .2), .02) if q == 0 else b.tube([(-.14, .07, 0), (0, .10, 0), (.16, .07, .02)], [.05, .045, .03], "metal", (.5, .5, .52), 10) if q == 1 else b.lathe([(.08, 0), (.10, .08), (.05, .2), (.07, .3), (0, .3)], (0, 0, 0), "lacquer", (.05, .15, .25), 14) if q == 2 else b.lathe([(0, 0), (.12, .02), (.12, .05), (0, .07)], (0, .12, 0), "metal", (.7, .6, .3), 18, (0, .2, 1))); b.stack.pop()
    signquad(b, "s_pawn", (u1 - .012, 1.9, -1.0), (0, 0, 1), (0, 1, 0)); b.light((m, 2.7, -3.2), AM, 9, 6); b.light((m, 2.6, -1.), YL, 6, 5); b.lathe([(0, 0), (.08, .02), (.06, .10)], (m, 2.9, -1.2), "glow", AM, 14, a=.8); spot(b, "pawn_owner", (m, 0, -3.1), 0, "work"); ZONES.append(["莫记当铺", *b.w((u0, 0, 0))[[0, 2]].tolist(), *b.w((u1, 0, -dep))[[0, 2]].tolist()])


# ---- 主街西侧
lot(-30, -66, -12.5, -48, 88, "glass", "ENS", {"E": [(3, "glass", None, None), (3, "glass", "h_miyin", CY), (3, "glass", None, None)]}, strip=CY)
lot(-30, -48, -12.5, -30, 47, "mega", "E", {"E": [(5, "glass", "h_arcade", GR), (2, "door", None, None), (5, "grille", "h_cyber", None), (4, "glass", "h_wash", None)]}, strip=MG)
lot(-30, -30, -12.5, -9, 33, "tenement", "ES", {"E": [(5.2, "glass", None, None), (2.4, "door", None, None), (4.8, "shutter", "h_curry", None), (8.6, "room", "h_mart", None)], "S": [(4, "shutter", None, None), (2, "door", None, None), (4, "glass", "h_school", None), (7.5, "glass", None, None)]}, room=("E", 12.4, 21, 8.0, r_mart), wall="ceramic", tint=(.62, .66, .62))
lot(-30, 9, -12.5, 28, 29, "tenement", "EN", {"E": [(6, "glass", "h_theater", RD), (2.2, "door", None, None), (4, "grille", "h_tool", None), (4, "glass", None, None)], "N": [(6, "glass", None, None), (3, "door", None, None), (5, "shutter", "h_wash", None)]}, wall="brick", tint=(.8, .8, .8))
lot(-30, 28, -12.5, 48, 41, "capsule", "E", {"E": [(4, "wall", None, None), (4, "glass", "h_hotel", CY), (4, "shutter", None, None), (4, "glass", None, None)]})
lot(-30, 48, -12.5, 66, 102, "glass", "ES", {"E": [(5, "glass", "h_bank", AM), (5, "glass", None, None), (5, "glass", None, None)]}, strip=AM, lit=.45)
lot(-30, 74, -12.5, 112, 39, "tenement", "EN", None, wall="concrete", tint=(.6, .58, .55))
lot(-30, -112, -12.5, -84, 36, "mega", "ES", {"E": [(5, "glass", "h_police", BL), (3, "door", None, None), (5, "wall", None, None), (5, "shutter", None, None)]}, strip=BL)
# 哑巷东侧（面朝西）
lot(-42, -66, -30, -54, 19, "tenement", "WN", {"W": [(4, "shutter", None, None), (2, "door", None, None), (4, "grille", None, None)]}, wall="plaster", tint=(.55, .62, .60))
lot(-42, -54, -30, -42, 26, "tenement", "W", {"W": [(5, "glass", "h_music", None), (2, "door", None, None), (4, "shutter", None, None)]}, wall="brick", tint=(.75, .75, .75))
lot(-42, -42, -30, -30, 16, "indus", "W", {"W": [(4, "shutter", None, None), (4, "grille", "h_tool", None), (3, "wall", None, None)]}, tint=(.45, .5, .55))
lot(-42, -30, -30, -20, 23, "capsule", "W", {"W": [(4, "glass", None, MG), (3, "door", None, None), (3, "shutter", None, None)]}, tint=(.5, .42, .36))
lot(-42, -20, -30, -9, 28, "tenement", "WS", {"W": [(4, "wall", None, None), (3, "glass", None, None), (4, "shutter", None, None)], "S": [(4, "glass", "h_silent", None), (3, "door", None, None), (4, "wall", None, None)]}, wall="ceramic", tint=(.55, .60, .64))
lot(-42, 9, -30, 20, 24, "tenement", "WN", {"W": [(4, "shutter", None, None), (2.5, "door", None, None), (4, "glass", None, None)]}, wall="plaster", tint=(.66, .58, .50))
lot(-42, 20, -30, 32, 18, "tenement", "W", {"W": [(2, "wall", None, None), (7.6, "room", "h_clinic", None), (2.4, "door", None, None)]}, room=("W", 2.0, 9.6, 7.0, r_clinic), wall="ceramic", tint=(.50, .66, .66))
lot(-42, 32, -30, 44, 27, "mega", "W", {"W": [(4, "grille", None, None), (4, "glass", None, None), (4, "shutter", None, None)]}, strip=OR)
lot(-42, 44, -30, 56, 21, "tenement", "W", {"W": [(5, "shutter", None, None), (2, "door", None, None), (5, "glass", None, None)]}, wall="concrete", tint=(.6, .6, .58))
lot(-42, 56, -30, 66, 17, "indus", "WS", {"W": [(5, "wall", None, None), (5, "shutter", None, None)]}, tint=(.5, .4, .34))
# 哑巷西侧（面朝东）
lot(-64, -74, -50, -60, 24, "tenement", "E", {"E": [(5, "shutter", None, None), (2, "door", None, None), (5, "grille", None, None)]}, wall="plaster", tint=(.62, .56, .60))
lot(-64, -60, -50, -46, 31, "mega", "E", {"E": [(4, "glass", None, None), (4, "shutter", None, None), (3, "door", None, None)]}, strip=VT)
lot(-64, -46, -50, -34, 20, "tenement", "E", {"E": [(4, "wall", None, None), (5, "room", "h_pawn", None), (3, "shutter", None, None)]}, room=("E", 4.0, 9.0, 4.6, r_pawn), wall="brick", tint=(.7, .68, .66))
lot(-64, -34, -50, -22, 27, "capsule", "E", {"E": [(4, "glass", None, None), (3, "door", None, None), (4, "glass", None, None)]}, tint=(.46, .50, .54))
lot(-64, -22, -50, -9, 22, "tenement", "ES", {"E": [(1.6, "wall", None, None), (9.4, "room", "h_noodle", None), (2, "door", None, None)], "S": [(5, "glass", "h_curry", None), (3, "door", None, None), (5, "shutter", None, None)]}, room=("E", 1.6, 11.0, 5.0, r_noodle), wall="plaster", tint=(.70, .60, .48))
lot(-64, 9, -50, 22, 30, "tenement", "EN", {"E": [(4, "grille", None, None), (2.4, "door", None, None), (5, "glass", "h_fortune", None)]}, wall="concrete", tint=(.6, .6, .62))
lot(-64, 22, -50, 36, 21, "tenement", "E", {"E": [(4, "shutter", None, None), (5.6, "room", "h_tattoo", None), (4.4, "glass", None, None)]}, room=("E", 4.0, 9.6, 5.6, r_tattoo), wall="brick", tint=(.55, .5, .6))
lot(-64, 36, -50, 50, 34, "mega", "E", {"E": [(4, "glass", None, None), (3, "door", None, None), (5, "shutter", None, None)]}, strip=GR)
lot(-64, 50, -50, 62, 18, "indus", "E", {"E": [(5, "shutter", None, None), (5, "wall", None, None)]}, tint=(.42, .46, .50))
lot(-64, 62, -50, 74, 25, "tenement", "E", {"E": [(5, "glass", None, None), (2, "door", None, None), (4, "shutter", None, None)]}, wall="plaster", tint=(.5, .58, .54))
lot(-88, -30, -64, -9, 52, "glass", "S", strip=RD); lot(-88, 9, -64, 30, 44, "mega", "N", strip=AM)
# 主街东侧
lot(12.5, -66, 32, -46, 20, "indus", "WN", {"W": [(3, "wall", None, None), (12, "room", "h_garage", None), (2.4, "door", None, None), (2.6, "shutter", None, None)]}, room=("W", 3.0, 15.0, 9.0, r_garage), tint=(.42, .40, .36))
lot(12.5, -46, 32, -28, 43, "tenement", "W", {"W": [(5, "glass", "h_curry", None), (2.2, "door", None, None), (4, "shutter", None, None), (5, "glass", "h_music", None)]}, wall="concrete", tint=(.62, .60, .58))
lot(12.5, -28, 32, -9, 62, "mega", "WS", {"W": [(6, "glass", "h_cyber", None), (3, "door", None, None), (6, "glass", None, None)], "S": [(6, "glass", None, None), (6, "glass", "h_tool", None), (3, "door", None, None)]}, strip=CY)
lot(32, -30, 56, -9, 27, "tenement", "S", {"S": [(5, "shutter", None, None), (3, "door", None, None), (5, "grille", "h_wash", None), (5, "glass", None, None)]}, wall="brick", tint=(.8, .8, .8)); lot(56, -30, 82, -9, 94, "glass", "SW", strip=MG)
lot(56, 9, 80, 52, 58, "glass", "WN", {"W": [(5, "glass", None, None), (6, "glass", "h_theater", RD), (5, "glass", None, None), (5, "glass", None, None), (6, "glass", None, None), (4, "door", None, None)]}, strip=VT, lit=.6)
lot(12.5, 52, 56, 72, 35, "tenement", "NW", {"N": [(4, "glass", "h_music", None), (3, "door", None, None), (6, "shutter", None, None), (3.5, "wall", None, None), (14, "room", "h_blue", None), (3, "door", None, None), (5, "glass", None, None), (5, "grille", None, None)], "W": [(5, "glass", "h_noise", None), (3, "door", None, None), (6, "shutter", None, None), (5, "glass", None, None)]}, room=("N", 16.5, 30.5, 9.5, r_bar), wall="brick", tint=(.55, .55, .62))
lot(12.5, 72, 34, 112, 74, "glass", "W", strip=GR); lot(12.5, -112, 34, -84, 26, "indus", "WS", tint=(.4, .42, .45)); lot(34, -112, 60, -84, 48, "mega", "S", strip=OR); lot(-60, -112, -30, -84, 40, "capsule", "S")
lot(32, -66, 60, -30, 38, "tenement", "N", wall="concrete", tint=(.5, .5, .5))
