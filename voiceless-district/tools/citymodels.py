"""车辆与手持道具模型（程序化建模）。车头朝 +Z，原点在地面中心；道具原点在握持点。"""
import numpy as np
from meshkit import norm, rotX, rotY, rotZ, TAU

BLK = (.012, .012, .014); DK = (.03, .03, .034)


def _wheel(b, x, z, r, w, col, glow, sx):
    b.lathe([(r * 1.16, -w), (r * 1.16, w * .52), (r * 1.02, w * .52)], (x, r, z), "rubber", BLK, 22, (sx, 0, 0))                # 轮拱阴影
    b.lathe([(r * .72, w * .50), (r * .74, w * .62), (r * .96, w * .64), (r, w * .52), (r, -w * .5)], (x, r, z), "rubber", (.02, .02, .022), 24, (sx, 0, 0), smooth=True)
    b.lathe([(0, w * .52), (r * .16, w * .55), (r * .2, w * .42), (r * .60, w * .50), (r * .72, w * .56)], (x, r, z), "metal", (.35, .36, .38), 24, (sx, 0, 0))
    for k in range(5):
        a = k / 5 * TAU; d = np.array([0, np.sin(a), np.cos(a)]); p = np.array([x + sx * w * .56, r, z]); b.tube([p + d * r * .12, p + d * r * .68], .028, "metal", (.12, .12, .13), 6)
    if glow: b.lathe([(r * .73, w * .60), (r * .765, w * .645), (r * .80, w * .64)], (x, r, z), "glow", glow, 28, (sx, 0, 0), a=.35)


def car(b, kind="sedan", glow="#18e0ff", sign=None):
    P = {"sedan": dict(L=4.7, W=1.92, z=[-2.35, -2.25, -1.9, -1.35, -.65, .15, .55, 1.25, 1.85, 2.2, 2.35], top=[.80, .93, 1.00, 1.20, 1.33, 1.34, 1.24, .86, .72, .60, .50], belt=[.70, .84, .88, .87, .85, .84, .83, .78, .68, .57, .46], hw=[.80, .89, .94, .96, .95, .95, .95, .95, .93, .86, .74], rw=[.70, .78, .78, .66, .62, .62, .66, .80, .82, .76, .64], cab=(2, 7), r=.35, wz=(-1.42, 1.42)),
         "van": dict(L=4.9, W=1.95, z=[-2.45, -2.40, -2.0, -1.0, 0., 1.0, 1.35, 1.95, 2.3, 2.45], top=[1.75, 1.90, 1.94, 1.95, 1.95, 1.92, 1.82, 1.15, 1.0, .82], belt=[1.0, 1.02, 1.02, 1.0, 1.0, 1.0, .98, .95, .88, .72], hw=[.90, .96, .97, .97, .97, .97, .97, .96, .92, .82], rw=[.80, .84, .86, .86, .86, .85, .84, .88, .84, .74], cab=(1, 7), r=.36, wz=(-1.45, 1.5)),
         "sport": dict(L=4.6, W=2.0, z=[-2.3, -2.2, -1.8, -1.2, -.6, 0., .4, 1.1, 1.7, 2.1, 2.3], top=[.80, .92, .94, 1.02, 1.12, 1.13, 1.05, .74, .60, .48, .38], belt=[.72, .84, .84, .80, .76, .74, .72, .68, .58, .46, .34], hw=[.86, .97, 1.0, .99, .95, .94, .95, .99, .98, .90, .78], rw=[.80, .82, .74, .60, .56, .55, .58, .78, .84, .80, .68], cab=(3, 7), r=.35, wz=(-1.35, 1.38))}[kind]
    zc = np.array(P["z"]); t = np.linspace(0, len(zc) - 1, (len(zc) - 1) * 3 + 1); ip = lambda k: np.interp(t, np.arange(len(zc)), P[k]); z, top, belt, hw, rw = ip("z"), ip("top"), ip("belt"), ip("hw"), ip("rw"); n = len(z)
    for sx in (1, -1):
        low = np.zeros((n, 6, 3))
        for j, (f, y) in enumerate(((.86, np.full(n, .17)), (.97, np.full(n, .24)), (1.0, .24 + (belt - .24) * .30), (1.005, .24 + (belt - .24) * .62), (.985, .24 + (belt - .24) * .90), (.95, belt))): low[:, j] = np.stack([sx * hw * f, y, z], 1)
        b.loft(low, "paint", (1, 1, 1), flip=sx > 0)
        shoulder = np.stack([np.stack([sx * hw * .95, belt, z], 1), np.stack([sx * (hw * .95 * .25 + rw * .75) * .99, belt + np.minimum((top - belt) * .12, .05), z], 1)], 1); b.loft(shoulder, "paint", (1, 1, 1), flip=sx > 0)
        c0, c1 = P["cab"][0] * 3, P["cab"][1] * 3
        side = np.stack([shoulder[:, 1], np.stack([sx * rw, np.maximum(top - .06, belt + .01), z], 1)], 1)
        b.loft(side[c0:c1 + 1], "carglass", (.02, .024, .03), flip=sx > 0); b.loft(side[:c0 + 1], "paint", (1, 1, 1), flip=sx > 0); b.loft(side[c1:], "paint", (1, 1, 1), flip=sx > 0)
        roof = np.stack([side[:, 1], np.stack([sx * rw * .55, top - .01, z], 1), np.stack([0 * z, top, z], 1)], 1)
        wi = [np.argmin(np.abs(np.arange(n) - k * 3)) for k in range(len(zc))]; ws = (P["cab"][1] - 1) * 3 if kind != "van" else 5 * 3; rs = P["cab"][0] * 3
        b.loft(roof[:rs + 1], "paint", (1, 1, 1), flip=sx > 0); b.loft(roof[rs:rs + 4], "carglass", (.02, .024, .03), flip=sx > 0); b.loft(roof[rs + 3:ws + 1], "paint" if kind != "sport" else "carglass", (1, 1, 1) if kind != "sport" else (.02, .02, .03), flip=sx > 0); b.loft(roof[ws:c1 + 1], "carglass", (.02, .024, .03), flip=sx > 0); b.loft(roof[c1:], "paint", (1, 1, 1), flip=sx > 0)
        for k in (0, n - 1):                        # 车头/车尾封口
            pr = np.concatenate([low[k], side[k], roof[k][1:]]); c = np.array([0, .4, z[k]]); q = [[pr[i], pr[i + 1], c] for i in range(len(pr) - 1)] + [[pr[-1], [0, .17, z[k]], c], [[0, .17, z[k]], pr[0], c]]
            for tri in q:
                tri = np.array(tri); nn = np.cross(tri[1] - tri[0], tri[2] - tri[0]); tri = tri if nn[2] * (1 if k else -1) > 0 else tri[::-1]; b.add(tri, np.repeat([[0, 0, 1. if k else -1.]], 3, 0), tri[:, :2], [[0, 1, 2]], "paint" if k else "plastic", (1, 1, 1) if k else DK)
        for wz in P["wz"]: _wheel(b, sx * (hw.max() - .08), wz, P["r"], .13, None, glow, sx)
        zz = np.linspace(P["wz"][0] + .5, P["wz"][1] - .5, 9); hh = np.interp(zz, z, hw); b.tube(np.stack([sx * hh * 1.0, np.full(9, .205), zz], 1), .014, "glow", glow, 5, a=.30)          # 侧裙灯
        for dz in (-.55, .45): zz2 = np.full(6, dz); hh = np.interp(dz, z, hw); yb = np.interp(dz, z, belt); b.tube(np.stack([sx * hh * np.array([.98, 1.002, 1.006, 1.007, .99, .955]), np.linspace(.26, yb, 6), zz2], 1), .005, "plastic", BLK, 4, cap=False)
        m = np.interp(P["wz"][1] - .62, z, hw); b.bbox((sx * (m * .93), np.interp(.7, z, belt) - .02, .62), (sx * (m * .93 + .20), np.interp(.7, z, belt) + .11, .80), "paint", b=.03)
        fz = z[-2]; b.tube([(sx * hw[-1] * .30, belt[-1] - .02, z[-1] + .012), (sx * hw[-1] * .92, belt[-1] + .02, z[-1] - .012), (sx * hw[-3] * .99, belt[-3] + .0, z[-3])], .020, "glow", "#e8f4ff", 6, a=.85)
        b.tube([(0, belt[0] - .06, z[0] - .012), (sx * hw[0] * .95, belt[0] - .06, z[0] - .008), (sx * hw[2] * 1.0, belt[2] - .10, z[2])], .018, "glow", "#ff1428", 6, a=.55)
    b.box((-.62, .22, z[-1] - .06), (.62, .36, z[-1] + .02), "grate", (.4, .4, .4)); b.box((-hw[0] * .8, .20, z[0] - .03), (hw[0] * .8, .34, z[0] + .05), "plastic", DK); b.box((-.24, .40, z[0] - .016), (.24, .50, z[0] - .004), "glow", glow, a=.12)
    if sign:
        y = top.max(); b.bbox((-.42, y - .01, -.35), (.42, y + .20, -.12), "plastic", DK, .03); [b.rect((0, y + .10, zz), r, (0, 1, 0), .74, .15, "glow", sign, a=.35) for zz, r in ((-.115, (1, 0, 0)), (-.355, (-1, 0, 0)))]


def truck(b, glow="#ff7a18"):
    b.bbox((-1.15, .55, -3.6), (1.15, 3.05, 1.35), "corrugated", (.42, .44, .46), .05); b.bbox((-1.12, .45, 1.5), (1.12, 2.35, 3.3), "paint", (1, 1, 1), .14); b.bbox((-1.0, .30, -3.5), (1.0, .56, 3.2), "metal", DK, .03)
    b.quad([(-1.0, 1.35, 3.31), (1.0, 1.35, 3.31), (.96, 2.15, 3.31), (-.96, 2.15, 3.31)], "carglass", (.02, .024, .03))
    for sx in (1, -1):
        s = [(sx * 1.13, 1.35, 1.9), (sx * 1.13, 1.35, 3.1), (sx * 1.13, 2.1, 3.0), (sx * 1.13, 2.1, 1.9)]; b.quad(s if sx < 0 else s[::-1], "carglass", (.02, .024, .03))
        for wz in (-2.7, -1.7, 2.45): _wheel(b, sx * 1.02, wz, .46, .15, None, None, sx)
        b.tube([(sx * 1.16, .62, -3.5), (sx * 1.16, .62, 1.3)], .016, "glow", glow, 5, a=.35); b.cbox((sx * .85, .85, 3.32), (.36, .10, .04), "glow", "#fff0d8", .9); b.cbox((sx * .95, .75, -3.62), (.22, .12, .03), "glow", "#ff1428", .6); b.tube([(sx * 1.08, 1.7, 3.05), (sx * 1.38, 1.8, 3.1)], .015, "metal", DK, 5); b.bbox((sx * 1.3, 1.5, 3.04), (sx * 1.48, 1.95, 3.12), "plastic", DK, .02)


def bike(b, glow="#fcec0c", col=(1, 1, 1)):
    r = .33
    for z in (-.72, .74):
        b.lathe([(r * .80, -.06), (r, -.05), (r + .015, 0), (r, .05), (r * .80, .06), (r * .80, -.06)], (0, r, z), "rubber", (.02, .02, .022), 30, (1, 0, 0), smooth=True); b.lathe([(r * .74, -.045), (r * .8, -.045), (r * .8, .045), (r * .74, .045), (r * .74, -.045)], (0, r, z), "metal", (.3, .3, .32), 30, (1, 0, 0)); b.lathe([(0, -.05), (.10, -.05), (.10, .05), (0, .05)], (0, r, z), "metal", (.2, .2, .22), 16, (1, 0, 0))
        for sx in (-1, 1): b.lathe([(r * .62, .056 * sx), (r * .67, .062 * sx), (r * .72, .056 * sx)], (0, r, z), "glow", glow, 30, (1, 0, 0), a=.4)
    st = [(-1.0, .62, .10, .06), (-.75, .80, .15, .09), (-.35, .80, .17, .10), (-.05, .78, .20, .14), (.25, .92, .21, .16), (.50, .95, .17, .16), (.68, .86, .09, .10)]
    for sx in (1, -1):
        G = np.array([[(0, y + h, z), (sx * w * .8, y + h * .6, z), (sx * w, y, z), (sx * w * .8, y - h * .8, z), (0, y - h * 1.2, z)] for z, y, w, h in st]); b.loft(G, "paint", col, flip=sx < 0)
        b.tube([(sx * .09, .33, .74), (sx * .10, .66, .62), (sx * .09, .98, .48)], .024, "metal", (.25, .25, .27), 7); b.tube([(sx * .10, .33, -.72), (sx * .12, .45, -.2)], .028, "metal", (.2, .2, .22), 7); b.tube([(sx * .05, 1.02, .46), (sx * .34, 1.06, .32)], .016, "rubber", BLK, 6); b.bbox((sx * .10, .40, -.42), (sx * .19, .62, .32), "metal", (.10, .10, .11), .03); b.tube([(sx * .17, .32, -.15), (sx * .19, .34, -.95)], .035, "metal", (.3, .3, .32), 8)
    b.bbox((-.14, .88, -.62), (.14, .95, -.02), "rubber", (.02, .02, .022), .03); b.bbox((-.13, .32, -.35), (.13, .68, .30), "metal", (.08, .08, .09), .04); b.cbox((0, .88, .74), (.20, .05, .06), "glow", "#e8f4ff", .9); b.cbox((0, .70, -1.02), (.16, .03, .03), "glow", "#ff1428", .6); b.tube([(-.10, .33, .1), (-.24, .02, .02)], .012, "metal", DK, 5)


def av(b, glow="#18e0ff"):
    """空中飞车：楔形舱体 + 四个倾转推进器"""
    st = [(-3.0, 1.0, .75, .30), (-2.4, 1.1, 1.05, .55), (-1.0, 1.2, 1.2, .75), (.6, 1.15, 1.15, .72), (2.0, .95, .95, .42), (3.1, .75, .55, .14)]
    for sx in (1, -1):
        G = np.array([[(0, y + h, z), (sx * w * .6, y + h * .85, z), (sx * w, y + h * .15, z), (sx * w * .92, y - h * .4, z), (sx * w * .5, y - h * .7, z), (0, y - h * .75, z)] for z, y, w, h in st]); b.loft(G, "paint", (1, 1, 1), flip=sx < 0, smooth=False); b.loft(np.array([[g[0] * [1, 1, 1] + [0, .03, 0], g[1] + [sx * .02, .03, 0]] for g in G[2:5]]), "carglass", (.02, .03, .04), flip=sx < 0)
        for z in (-2.0, 1.7):
            c = np.array([sx * 1.75, 1.0, z]); b.lathe([(.44, -.28), (.56, -.18), (.58, .16), (.48, .28), (.42, .28), (.40, -.28), (.44, -.28)], c, "metal", (.18, .19, .21), 22); b.lathe([(0, -.20), (.40, -.24)], c, "glow", glow, 22, a=.7); b.bbox((sx * .9, .92, z - .18), (sx * 1.3, 1.08, z + .18), "paint", b=.03)
        b.tube([(sx * .9, .85, 2.6), (sx * 1.15, 1.0, 1.0), (sx * 1.2, 1.05, -2.2)], .025, "glow", glow, 5, a=.45)
    b.cbox((0, .72, 3.1), (.7, .06, .05), "glow", "#ffffff", 1.); b.cbox((0, 1.05, -3.03), (1.1, .08, .04), "glow", "#ff1428", .7)


def train(b):
    """悬挂空轨车厢（挂点在顶部 y=0）"""
    th = np.linspace(0, TAU, 25); prof = np.stack([np.sign(np.cos(th)) * np.abs(np.cos(th)) ** .45 * 1.35, np.sign(np.sin(th)) * np.abs(np.sin(th)) ** .45 * 1.45 - 2.1], 1); z = np.linspace(-8.5, 8.5, 9); sc = np.array([.72, .95, 1, 1, 1, 1, 1, .95, .72])
    G = np.array([[(x * s, (y + 2.1) * (s * .4 + .6) - 2.1, zz) for x, y in prof] for zz, s in zip(z, sc)]); b.loft(G, "paint", (1, 1, 1), flip=True)
    for sx in (1, -1):
        for k in range(7): b.rect((sx * 1.37, -1.75, -6.3 + k * 2.1), (0, 0, -sx), (0, 1, 0), 1.7, .95, "glow", "#ffd9a0", a=.16)
        b.box((sx * 1.36, -2.85, -7), (sx * 1.375, -2.75, 7), "glow", "#38ff9a", a=.4)
    for s in (1, -1): b.rect((0, -1.8, s * 8.52), (s, 0, 0), (0, 1, 0), 1.3, .8, "carglass", (.02, .03, .04)); b.cbox((0, -2.75, s * 8.5), (1.3, .08, .06), "glow", "#ffffff" if s > 0 else "#ff1428", .8)
    for zz in (-5.5, 5.5): b.bbox((-.35, -.75, zz - .8), (.35, .05, zz + .8), "metal", (.12, .12, .13), .05)


def drone(b, glow="#ff2438"):
    b.lathe([(0, -.10), (.16, -.08), (.22, 0), (.16, .08), (0, .10)], (0, 0, 0), "paint", (1, 1, 1), 18, smooth=True); b.lathe([(0, .02), (.05, .015), (.06, 0)], (0, -.02, .20), "glow", glow, 14, (0, 0, 1), a=.9)
    for sx in (-1, 1):
        for sz in (-1, 1): b.tube([(sx * .12, .02, sz * .12), (sx * .30, .05, sz * .30)], .014, "metal", DK, 6); b.lathe([(.13, .03), (.145, .05), (.145, .07), (.13, .07), (.13, .03)], (sx * .32, 0, sz * .32), "metal", (.1, .1, .11), 18); b.lathe([(0, .055), (.125, .055)], (sx * .32, 0, sz * .32), "plastic", (.03, .03, .03), 14)


VEH = {"sedan": lambda b: car(b, "sedan", "#18e0ff"), "sport": lambda b: car(b, "sport", "#ff28c8"), "van": lambda b: car(b, "van", "#ffb030"), "taxi": lambda b: car(b, "sedan", "#fcec0c", "#fcec0c"), "police": lambda b: car(b, "sport", "#2f6bff", "#2f6bff"), "truck": truck, "bike": bike, "av": av, "train": train, "drone": drone}


# ------------------------------------------------------------ 手持道具
# 约定：握在手中时 +Y 为拇指方向（向上），+Z 为手指朝向（向前）
def umbrella(b):
    b.cyl((0, -.10, 0), (0, .86, 0), .0065, "metal", (.4, .4, .42), 8); b.tube([(0, -.10, 0), (0, -.15, .005), (0, -.17, .03), (0, -.15, .055)], .010, "plastic", BLK, 8)
    R = .56; top = .88; n = 8; m = 7
    for k in range(n):
        a0, a1 = k / n * TAU, (k + 1) / n * TAU; G = np.zeros((m, 5, 3))
        for i, s in enumerate(np.linspace(0, 1, m)):
            r = R * np.sin(s * 1.18) / np.sin(1.18); y = top - .26 * (1 - np.cos(s * 1.25)) / (1 - np.cos(1.25))
            for j, t in enumerate(np.linspace(0, 1, 5)): a = a0 + (a1 - a0) * t; sag = 1 - .10 * s * s * np.sin(t * np.pi); G[i, j] = (np.sin(a) * r * sag, y + .018 * s * np.sin(t * np.pi), np.cos(a) * r * sag)
        b.loft(G, "canopy", (1, 1, 1), flip=False); b.loft(G - [0, .003, 0], "canopy", (.35, .35, .38), flip=True)
        rib = np.array([[np.sin(a0) * R * np.sin(s * 1.18) / np.sin(1.18), top - .26 * (1 - np.cos(s * 1.25)) / (1 - np.cos(1.25)) - .006, np.cos(a0) * R * np.sin(s * 1.18) / np.sin(1.18)] for s in np.linspace(0, 1, 6)]); b.tube(rib, .0022, "metal", (.4, .4, .42), 4)
        b.tube([[0, .62, 0], rib[3]], .0018, "metal", (.4, .4, .42), 4)
    e = np.array([[np.sin(a) * R * 1.0, top - .262, np.cos(a) * R] for a in np.linspace(0, TAU, 33)]); b.tube(e, .0035, "glowtint", (1, 1, 1), 5, a=.25)


def phone(b):
    b.bbox((-.036, -.05, -.005), (.036, .105, .004), "plastic", (.03, .03, .035), .006); b.rect((0, .0275, -.0056), (-1, 0, 0), (0, 1, 0), .062, .138, "glow", "#7ac8ff", a=.12)
def tablet(b):
    b.bbox((-.13, -.09, -.005), (.13, .09, .005), "plastic", (.04, .04, .045), .008); b.rect((0, 0, -.0056), (-1, 0, 0), (0, 1, 0), .235, .155, "glow", "#58e0ff", a=.10)
def cigarette(b):
    b.cyl((0, 0, -.01), (0, 0, .055), .0038, "plastic", (.8, .78, .72), 8); b.cyl((0, 0, .055), (0, 0, .062), .0039, "glow", "#ff5010", 8, a=.7)
def bottle(b):
    b.lathe([(0, -.11), (.036, -.11), (.038, -.10), (.038, .06), (.014, .115), (.013, .17), (.016, .172), (.016, .185), (0, .185)], (0, 0, 0), "carglass", (.05, .16, .05), 18, smooth=True); b.lathe([(.0385, -.06), (.0385, .03)], (0, 0, 0), "plain", (.6, .5, .3), 18)
def glass(b):
    b.lathe([(0, -.04), (.028, -.04), (.034, .05), (.031, .05), (.026, -.03), (0, -.03)], (0, 0, 0), "carglass", (.3, .33, .36), 16); b.lathe([(0, .025), (.030, .025)], (0, 0, 0), "glow", "#ff9020", 16, a=.12)
def shaker(b): b.lathe([(0, -.10), (.036, -.10), (.043, .03), (.036, .08), (.022, .10), (.020, .125), (0, .13)], (0, 0, 0), "metal", (.75, .76, .78), 20, smooth=True)
def ladle(b): b.tube([(0, .10, 0), (0, -.10, .01), (0, -.26, .02)], .006, "metal", (.7, .7, .72), 7); b.lathe([(0, -.045), (.030, -.036), (.045, 0), (.042, 0), (.028, -.033), (0, -.041)], (0, -.27, .05), "metal", (.7, .7, .72), 16, smooth=True)
def broom(b):
    b.cyl((0, -.95, 0), (0, .55, 0), .013, "wood", (.6, .5, .4), 8); b.bbox((-.16, -1.02, -.025), (.16, -.94, .025), "plastic", (.8, .35, .05), .01)
    r = np.random.default_rng(2)
    for i in range(26): x = -.15 + .3 * i / 25; b.tube([(x, -1.02, 0), (x * 1.12 + r.normal(0, .004), -1.16, r.normal(0, .02))], .0045, "plastic", (.55, .5, .1), 4, cap=False)
def flyer(b):
    b.rect((0, .06, 0), (1, 0, 0), (0, 1, 0), .10, .15, "plain", (.75, .73, .66), two=True)
def chip(b):
    b.bbox((-.018, -.004, -.026), (.018, .006, .026), "plastic", (.03, .03, .04), .003); b.box((-.012, .0061, -.018), (.012, .0075, .018), "glow", "#18e0ff", a=.9)
def parcel(b):
    b.bbox((-.13, -.08, -.10), (.13, .08, .10), "cardboard", (1, 1, 1), .006); b.box((-.025, -.082, -.102), (.025, .082, .102), "plastic", (.6, .5, .1)); b.rect((.07, .0815, .02), (1, 0, 0), (0, 0, -1), .06, .08, "plain", (.8, .8, .8))
def scanner(b):
    b.bbox((-.018, -.07, -.02), (.018, .03, .02), "plastic", (.05, .05, .06), .006); b.bbox((-.026, .02, -.05), (.026, .075, .09), "paint", (.75, .78, .8), .010); b.lathe([(0, .002), (.018, .002), (.022, -.004)], (0, .047, .092), "glow", "#38ff9a", 14, (0, 0, 1), a=.9); b.rect((0, .0765, .01), (1, 0, 0), (0, 0, -1), .036, .06, "glow", "#40e0ff", a=.2)
def sax(b):
    P = np.array([(0, .32, -.16), (0, .345, -.10), (0, .33, -.03), (0, .26, .0), (0, .05, .015), (0, -.18, .035), (0, -.30, .07), (0, -.335, .13), (0, -.29, .19), (0, -.16, .22), (0, -.05, .245)]); r = np.array([.007, .009, .011, .014, .020, .028, .033, .037, .044, .058, .085]); t = np.linspace(0, 10, 41); PP = np.stack([np.interp(t, np.arange(11), P[:, i]) for i in range(3)], 1); rr = np.interp(t, np.arange(11), r)
    for _ in range(3): PP[1:-1] = (PP[:-2] + PP[1:-1] * 2 + PP[2:]) / 4
    b.tube(PP, rr, "metal", (.95, .62, .20), 16, cap=False); b.lathe([(.085, 0), (.092, .006), (.080, .0)], PP[-1], "metal", (.95, .66, .24), 20, norm(PP[-1] - PP[-3])); b.tube([PP[0], PP[0] + [0, -.012, -.05]], .009, "plastic", BLK, 8)
    for i in range(9): q = PP[8 + i * 2]; b.lathe([(0, .010), (.013, .010), (.014, 0)], q + [.022, 0, 0], "metal", (.9, .7, .35), 10, (1, 0, .2)); b.tube([q + [.026, .015, 0], q + [.026, -.02, 0]], .002, "metal", (.9, .7, .35), 4)
def paperlamp(b):
    b.lathe([(.05, -.30), (.085, -.24), (.095, -.17), (.085, -.10), (.05, -.05)], (0, 0, 0), "glow", "#ffa040", 16, a=.18, smooth=True); b.tube([(0, .02, 0), (0, -.05, 0)], .003, "wood", (.4, .3, .2), 5); b.lathe([(.05, -.05), (.05, -.035), (0, -.035)], (0, 0, 0), "wood", (.3, .2, .12), 14)
def cane(b): b.cyl((0, -.80, 0), (0, .03, 0), .011, "wood", (.4, .26, .16), 8); b.tube([(0, .03, -.05), (0, .05, 0), (0, .035, .06)], .014, "wood", (.4, .26, .16), 8)
def wrench(b): b.cyl((0, -.05, 0), (0, .14, 0), .009, "metal", (.6, .6, .62), 8); b.bbox((-.022, .13, -.008), (.022, .175, .008), "metal", (.6, .6, .62), .004)
def recorder(b):
    b.bbox((-.028, -.055, -.012), (.028, .055, .012), "metal", (.22, .20, .18), .004); [b.lathe([(0, .002), (.010, .002), (.012, 0)], (sx * .013, .02, -.012), "metal", (.7, .6, .4), 12, (0, 0, -1)) for sx in (-1, 1)]; b.cbox((0, -.03, -.0125), (.03, .006, .002), "glow", "#ff2438", .8)
def cards(b): [b.rect((-.02 + i * .012, .05, i * .001), rotZ(.3 - i * .15) @ [1, 0, 0], rotZ(.3 - i * .15) @ [0, 1, 0], .045, .075, "plain", (.35, .12, .5), two=True) for i in range(5)]
def skewer(b): b.cyl((0, -.05, 0), (0, .20, 0), .002, "wood", (.7, .55, .35), 5); [b.bbox((-.012, .04 + i * .034, -.012), (.012, .068 + i * .034, .012), "plain", (.35, .12, .05), .004) for i in range(5)]
def notebook(b): b.bbox((-.07, -.05, -.008), (.07, .13, .008), "cardboard", (.35, .2, .15), .003)


PROPS = dict(umbrella=umbrella, phone=phone, tablet=tablet, cigarette=cigarette, bottle=bottle, glass=glass, shaker=shaker, ladle=ladle, broom=broom, flyer=flyer, chip=chip, parcel=parcel, scanner=scanner, sax=sax, paperlamp=paperlamp, cane=cane, wrench=wrench, recorder=recorder, cards=cards, skewer=skewer, notebook=notebook)
