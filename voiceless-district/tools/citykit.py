"""城市零件库：材质表、招牌、立面风格、街道设施。所有函数在 Mesh 的当前局部坐标系内工作。
立面局部坐标：x 沿墙面向右，y 向上，z 为朝外（z<0 是建筑内部）。"""
import json, os
import numpy as np
from meshkit import Mesh, lin, norm, rotX, rotY, rotZ, TAU

AS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "world")
SG = json.load(open(AS + "/signs.json"))["signs"]; TILE = json.load(open(AS + "/tiles.json"))
CY, MG, YL, RD, OR, VT, GR, WH, AM, BL = ("#18e0ff", "#ff28c8", "#fcec0c", "#ff2438", "#ff7a18", "#8a4bff", "#38ff9a", "#e8f4ff", "#ffb030", "#2f6bff")
WARM, COOL = "#ffcf90", "#cfe4ff"

# 材质：名称 -> (种类, 贴图, 每块米数, 粗糙倍率, 金属倍率, 法线倍率)
# 种类 0 标准 1 窗户(室内映射) 2 招牌 3 动态广告屏 4 自发光 5 路面 6 路面标线 7 海报 8 可染色漆面
_M = [("asphalt", 5, "asphalt", 3.0, 1, 1, 1), ("pave", 0, "pave", 2.4, 1, 1, 1), ("slab", 0, "slab", 2.6, 1, 1, 1), ("concrete", 0, "concrete", 4.0, 1, 1, 1), ("plaster", 0, "plaster", 4.0, 1, 1, 1), ("brick", 0, "brick", 1.7, 1, 1, 1),
      ("ceramic", 0, "ceramic", 1.4, 1, 1, 1), ("panel", 0, "panel", 3.4, 1, 1, 1), ("corrugated", 0, "corrugated", 1.4, 1, 1, 1), ("rust", 0, "rust", 2.0, 1, 1, 1), ("metal", 0, "metal", 1.0, 1, 1, 1), ("shutter", 0, "shutter", 1.0, 1, 1, 1), ("grate", 0, "grate", .7, 1, 1, 1),
      ("wood", 0, "wood", 1.3, 1, 1, 1), ("fabric", 0, "fabric", .5, 1, 1, 1), ("plastic", 0, "plastic", .8, 1, 1, 1), ("cardboard", 0, "cardboard", .7, 1, 1, 1), ("greeble", 0, "greeble", 5.0, 1, 1, 1), ("checker", 0, "checker", 1.6, 1, 1, 1), ("plain", 0, "plain", 1.0, 1, 0, 1), ("precast", 0, "precast", 3.2, 1, 1, 1),
      ("rubber", 0, "plastic", .8, 1.7, 0, 1), ("lacquer", 0, "plain", 1.0, .45, 0, .3), ("carglass", 0, "plain", 1.0, .10, 0, 0), ("darkglass", 0, "plain", 2.0, .14, .0, .15), ("canopy", 8, "fabric", .5, .8, 0, 1), ("paint", 8, "plain", 1.0, .42, .35, .2),
      ("win_res", 1, "plain", 1.0, .1, 0, 0), ("win_off", 1, "plain", 1.0, .06, 0, 0), ("win_shop", 1, "plain", 1.0, .08, 0, 0), ("win_far", 1, "panel", 3.0, .4, 0, 0),
      ("sign", 2, "plain", 1.0, .35, 0, 0), ("ad", 3, "plain", 1.0, .3, 0, 0), ("glow", 4, "plain", 1.0, .4, 0, 0), ("glowtint", 4, "plain", 1.0, .4, 0, 0), ("mark", 6, "asphalt", 3.0, .8, 0, .6), ("poster", 7, "plain", 1.0, 1.4, 0, .5)]
MATS = {m[0]: i for i, m in enumerate(_M)}
WINROOM = {"win_res": (3.0, 3.1, 4.2), "win_off": (4.2, 3.6, 6.5), "win_shop": (5.0, 3.6, 5.5), "win_far": (3.4, 3.4, 4.0)}


def mats_json():
    return dict(names=[m[0] for m in _M], rows=[[m[1], TILE.index(m[2]), 1 / m[3], m[4], m[5], m[6], *WINROOM.get(m[0], (0, 0, 0))] for m in _M])


# ---------------------------------------------------------------- 招牌
AVG = {k: np.array(v["avg"]) for k, v in SG.items()}
LK = 5.0          # 招牌光照系数


def signquad(b, k, c, r, u, w=None, h=None, flick=0, mat="sign", es=None):
    s = SG[k]; w = w or s["w"]; h = h or s["h"]; x0, y0, x1, y1 = s["uv"]; e = (s["es"] if es is None else es)
    b.rect(c, r, u, w, h, mat, uv=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], raw=[s["layer"], flick, int(np.random.default_rng(int(abs(c[0] * 71 + c[1] * 13 + c[2] * 7))).integers(256)), int(min(e / 4, 1) * 255)])


def signlight(b, k, p, scale=1.0, flick=0, w=None, h=None, kind=0, dir=(0, 0, 1)):
    s = SG[k]; w = w or s["w"]; h = h or s["h"]; c = AVG[k]; P = c.sum() * w * h * s["es"]
    if P < .02: return
    cc = c / c.max(); b.light(p, cc, min(P * LK * scale, 26), 5.5 + min(np.sqrt(w * h) * 2.2, 8), flick=flick, sign=True)


def sign_flat(b, k, x, y, z=0., sc=1., flick=0, light=1.0, depth=.16):
    """贴墙招牌：外框箱体 + 灯面"""
    s = SG[k]; w, h = s["w"] * sc, s["h"] * sc
    b.bbox((x - w / 2 - .05, y - h / 2 - .05, z), (x + w / 2 + .05, y + h / 2 + .05, z + depth), "metal", (.06, .06, .07), .03); signquad(b, k, (x, y, z + depth + .004), (1, 0, 0), (0, 1, 0), w, h, flick)
    if light: signlight(b, k, (x, y - h * .2, z + depth + .55), light, flick, w, h)


def sign_blade(b, k, x, y, z=0., sc=1., flick=0, gap=.35, light=1.0, t=.18):
    """侧挑招牌：垂直于墙面，双面发光，带支架"""
    s = SG[k]; w, h = s["w"] * sc, s["h"] * sc; zc = z + gap + w / 2
    b.bbox((x - t / 2, y - h / 2 - .06, zc - w / 2 - .06), (x + t / 2, y + h / 2 + .06, zc + w / 2 + .06), "metal", (.05, .05, .06), .03)
    signquad(b, k, (x + t / 2 + .004, y, zc), (0, 0, -1), (0, 1, 0), w, h, flick); signquad(b, k, (x - t / 2 - .004, y, zc), (0, 0, 1), (0, 1, 0), w, h, flick)
    for yy in (y - h * .36, y + h * .36): b.cbox((x, yy, z + gap / 2), (.05, .05, gap), "metal", (.1, .1, .1))
    if light: signlight(b, k, (x, y - h * .25, zc), light * 1.3, flick, w, h)


def screen(b, ad, x, y, z, w, h, es=.5, depth=.25, light=1.0, col=(.3, .7, 1.)):
    b.bbox((x - w / 2 - .12, y - h / 2 - .12, z), (x + w / 2 + .12, y + h / 2 + .12, z + depth), "metal", (.05, .05, .055), .05)
    b.rect((x, y, z + depth + .005), (1, 0, 0), (0, 1, 0), w, h, "ad", uv=[[0, 0], [1, 0], [1, 1], [0, 1]], raw=[ad, int(np.clip(w / h * 40, 0, 255)), int(np.clip(h * 8, 0, 255)), int(es * 255)])
    if light: b.light((x, y - h * .1, z + depth + min(w, h) * .45), col, min(w * h * es * light * 1.2, 70), 10 + np.sqrt(w * h) * 1.6, sign=True)


def tubeneon(b, pts, col, r=.022, a=.5, light=0, flick=0):
    b.tube(pts, r, "glow", col, 6, a=a)
    if light: p = np.mean(np.asarray(pts, float), 0); b.light(p + np.array([0, 0, .3]), col, light, 6, flick=flick)


# ---------------------------------------------------------------- 立面零件
def win(b, x0, x1, y0, y1, z, mat="win_res", lit=.45, r=None, hue=None):
    r = r or np.random; raw = [int(r.integers(256)) if hue is None else hue, int(np.clip(lit, 0, 1) * 255), int(r.integers(256)), 255]
    b.quad([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], mat, uv=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], raw=raw)


def hole(b, x0, x1, y0, y1, d, mat, col):
    """窗洞四周的侧壁"""
    b.quad([(x0, y0, 0), (x1, y0, 0), (x1, y0, -d), (x0, y0, -d)], mat, col); b.quad([(x0, y1, -d), (x1, y1, -d), (x1, y1, 0), (x0, y1, 0)], mat, col * .6)
    b.quad([(x0, y0, 0), (x0, y0, -d), (x0, y1, -d), (x0, y1, 0)], mat, col * .8); b.quad([(x1, y0, -d), (x1, y0, 0), (x1, y1, 0), (x1, y1, -d)], mat, col * .8)


def ac(b, x, y, z, r, s=1.0):
    w, h, d = .82 * s, .58 * s, .34 * s; c = np.array([.42, .42, .40]) * r.uniform(.6, 1.1)
    b.bbox((x - w / 2, y, z), (x + w / 2, y + h, z + d), "rust" if r.random() < .3 else "plastic", c, .025); b.lathe([(h * .40, .0), (h * .42, .012), (h * .36, .014), (h * .34, -.02), (0, -.02)], (x - w * .13, y + h * .5, z + d), "metal", (.09, .09, .10), 16, (0, 0, 1))
    for k in range(3): b.cbox((x - w * .13, y + h * .5, z + d + .008), (h * .76, .012, .006), "metal", (.3, .3, .3)) if k == 0 else b.cbox((x - w * .13, y + h * (.28 + .22 * k), z + d + .008), (h * .6, .008, .006), "metal", (.3, .3, .3))
    for sx in (-.3, .3): b.cbox((x + sx * w, y - .03, z + d * .5), (.03, .05, d), "metal", (.12, .12, .12))
    b.tube([(x + w * .42, y + .1, z + .05), (x + w * .55, y - .15, z + .04), (x + w * .55, y - r.uniform(.5, 1.6), z + .03)], .015, "rubber", (.25, .25, .23), 5, cap=False)


def cage(b, x0, x1, y0, y1, d=.42, col=(.10, .10, .10)):
    n = max(3, int((x1 - x0) / .16))
    for i in range(n + 1): x = x0 + (x1 - x0) * i / n; b.box((x - .008, y0, d - .016), (x + .008, y1, d), "metal", col, faces="xXzZ")
    for y in (y0, (y0 + y1) / 2, y1): b.box((x0, y - .012, d - .02), (x1, y + .012, d + .004), "metal", col); [b.box((x - .012, y - .012, 0), (x + .012, y + .012, d), "metal", col) for x in (x0, x1)]
    b.box((x0, y0 - .01, 0), (x1, y0 + .01, d), "grate", (.4, .4, .4))


def awning(b, x0, x1, y, d=1.1, drop=.45, col=(.5, .1, .08), stripes=None, val=.16):
    n = max(1, int((x1 - x0) / .45)) if stripes is not None else 1
    for i in range(n):
        a, c = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n; cc = col if i % 2 == 0 else stripes
        b.quad([(a, y - drop, d), (c, y - drop, d), (c, y, .02), (a, y, .02)], "fabric", cc); b.quad([(a, y, .0), (c, y, .0), (c, y - drop - .01, d), (a, y - drop - .01, d)], "fabric", np.asarray(cc) * .5); b.quad([(a, y - drop - val, d), (c, y - drop - val, d), (c, y - drop, d), (a, y - drop, d)], "fabric", cc, two=True)
    for x in (x0, x1): b.tube([(x, y, .02), (x, y - drop, d)], .014, "metal", (.2, .2, .2), 5); b.tube([(x, y - drop - .4, .02), (x, y - drop, d)], .012, "metal", (.2, .2, .2), 5)


def laundry(b, x0, x1, y, z, r):
    b.tube([(x0, y, z), (x1, y, z)], .008, "metal", (.3, .3, .3), 4)
    x = x0 + .08; pal = ["#8a3030", "#304a7a", "#c8c4b8", "#2e6a5a", "#c89040", "#6a4a80", "#d8d8d8", "#30343c"]
    while x < x1 - .3:
        w = r.uniform(.28, .5); h = r.uniform(.45, .85); c = lin(pal[r.integers(8)]) * .8; g = np.array([[[x + w * i / 4, y - h * j / 3, z + .03 * np.sin(i * 2 + j + x * 5) * j / 3] for j in range(4)] for i in range(5)]); b.loft(g, "fabric", c); b.loft(g, "fabric", c * .8, flip=True); x += w + r.uniform(.05, .2)


def balcony(b, x0, x1, y, d, r, col, solid=False):
    b.box((x0, y - .14, 0), (x1, y, d), "concrete", col); n = int((x1 - x0) / .14)
    if solid: b.box((x0, y, d - .08), (x1, y + 1.0, d), "corrugated", np.array(col) * .9); [b.box((x - .04, y, 0), (x + .04, y + 1.0, d), "corrugated", col) for x in (x0 + .04, x1 - .04)]
    else:
        for i in range(n + 1): x = x0 + (x1 - x0) * i / n; b.box((x - .008, y, d - .03), (x + .008, y + 1.0, d - .014), "metal", (.08, .08, .08), faces="xXzZ")
        b.box((x0, y + 1.0, d - .05), (x1, y + 1.05, d), "metal", (.1, .1, .1)); [b.box((x - .02, y + 1.0, 0), (x + .02, y + 1.05, d), "metal", (.1, .1, .1)) for x in (x0, x1)]
    k = r.random()
    if k < .35: laundry(b, x0 + .1, x1 - .1, y + 2.1, d * .75, r)
    elif k < .55:
        for i in range(3): px = r.uniform(x0 + .3, x1 - .3); b.lathe([(0, 0), (.11, 0), (.14, .24), (0, .24)], (px, y, d * .6), "plaster", (.35, .16, .08), 10); [b.tube([(px, y + .2, d * .6), (px + r.normal(0, .12), y + .55, d * .6 + r.normal(0, .1))], .02, "fabric", (.02, .10, .03), 4) for _ in range(5)]
    elif k < .75: b.bbox((x0 + .2, y, .1), (x0 + .9, y + .7, .6), "cardboard", (.8, .8, .8))


def pipes(b, x, y0, y1, r, n=2, z=.08):
    for i in range(n):
        rr = r.choice([.03, .045, .07]); xx = x + i * .16; c = r.choice([.10, .22, .35]); b.cyl((xx, y0, z + rr), (xx, y1, z + rr), rr, "rust" if r.random() < .5 else "metal", (c, c, c), 8, cap=False); [b.cbox((xx, y, z + rr * .6), (rr * 2.8, .05, rr * 2.4), "metal", (.08, .08, .08)) for y in np.arange(y0 + 1, y1, 2.8)]


def firescape(b, x0, x1, floors, fh, y0, r):
    d = 1.15
    for j in range(floors):
        y = y0 + j * fh; b.box((x0, y - .06, .05), (x1, y, d), "grate", (.35, .33, .32)); b.box((x0, y + .95, d - .03), (x1, y + 1.0, d), "metal", (.07, .07, .07)); b.box((x0, y + .5, d - .02), (x1, y + .53, d), "metal", (.07, .07, .07))
        for i in range(int((x1 - x0) / .3) + 1): xx = x0 + i * .3; b.box((xx - .01, y, d - .03), (xx + .01, y + 1., d - .01), "metal", (.07, .07, .07), faces="xXzZ")
        for xx in (x0, x1): b.box((xx - .015, y + .95, .05), (xx + .015, y + 1.0, d), "metal", (.07, .07, .07)); b.box((xx - .02, y - fh * .4, .02), (xx + .02, y - .05, .08), "metal", (.07, .07, .07))
        if j < floors - 1:
            a, c = (x0 + .4, x1 - .5) if j % 2 == 0 else (x1 - .4, x0 + .5)
            for zz in (.35, .85): b.tube([(a, y, zz), (c, y + fh, zz)], .025, "metal", (.07, .07, .07), 5)
            for k in range(11): t = (k + .5) / 11; b.box((a + (c - a) * t - .11, y + fh * t - .012, .35), (a + (c - a) * t + .11, y + fh * t + .012, .85), "grate", (.4, .4, .4))


# ---------------------------------------------------------------- 立面风格（二层以上）
WALLS = {"tenement": ["plaster", "concrete", "ceramic", "plaster"], "brick": ["brick"], "precast": ["precast", "concrete"]}


def facade_tenement(b, w, y0, y1, r, wall="plaster", tint=(.7, .7, .7), fh=3.1, detail=26, lit=.45, plain=False):
    tint = np.asarray(tint, float); nb = max(1, int(round(w / 3.0))); bw = w / nb; nf = int((y1 - y0) / fh); balc = set(i for i in range(nb) if r.random() < .28); blank = set(i for i in range(nb) if r.random() < .12 and i not in balc); D = .24
    for j in range(nf):
        y = y0 + j * fh; near = y < detail and not plain
        b.quad([(0, y, 0), (w, y, 0), (w, y + .95, 0), (0, y + .95, 0)], wall, tint); b.quad([(0, y + 2.45, 0), (w, y + 2.45, 0), (w, y + fh, 0), (0, y + fh, 0)], wall, tint)
        if j % 3 == 0 and not plain: b.box((-.05, y - .10, 0), (w + .05, y + .06, .10), "concrete", tint * .8, faces="yYZxX")
        for i in range(nb):
            a = i * bw; ww = min(bw - .7, r.choice([1.3, 1.6, 2.0])); m = a + bw / 2; x0, x1 = m - ww / 2, m + ww / 2
            if i in blank: b.quad([(a, y + .95, 0), (a + bw, y + .95, 0), (a + bw, y + 2.45, 0), (a, y + 2.45, 0)], wall, tint); near and r.random() < .3 and ac(b, m, y + 1.2, .02, r); continue
            b.quad([(a, y + .95, 0), (x0, y + .95, 0), (x0, y + 2.45, 0), (a, y + 2.45, 0)], wall, tint); b.quad([(x1, y + .95, 0), (a + bw, y + .95, 0), (a + bw, y + 2.45, 0), (x1, y + 2.45, 0)], wall, tint)
            hole(b, x0, x1, y + .95, y + 2.45, D, wall, tint); win(b, x0, x1, y + .95, y + 2.45, -D, "win_res", lit, r)
            fc = (.25, .25, .24) if r.random() < .6 else (.05, .05, .05)
            if near:
                b.box((x0, y + .95, -D), (x1, y + 1.0, -D + .06), "metal", fc, faces="YZ"); b.box((x0, y + 2.4, -D), (x1, y + 2.45, -D + .06), "metal", fc, faces="yZ"); [b.box((xx - .025, y + 1.0, -D), (xx + .025, y + 2.4, -D + .06), "metal", fc, faces="xXZ") for xx in (x0 + .025, m, x1 - .025)]
                b.box((x0 - .08, y + .88, -.02), (x1 + .08, y + .95, .09), "concrete", tint * .9, faces="yYZxX")
                if i in balc: balcony(b, a + .25, a + bw - .25, y + .1, .95, r, tint * .8, r.random() < .35)
                else:
                    q = r.random()
                    if q < .30: ac(b, x1 - .3 if r.random() < .5 else x0 + .3, y + .20, .02, r)
                    elif q < .46: cage(b, x0 - .06, x1 + .06, y + .85, y + 2.5, r.uniform(.3, .55))
                    elif q < .60: awning(b, x0 - .15, x1 + .15, y + 2.75, .75, .32, np.array(lin(["#28506a", "#6a2a20", "#2a5a3a", "#8a6a2a"][r.integers(4)])) * .9)
                    elif q < .70: laundry(b, x0 - .2, x1 + .3, y + .80, .55, r)
        if j == nf - 1 and y + fh < y1: b.quad([(0, y + fh, 0), (w, y + fh, 0), (w, y1, 0), (0, y1, 0)], wall, tint)
    if not plain:
        for _ in range(max(1, int(w / 7))): pipes(b, r.uniform(.3, w - .6), y0 - .6, min(y1, detail + 8), r, r.integers(1, 4))
        for _ in range(int(w / 6) + 1):
            x = r.uniform(.5, w - .5); y = y0 + r.uniform(.5, 8); b.bbox((x, y, 0), (x + .45, y + .6, .16), "rust", (.4, .42, .42), .01)
        for k in range(int(w / 5)): y = y0 + r.uniform(0, 14); p = [(0, y, .05), (w * .3, y - r.uniform(.05, .3), .07), (w * .7, y - r.uniform(.05, .3), .07), (w, y + r.uniform(-.2, .2), .05)]; b.tube(p, .012, "rubber", (.03, .03, .03), 4, cap=False)


def facade_glass(b, w, y0, y1, r, strip=CY, tint=(.12, .13, .15), fh=3.6, lit=.55, fins=True, plain=False):
    nf = max(1, int(round((y1 - y0) / fh))); fh = (y1 - y0) / nf; nb = max(1, int(round(w / 1.7))); bw = w / nb
    for k in range(0, nf, 4): win(b, 0, w, y0 + k * fh, y0 + min(k + 4, nf) * fh, 0, "win_off", lit, r)
    for j in range(nf + 1): y = y0 + j * fh; b.box((0, y - .22, 0), (w, y + .12, .07), "metal", tint, faces="yYZ") if y < 60 or j % 2 == 0 else None
    if fins:
        for i in range(nb + 1): x = i * bw; b.box((x - .04, y0, 0), (x + .04, y1, .22 if i % 3 == 0 else .10), "metal", np.asarray(tint) * 1.3, faces="xXZ")
    if strip and not plain:
        for x in (.0, w): b.box((x - .10, y0, 0), (x + .10, y1, .34), "metal", (.06, .06, .07), faces="xXZ"); b.box((x - .035, y0, .34), (x + .035, y1, .365), "glow", strip, a=.35, faces="xXZ")
        b.box((0, y0 - .12, .0), (w, y0 + .10, .42), "metal", (.06, .06, .07)); b.box((0, y0 - .03, .42), (w, y0 + .02, .445), "glow", strip, a=.45)


def facade_mega(b, w, y0, y1, r, strip=OR, tint=(.30, .31, .33), fh=3.4, lit=.5, plain=False):
    """巨构住宅：深挑檐、凹入走廊、机械井"""
    nf = int((y1 - y0) / fh); tint = np.asarray(tint); shaft = sorted(r.choice(np.arange(1, max(2, int(w / 4))), size=max(1, int(w / 14)), replace=False)) if w > 9 else []
    b.quad([(0, y0, -1.1), (w, y0, -1.1), (w, y0 + nf * fh, -1.1), (0, y0 + nf * fh, -1.1)], "greeble", tint * .7)
    for j in range(nf):
        y = y0 + j * fh; b.box((0, y - .30, -1.1), (w, y + .12, .12), "precast", tint, faces="yYZxX"); near = y < 30 and not plain
        x = 0
        while x < w - .1:
            ww = min(r.choice([2.4, 3.2, 4.0]), w - x)
            if ww > 1.2: win(b, x + .25, x + ww - .15, y + .55, y + 2.55, -1.05, "win_res", lit, r); b.box((x, y + .12, -1.1), (x + .22, y + fh - .3, -.55), "precast", tint * .9, faces="xXZ")
            if near:
                q = r.random(); xx = x + ww * .5
                if q < .35: ac(b, xx, y + .15, -.75, r)
                elif q < .5: b.bbox((xx - .4, y + .12, -.8), (xx + .4, y + 1.1, -.2), "cardboard" if r.random() < .5 else "rust", (.6, .6, .6))
                elif q < .62: laundry(b, x + .3, x + ww - .3, y + 2.6, -.25, r)
            x += ww
        if near:
            b.box((0, y + 1.0, .02), (w, y + 1.06, .10), "metal", (.08, .08, .08)); [b.box((q - .015, y + .1, .04), (q + .015, y + 1., .08), "metal", (.08, .08, .08), faces="xXzZ") for q in np.arange(.1, w, .55)]
        elif not plain: b.box((0, y + .12, .0), (w, y + .95, .06), "corrugated", tint * .8, faces="YZz")
        if strip and j % 5 == 2: b.box((0, y - .16, .12), (w, y - .10, .14), "glow", strip, a=.35)
    for s in shaft:
        x = s * 4.; b.box((x - .9, y0, -1.1), (x + .9, y0 + nf * fh + 1.5, .55), "greeble", tint * .8, faces="xXZY"); [b.cyl((x + q, y0, .68), (x + q, y0 + nf * fh, .68), .10, "rust", (.4, .4, .4), 8, cap=False) for q in (-.55, -.2, .4)]
        for y in np.arange(y0 + 2, y0 + nf * fh, 7): b.cbox((x, y, .57), (.5, .10, .03), "glow", RD if r.random() < .5 else strip or CY, .5)


def facade_capsule(b, w, y0, y1, r, tint=(.55, .53, .48), plain=False, lit=.6):
    """胶囊公寓：错落外挑的舱体与圆窗"""
    cw, chh = 2.5, 2.35; nb = int(w / cw); nf = int((y1 - y0) / chh); off = (w - nb * cw) / 2; tint = np.asarray(tint); b.quad([(0, y0, 0), (w, y0, 0), (w, y1, 0), (0, y1, 0)], "greeble", (.25, .25, .26))
    for j in range(nf):
        for i in range(nb):
            if r.random() < .06: continue
            d = r.choice([.55, .8, 1.15]); x, y = off + i * cw + .06, y0 + j * chh + .06; c = tint * r.uniform(.75, 1.1); b.bbox((x, y, 0), (x + cw - .12, y + chh - .12, d), "rust" if r.random() < .18 else "precast", c, .10); m = (x + cw / 2 - .06, y + chh / 2 - .02)
            n = 18; th = np.linspace(0, TAU, n + 1)[:-1]; R = .62; P = np.stack([m[0] + np.cos(th) * R, m[1] + np.sin(th) * R, np.full(n, d + .005)], 1); b.add(P, np.repeat([[0, 0, 1.]], n, 0), P[:, :2], [[0, k, k + 1] for k in range(1, n - 1)], "win_res", raw=[int(r.integers(256)), int(lit * 255), int(r.integers(256)), 255])
            if y < 34 and not plain: b.lathe([(R - .02, .0), (R - .02, .05), (R + .10, .05), (R + .12, .0)], (m[0], m[1], d), "metal", (.12, .12, .13), 18, (0, 0, 1)); r.random() < .3 and ac(b, m[0], y - .05, d, r, .6)


def facade_indus(b, w, y0, y1, r, tint=(.5, .5, .5), plain=False, lit=.35):
    tint = np.asarray(tint); b.quad([(0, y0, 0), (w, y0, 0), (w, y1, 0), (0, y1, 0)], "corrugated", tint)
    for x in np.arange(0, w + .1, w / max(1, round(w / 5))): b.box((x - .12, y0, 0), (x + .12, y1, .22), "rust", (.4, .4, .42), faces="xXZ")
    for y in np.arange(y0 + 1.2, y1 - 2, 4.6):
        for x in np.arange(.8, w - 3, 5):
            if r.random() < .7: win(b, x, x + 3.2, y, y + 1.5, .03, "win_res", lit, r); [b.box((x + k * .8 - .03, y, .03), (x + k * .8 + .03, y + 1.5, .08), "metal", (.06, .06, .06), faces="xXZ") for k in range(5)]; b.box((x - .05, y + 1.5, .0), (x + 3.25, y + 1.6, .3), "metal", (.1, .1, .1))
        b.box((0, y - .5, 0), (w, y - .35, .12), "rust", (.35, .35, .36), faces="yYZ")
    if not plain:
        for k in range(max(1, int(w / 8))):
            x = r.uniform(1, w - 1.5); R = r.uniform(.28, .5); yb = y0 + r.uniform(.5, 2); b.tube([(x, yb, .2), (x, yb, R + .4), (x, yb + .5, R + .55), (x, y1 + 1.6, R + .55)], R, "metal", (.30, .31, .32), 14); [b.lathe([(R, -.04), (R + .05, -.04), (R + .05, .04), (R, .04)], (x, y, R + .55), "metal", (.2, .2, .2), 14) for y in np.arange(yb + 1.5, y1, 2.2)]
        pipes(b, r.uniform(0, w - 1), y0, y1, r, 4)


def facade_far(b, w, y0, y1, r, lit=.4, tint=(.3, .3, .33)): win(b, 0, w, y0, y1, 0, "win_far", lit, r)


# ---------------------------------------------------------------- 底层店面
def shopfront(b, x0, x1, h, kind, r, sign=None, glow=None):
    """x0..x1 段的底层店面，h 为底层高"""
    w = x1 - x0; m = (x0 + x1) / 2; top = h - 1.15
    b.box((x0, 0, -.35), (x0 + .28, h, .06), "concrete", (.25, .25, .26), faces="xXZ"); b.box((x1 - .28, 0, -.35), (x1, h, .06), "concrete", (.25, .25, .26), faces="xXZ"); a, c = x0 + .28, x1 - .28
    b.box((a, top, -.35), (c, h, .0), "panel", (.18, .18, .20), faces="yZ")
    if kind == "glass":
        win(b, a, c, .45, top, -.30, "win_shop", 1.0, r); b.box((a, 0, -.35), (c, .45, -.22), "ceramic", (.12, .12, .13), faces="YZ"); n = max(1, int(w / 1.6))
        for i in range(n + 1): x = a + (c - a) * i / n; b.box((x - .03, .45, -.30), (x + .03, top, -.20), "metal", (.2, .2, .21), faces="xXZ")
        b.box((a, top - .05, -.3), (c, top, -.18), "metal", (.2, .2, .2)); b.light((m, 1.7, .9), WARM if r.random() < .5 else COOL, 3.2, 6.0)
        if r.random() < .6: k = r.choice(["r_open", "r_24"]); sign_flat(b, k, a + .7, 1.9, -.26, .6, light=.5, depth=.03)
    elif kind == "shutter":
        b.quad([(a, 0, -.22), (c, 0, -.22), (c, top, -.22), (a, top, -.22)], "shutter", np.array(lin(["#506070", "#705848", "#4a6a5a", "#6a6a6a"][r.integers(4)])) * 1.4); b.box((a, top - .32, -.3), (c, top, -.05), "metal", (.18, .18, .19))
        for _ in range(int(r.integers(1, 5))): posterq(b, r.uniform(a + .5, max(a + .6, c - .5)), r.uniform(.9, 1.9), -.21, r)
    elif kind == "door":
        b.quad([(a, 0, -.12), (c, 0, -.12), (c, top, -.12), (a, top, -.12)], "ceramic", (.35, .40, .38)); b.bbox((m - .55, 0, -.12), (m + .55, 2.2, -.04), "rust", (.25, .30, .33), .02); b.cbox((m + .4, 1.05, -.02), (.05, .16, .04), "metal", (.6, .6, .6)); b.cbox((m, 2.5, .02), (1.0, .07, .10), "glow", WARM, .8); b.light((m, 2.35, .4), WARM, 2.6, 5.5)
        for i in range(3): b.bbox((a + .15 + i * .36, 1.2, -.12), (a + .45 + i * .36, 1.75, -.02), "metal", (.3, .3, .32), .01) if a + .5 + i * .36 < m - .6 else None
        b.bbox((m + .75, 1.2, -.12), (m + .98, 1.6, -.05), "plastic", (.05, .05, .06), .01); b.cbox((m + .865, 1.45, -.045), (.14, .10, .01), "glow", CY, .3)
    elif kind == "grille":
        win(b, a, c, .3, top, -.32, "win_shop", .9, r)
        for x in np.arange(a, c, .13): b.box((x - .008, 0, -.15), (x + .008, top, -.134), "metal", (.2, .2, .2), faces="xXZ")
        for y in np.arange(.3, top, .55): b.box((a, y - .012, -.16), (c, y + .012, -.13), "metal", (.2, .2, .2), faces="yYZ")
    else:
        b.quad([(a, 0, -.15), (c, 0, -.15), (c, top, -.15), (a, top, -.15)], "ceramic" if r.random() < .5 else "concrete", (.4, .4, .4))
        for _ in range(int(r.integers(1, 4))): posterq(b, r.uniform(a + .5, max(a + .6, c - .5)), r.uniform(1.2, 1.9), -.14, r)
        if w > 3: pipes(b, a + .4, 0, h, r, 3, -.12)
    if sign: sc = min(1.0, (w - .3) / SG[sign]["w"]); sign_flat(b, sign, m, top + .58, .0, sc)
    if glow: tubeneon(b, [(a, top - .02, .08), (c, top - .02, .08)], glow, light=1.2)


def posterq(b, x, y, z, r, k=None, sc=1.0):
    k = k or "p_" + r.choice(["missing", "law", "gig", "job", "gospel", "race", "noodle", "torn", "sign", "drink", "missing", "law"]); a = r.normal(0, .05); s = SG[k]; signquad(b, k, (x, y, z + .006 + r.random() * .006), (np.cos(a), np.sin(a), 0), (-np.sin(a), np.cos(a), 0), s["w"] * sc, s["h"] * sc, mat="poster", es=4)


# ---------------------------------------------------------------- 街道设施（原点在地面，z 朝向使用者）
def lamp(b, col=COOL, h=7.0, arm=1.9, style=0):
    b.lathe([(.16, 0), (.16, .5), (.10, .6), (.085, h)], (0, 0, 0), "metal", (.10, .105, .11), 12); b.bbox((-.11, 1.1, -.11), (.11, 1.6, .11), "metal", (.08, .08, .09), .02)
    b.tube([(0, h - .2, 0), (0, h, .1), (0, h + .12, arm * .5), (0, h + .10, arm)], .05, "metal", (.10, .105, .11), 8); b.bbox((-.13, h + .02, arm - .45), (.13, h + .14, arm + .35), "metal", (.09, .09, .10), .03); b.box((-.10, h + .005, arm - .40), (.10, h + .02, arm + .30), "glow", col, a=1.); b.collide((-.18, 0, -.18), (.18, 3, .18))
    b.box((-.012, 1.7, .10), (.012, h - .6, .112), "glow", CY if style == 0 else MG, a=.25); b.light((0, h - .05, arm), col, 46, 15, 1, (0, -1, .08), (np.cos(np.radians(66)), np.cos(np.radians(30))), shadow=True); b.emitter("lamp", (0, h, arm), 1, lin(col))
    if style: b.bbox((-.30, 3.3, -.02), (.30, 4.5, .06), "metal", (.07, .07, .08), .02); signquad(b, "p_gig" if style == 1 else "p_law", (0, 3.9, .067), (1, 0, 0), (0, 1, 0), .54, 1.1, mat="poster", es=4)


def alleylamp(b, y, col=WARM, p=7):
    """墙面工业灯"""
    b.tube([(0, y, 0), (0, y + .15, .25), (0, y, .5)], .02, "metal", (.1, .1, .1), 6); b.lathe([(.04, .10), (.09, .06), (.20, -.04), (.19, -.05), (.05, .02)], (0, y, .5), "metal", (.12, .14, .12), 16); b.lathe([(0, -.05), (.055, -.02), (.05, .03)], (0, y, .5), "glow", col, 12, a=1., smooth=True); b.light((0, y - .1, .5), col, p, 8, 1, (0, -1, .1), (np.cos(np.radians(74)), np.cos(np.radians(35))))


def vending(b, k):
    b.bbox((-.6, .05, -.42), (.6, 2.0, .38), "plastic", (.10, .10, .12), .04, solid=True); signquad(b, k, (0, 1.03, .386), (1, 0, 0), (0, 1, 0), 1.08, 1.78); signlight(b, k, (0, 1.2, .9), .8, w=1.1, h=1.8); [b.cbox((x, .03, z), (.1, .06, .1), "metal", (.1, .1, .1)) for x in (-.5, .5) for z in (-.3, .3)]


def trashcan(b, r):
    b.lathe([(.24, 0), (.27, .75), (.29, .78), (.29, .86), (.20, .92), (0, .94)], (0, 0, 0), "metal", (.14, .16, .16), 16); b.cbox((0, .72, .26), (.26, .09, .03), "plastic", (.01, .01, .01)); b.lathe([(.273, .55), (.278, .57), (.276, .60)], (0, 0, 0), "glow", GR, 16, a=.15); b.collide((-.27, 0, -.27), (.27, .9, .27)); r.random() < .7 and bags(b, .5, .1, r, 2)


def bags(b, x, z, r, n=3):
    for _ in range(n):
        R = r.uniform(.2, .32); c = np.array([x + r.normal(0, .25), R * .72, z + r.normal(0, .22)]); m, k = 9, 12; G = np.zeros((k + 1, m, 3)); ph = r.uniform(0, 6, 3)
        for i in range(k + 1):
            t = i / k * TAU
            for j in range(m): q = j / (m - 1) * np.pi; s = np.sin(q) ** .8 * R * (1 + .12 * np.sin(3 * t + ph[0]) + .07 * np.sin(7 * t + j + ph[1])); G[i, j] = c + [np.cos(t) * s, -np.cos(q) * R * .72, np.sin(t) * s]
        b.loft(G, "rubber", (.012, .012, .014) if r.random() < .7 else (.05, .09, .16)); b.tube([c + [0, R * .7, 0], c + [.02, R * .7 + .10, .02]], .03, "rubber", (.012, .012, .014), 6)


def boxes(b, x, z, r, n=4):
    y = 0
    for i in range(n):
        s = r.uniform(.28, .52, 3); s[1] *= .8; a = r.normal(0, .25); b.push((x + (0 if i % 2 else r.normal(0, .3)), y if i % 2 else 0, z + r.normal(0, .06)), a); b.bbox((-s[0] / 2, 0, -s[2] / 2), (s[0] / 2, s[1], s[2] / 2), "cardboard" if r.random() < .7 else "plastic", (1, 1, 1) if r.random() < .7 else lin(["#3060a0", "#a03828", "#388050"][r.integers(3)]), .008); b.box((-.03, -.001, -s[2] / 2 - .001), (.03, s[1] + .002, s[2] / 2 + .001), "plastic", (.45, .38, .2)); b.stack.pop(); y = s[1] if i % 2 == 0 else y + s[1]
    b.collide((x - .35, 0, z - .3), (x + .35, y, z + .3))


def bench(b, w=1.9):
    for i in range(4): b.bbox((-w / 2, .42, -.22 + i * .115), (w / 2, .46, -.12 + i * .115), "wood", (.8, .8, .8), .01)
    for i in range(2): b.bbox((-w / 2, .62 + i * .14, -.30 - i * .03), (w / 2, .73 + i * .14, -.265 - i * .03), "wood", (.8, .8, .8), .01)
    for x in (-w / 2 + .2, w / 2 - .2): b.bbox((x - .03, 0, -.28), (x + .03, .42, .22), "metal", (.1, .1, .11)); b.tube([(x, .4, -.24), (x, .9, -.34)], .022, "metal", (.1, .1, .11), 6)
    b.box((-w / 2, .39, .215), (w / 2, .41, .23), "glow", CY, a=.25); b.collide((-w / 2, 0, -.33), (w / 2, .5, .24))


def bollard(b, col=CY): b.lathe([(.07, 0), (.07, .80), (.055, .86), (0, .87)], (0, 0, 0), "metal", (.16, .16, .17), 12); b.lathe([(.0715, .68), (.074, .70), (.0715, .72)], (0, 0, 0), "glow", col, 12, a=.5); b.collide((-.08, 0, -.08), (.08, .9, .08))
def hydrant(b): b.lathe([(.14, 0), (.14, .06), (.09, .08), (.09, .5), (.12, .52), (.12, .56), (.08, .66), (0, .70)], (0, 0, 0), "lacquer", (.5, .03, .02), 14); [b.lathe([(.045, 0), (.05, .08), (.03, .10), (0, .10)], (s * .08, .38, 0), "lacquer", (.5, .03, .02), 10, (s, 0, 0)) for s in (-1, 1)]; b.collide((-.15, 0, -.15), (.15, .7, .15))
def manhole(b, steam=False):
    b.lathe([(0, .012), (.36, .012), (.40, .008), (.44, .0)], (0, 0, 0), "grate", (.5, .5, .5), 22); steam and b.emitter("steam", (0, .05, 0), 1.0)
def crates(b, r, n=3):
    for i in range(n): c = lin(["#1e5a8a", "#8a2a1e", "#2a6a3a", "#7a7a20"][r.integers(4)]); y = i * .3; b.box((-.25, y, -.18), (.25, y + .28, .18), "plastic", c, faces="xXyzZ"); b.box((-.27, y + .24, -.20), (.27, y + .29, .20), "plastic", c * .8, faces="xXyzZ"); [b.lathe([(0, 0), (.035, .01), (.035, .16), (.012, .22), (.012, .27)], (-.17 + .115 * k, y + .03, zz), "carglass", (.03, .12, .04), 7) for k in range(4) for zz in (-.08, .08)] if i == n - 1 else None
    b.collide((-.27, 0, -.2), (.27, n * .3, .2))


def traffic_light(b, idx, ped=True):
    """灯头由运行时按相位点亮，这里只建灯体"""
    b.lathe([(.12, 0), (.12, .4), (.075, .5), (.07, 5.4)], (0, 0, 0), "metal", (.12, .12, .13), 12); b.tube([(0, 5.2, 0), (0, 5.35, .5), (0, 5.4, 4.2)], .05, "metal", (.12, .12, .13), 8); b.bbox((-.16, 4.75, 3.6), (.16, 5.75, 3.95), "plastic", (.03, .03, .035), .03); b.collide((-.13, 0, -.13), (.13, 3, .13))
    if ped: b.bbox((-.15, 2.4, .08), (.15, 3.0, .28), "plastic", (.03, .03, .035), .02)
    b.box((-.05, .9, .075), (.05, 1.5, .083), "glow", GR, a=.3)


def terminal(b):
    b.bbox((-.40, 0, -.14), (.40, 2.1, .14), "metal", (.10, .11, .12), .04, solid=True); signquad(b, "s_map", (0, 1.35, .146), (1, 0, 0), (0, 1, 0), .68, .95); b.box((-.41, 2.02, -.15), (.41, 2.06, .15), "glow", CY, a=.4); b.light((0, 1.5, .8), CY, 2.4, 4.5); b.bbox((-.3, .72, .14), (.3, .78, .32), "metal", (.15, .15, .16), .015)


def planter(b, r, w=1.6):
    b.bbox((-w / 2, 0, -.4), (w / 2, .5, .4), "concrete", (.35, .35, .36), .04, solid=True); b.box((-w / 2 + .06, .42, -.34), (w / 2 - .06, .46, .34), "asphalt", (.2, .15, .1))
    for _ in range(int(w * 14)):
        x, z = r.uniform(-w / 2 + .15, w / 2 - .15), r.uniform(-.26, .26); h = r.uniform(.5, 1.25); d = np.array([r.normal(0, .35), 0, r.normal(0, .35)]); p = [np.array([x, .45, z]) + d * (t ** 2) * .8 + np.array([0, h * (t - .35 * t * t), 0]) for t in np.linspace(0, 1, 5)]; s = norm(np.cross(d + .01, [0, 1, 0])) * .035; c = np.array([.015, .10, .035]) * r.uniform(.6, 1.6)
        g = np.array([[q - s * np.sin(np.pi * (.15 + .8 * i / 4)), q + s * np.sin(np.pi * (.15 + .8 * i / 4))] for i, q in enumerate(p)]); b.loft(g, "fabric", c); b.loft(g, "fabric", c * .8, flip=True)
    b.box((-w / 2, .02, .402), (w / 2, .05, .412), "glow", GR, a=.25)


def busstop(b):
    for x in (-2, 2): b.bbox((x - .05, 0, -.7), (x + .05, 2.6, -.55), "metal", (.12, .12, .13), .02); b.collide((x - .06, 0, -.7), (x + .06, 2.6, -.55))
    b.bbox((-2.2, 2.55, -.8), (2.2, 2.68, .9), "metal", (.10, .10, .11), .04); b.box((-2.1, 2.52, -.6), (2.1, 2.55, -.5), "glow", COOL, a=.8); b.light((0, 2.35, .1), COOL, 7, 6); b.bbox((-1.6, .42, -.55), (1.6, .47, -.12), "metal", (.3, .3, .32), .015); [b.box((x - .03, 0, -.4), (x + .03, .42, -.3), "metal", (.1, .1, .1)) for x in (-1.2, 1.2)]; b.collide((-1.6, 0, -.55), (1.6, .5, -.12)); signquad(b, "led_5", (-1.2, 2.25, .25), (1, 0, 0), (0, 1, 0), 1.4, .56)


def stall(b, r, w=2.6, cloth=("#a02818", "#d8c8a0"), kind="food", sign=None):
    """夜市小摊：台面、棚架、灯泡与货物"""
    d = 1.1; b.bbox((-w / 2, .10, -d / 2), (w / 2, .92, d / 2), "wood" if kind != "chips" else "metal", (.5, .5, .5), .02, solid=True); b.bbox((-w / 2 - .06, .92, -d / 2 - .06), (w / 2 + .06, .97, d / 2 + .06), "metal", (.5, .5, .5), .01)
    for x in (-w / 2, w / 2):
        for z, h in ((-d / 2, 2.55), (d / 2, 2.25)): b.box((x - .02, 0, z - .02), (x + .02, h, z + .02), "metal", (.18, .18, .18), faces="xXzZ")
    b.push((0, 0, -d / 2 - .1)); awning(b, -w / 2 - .15, w / 2 + .15, 2.62, d + .55, .38, lin(cloth[0]), lin(cloth[1])); b.stack.pop()
    n = 3
    for i in range(n): x = -w / 2 + (i + .5) * w / n; b.tube([(x, 2.3, .1), (x, 1.98, .1)], .006, "rubber", (.02, .02, .02), 4); b.lathe([(0, -.05), (.035, -.02), (.03, .03), (.012, .06)], (x, 1.93, .1), "glow", WARM, 10, a=1., smooth=True)
    b.light((0, 1.85, .25), WARM, 9, 6.5)
    if sign: sc = min(1, (w - .2) / SG[sign]["w"]); signquad(b, sign, (0, .52, d / 2 + .008), (1, 0, 0), (0, 1, 0), SG[sign]["w"] * sc, SG[sign]["h"] * sc)
    if kind == "food":
        for i in range(3): x = -w / 2 + .4 + i * .62; b.lathe([(0, 0), (.20, 0), (.22, .18), (.23, .18)], (x, .97, -.15), "metal", (.55, .55, .56), 18); b.lathe([(0, .15), (.21, .15)], (x, .97, -.15), "lacquer", [(.35, .06, .01), (.30, .16, .03), (.05, .03, .01)][i], 18)
        for i in range(7): x = -w / 2 + .3 + i * .30; b.push((x, .97, .32)); b.lathe([(.03, 0), (.07, .05), (.068, .05), (.03, .01), (0, .01)], (0, 0, 0), "plastic", (.7, .68, .62), 12); b.stack.pop()
        b.emitter("steam", (-.3, 1.15, -.15), .55)
    elif kind == "grill":
        b.bbox((-w / 2 + .2, .97, -.3), (w / 2 - .2, 1.10, .12), "metal", (.08, .08, .08), .02); b.box((-w / 2 + .25, 1.085, -.26), (w / 2 - .25, 1.10, .08), "glow", "#ff3000", a=.22)
        for i in range(16): x = -w / 2 + .3 + i * (w - .6) / 15; b.cyl((x, 1.135, -.34), (x, 1.135, .22), .004, "wood", (.7, .55, .4), 4); b.bbox((x - .018, 1.115, -.24), (x + .018, 1.155, .05), "plain", (.28, .08, .03), .008)
        b.light((0, 1.35, 0), "#ff5010", 3.5, 3.5, flick=2); b.emitter("steam", (0, 1.2, -.1), .8)
    elif kind == "chips":
        for i in range(24): x, z = -w / 2 + .2 + (i % 8) * (w - .4) / 7, -.32 + (i // 8) * .30; b.bbox((x - .08, .97, z - .09), (x + .08, .985, z + .09), "plastic", (.03, .03, .035), .004); b.box((x - .05, .986, z - .05), (x + .05, .99, z + .03), "glow", [CY, MG, GR, AM][int(r.integers(4))], a=.18)
        [b.bbox((x - .16, .98, -.42), (x + .16, 1.35, -.36), "plastic", (.04, .04, .045), .01) or b.rect((x, 1.165, -.355), (1, 0, 0), (0, 1, 0), .27, .3, "glow", c, a=.10) for x, c in ((-.7, CY), (0, MG), (.7, GR))]
    elif kind == "fruit":
        for i in range(5):
            x = -w / 2 + .3 + i * (w - .6) / 4; c = lin(["#d02818", "#e89010", "#50a020", "#e8d020", "#7a2050"][i]); b.push((x, .99, .05), R=rotX(.25)); b.box((-.2, 0, -.3), (.2, .06, .3), "wood", (.6, .6, .6)); [b.lathe([(0, -.04), (.035, -.02), (.035, .02), (0, .04)], (-.14 + (k % 5) * .07, .08 + (.03 if k % 3 == 0 else 0), -.24 + (k // 5) * .075), "lacquer", c * r.uniform(.7, 1.2), 7, smooth=True) for k in range(35)]; b.stack.pop()
    elif kind == "umbrella":
        for i in range(9): x = -w / 2 + .2 + i * (w - .4) / 8; c = lin(["#20c0ff", "#ff40a0", "#f0f0f0", "#ffd020"][i % 4]); b.cyl((x, .3, .62), (x + .05, 1.15, .60), .022, "fabric", c, 7); b.cyl((x + .05, 1.15, .6), (x + .055, 1.28, .6), .012, "plastic", (.02, .02, .02), 6)


def stool(b, col=(.5, .05, .04), h=.46): b.lathe([(0, h), (.16, h), (.17, h - .03), (.15, h - .06), (0, h - .06)], (0, 0, 0), "plastic", col, 14); [b.tube([(np.cos(a) * .10, h - .05, np.sin(a) * .10), (np.cos(a) * .17, 0, np.sin(a) * .17)], .012, "metal", (.3, .3, .3), 5) for a in (.8, 2.4, 3.9, 5.5)]; b.collide((-.13, 0, -.13), (.13, h, .13))
def table(b, w=.75, h=.72, col=(.4, .4, .4)): b.bbox((-w / 2, h - .035, -w / 2), (w / 2, h, w / 2), "metal", col, .01); b.cyl((0, 0, 0), (0, h, 0), .035, "metal", (.15, .15, .15), 8); b.lathe([(.22, 0), (.22, .02), (.04, .05)], (0, 0, 0), "metal", (.15, .15, .15), 14); b.collide((-w / 2, 0, -w / 2), (w / 2, h, w / 2))
def lanterns(b, p0, p1, k, n=5, sag=.5, power=1.6):
    P = b.cable(p0, p1, sag, .008, n=n * 2 + 1)
    for i in range(n):
        p = P[2 * i + 1] - [0, .30, 0]; s = SG[k]; x0, y0, x1, y1 = s["uv"]; m = 16; th = np.linspace(0, TAU, m + 1); pr = [(.10, -.21), (.165, -.14), (.185, 0), (.165, .14), (.10, .21)]; G = np.array([[p + [np.sin(t) * a, h, np.cos(t) * a] for a, h in pr] for t in th]); du = np.gradient(G, axis=0); dv = np.gradient(G, axis=1); N = np.cross(du, dv).reshape(-1, 3)
        uv = np.array([[(x0 + (x1 - x0) * i / m), y0 + (y1 - y0) * j / 4] for i in range(m + 1) for j in range(5)]); a, c = np.meshgrid(np.arange(m), np.arange(4), indexing="ij"); q = (a * 5 + c).reshape(-1); b.add(G.reshape(-1, 3), N, uv, np.concatenate([np.stack([q, q + 5, q + 6], 1), np.stack([q, q + 6, q + 1], 1)]), "sign", raw=[s["layer"], 0, 0, int(min(s["es"] / 4, 1) * 255)])
        for h in (-.215, .215): b.lathe([(.10, -.02), (.105, 0), (.10, .02), (0, .02)], p + [0, h, 0], "wood", (.12, .05, .03), 12)
        b.tube([p + [0, .23, 0], p + [0, .32, 0]], .004, "rubber", (.02, .02, .02), 4, cap=False); b.tube([p - [0, .23, 0], p - [0, .42, 0]], .010, "fabric", (.4, .05, .03), 5, cap=False)
        if i % 2 == 0: b.light(p - [0, .15, 0], "#ff9040", power * 2, 5)
