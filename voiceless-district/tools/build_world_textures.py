"""程序化生成城市贴图：
  assets/world/tileA|tileB : 可平铺材质（A=反照率+粗糙度，B=法线xy+金属度+高度）
  assets/world/sign*.webp  : 招牌图集（RGB=发光色，A=面板遮罩）+ signs.json
全部由 numpy / Pillow 运算得到，不含任何照片或第三方图片。
用法: python tools/build_world_textures.py [tiles|signs]"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
from scipy.ndimage import gaussian_filter, distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "assets", "world"); os.makedirs(OUT, exist_ok=True)
FD = os.environ.get("FONT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")); NOTO = "/usr/share/fonts/opentype/noto/"
N = 512
rng = np.random.default_rng(7)


# ================================================================ 平铺材质
def fbm(beta=1.8, seed=0, lo=1, hi=1e9, ax=1.0, ay=1.0):
    """周期性分形噪声（频域合成，天然可平铺），输出 0..1"""
    r = np.random.default_rng(seed); fx = np.fft.fftfreq(N) * N * ax; fy = np.fft.fftfreq(N)[:, None] * N * ay; f = np.hypot(fx, fy); f[0, 0] = 1
    A = np.where((f >= lo) & (f <= hi), f ** -beta, 0); z = np.fft.ifft2(A * np.exp(2j * np.pi * r.random((N, N)))).real; z -= z.mean(); z /= z.std() * 5; return np.clip(z + .5, 0, 1)


def smooth(e0, e1, x): t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
def wrapblur(a, s): return gaussian_filter(a, s, mode="wrap")


yy, xx = np.mgrid[0:N, 0:N] / N
TILES = []


def tile(name, alb, rough, height, metal=0.0, k=4.0, ao=True):
    """alb: HxWx3 线性感知色 0..1；height 0..1；k 法线强度"""
    h = np.broadcast_to(height, (N, N)).astype(float); dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * .5 * N / 512; dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * .5
    nx, ny = -dx * k * 8, -dy * k * 8; nz = 1 / np.sqrt(nx * nx + ny * ny + 1); nx *= nz; ny *= nz
    cav = np.clip(1 + (h - wrapblur(h, 6)) * 1.6, .45, 1.15) if ao else 1
    alb = np.clip(np.asarray(alb) * (np.asarray(cav)[..., None] if ao else 1), 0, 1); alb = np.broadcast_to(alb, (N, N, 3)); r = np.broadcast_to(np.clip(rough, .02, 1), (N, N)); m = np.broadcast_to(np.clip(metal, 0, 1), (N, N))
    A = np.dstack([alb, r]); B = np.dstack([nx * .5 + .5, ny * .5 + .5, m, h]); TILES.append((name, A, B))


def col(c): return np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])
def mix(a, b, t): t = np.asarray(t)[..., None] if np.ndim(t) == 2 else t; return a * (1 - t) + b * t


def bricks(nx, ny, gap, off=.5, jitter=0, seed=0, bev=.02):
    """砖块/铺装：返回 高度遮罩、每块随机值"""
    r = np.random.default_rng(seed); row = np.floor(yy * ny).astype(int); sh = (row % 2) * off; u = (xx * nx + sh); c = np.floor(u).astype(int) % nx; fu, fv = u % 1, (yy * ny) % 1
    gx, gy = gap * nx, gap * ny; ex = np.minimum(fu, 1 - fu) / nx; ey = np.minimum(fv, 1 - fv) / ny; d = np.minimum(ex, ey) - gap / 2; m = smooth(0, bev, d); R = r.random((ny, nx)); return m, R[row % ny, c]


def cracks(seed, n=9, w=.004):
    """维诺边界作为裂缝"""
    r = np.random.default_rng(seed); p = r.random((n, 2)); wx = (fbm(1.6, seed + 1) - .5) * .18; wy = (fbm(1.6, seed + 2) - .5) * .18; D = []
    for q in p:
        dx = (xx + wx - q[0] + .5) % 1 - .5; dy = (yy + wy - q[1] + .5) % 1 - .5; D.append(np.hypot(dx, dy))
    D = np.sort(np.array(D), 0); return 1 - smooth(0, w, D[1] - D[0])


def tiles():
    n1, n2, n3 = fbm(1.2, 1), fbm(2.0, 2), fbm(.3, 3, 40); fine = fbm(.1, 4, 60); big = fbm(2.4, 5, 1, 12); streak = fbm(1.7, 6, ax=.10); scr = fbm(.6, 8, 6, ax=.05)
    g = lambda v: np.repeat(np.asarray(v)[..., None], 3, -1)
    # 沥青
    ag = smooth(.52, .75, n3); cr = cracks(11, 7, .006) * smooth(.45, .6, fbm(2, 12, 1, 6)); h = .5 + ag * .25 + n1 * .15 - cr * .5
    tile("asphalt", mix(col("#2b2c2f"), col("#4a4a4c"), ag * .7) * (.8 + .4 * n1[..., None]) * (1 - .6 * cr[..., None]), .84 - ag * .1, h, k=1.6)
    # 人行道砖
    m, R = bricks(6, 6, .006, 0, seed=3, bev=.006); h = m * (.8 + .1 * R) + n1 * .06 + fine * .03; c = mix(col("#4a4c50"), col("#66686a"), R) * (.78 + .44 * n1[..., None]); c = mix(col("#1d1e20") * np.ones((N, N, 3)), c, m)
    c = c * (1 - .35 * smooth(.55, .8, big))[..., None]; tile("pave", c, .74 - .1 * R + .1 * (1 - m), h, k=2.6)
    # 清水混凝土
    seam = np.minimum(np.abs((xx * 2) % 1 - .5), np.abs((yy * 2) % 1 - .5)) * 0 + np.minimum(np.minimum((xx * 2) % 1, 1 - (xx * 2) % 1), np.minimum((yy * 2) % 1, 1 - (yy * 2) % 1)); sm = smooth(0, .012, seam)
    hx, hy = np.abs(((xx * 4 - .5) % 1) - .5), np.abs(((yy * 4 - .5) % 1) - .5); hole = 1 - smooth(.028, .04, np.hypot(((xx * 4) % 1) - .5, ((yy * 4) % 1) - .5)); st = smooth(.5, .8, streak)
    c = mix(col("#6d6c69"), col("#8c8a85"), n2) * (1 - .42 * st[..., None]) * (.55 + .45 * sm[..., None]) * (1 - .5 * hole[..., None]); tile("concrete", c, .82 - .1 * st, .6 + n1 * .12 + fine * .04 - (1 - sm) * .3 - hole * .4, k=2.4)
    # 斑驳灰泥
    peel = smooth(.55, .60, fbm(1.9, 21, 2)); c = mix(col("#9a948a") * (.8 + .35 * n2[..., None]), col("#6b5f55") * (.8 + .4 * n1[..., None]), peel); c = c * (1 - .5 * smooth(.45, .8, streak))[..., None]
    tile("plaster", c, .86, .6 - peel * .22 + n1 * .10 + fine * .05, k=2.4)
    # 砖墙
    m, R = bricks(8, 20, .006, .5, seed=5, bev=.004); c = mix(col("#4a2620"), col("#7c4232"), R) * (.75 + .5 * n1[..., None]); c = mix(col("#4c4844") * np.ones((N, N, 3)), c, m) * (1 - .4 * smooth(.5, .8, streak))[..., None]
    tile("brick", c, .84, m * .7 + R * .1 + n1 * .12 + fine * .04, k=3.0)
    # 瓷砖
    m, R = bricks(8, 16, .004, .5, seed=6, bev=.004); c = mix(col("#b8bab6"), col("#d4d6d0"), R); c = mix(col("#4d4b46") * np.ones((N, N, 3)), c, m) * (1 - .35 * smooth(.55, .85, streak))[..., None]; tile("ceramic", c, .18 + .5 * (1 - m) + .15 * n1, m * .8, k=2.4)
    # 科幻金属面板
    r = np.random.default_rng(9); h = np.zeros((N, N)); idv = np.zeros((N, N))
    def split(x0, y0, x1, y1, d):
        w, hh = x1 - x0, y1 - y0
        if d == 0 or (min(w, hh) < 72) or (d < 4 and r.random() < .22):
            v = r.random(); X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); e = np.minimum(np.minimum(X - x0, x1 - 1 - X), np.minimum(Y - y0, y1 - 1 - Y)); q = smooth(1, 5, e); h[y0:y1, x0:x1] = q * (.6 + .25 * v); idv[y0:y1, x0:x1] = v
            if v > .72 and min(w, hh) > 60:       # 百叶/散热槽
                for k in range(6):
                    yk = y0 + hh // 4 + k * hh // 13; h[yk:yk + 3, x0 + w // 5:x1 - w // 5] -= .35
            for (bx, by) in ((x0 + 9, y0 + 9), (x1 - 10, y0 + 9), (x0 + 9, y1 - 10), (x1 - 10, y1 - 10)): h[by - 2:by + 2, bx - 2:bx + 2] += .15
            return
        if w > hh: s = x0 + int(w * r.uniform(.3, .7)); split(x0, y0, s, y1, d - 1); split(s, y0, x1, y1, d - 1)
        else: s = y0 + int(hh * r.uniform(.3, .7)); split(x0, y0, x1, s, d - 1); split(x0, s, x1, y1, d - 1)
    split(0, 0, N, N, 6); wear = smooth(.55, .8, fbm(1.4, 33)); c = mix(col("#7a7e84"), col("#9a9da0"), idv) * (.8 + .3 * n2[..., None]) * (1 - .4 * smooth(.5, .8, streak))[..., None] * (.35 + .65 * smooth(.02, .3, h))[..., None]
    tile("panel", c, .42 + .25 * wear + .1 * n1, h + fine * .015, .55, k=2.4)
    # 瓦楞板
    w = .5 + .5 * np.cos(xx * 2 * np.pi * 12); rs = smooth(.58, .74, fbm(1.5, 41, ax=.4)); c = mix(col("#8a8d8f") * (.8 + .4 * n2[..., None]), col("#5e3a24") * (.7 + .6 * n1[..., None]), rs); tile("corrugated", c, .45 + .4 * rs, w * .75 + n1 * .05, .6 * (1 - rs), k=1.7)
    # 锈蚀漆面
    rs = smooth(.50, .62, fbm(1.7, 43, 2)); c = mix(col("#8c8e90") * (.85 + .3 * n2[..., None]), col("#64391f") * (.6 + .8 * n1[..., None]), rs) * (1 - .35 * smooth(.5, .8, streak))[..., None]; tile("rust", c, .48 + .4 * rs, .6 - rs * .12 + n1 * .12 * rs + fine * .02, .4 * (1 - rs), k=2.6)
    # 拉丝金属
    c = g(.62 + .12 * scr + .1 * n2); tile("metal", c, .30 + .22 * n2 + .15 * scr, .5 + scr * .06, .92, k=1.0, ao=False)
    # 卷帘门
    v = (yy * 10) % 1; h = smooth(0, .18, v) * smooth(1, .72, v); c = mix(col("#707478"), col("#8b8e90"), n2) * (1 - .45 * smooth(.5, .85, streak))[..., None] * (.6 + .4 * h[..., None]); tile("shutter", c, .5 + .2 * n1, h * .8 + n1 * .03, .5, k=2.2)
    # 格栅
    a = np.minimum(np.abs((xx * 16) % 1 - .5), 1) * 2; b = np.abs((yy * 4) % 1 - .5) * 2; bar = np.maximum(smooth(.45, .6, a), smooth(.84, .9, b)); tile("grate", mix(col("#08090a") * np.ones((N, N, 3)), col("#6a6e72") * (.8 + .4 * n1[..., None]), bar), .5, bar * .9, .7 * bar, k=2.5)
    # 木板
    p = np.floor(yy * 5); fv = (yy * 5) % 1; R = np.random.default_rng(3).random(5)[p.astype(int)]; gr = fbm(1.2, 51, ax=.08); gp = smooth(0, .03, fv) * smooth(1, .97, fv); c = mix(col("#4a3222"), col("#7c5838"), gr * .8 + R[...] * .25) * (.5 + .5 * gp[..., None]); tile("wood", c, .6, gp * .7 + gr * .12, k=2.0)
    # 织物
    wv = .5 + .25 * np.sin(xx * 2 * np.pi * 96) + .25 * np.sin(yy * 2 * np.pi * 96); tile("fabric", g(.72 + .12 * n2 + .1 * wv), .92, wv * .3 + n2 * .3, k=1.2)
    tile("plastic", g(.78 + .06 * n2), .36 + .14 * n1, .5 + fine * .03, k=.8, ao=False)
    cw = .5 + .5 * np.sin(xx * 2 * np.pi * 40); c = mix(col("#8a6a48"), col("#a88460"), n2) * (.92 + .08 * cw[..., None]); tile("cardboard", c, .9, cw * .1 + n1 * .1, k=1.0)
    # 巨构外墙机械纹理
    r = np.random.default_rng(19); h = np.full((N, N), .3); v = np.zeros((N, N))
    for _ in range(420):
        w, hh = int(2 ** r.uniform(3, 6.2)), int(2 ** r.uniform(3, 6.2)); x, y = r.integers(0, N, 2); ix = np.arange(x, x + w) % N; iy = np.arange(y, y + hh) % N; q = r.uniform(.15, 1); h[np.ix_(iy, ix)] = q; v[np.ix_(iy, ix)] = r.random()
    for _ in range(26): y = r.integers(0, N); h[np.arange(y, y + 4) % N] = .9; x = r.integers(0, N); h[:, np.arange(x, x + 3) % N] = .1
    tile("greeble", mix(col("#54575c"), col("#7e8082"), v) * (.75 + .5 * n2[..., None]) * (.5 + .6 * h[..., None]), .55 + .2 * n1, wrapblur(h, .8), .5, k=2.6)
    ck = ((np.floor(xx * 4) + np.floor(yy * 4)) % 2); m, _ = bricks(4, 4, .005, 0, bev=.004); c = mix(col("#23262b"), col("#8b8d8e"), ck) * (.85 + .3 * n2[..., None]) * (.5 + .5 * m[..., None]); tile("checker", c, .22 + .25 * n1 + .3 * (1 - m), m * .6, k=1.6)
    tile("plain", g(.80 + .05 * n1), .5 + .08 * n1, .5 + fine * .02, k=.6, ao=False)
    # 老巷石板
    r = np.random.default_rng(23); m, R = bricks(4, 7, .010, .5, seed=8, bev=.012); m = m * smooth(.0, .1, m); c = mix(col("#3a3c40"), col("#5c5c5c"), R) * (.7 + .6 * n1[..., None]); c = mix(col("#16171a") * np.ones((N, N, 3)), c, m); tile("slab", c, .72 - .12 * R, m * (.6 + .25 * R) + n1 * .14 + fine * .03, k=2.8)
    # 预制板外墙
    e = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy)); sm = smooth(.004, .012, e); c = mix(col("#7c7d7e"), col("#96958f"), n2) * (.6 + .4 * sm[..., None]) * (1 - .5 * smooth(.45, .85, streak))[..., None]; tile("precast", c, .78, sm * .5 + n1 * .10, k=2.0)
    A = [np.round(np.clip(t[1], 0, 1) * 255).astype("u1") for t in TILES]; B = [np.round(np.clip(t[2], 0, 1) * 255).astype("u1") for t in TILES]
    for nm, L in (("tileA", A), ("tileB", B)): Image.fromarray(np.concatenate(L, 0), "RGBA").save(f"{OUT}/{nm}.webp", quality=88, method=4, exact=True)
    json.dump([t[0] for t in TILES], open(f"{OUT}/tiles.json", "w"))
    W = Image.new("RGB", (256 * 7, 256 * 3))
    for i, a in enumerate(A): W.paste(Image.fromarray(a[..., :3]).resize((256, 256)), (i % 7 * 256, i // 7 * 256))
    return W


# ================================================================ 招牌
CY, MG, YL, RD, OR, VT, GR, WH, AM, BL = ("#18e0ff", "#ff28c8", "#fcec0c", "#ff2438", "#ff7a18", "#8a4bff", "#38ff9a", "#e8f4ff", "#ffb030", "#2f6bff")
import glob
FONTS = {"dela": "dela-gothic-one", "dot": "dotgothic16", "brush": "ma-shan-zheng", "orb": "orbitron", "raj": "rajdhani", "reggae": "reggae-one", "huang": "zcool-qingke-huangyou", "zen": "zen-dots"}


def font(k, size):
    if k == "bold": return ImageFont.truetype(NOTO + "NotoSansCJK-Bold.ttc", size, index=2)
    if k == "serif": return ImageFont.truetype(NOTO + "NotoSerifCJK-Bold.ttc", size, index=2)
    d = f"{FD}/{FONTS[k]}"; c = sorted(glob.glob(d + "/**/*.ttf", recursive=True)); pref = [p for p in c if any(t in p for t in ("900", "Black", "700Bold", "Bold"))] or c
    return ImageFont.truetype(pref[-1] if k in ("orb", "raj") else c[0], size)


def has(f, ch):
    return f.getmask(ch).getbbox() is not None and f.getmask(ch).getbbox() != f.getmask("\uffff").getbbox() or ch in " ·-"


def fitline(text, fk, w, h, vertical=False):
    """把文字排成尽量填满 w×h 的灰度遮罩"""
    if vertical:
        n = len(text); s = int(min(w, h / n)); f = font(fk, s); M = Image.new("L", (int(w), int(h)), 0); d = ImageDraw.Draw(M); step = h / n
        for i, ch in enumerate(text):
            ff = f if has(f, ch) else font("bold", s); d.text((w / 2, step * (i + .5)), "|" if ch in "ー-" else ch, font=ff, fill=255, anchor="mm")
        return M
    s = int(h); f = font(fk, s); L = f.getlength(text)
    if any(not has(f, c) for c in text): f = font("bold", s); L = f.getlength(text)
    if L > w: s = int(s * w / L); f = f.font_variant(size=max(s, 6))
    M = Image.new("L", (int(w), int(h)), 0); ImageDraw.Draw(M).text((w / 2, h / 2), text, font=f, fill=255, anchor="mm"); return M


def A(im): return np.asarray(im).astype(float) / 255


def neon(mask, colr, tube=False, wpx=5):
    """文字遮罩 → 霓虹发光图层（线性叠加）。tube=True 只保留轮廓灯管"""
    m = A(mask)
    if tube:
        d = distance_transform_edt(m > .5) ; d2 = distance_transform_edt(m <= .5); e = np.where(m > .5, d, d2); line = np.clip(1 - np.abs(e - 0.5) / wpx * 1.6, 0, 1)
    else: line = m
    c = col(colr); g1 = gaussian_filter(line, wpx * .9); g2 = gaussian_filter(line, wpx * 3.2); core = np.clip(line * 1.2, 0, 1) ** 1.5
    return line[..., None] * c * .9 + core[..., None] * .45 + g1[..., None] * c * .55 + g2[..., None] * c * .75


def panel(w, h, base="#0b0c11", edge=None, ew=4):
    im = np.ones((h, w, 3)) * col(base) * .5
    if edge:
        y, x = np.mgrid[0:h, 0:w]; e = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)); inset = max(8, min(w, h) // 14); L = np.clip(1 - np.abs(e - inset) / ew, 0, 1); im += neon(Image.fromarray((L * 255).astype("u1")), edge, wpx=ew)
    return im


def paste(im, mask_im, x, y):
    h, w = mask_im.shape[:2]; im[y:y + h, x:x + w] += mask_im[:im.shape[0] - y, :im.shape[1] - x]


def lay(im, text, fk, c, box, vertical=False, tube=False, wpx=4):
    x, y, w, h = [int(v) for v in box]; pad = 30; M = Image.new("L", (w + pad * 2, h + pad * 2), 0); M.paste(fitline(text, fk, w, h, vertical), (pad, pad)); L = neon(M, c, tube, wpx)
    H, W = im.shape[:2]; X0, Y0 = max(x - pad, 0), max(y - pad, 0); X1, Y1 = min(x + w + pad, W), min(y + h + pad, H); im[Y0:Y1, X0:X1] += L[Y0 - y + pad:Y1 - y + pad, X0 - x + pad:X1 - x + pad]


def ink(im, text, fk, c, box, vertical=False):
    """灯箱上的不发光/反白文字：直接覆盖"""
    x, y, w, h = [int(v) for v in box]; m = A(fitline(text, fk, w, h, vertical))[..., None]; im[y:y + h, x:x + w] = im[y:y + h, x:x + w] * (1 - m) + col(c) * m


def lightbox(w, h, c0, c1=None, frame="#101114", vertical=True):
    t = np.linspace(0, 1, h if vertical else w); g = col(c0)[None] * (1 - t[:, None]) + col(c1 or c0)[None] * t[:, None]; im = np.repeat(g[:, None], w, 1) if vertical else np.repeat(g[None], h, 0)
    y, x = np.mgrid[0:h, 0:w]; e = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)); im = im * (.72 + .28 * smooth(0, min(w, h) * .3, e))[..., None]; f = smooth(3, 7, e); return im * f[..., None] + col(frame) * .2 * (1 - f[..., None])


def v_tube(cn, en, c1, c2, fk="dela", edge=True):
    def f(w, h):
        im = panel(w, h, edge=c2 if edge else None); m = int(w * .16); eh = int(w * .30) if en else 0; lay(im, cn, fk, c1, (m, m * 1.2, w - 2 * m, h - m * 2.4 - eh), True, wpx=max(3, w // 40))
        if en: lay(im, en, "raj", c2, (m, h - m - eh, w - 2 * m, eh * .8), wpx=2)
        return im
    return f


def v_box(cn, en, bg, fg, bg2=None, fk="bold"):
    def f(w, h):
        im = lightbox(w, h, bg, bg2); m = int(w * .13); eh = int(w * .3) if en else 0; ink(im, cn, fk, fg, (m, m, w - 2 * m, h - 2 * m - eh), True)
        if en: ink(im, en, "raj", fg, (m, h - m - eh, w - 2 * m, eh * .85))
        return im
    return f


def h_tube(cn, en, c1, c2, fk="dela", outline=False, edge=True, ratio=.62):
    def f(w, h):
        im = panel(w, h, edge=c2 if edge else None); m = int(h * .16); H = h - 2 * m; ch = int(H * (ratio if en else 1)); lay(im, cn, fk, c1, (m * 1.6, m, w - 3.2 * m, ch), tube=outline, wpx=max(3, h // 45))
        if en: lay(im, en, "orb", c2, (m * 1.6, m + ch + H * .06, w - 3.2 * m, H - ch - H * .08), wpx=2)
        return im
    return f


def h_box(cn, en, bg, fg, bg2=None, fk="bold", ratio=.66):
    def f(w, h):
        im = lightbox(w, h, bg, bg2, vertical=False); m = int(h * .14); H = h - 2 * m; ch = int(H * (ratio if en else 1)); ink(im, cn, fk, fg, (m * 1.5, m, w - 3 * m, ch))
        if en: ink(im, en, "raj", fg, (m * 1.5, m + ch, w - 3 * m, H - ch))
        return im
    return f


def led(lines, c):
    def f(w, h):
        n = len(lines); H = 16 * n + 4 * n; W = int(H * w / h); M = Image.new("L", (W, H), 0); d = ImageDraw.Draw(M)
        for i, t in enumerate(lines): d.text((3, i * 20 - 2), t, font=ImageFont.truetype(NOTO + "NotoSansCJK-Regular.ttc", 15, index=2), fill=255)
        M = M.point(lambda v: 255 if v > 80 else 0).resize((w, h), Image.NEAREST); y, x = np.mgrid[0:h, 0:w]; s = h / H; dot = smooth(.52, .30, np.hypot((x / s) % 1 - .5, (y / s) % 1 - .5)); m = A(M) * dot; cc = c if isinstance(c, list) else [c] * n
        im = np.ones((h, w, 3)) * .012 + (dot * .03)[..., None]
        for i in range(n): r = slice(int(h * i / n), int(h * (i + 1) / n)); im[r] += m[r][..., None] * col(cc[i]) + gaussian_filter(m[r], 5)[..., None] * col(cc[i]) * .5
        return im
    return f


def wave(d, x, y, w, h, n, fill, seed=1):
    r = np.random.default_rng(seed)
    for i in range(n): a = (np.sin(i * .9) * .5 + .5) * r.uniform(.3, 1) * h; X = x + w * i / n; d.rectangle((X, y - a / 2, X + w / n * .5, y + a / 2), fill=fill)


def poster(kind):
    """纸质海报：不发光，A 用作反照率"""
    def f(w, h):
        r = np.random.default_rng(len(kind) * 7 + ord(kind[0])); pal = {"missing": ("#d8d2c0", "#23201c", "#a02020"), "law": ("#14284a", "#e8eef4", "#ffb030"), "gig": ("#1a0820", "#ff50c0", "#40e0ff"), "job": ("#c8a020", "#1a1408", "#1a1408"), "gospel": ("#ececec", "#101010", "#808080"), "race": ("#101010", "#f4e020", "#ff3020"), "noodle": ("#b02818", "#f8e8c0", "#f8d040"), "torn": ("#7a7468", "#3a3630", "#4a4038"), "sign": ("#e8f4f4", "#104048", "#10a0a8"), "drink": ("#103830", "#e0fff0", "#40ffb0")}[kind]
        im = Image.new("RGB", (w, h), pal[0]); d = ImageDraw.Draw(im); T = lambda s, y, sz, c=1, fk="bold": d.text((w / 2, h * y), s, font=font(fk, int(sz * w)), fill=pal[c], anchor="mm")
        if kind == "missing":
            T("寻 人", .09, .2, 2); d.rectangle((w * .16, h * .18, w * .84, h * .62), fill="#8a8478"); d.ellipse((w * .34, h * .25, w * .66, h * .47), fill="#4a4640"); d.pieslice((w * .2, h * .44, w * .8, h * .84), 180, 360, fill="#4a4640"); d.rectangle((w * .16, h * .62, w * .84, h * .66), fill=pal[0]); T("霍小雨 24岁", .70, .11); T("静默夜当晚离家未归", .78, .075); T("知情者请联系温蒂·霍", .86, .07); T("声纹 已被注销", .94, .07, 2)
        elif kind == "law": T("真声 = 违规", .16, .15, 2); T("请佩戴声纹面具", .28, .10); wave(d, w * .1, h * .47, w * .8, h * .2, 26, pal[2]); d.line((w * .12, h * .38, w * .88, h * .57), fill="#ff3040", width=max(3, w // 30)); T("初犯罚款 ¥ 40,000", .68, .085); T("弥音集团 · 声纹合规部", .78, .07); T("MIYIN VOICE COMPLIANCE", .90, .055, fk="raj")
        elif kind == "gig": T("沈听", .22, .36, 1, "brush"); T("雨停之前", .42, .16, 2, "brush"); wave(d, w * .08, h * .58, w * .84, h * .14, 34, pal[1], 4); T("LAST LIVE 2084.06.17", .72, .075, fk="raj"); T("雾港体育馆 · 已取消", .82, .075); T("CANCELLED", .92, .12, 2, "orb")
        elif kind == "job": T("招", .24, .5, fk="dela"); T("搬运 · 夜班 · 日结", .52, .10); T("义体不限 哑者优先", .64, .09); T("联系：灰鸽", .78, .1); T("撕一张走 ↓", .92, .08)
        elif kind == "gospel": T("静 默", .22, .34, fk="serif"); d.ellipse((w * .3, h * .36, w * .7, h * .36 + w * .4), outline=pal[1], width=5); T("不必再说", .76, .11, fk="serif"); T("静默教团 每夜两点", .88, .07, 2)
        elif kind == "race": T("高架夜赛", .16, .19, fk="huang"); [d.polygon([(w * (.1 + i * .27), h * .3), (w * (.28 + i * .27), h * .3), (w * (.16 + i * .27), h * .62), (w * (-.02 + i * .27), h * .62)], fill=pal[2] if i % 2 else pal[1]) for i in range(3)]; T("周野 VS 全城", .74, .12, fk="huang"); T("ZHOU GARAGE", .86, .09, fk="orb")
        elif kind == "noodle": T("听雨面馆", .2, .2, 2, "brush"); d.pieslice((w * .15, h * .3, w * .85, h * .3 + w * .7), 0, 180, fill=pal[1]); [d.line((w * (.3 + i * .08), h * .33, w * (.32 + i * .08), h * .46), fill=pal[2], width=5) for i in range(6)]; T("清汤 18  红油 20", .8, .1); T("加蛋免费", .9, .1, 2)
        elif kind == "sign": T("手语班", .16, .22, 2); [d.rounded_rectangle((w * (.2 + i * .15), h * (.34 + .03 * abs(i - 1.5)), w * (.31 + i * .15), h * .62), w * .05, fill=pal[1]) for i in range(4)]; d.rounded_rectangle((w * .2, h * .52, w * .76, h * .70), w * .08, fill=pal[1]); T("嘴被封了 手还能说话", .80, .075); T("梁静 每晚八点 免费", .90, .08)
        elif kind == "drink": T("雾港汽水", .16, .18, 2, "huang"); d.rounded_rectangle((w * .32, h * .28, w * .68, h * .8), w * .08, fill=pal[2]); d.text((w * .5, h * .54), "雾", font=font("dela", int(w * .3)), fill=pal[0], anchor="mm"); T("喝一口 声音就清楚了", .9, .075)
        else: T("招租", .2, .28); T("第七区 4-12 层", .42, .1); T("无窗单间", .55, .1); T("不问来历", .7, .14, 2)
        a = A(im); y, x = np.mgrid[0:h, 0:w]; n = np.asarray(Image.fromarray((fbm(1.6, int(r.integers(1e6))) * 255).astype("u1")).resize((w, h))) / 255; a = a * (.62 + .5 * n[..., None]); e = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)) + (n - .5) * w * .22; al = (e > w * .01) & (n < .80); return a * .55, al
    return f


def ui_screen(kind):
    def f(w, h):
        im = Image.new("RGB", (w, h), (2, 6, 12)); d = ImageDraw.Draw(im); c = {"clinic": "#30e8d0", "menu": "#ffb040", "rail": "#38ff9a", "arcade": "#ff40c0", "atm": "#40a0ff", "map": "#18e0ff", "term": "#38ff9a", "bank": "#ffd060"}[kind]; s = w / 100
        def t(x, y, st, z, cc=c, fk="bold", a="lm"): d.text((x * s, y * s), st, font=font(fk, max(8, int(z * s))), fill=cc, anchor=a)
        H = h / s
        if kind == "menu":
            t(50, 10, "听雨面馆 · 今日", 11, "#ffe0a0", "bold", "mm")
            for i, (a, b) in enumerate((("清汤阳春面", "18"), ("红油抄手", "20"), ("合成牛腩面", "32"), ("真·葱油拌面", "58"), ("加蛋", "免费"), ("热黄酒", "15"), ("开口说话", "不收钱"))): y = 26 + i * (H - 32) / 7; t(8, y, a, 8.5); t(92, y, b, 8.5, "#ff6040", "bold", "rm"); d.line((8 * s, (y + 6) * s, 92 * s, (y + 6) * s), fill="#402008")
        elif kind == "clinic":
            t(6, 7, "神经义体监测", 7); [d.line([(x * s, (22 + k * 15 + np.sin(x * .7 + k) * np.exp(-((x % 24) - 12) ** 2 / 9) * 7) * s) for x in np.arange(6, 94, .5)], fill=cc, width=max(2, int(s * .5))) for k, cc in enumerate((c, "#ff4060", "#ffd040"))]; [t(8 + (i % 2) * 46, 66 + i // 2 * 9, v, 5.5) for i, v in enumerate(("心率 72", "排异 3%", "喉部芯片 异常", "声纹 未登记"))]
        elif kind == "rail":
            t(4, 8, "空轨 7 号线 SKYRAIL", 7); [(t(4, 22 + i * 12, a, 7, "#c0ffe0"), t(66, 22 + i * 12, b, 7, cc), t(96, 22 + i * 12, e, 7, cc, "bold", "rm")) for i, (a, b, e, cc) in enumerate((("旧港", "2分", "准点", c), ("弥音塔", "5分", "准点", c), ("静默纪念馆", "--", "停运", "#ff4050"), ("体育馆", "--", "永久关闭", "#ff4050")))]
        elif kind == "arcade":
            t(50, 12, "GHOST ARCADE", 9, c, "orb", "mm"); r = np.random.default_rng(3); [d.rectangle((x * s, y * s, (x + 3.4) * s, (y + 3.4) * s), fill=["#ff40c0", "#40e0ff", "#ffe040", "#40ff90"][int(r.integers(4))]) for x in range(8, 92, 4) for y in range(24, int(H) - 16, 4) if r.random() < .4]; t(50, H - 8, "INSERT COIN 投币", 6, "#ffffff", "bold", "mm")
        elif kind == "atm": t(50, 12, "声带银行", 12, c, "bold", "mm"); wave(d, 8 * s, 34 * s, 84 * s, 20 * s, 30, c, 6); t(50, 56, "今日牌价", 7, "#ffffff", "bold", "mm"); t(50, 68, "女中音 ¥ 88,200 ▲", 7, "#40ff90", "bold", "mm"); t(50, 79, "童声 ¥ 412,000 ▲", 7, "#40ff90", "bold", "mm"); t(50, 90, "真声 禁止交易", 7, "#ff4050", "bold", "mm")
        elif kind == "map": r = np.random.default_rng(5); [d.line((a * s, 14 * s, a * s, (H - 6) * s), fill="#0a4858") for a in range(4, 100, 8)]; [d.line((4 * s, b * s, 96 * s, b * s), fill="#0a4858") for b in range(14, int(H) - 4, 8)]; [d.rectangle((a * s, b * s, (a + r.uniform(5, 16)) * s, (b + r.uniform(5, 14)) * s), outline=c) for a, b in zip(r.uniform(6, 80, 20), r.uniform(16, H - 22, 20))]; t(4, 7, "第七区 导览 YOU ARE HERE", 6)
        elif kind == "term": [t(4, 7 + i * 8, v, 5.5, "#30e080" if i % 5 else "#ff5060", "dot") for i, v in enumerate(("> VOICEPRINT SCAN", "ID   : UNKNOWN", "MASK : NONE", "FINE : 40000", "!! REAL VOICE DETECTED", "TRACE 7-11-42", "> _"))]
        else: t(50, 14, "当 PAWN", 14, c, "dela", "mm"); [t(8, 32 + i * 10, v, 6.5) for i, v in enumerate(("旧义肢  高价收", "记忆片段  面议", "声带  不问来源", "戒指  不收"))]
        a = A(im); y = np.arange(h)[:, None, None]; a = a * (.82 + .18 * np.sin(y * np.pi / max(2, s * .7))); g = gaussian_filter(a, (4, 4, 0)); return a + g * .5
    return f


def vending(c1, c2, title):
    def f(w, h):
        im = lightbox(w, h, "#e8f0f4", "#c8d8e0") * .55; H = int(h * .72); im[:int(h * .13)] = col(c1) * .9; ink(im, title, "huang", "#ffffff", (w * .05, h * .015, w * .9, h * .10)); r = np.random.default_rng(len(title)); pal = ["#ff3040", "#20c0ff", "#ffd020", "#30d070", "#ff70c0", "#f08020", "#9050ff", "#f0f0f0"]
        for j in range(5):
            y0 = int(h * (.15 + j * .115)); im[y0 + int(h * .098):y0 + int(h * .108)] = .05
            for i in range(7):
                x0 = int(w * (.06 + i * .127)); cc = col(pal[int(r.integers(8))]); ww, hh = int(w * .085), int(h * .085); s = 1 - np.abs(np.linspace(-1, 1, ww)) ** 2 * .6; im[y0 + int(h * .012):y0 + int(h * .012) + hh, x0:x0 + ww] = cc * s[None, :, None] * .9; im[y0 + int(h * .035):y0 + int(h * .055), x0:x0 + ww] = np.clip(cc * .3 + .55, 0, 1) * s[None, :, None]
        im[H + 8:] = col(c2) * .12; ink(im, "请取商品 PUSH", "bold", "#99aabb", (w * .2, h * .80, w * .6, h * .04)); im[int(h * .85):int(h * .95), int(w * .12):int(w * .88)] = .01; im[int(h * .74):int(h * .78), int(w * .66):int(w * .92)] = col("#40ff90") * .7; return im
    return f


def logo_miyin(w, h):
    M = Image.new("L", (w, h), 0); d = ImageDraw.Draw(M); cx, cy, r = w / 2, h * .42, min(w, h) * .32
    for i, a in enumerate((.25, .55, .9, 1.25, .9, .55, .25)): x = cx + (i - 3) * r * .30; d.rounded_rectangle((x - r * .07, cy - r * a * .72, x + r * .07, cy + r * a * .72), r * .07, fill=255)
    d.arc((cx - r * 1.25, cy - r * 1.25, cx + r * 1.25, cy + r * 1.25), 200, 520, fill=255, width=int(r * .1)); im = panel(w, h, "#04060a") * .3 + neon(M, "#cfe8ff", wpx=6); lay(im, "弥音 MIYIN", "bold", "#cfe8ff", (w * .12, h * .82, w * .76, h * .12), wpx=3); return im


def lantern(ch, c):
    def f(w, h):
        x = np.linspace(-1, 1, w)[None]; y = np.linspace(-1, 1, h)[:, None]; im = np.clip(1.05 - .5 * x * x - .35 * y * y, 0, 1)[..., None] * col(c); rib = .82 + .18 * np.abs(np.sin(np.linspace(0, np.pi * 9, h)))[:, None, None]; im = im * rib; s = int(w / 2)
        for k in (0, 1): ink(im, ch, "brush", "#200604", (k * s + s * .2, h * .25, s * .6, h * .5), len(ch) > 1)
        return im
    return f


# id: (宽米, 高米, 绘制函数, 发光强度)
S = {
 "v_noodle": (1.1, 4.4, v_box("听雨面馆", "NOODLE", "#c02a14", "#ffe8b0", "#e85a18", "brush"), 1.4), "v_blue": (1.2, 4.8, v_tube("蓝时", "BLUE HOUR", CY, BL), 2.2), "v_clinic": (1.0, 4.2, v_box("七区义体诊所", None, "#0e8a8a", "#eaffff", "#0a5a70"), 1.3),
 "v_pawn": (1.0, 3.2, v_tube("当铺", "PAWN", YL, AM, "serif"), 2.0), "v_tattoo": (.9, 3.4, v_tube("刺青", "TATTOO", VT, MG, "brush"), 2.2), "v_hotel": (1.2, 5.6, v_tube("月见旅館", "HOTEL", MG, CY), 2.2), "v_karaoke": (1.1, 5.0, v_tube("カラオケ", "OPEN", YL, MG, "reggae"), 2.0),
 "v_cyber": (1.1, 5.0, v_tube("義體改裝", "CHROME", OR, RD), 2.1), "v_voice": (1.0, 5.0, v_box("声纹登记处", "ID", "#1a3a8a", "#ffffff", "#2050c0"), 1.3), "v_ramen": (1.0, 4.4, v_box("ラーメン", None, "#e8e0d0", "#c01810", "#f0c890", "reggae"), 1.3), "v_drug": (.9, 2.8, v_box("薬局", "RX", "#10a050", "#ffffff", "#0a7038"), 1.3),
 "v_net": (1.0, 4.2, v_tube("電脳網吧", "NET", GR, CY, "huang"), 2.0), "v_night": (1.0, 4.4, v_tube("深夜食坊", None, RD, OR, "brush"), 2.2), "v_foot": (.9, 3.4, v_box("足浴推拿", None, "#d03060", "#fff0c0", "#902060", "huang"), 1.2), "v_game": (1.1, 4.4, v_tube("幽灵电玩", "ARCADE", GR, MG, "huang"), 2.1),
 "v_rain": (.9, 3.0, v_box("雨具", "UMBRELLA", "#2070d0", "#ffffff"), 1.2), "v_chip": (.9, 4.0, v_box("二手芯片", None, "#f0c020", "#101010", None, "huang"), 1.2), "v_tea": (1.0, 4.2, v_tube("喫茶夜鳴", None, AM, OR, "serif"), 2.0), "v_mahjong": (.9, 3.2, v_tube("麻将", "24H", GR, YL, "dela"), 2.0),
 "v_wine": (.8, 1.9, v_box("酒", None, "#b01818", "#ffe0a0", None, "brush"), 1.3), "v_lawyer": (.9, 4.2, v_box("声权律师", None, "#303848", "#e0e8ff", "#202838", "serif"), 1.0), "v_dental": (.9, 3.0, v_box("牙科", "DENTAL", "#e0f0f4", "#1070a0"), 1.1), "v_kr": (1.0, 4.4, v_tube("노래방", "SONG", MG, VT, "bold"), 2.1), "v_love": (1.0, 4.0, v_tube("梦境租赁", None, MG, RD, "huang"), 2.1),
 "h_noodle": (5.0, 1.1, h_box("听雨面馆", "SINCE 2049 · 真汤 真火 真话", "#a02010", "#ffe8b0", "#d05018", "brush"), 1.3), "h_blue": (6.5, 1.7, h_tube("BLUE HOUR", "蓝时 · 酒与旧唱片", CY, MG, "orb", True), 2.4), "h_mart": (6.0, 1.0, h_box("方圆便利", "FANGYUAN MART 24H", "#f4f8f4", "#0a8050", "#d8f0e0", "huang"), 1.5),
 "h_clinic": (4.6, 1.0, h_box("老K义体诊所", "NO QUESTIONS CLINIC", "#0a7078", "#e8ffff", "#0a5068"), 1.3), "h_pawn": (3.8, 1.0, h_tube("莫记当铺", "MO'S PAWN", YL, OR, "serif"), 2.0), "h_tattoo": (3.6, 1.0, h_tube("SUA INK", "刺青 · 声纹入肤", VT, CY, "zen"), 2.2), "h_miyin": (7.0, 1.6, h_tube("弥音 MIYIN", "WE KEEP YOUR VOICE SAFE", WH, CY, "bold"), 2.2),
 "h_bank": (5.4, 1.2, h_box("声带银行", "VOCAL CORD BANK", "#102040", "#ffd070", "#1a3060", "serif"), 1.2), "h_garage": (5.0, 1.2, h_tube("周野改装", "ZHOU GARAGE", YL, RD, "huang"), 2.1), "h_arcade": (5.0, 1.3, h_tube("GHOST ARCADE", "幽灵电玩", GR, MG, "zen"), 2.2), "h_rail": (4.8, 1.0, h_box("空轨 第七区站", "SKYRAIL DISTRICT 7", "#106040", "#ffffff", "#0c5038"), 1.2),
 "h_fortune": (3.2, .9, h_tube("占い 玛蒂尔达", None, VT, MG, "serif"), 2.0), "h_bbq": (3.6, .9, h_box("阿布烤串", None, "#e06010", "#fff0c0", "#c03010", "huang"), 1.3), "h_cyber": (5.2, 1.2, h_box("义肢超市", "CHROME DEPOT", "#e8e020", "#101010", "#f0a010", "dela"), 1.3), "h_hotel": (4.4, 1.1, h_tube("CAPSULE HOTEL", "胶囊旅馆 时租 ¥90", CY, YL, "orb"), 2.0),
 "h_theater": (6.0, 1.4, h_tube("雾港大戏院", "HARBOR THEATRE", RD, YL, "serif"), 2.1), "h_silent": (4.0, 1.0, h_box("静默教团", "BE STILL", "#e8e8ec", "#101012", "#c8c8d0", "serif"), 1.0), "h_noise": (3.8, .9, h_tube("失声区", "VOICELESS DISTRICT", MG, CY, "dela"), 2.3), "h_tool": (4.2, .9, h_box("五金电料", "HARDWARE", "#2048a0", "#ffffff", None, "huang"), 1.1), "h_wash": (3.8, .9, h_box("自助洗衣", "LAUNDRY 24H", "#50b0e0", "#ffffff", "#2080c0", "huang"), 1.2),
 "h_curry": (3.6, .9, h_box("カレー食堂", None, "#e0a020", "#601008", None, "reggae"), 1.2), "h_music": (4.2, 1.0, h_tube("旧唱片", "VINYL & TAPE", OR, CY, "serif"), 2.0), "h_police": (5.4, 1.1, h_box("第七区警督署", "DISTRICT 7 POLICE", "#102a70", "#e8f0ff", "#183890"), 1.3), "h_school": (3.8, .9, h_box("手语教室", "SIGN LANGUAGE", "#d8f0f0", "#106070"), 1.1),
 "r_open": (1.0, 1.0, h_tube("OPEN", "营业中", RD, CY, "orb"), 2.0), "r_24": (.9, .9, h_tube("24H", None, YL, YL, "orb"), 2.0), "r_cup": (1.2, 1.2, logo_miyin, 1.8), "logo": (3.0, 3.0, logo_miyin, 2.0),
 "led_1": (6.0, .55, led(["雨量12mm 声压警戒65dB"], OR), 1.8), "led_2": (5.0, .5, led(["今夜无语者免费 BLUE HOUR"], CY), 1.8), "led_3": (4.0, 1.0, led(["前方施工 请绕行", "ROAD CLOSED"], [AM, RD]), 1.8), "led_4": (5.0, .5, led(["童声 4.12▲ 真声 停牌"], GR), 1.7), "led_5": (3.0, 1.2, led(["空轨7号线", "旧港 2分"], [GR, AM]), 1.7),
 **{f"p_{k}": (.8, 1.15, poster(k), 0) for k in ("missing", "law", "gig", "job", "gospel", "race", "noodle", "torn", "sign", "drink")},
 "s_menu": (1.2, 1.5, ui_screen("menu"), 1.2), "s_clinic": (1.6, 1.1, ui_screen("clinic"), 1.3), "s_rail": (2.0, 1.1, ui_screen("rail"), 1.3), "s_arcade": (.7, .6, ui_screen("arcade"), 1.4), "s_atm": (.8, .85, ui_screen("atm"), 1.3), "s_map": (1.2, 1.4, ui_screen("map"), 1.2), "s_term": (.9, .55, ui_screen("term"), 1.3), "s_pawn": (1.1, .75, ui_screen("bank"), 1.2),
 "vend_1": (1.1, 1.8, vending("#e02840", "#e02840", "雾港汽水"), 1.0), "vend_2": (1.1, 1.8, vending("#1060d0", "#1060d0", "ドリンク"), 1.0), "vend_3": (1.1, 1.8, vending("#d0a010", "#d0a010", "热食 HOT"), 1.0), "vend_4": (1.1, 1.8, vending("#8030c0", "#8030c0", "声纹面具"), 1.0),
 "lan_noodle": (1.2, .8, lantern("面", "#ff5a20"), 1.6), "lan_wine": (1.2, .8, lantern("酒", "#ff3018"), 1.6), "lan_rain": (1.2, .8, lantern("雨", "#ffb050"), 1.5), "lan_voice": (1.2, .8, lantern("聲", "#ffd8a0"), 1.4),
}
VAR = {"weather": 1}


def signs():
    PPM, ATL = 170, 2048; items = []
    for k, (wm, hm, fn, es) in S.items():
        ppm = PPM * (1.5 if max(wm, hm) < 1.3 else (1.35 if min(wm, hm) < 1.05 else 1)); w, h = int(wm * ppm), int(hm * ppm); r = fn(w, h); al = np.ones((h, w))
        if isinstance(r, tuple): r, al = r[0], r[1].astype(float)
        items.append((k, w, h, np.clip(r, 0, 1), al, wm, hm, es))
    items.sort(key=lambda t: -t[2]); L = []; meta = {}; x = y = rowh = 0; cur = np.zeros((ATL, ATL, 4), "f4"); L.append(cur)
    for k, w, h, im, al, wm, hm, es in items:
        if x + w + 8 > ATL: x = 0; y += rowh + 8; rowh = 0
        if y + h + 8 > ATL: cur = np.zeros((ATL, ATL, 4), "f4"); L.append(cur); x = y = rowh = 0
        cur[y + 4:y + 4 + h, x + 4:x + 4 + w, :3] = im; cur[y + 4:y + 4 + h, x + 4:x + 4 + w, 3] = al
        cur[y:y + 4, x + 4:x + 4 + w] = cur[y + 4, x + 4:x + 4 + w]; cur[y + 4 + h:y + 8 + h, x + 4:x + 4 + w] = cur[y + 3 + h, x + 4:x + 4 + w]
        cur[y:y + h + 8, x:x + 4] = cur[y:y + h + 8, x + 4:x + 5]; cur[y:y + h + 8, x + 4 + w:x + 8 + w] = cur[y:y + h + 8, x + 3 + w:x + 4 + w]
        lc = (im ** 2.2 * al[..., None]).mean((0, 1)); meta[k] = dict(layer=len(L) - 1, uv=[(x + 4) / ATL, 1 - (y + 4 + h) / ATL, (x + 4 + w) / ATL, 1 - (y + 4) / ATL], w=wm, h=hm, es=es, avg=[float(v) for v in lc]); x += w + 8; rowh = max(rowh, h)
    for i, a in enumerate(L): Image.fromarray(np.round(a * 255).astype("u1"), "RGBA").save(f"{OUT}/sign{i}.webp", quality=86, method=4, exact=True)
    for f in glob.glob(f"{OUT}/sign[0-9].webp"):
        if int(f[-6]) >= len(L): os.remove(f)
    json.dump(dict(n=len(L), signs=meta), open(f"{OUT}/signs.json", "w")); print("招牌", len(S), "图集层", len(L))
    W = Image.new("RGB", (800 * len(L), 800)); [W.paste(Image.fromarray(np.round(a[..., :3] * 255).astype("u1")).resize((800, 800)), (i * 800, 0)) for i, a in enumerate(L)]; return W


if __name__ == "__main__":
    k = sys.argv[1]; prev = tiles() if k == "tiles" else signs()
    if len(sys.argv) > 2: prev.save(sys.argv[2])
