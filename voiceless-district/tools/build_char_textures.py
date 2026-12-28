"""人物贴图构建：从 CC0 皮肤/服装贴图裁剪、去标、改制，并程序化绘制机械/皮革/织物/电子眼贴图。
输出 assets/char/hi/*.webp (1024，衣物 A=自发光遮罩，头部皮肤) 与 lo/*.webp (512)。
用法: python tools/build_char_textures.py <ara3d-data/assets 目录>
"""

import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops
from scipy.ndimage import gaussian_filter, sobel

SRC = os.path.join(sys.argv[1], "textures")
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "char")
HEAD = (0.635, 0.165, 1.0, 0.865)  # 皮肤贴图中头部所在区域(左,上,右,下)
names = {"hi": [], "lo": [], "nrm": []}


def save(kind, name, im, size=None):
    size = size or {"hi": 1024, "lo": 512, "nrm": 512}[kind]
    d = os.path.join(OUT, kind)
    os.makedirs(d, exist_ok=True)
    if im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    im.save(os.path.join(d, name + ".webp"), quality=90 if kind != "nrm" else 92, method=4, alpha_quality=90, exact=True)
    names[kind].append(name)


def rgba(rgb, a):
    im = rgb.convert("RGB").copy()
    im.putalpha(a.convert("L").resize(im.size))
    return im


def noise(n, octaves, seed, tile=True):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n))
    for k, w in octaves:
        g = rng.random((k, k))
        im = np.asarray(Image.fromarray(np.tile(g, (3, 3)).astype("f4")).resize((3 * n, 3 * n), Image.BICUBIC))[
            n : 2 * n, n : 2 * n
        ]
        out += im * w
    out -= out.min()
    return out / out.max()


def nmap(h, strength):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.stack([-dx, dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return Image.fromarray(((n * 0.5 + 0.5) * 255).astype("u1"))


# ------------------------------------------------------------ 皮肤
SKINS = [
    "young_asian_female",
    "young_asian_male",
    "young_caucasian_female",
    "young_caucasian_male",
    "young_african_male",
    "young_african_female",
    "middleage_asian_female",
    "middleage_asian_male",
    "middleage_caucasian_male",
    "middleage_african_male",
    "old_asian_female",
    "old_asian_male",
    "old_caucasian_female",
    "young_caucasian_male2",
]
for s in SKINS:
    im = Image.open(f"{SRC}/skin_{s}.jpg").convert("RGB")
    n = im.size[0]
    box = [int(b * n) for b in HEAD]
    head = im.crop(box).resize((1024, 1024), Image.LANCZOS)
    a = np.asarray(head).astype(float)
    lum = a.mean(-1)
    # 轻微提高局部对比，近景皮肤更有细节
    a = np.clip(a + (a - gaussian_filter(a, (3, 3, 0))) * 0.8, 0, 255)
    head = Image.fromarray(a.astype("u1"))
    save("hi", "head_" + s, rgba(head, Image.new("L", (1024, 1024), 0)))
    body = im.resize((512, 512), Image.LANCZOS)
    bl = body.filter(ImageFilter.GaussianBlur(26))
    m = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(m).rectangle((60, 95, 250, 330), fill=255)
    m = m.filter(ImageFilter.GaussianBlur(10))
    body.paste(bl, (0, 0), m)
    save("lo", "body_" + s, body.convert("RGBA"))

# ------------------------------------------------------------ 服装（灰度可染色）
F_BLACK = ImageFont.truetype(os.environ.get("CJK_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc"), 60)


def cloth(src, name, erase=None, emis=None, prints=None, dye=True, bright=1.0):
    p = f"{SRC}/outfit_{src}_dye"
    p = next((p + e for e in (".jpg", ".png") if os.path.exists(p + e)), None) if dye else f"{SRC}/outfit_{src}.jpg"
    im = Image.open(p).convert("L" if dye else "RGB").convert("RGB").resize((1024, 1024), Image.LANCZOS)
    for x, y, r in erase or []:  # 去除原贴图上的标志：用邻近织物填补
        x, y, r = int(x * 1024), int(y * 1024), int(r * 1024)
        src_patch = im.crop((x - 3 * r - 4, y - r, x - r - 4, y + r)).transpose(Image.FLIP_LEFT_RIGHT)
        m = Image.new("L", (2 * r, 2 * r), 0)
        ImageDraw.Draw(m).ellipse((4, 4, 2 * r - 4, 2 * r - 4), fill=255)
        im.paste(src_patch, (x - r, y - r), m.filter(ImageFilter.GaussianBlur(5)))
    A = Image.new("L", (1024, 1024), 0)
    if prints:
        prints(im, A)
    if bright != 1:
        im = im.point(lambda v: min(255, int(v * bright)))
    save("hi", name, rgba(im, A))
    q = f"{SRC}/outfit_{src}_normal.jpg"
    if os.path.exists(q):
        save("nrm", name, Image.open(q).convert("RGB"))


def glyph(A, xy, text, size, rot=0, w=0, fill=255):
    f = F_BLACK.font_variant(size=size)
    L = Image.new("L", (size * (len(text) + 1), int(size * 1.7)), 0)
    ImageDraw.Draw(L).text((size * 0.3, 0), text, font=f, fill=fill if not w else 0, stroke_width=w, stroke_fill=fill)
    L = L.crop(L.getbbox())
    if rot:
        L = L.rotate(rot, expand=True)
    A.paste(L, (int(xy[0] - L.size[0] / 2), int(xy[1] - L.size[1] / 2)), L)


def tee_print(kind):
    def go(im, A):
        d = ImageDraw.Draw(A)
        c = (765, 175)
        if kind == 0:
            glyph(A, (c[0], c[1]), "失声", 74)
            d.rectangle((c[0] - 78, c[1] + 48, c[0] + 78, c[1] + 53), fill=255)
            for i in range(17):
                h = 5 + abs(np.sin(i * 1.7)) * 26
                d.rectangle((c[0] - 78 + i * 9.6, c[1] + 72 - h / 2, c[0] - 74 + i * 9.6, c[1] + 72 + h / 2), fill=220)
        elif kind == 1:
            d.ellipse((c[0] - 62, c[1] - 62, c[0] + 62, c[1] + 62), outline=255, width=7)
            for i in range(5):
                d.line(
                    (c[0] - 48 + i * 24, c[1] - 30 + abs(i - 2) * 12, c[0] - 48 + i * 24, c[1] + 30 - abs(i - 2) * 12),
                    fill=255,
                    width=8,
                )
        else:
            glyph(A, (c[0], c[1] - 10), "零", 110, w=4)
            for i in range(6):
                d.rectangle((c[0] - 70, c[1] + 62 + i * 5, c[0] - 70 + 24 * (i % 5 + 2), c[1] + 64 + i * 5), fill=200)
        g = ImageChops.lighter(A, A.filter(ImageFilter.GaussianBlur(3)).point(lambda v: v // 2))
        A.paste(g)

    return go


def ftee_print(im, A):  # 女款 T 恤的 UV 岛横放：印花顺时针转 90°
    B = Image.new("L", (1024, 1024), 0)
    tee_print(0)(im, B)
    A.paste(B.crop((645, 55, 885, 295)).rotate(-90), (795 - 120, 240 - 120))


cloth("female_casualsuit01", "ftee", erase=[(0.79, 0.235, 0.085)], prints=ftee_print)


def male_tee(kind):
    def go(im, A):
        B = Image.new("L", (1024, 1024), 0)
        tee_print(kind)(im, B)
        A.paste(B.crop((640, 80, 890, 300)), (574 - 125, 178 - 95))

    return go


cloth("male_casualsuit04", "tee", erase=[(0.56, 0.17, 0.075)], prints=male_tee(2))
cloth("male_casualsuit02", "longsleeve", erase=[(0.56, 0.17, 0.075)], prints=male_tee(1))
cloth("male_casualsuit06", "teeplain")
cloth("male_casualsuit03", "shirt")
cloth("male_casualsuit05", "fieldjacket")
cloth("male_elegantsuit01", "suit")
cloth("male_worksuit01", "worksuit")
cloth("female_elegantsuit01", "blouse")
cloth("female_sportsuit01", "sport")
cloth("female_casualsuit02", "shorts", erase=[(0.79, 0.235, 0.085)])
cloth("mindfront_kimono", "kimono")
cloth("toigo_bodice_dress_with_lace_ruffle_skirt", "ruffle")
cloth("toigo_halter_dress_midi", "halter")
cloth("toigo_halter_dress_with_fluted_skirt", "gown")
cloth("toigo_male_double-breasted_suit", "dbsuit")
cloth("toigo_female_double-breasted_suit", "fdbsuit")
cloth("toigo_female_suit", "fsuit")
cloth("toigo_suit_with_dinner_jacket", "dinner")
cloth("toigo_suit_with_jacket_and_bowtie", "bowsuit")
for i in (1, 2, 3, 4, 5):
    im = Image.open(f"{SRC}/outfit_shoes0{i}.jpg").convert("RGB")
    if i in (1, 5):
        im = im.convert("L").point(lambda v: min(255, int(v * 1.5))).convert("RGB")
    save("lo", f"shoes{i}", im.convert("RGBA"))
hat = Image.open(f"{SRC}/outfit_fedora01.jpg").convert("L").point(lambda v: min(255, int(v * 1.6))).convert("RGBA")
save("lo", "fedora", hat)

# ------------------------------------------------------------ 毛发 / 眼 / 牙
for h in [
    "afro01",
    "bob01",
    "bob02",
    "braid01",
    "culturalibre_hair_01",
    "culturalibre_hair_02",
    "elvs_double_mh_braid",
    "elvs_french_braid_variation",
    "elvs_reverse_french_braid_bun",
    "long01",
    "ponytail01",
    "rehmanpolanski_hair_bun_brown",
    "short01",
    "short02",
    "short03",
    "short04",
    "toigo_blunt_bob",
    "toigo_blunt_bob_with_bangs",
    "toigo_curled_under_bob_with_bangs",
    "toigo_inverted_bob",
]:
    im = Image.open(f"{SRC}/hair_{h}_dye.png").convert("RGBA")
    a = np.asarray(im.resize((512, 512), Image.LANCZOS)).astype(float)
    g = a[..., :3].mean(-1)
    m = a[..., 3] > 128
    g = np.clip((g - g[m].mean()) / max(g[m].std(), 1) * 38 + 150, 30, 255)  # 统一亮度分布，方便染色
    # 透明区域颜色外扩，防止边缘发黑
    k = gaussian_filter(m.astype(float), 6)
    gg = gaussian_filter(np.where(m, g, 0), 6) / np.maximum(k, 0.02)
    g = np.where(m, g, np.clip(gg, 60, 255))
    save("lo", "hair_" + h, Image.fromarray(np.dstack([g, g, g, a[..., 3]]).clip(0, 255).astype("u1")))
im = Image.open(f"{SRC}/hair_culturalibre_hair_05_dye.jpg").convert("L")
save("lo", "hair_culturalibre_hair_05", Image.merge("RGBA", (im, im, im, Image.new("L", im.size, 255))))
for b in (1, 3, 4, 7, 10):
    im = Image.open(f"{SRC}/eyebrows_eyebrow{b:03d}.png").convert("RGBA")
    save("lo", f"brow{b}", Image.merge("RGBA", [Image.new("L", im.size, 255)] * 3 + [im.split()[3]]))
for b in (1, 2):
    im = Image.open(f"{SRC}/eyelashes_eyelashes{b:02d}.png").convert("RGBA")
    save("lo", f"lash{b}", Image.merge("RGBA", [Image.new("L", im.size, 12)] * 3 + [im.split()[3]]))
save("lo", "teeth", Image.open(f"{SRC}/teeth_teeth_base.png").convert("RGBA"))
for e in ("brown", "blackbrown", "ice", "green", "grey", "lightblue"):
    save("lo", "eye_" + e, Image.open(f"{SRC}/eyes_{e}.png").convert("RGBA"))

# 电子眼：在虹膜位置画多环光圈（亮部即发光遮罩）
base = Image.open(f"{SRC}/eyes_grey.png").convert("RGBA").resize((1024, 1024), Image.LANCZOS)
for k, style in enumerate(("ring", "iris", "cross")):
    im = base.copy()
    d = ImageDraw.Draw(im)
    for cx, cy in ((0.707, 0.297), (0.29, 0.71)):
        cx, cy, r = cx * 1024, cy * 1024, 0.118 * 1024
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(18, 20, 24, 255))

        def ring(f, w, c=255):
            d.ellipse((cx - r * f, cy - r * f, cx + r * f, cy + r * f), outline=(c, c, c, 255), width=w)

        ring(0.94, 5, 90)
        if style == "ring":
            ring(0.80, 13)
            ring(0.52, 7, 255)
        elif style == "iris":
            for q in range(24):
                t = q / 24 * np.pi * 2
                d.line(
                    (
                        cx + np.cos(t) * r * 0.42,
                        cy + np.sin(t) * r * 0.42,
                        cx + np.cos(t + 0.25) * r * 0.82,
                        cy + np.sin(t + 0.25) * r * 0.82,
                    ),
                    fill=(255,) * 4,
                    width=6,
                )
            ring(0.40, 6)
        else:
            ring(0.78, 9)
            for q in range(4):
                t = q / 4 * np.pi * 2 + np.pi / 4
                d.line(
                    (cx + np.cos(t) * r * 0.3, cy + np.sin(t) * r * 0.3, cx + np.cos(t) * r * 0.92, cy + np.sin(t) * r * 0.92),
                    fill=(255,) * 4,
                    width=12,
                )
        d.ellipse((cx - r * 0.16, cy - r * 0.16, cx + r * 0.16, cy + r * 0.16), fill=(255, 255, 255, 255))
    save("lo", "eye_cyber_" + style, im)

# ------------------------------------------------------------ 可平铺材质（RGB=反照率灰度, A=自发光/未用；法线单独）
N = 512
yy, xx = np.mgrid[0:N, 0:N] / N


def tile(name, alb, hgt, ns, alpha=None):
    a = np.clip(alb, 0, 1) * 255
    if a.ndim == 2:
        a = np.dstack([a] * 3)
    save("lo", name, Image.fromarray(np.dstack([a, np.full((N, N), 255.0) if alpha is None else alpha * 255]).astype("u1")))
    save("nrm", name, nmap(hgt, ns))


n1 = noise(N, [(8, 1), (16, 0.5), (32, 0.3), (64, 0.2), (128, 0.12)], 1)
n2 = noise(N, [(64, 1), (128, 0.8), (256, 0.4)], 2)
# 机械面板：递归切分 + 缝隙 + 螺钉
rng = np.random.default_rng(7)
H = Image.new("L", (N, N), 200)
D = ImageDraw.Draw(H)
al = Image.new("L", (N, N), 170)
DA = ImageDraw.Draw(al)


def split(x0, y0, x1, y1, dep):
    w, h = x1 - x0, y1 - y0
    if dep == 0 or min(w, h) < 70 or (dep < 3 and rng.random() < 0.25):
        t = int(rng.integers(150, 235))
        D.rectangle((x0 + 3, y0 + 3, x1 - 3, y1 - 3), fill=t)
        DA.rectangle((x0 + 3, y0 + 3, x1 - 3, y1 - 3), fill=int(188 + rng.integers(0, 34)))
        D.rectangle((x0, y0, x1, y1), outline=20, width=3)
        DA.rectangle((x0, y0, x1, y1), outline=40, width=2)
        if min(w, h) > 60 and rng.random() < 0.6:
            for sx, sy in ((x0 + 12, y0 + 12), (x1 - 12, y0 + 12), (x0 + 12, y1 - 12), (x1 - 12, y1 - 12)):
                D.ellipse((sx - 4, sy - 4, sx + 4, sy + 4), fill=60)
                D.line((sx - 3, sy, sx + 3, sy), fill=20)
        if min(w, h) > 60 and rng.random() < 0.45:
            for q in range(4):
                D.rectangle((x0 + w * 0.3, y0 + h * (0.35 + q * 0.1), x0 + w * 0.7, y0 + h * (0.39 + q * 0.1)), fill=40)
        return
    if w > h:
        c = x0 + int(w * rng.uniform(0.35, 0.65))
        split(x0, y0, c, y1, dep - 1)
        split(c, y0, x1, y1, dep - 1)
    else:
        c = y0 + int(h * rng.uniform(0.35, 0.65))
        split(x0, y0, x1, c, dep - 1)
        split(x0, c, x1, y1, dep - 1)


split(0, 0, N, N, 5)
h = np.asarray(H.filter(ImageFilter.GaussianBlur(0.8))) / 255.0
a = np.asarray(al) / 255.0 * (0.85 + 0.3 * n1) * (0.92 + 0.16 * n2)
tile("mech", a, h, 4.0)
br = noise(N, [(4, 0.3)], 5) * 0 + gaussian_filter(np.random.default_rng(3).random((N, N)), (0, 24), mode="wrap")
br = (br - br.min()) / np.ptp(br)
tile("metal", 0.72 + 0.2 * br * (0.6 + 0.4 * n1), br, 1.2)


# 皮革：Voronoi 细胞纹
def voro(k, seed):
    rng = np.random.default_rng(seed)
    p = rng.random((k, 2))
    q = np.concatenate([p + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    from scipy.spatial import cKDTree

    d, _ = cKDTree(q).query(np.stack([xx, yy], -1).reshape(-1, 2), k=2)
    return (d[:, 1] - d[:, 0]).reshape(N, N)


v = voro(2600, 4)
v = np.clip(v / 0.010, 0, 1) ** 0.6
tile("leather", 0.62 + 0.22 * n1 + 0.16 * v, v * 0.7 + n1 * 0.8, 2.2)
w = (np.sin(xx * 128 * np.pi) * 0.5 + 0.5) * (np.sin(yy * 128 * np.pi) * 0.5 + 0.5)
rip = ((xx * 16 % 1 < 0.06) | (yy * 16 % 1 < 0.06)).astype(float)
tile("nylon", 0.66 + 0.12 * w + 0.10 * rip + 0.10 * n1, gaussian_filter(w * 0.4 + rip * 0.8 + n1 * 0.8, 0.7), 2.6)
kn = np.abs(((xx * 32) % 1) - 0.5) * 2
k2 = np.sin((yy * 40 + kn * 0.55) * 2 * np.pi) * 0.5 + 0.5
hk = k2 * (1 - (kn > 0.9) * 0.7)
tile("knit", 0.55 + 0.3 * hk + 0.12 * n1, gaussian_filter(hk, 1), 5.0)
cf = (np.floor(xx * 32) + np.floor(yy * 32)) % 2
cf = np.where(cf > 0.5, np.sin(xx * 32 * np.pi * 4) * 0.5 + 0.5, np.sin(yy * 32 * np.pi * 4) * 0.5 + 0.5)
tile("carbon", 0.35 + 0.35 * cf, cf, 1.2)
tile("rubber", 0.5 + 0.15 * n2 + 0.1 * n1, np.sin(yy * 64 * np.pi * 2) * 0.5 + 0.5, 3.0)
tile("plain", 0.85 + 0.1 * n1, n1 * 0.5 + n2 * 0.15, 1.0)
tile("white", np.ones((N, N)), n1 * 0, 1.0)
# 发束贴图（莫西干/寸头）：竖向纤维，边缘与尖端透明
st = gaussian_filter(np.random.default_rng(9).random((N, N)), (40, 1.0), mode="wrap")
st = (st - st.min()) / np.ptp(st)
al = np.ones((N, N))
al *= np.where(yy < 0.30, (st > (0.30 - yy) * 2.4), 1)  # v 向上为发梢
save("lo", "hairstrip", Image.fromarray(np.dstack([90 + 165 * st] * 3 + [al * 255]).astype("u1")))

json.dump(names, open(os.path.join(OUT, "textures.json"), "w"), indent=0)
print({k: len(v) for k, v in names.items()})
