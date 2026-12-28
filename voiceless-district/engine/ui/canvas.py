"""即时模式 2D 画布：实例化四边形批渲染 + Pillow 动态字形图集。坐标为“虚拟像素”（高约 1080），随窗口自适应缩放，文字按实际像素栅格化"""
import math, os
import numpy as np
import moderngl
from PIL import Image, ImageDraw, ImageFont
from engine.core.gl import ASSETS, Prog

FONTS = dict(r="NotoSansSC-Regular.otf", b="NotoSansSC-Bold.otf", s="NotoSerifSC-Bold.otf", o="Orbitron-Bold.ttf", O="Orbitron-Black.ttf", j="Rajdhani-SemiBold.ttf"); LATIN = {"o": 1., "O": 1., "j": 1.12}
YEL, CYAN, MAG, RED, WHITE, GREY, DARK, GREEN = (.99, .925, .05), (.10, .88, 1.), (1., .16, .78), (1., .14, .22), (.93, .97, 1.), (.52, .60, .68), (.020, .032, .055), (.22, 1., .60)
ATLAS = 2048


def hexc(h): return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


class Canvas:
    def __init__(s, ctx):
        s.ctx = ctx; s.p = Prog(ctx, "ui.vert", "ui.frag"); s.buf = ctx.buffer(reserve=96 * 8192, dynamic=True); s.vao = ctx.vertex_array(s.p.p, [(s.buf, "4f 4f 4f 4f 4f 4f /i", "iRect", "iUv", "iA", "iB", "iP", "iM")]); s.atlas = ctx.texture((ATLAS, ATLAS), 1, bytes(ATLAS * ATLAS)); s.atlas.filter = (moderngl.LINEAR, moderngl.LINEAR); s.white = ctx.texture((1, 1), 3, bytes(3)); s.fonts, s.gl, s.lay, s.q = {}, {}, {}, []; s.px = s.py = s.row = 1; s.t = 0.; s.img = None; s.back = None; s.alpha = 1.; s.ox = s.oy = 0.; s.begin((1280, 720), 0.)

    def begin(s, size, t, back=None, back_k=1.):
        w, h = size; k = min(h / 1080, w / 1440); s.k = k; s.W, s.H = w / k, h / k; s.size = size; s.t = t; s.back = back; s.back_k = back_k; s.q.clear(); s.alpha = 1.; s.ox = s.oy = 0.
        if len(s.lay) > 3000: s.lay.clear()

    # ---------------------------------------------------------------- 图元
    def _add(s, r, a, b, p, m, uv=(0, 0, 1, 1)): s.q.append(np.array([[r[0] + s.ox, r[1] + s.oy, r[2], r[3], *uv, a[0], a[1], a[2], a[3] * s.alpha, b[0], b[1], b[2], b[3] * s.alpha, *p, *m]], "f4"))
    def rect(s, x, y, w, h, c, a=1., c2=None, a2=None, horiz=False): c2 = c if c2 is None else c2; s._add((x, y, w, h), (*c, a), (*c2, a if a2 is None else a2), (float(horiz), 0, 0, 0), (0, 0, 0, 0))
    def panel(s, x, y, w, h, c=DARK, a=.80, border=CYAN, ba=.55, cut=(0, 18, 0, 18), bw=1.1, scan=1.): s._add((x, y, w, h), (*c, a), (*border, ba), cut, (2, 0, bw, scan))
    def line(s, x0, y0, x1, y1, c, a=1., w=1.5): L = math.hypot(x1 - x0, y1 - y0); s._add(((x0 + x1) / 2 - L / 2, (y0 + y1) / 2 - w / 2, L, w), (*c, a), (*c, a), (1, 0, 0, 0), (0, math.atan2(y1 - y0, x1 - x0), 0, 0))
    def ring(s, x, y, r, w, c, a=1., a0=0., a1=6.2832, glow=0.): R = r + w + 14 * (glow > 0) + 2; s._add((x - R, y - R, 2 * R, 2 * R), (*c, a), (0, 0, 0, glow), (r, w * .5, a0, a1), (3, 0, 0, 0))
    def poly(s, x, y, r, n, rot, c, a=1., w=0., glow=0.): R = r * 2.1 + 14 * (glow > 0) + 2; s._add((x - R, y - R, 2 * R, 2 * R), (*c, a), (0, 0, 0, glow), (n, rot, r, w), (6, 0, 0, 0))
    def wave(s, x, y, w, h, n, lv, c, a=1.): s._add((x, y, w, h), (*c, a), (*c, a * .3), (n, lv, 0, 0), (7, 0, 0, 0))
    def image(s, tex, x, y, w, h, a=1., cut=(0, 0, 0, 0), tint=(1, 1, 1), mono=None): s.flush(); s.img = tex; s._add((x, y, w, h), (*tint, a), (*(mono or (0, 0, 0)), .85 if mono else 0.), cut, (4, 0, 0, 0)); s.flush()

    # ---------------------------------------------------------------- 文字
    def _font(s, f, px):
        k = (f, px)
        if k not in s.fonts: s.fonts[k] = ImageFont.truetype(os.path.join(ASSETS, "fonts", FONTS[f]), px)
        return s.fonts[k]

    def _glyph(s, f, size, ch):
        if f in LATIN: f, size = (f, size * LATIN[f]) if ord(ch) < 0x250 else ("b", size * .94)
        px = max(6, round(size * s.k)); key = (f, px, ch); g = s.gl.get(key)
        if g is None:
            F = s._font(f, px); x0, y0, x1, y1 = F.getbbox(ch, anchor="ls"); w, h = max(1, x1 - x0 + 2), max(1, y1 - y0 + 2)
            if s.px + w + 1 > ATLAS: s.px, s.py, s.row = 1, s.py + s.row + 1, 1
            if s.py + h + 1 > ATLAS: s.gl.clear(); s.lay.clear(); s.px = s.py = s.row = 1; s.flush(); s.atlas.write(bytes(ATLAS * ATLAS))
            im = Image.new("L", (w, h)); ImageDraw.Draw(im).text((1 - x0, 1 - y0), ch, 255, F, anchor="ls"); s.atlas.write(im.tobytes(), viewport=(s.px, s.py, w, h), alignment=1); g = s.gl[key] = (s.px / ATLAS, s.py / ATLAS, (s.px + w) / ATLAS, (s.py + h) / ATLAS, x0 - 1, y0 - 1, w, h, F.getlength(ch)); s.px += w + 1; s.row = max(s.row, h)
        return g

    def _layout(s, t, size, f, sp):
        k = (t, size, f, sp, s.size); L = s.lay.get(k)
        if L is None:
            x = 0.; out = []; ik = 1 / s.k
            for ch in t:
                g = s._glyph(f, size, ch)
                if ch != " ": out.append((x + g[4] * ik, g[5] * ik, g[6] * ik, g[7] * ik, *g[:4]))
                x += g[8] * ik + sp
            L = s.lay[k] = (np.array(out, "f4").reshape(-1, 8), x - sp if t else 0.)
        return L

    def measure(s, t, size, f="r", sp=0.): return s._layout(t, size, f, sp)[1]

    def text(s, x, y, t, size, c=WHITE, a=1., f="r", align=0., sp=0., shadow=.55, n=None, c2=None):
        """y 为基线；align 0 左 .5 中 1 右；n 只显示前 n 个字形；返回宽度"""
        if not t or a <= .003: return 0.
        G, w = s._layout(t, size, f, sp); G = G if n is None else G[:n]; m = len(G)
        if m:
            snap = lambda v: round(v * s.k) / s.k
            d = np.zeros((m, 24), "f4"); d[:, :8] = G; d[:, 0] += snap(x + s.ox - w * align); d[:, 1] += snap(y + s.oy); d[:, 8:12] = (*c, a * s.alpha); d[:, 12:16] = (*(c2 or c), a * s.alpha); d[:, 16] = float(c2 is not None); d[:, 20] = 1
            if shadow > 0: h = d.copy(); h[:, 0] += 1.5; h[:, 1] += 1.5; h[:, 8:16] = (0, 0, 0, a * s.alpha * shadow) * 2; s.q.append(h)
            s.q.append(d)
        return w

    def glitch(s, x, y, t, size, c, a=1., f="b", align=0., k=1., sp=0.):
        """色散错位文字"""
        import random
        r = random.Random(int(s.t * 18)); on = r.random() < .5 * k; j = (r.uniform(-5, 5) if on else 0) * k; s.text(x - 2.5 * k + j, y, t, size, MAG, a * .75, f, align, sp, 0); s.text(x + 2.5 * k - j * .6, y, t, size, CYAN, a * .75, f, align, sp, 0); return s.text(x + (j * .3), y, t, size, c, a, f, align, sp, .4)

    def wrap(s, t, size, width, f="r", sp=0.):
        k = ("w", t, size, width, f, sp, s.size); o = s.lay.get(k)
        if o is None:
            o = []
            for para in t.split("\n"):
                cur = ""; w = 0.
                for ch in para:
                    q = s._glyph(f, size, ch)[8] / s.k + sp
                    if w + q > width and cur:
                        if ch in "，。！？、；：”’）》」…—,.!?": o.append(cur + ch); cur, w = "", 0.; continue
                        o.append(cur); cur, w = "", 0.
                    cur += ch; w += q
                o.append(cur)
            o = [x for i, x in enumerate(o) if x or i < len(o) - 1]; s.lay[k] = o
        return o

    def para(s, x, y, t, size, width, c=WHITE, a=1., f="r", lh=1.55, align=0., n=None, maxl=None):
        """自动换行段落，返回下一行基线"""
        L = s.wrap(t, size, width, f); L = L[:maxl] if maxl else L
        for ln in L:
            m = None if n is None else max(0, n)
            if m != 0: s.text(x, y, ln, size, c, a, f, align, n=m)
            if n is not None: n -= len(ln.replace(" ", ""))
            y += size * lh
        return y

    # ---------------------------------------------------------------- 提交
    def flush(s):
        if not s.q: return
        d = np.concatenate(s.q); s.q.clear(); s.p.set(uScreen=(1 / s.W, 1 / s.H, 1 / s.k, 0.), uUi=(s.t, s.back_k, 0., 0.)).tex(tAtlas=s.atlas, tImg=s.img or s.white, tBack=s.back or s.white); s.ctx.enable_only(moderngl.BLEND); s.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        for i in range(0, len(d), 8192): b = d[i:i + 8192]; s.buf.write(b.tobytes()); s.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(b))
