"""即时模式 2D 画布：实例化四边形批渲染 + Pillow 动态字形图集。坐标为“虚拟像素”（高约 1080），随窗口自适应缩放，文字按实际像素栅格化"""

import math, os
import numpy as np
import moderngl
from PIL import Image, ImageDraw, ImageFont
from engine.core.gl import ASSETS, Prog

FONTS = dict(
    r="NotoSansSC-Regular.otf",
    b="NotoSansSC-Bold.otf",
    s="NotoSerifSC-Bold.otf",
    o="Orbitron-Bold.ttf",
    O="Orbitron-Black.ttf",
    j="Rajdhani-SemiBold.ttf",
)
LATIN = {"o": 1.0, "O": 1.0, "j": 1.12}
YEL, CYAN, MAG, RED, WHITE, GREY, DARK, GREEN = (
    (0.99, 0.925, 0.05),
    (0.10, 0.88, 1.0),
    (1.0, 0.16, 0.78),
    (1.0, 0.14, 0.22),
    (0.93, 0.97, 1.0),
    (0.52, 0.60, 0.68),
    (0.020, 0.032, 0.055),
    (0.22, 1.0, 0.60),
)
ATLAS = 2048


def hexc(h):
    return tuple(int(h[i : i + 2], 16) / 255 for i in (1, 3, 5))


class Canvas:
    """2D 画布：begin 后累积矩形、多边形、文字，flush 时一次提交"""

    def __init__(self, ctx):
        self.ctx = ctx
        self.p = Prog(ctx, "ui.vert", "ui.frag")
        self.buf = ctx.buffer(reserve=96 * 8192, dynamic=True)
        self.vao = ctx.vertex_array(self.p.p, [(self.buf, "4f 4f 4f 4f 4f 4f /i", "iRect", "iUv", "iA", "iB", "iP", "iM")])
        self.atlas = ctx.texture((ATLAS, ATLAS), 1, bytes(ATLAS * ATLAS))
        self.atlas.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.white = ctx.texture((1, 1), 3, bytes(3))
        self.fonts, self.gl, self.lay, self.q = {}, {}, {}, []
        self.px = self.py = self.row = 1
        self.t = 0.0
        self.img = None
        self.back = None
        self.alpha = 1.0
        self.ox = self.oy = 0.0
        self.begin((1280, 720), 0.0)

    def begin(self, size, t, back=None, back_k=1.0):
        w, h = size
        k = min(h / 1080, w / 1440)
        self.k = k
        self.W, self.H = w / k, h / k
        self.size = size
        self.t = t
        self.back = back
        self.back_k = back_k
        self.q.clear()
        self.alpha = 1.0
        self.ox = self.oy = 0.0
        if len(self.lay) > 3000:
            self.lay.clear()

    # ---------------------------------------------------------------- 图元
    def _add(self, r, a, b, p, m, uv=(0, 0, 1, 1)):
        self.q.append(
            np.array(
                [
                    [
                        r[0] + self.ox,
                        r[1] + self.oy,
                        r[2],
                        r[3],
                        *uv,
                        a[0],
                        a[1],
                        a[2],
                        a[3] * self.alpha,
                        b[0],
                        b[1],
                        b[2],
                        b[3] * self.alpha,
                        *p,
                        *m,
                    ]
                ],
                "f4",
            )
        )

    def rect(self, x, y, w, h, c, a=1.0, c2=None, a2=None, horiz=False):
        c2 = c if c2 is None else c2
        self._add((x, y, w, h), (*c, a), (*c2, a if a2 is None else a2), (float(horiz), 0, 0, 0), (0, 0, 0, 0))

    def panel(self, x, y, w, h, c=DARK, a=0.80, border=CYAN, ba=0.55, cut=(0, 18, 0, 18), bw=1.1, scan=1.0):
        self._add((x, y, w, h), (*c, a), (*border, ba), cut, (2, 0, bw, scan))

    def line(self, x0, y0, x1, y1, c, a=1.0, w=1.5):
        L = math.hypot(x1 - x0, y1 - y0)
        self._add(
            ((x0 + x1) / 2 - L / 2, (y0 + y1) / 2 - w / 2, L, w),
            (*c, a),
            (*c, a),
            (1, 0, 0, 0),
            (0, math.atan2(y1 - y0, x1 - x0), 0, 0),
        )

    def ring(self, x, y, r, w, c, a=1.0, a0=0.0, a1=6.2832, glow=0.0):
        R = r + w + 14 * (glow > 0) + 2
        self._add((x - R, y - R, 2 * R, 2 * R), (*c, a), (0, 0, 0, glow), (r, w * 0.5, a0, a1), (3, 0, 0, 0))

    def poly(self, x, y, r, n, rot, c, a=1.0, w=0.0, glow=0.0):
        R = r * 2.1 + 14 * (glow > 0) + 2
        self._add((x - R, y - R, 2 * R, 2 * R), (*c, a), (0, 0, 0, glow), (n, rot, r, w), (6, 0, 0, 0))

    def wave(self, x, y, w, h, n, lv, c, a=1.0):
        self._add((x, y, w, h), (*c, a), (*c, a * 0.3), (n, lv, 0, 0), (7, 0, 0, 0))

    def image(self, tex, x, y, w, h, a=1.0, cut=(0, 0, 0, 0), tint=(1, 1, 1), mono=None):
        self.flush()
        self.img = tex
        self._add((x, y, w, h), (*tint, a), (*(mono or (0, 0, 0)), 0.85 if mono else 0.0), cut, (4, 0, 0, 0))
        self.flush()

    # ---------------------------------------------------------------- 文字
    def _font(self, f, px):
        k = (f, px)
        if k not in self.fonts:
            self.fonts[k] = ImageFont.truetype(os.path.join(ASSETS, "fonts", FONTS[f]), px)
        return self.fonts[k]

    def _glyph(self, f, size, ch):
        if f in LATIN:
            f, size = (f, size * LATIN[f]) if ord(ch) < 0x250 else ("b", size * 0.94)
        px = max(6, round(size * self.k))
        key = (f, px, ch)
        g = self.gl.get(key)
        if g is None:
            F = self._font(f, px)
            x0, y0, x1, y1 = F.getbbox(ch, anchor="ls")
            w, h = max(1, x1 - x0 + 2), max(1, y1 - y0 + 2)
            if self.px + w + 1 > ATLAS:
                self.px, self.py, self.row = 1, self.py + self.row + 1, 1
            if self.py + h + 1 > ATLAS:
                self.gl.clear()
                self.lay.clear()
                self.px = self.py = self.row = 1
                self.flush()
                self.atlas.write(bytes(ATLAS * ATLAS))
            im = Image.new("L", (w, h))
            ImageDraw.Draw(im).text((1 - x0, 1 - y0), ch, 255, F, anchor="ls")
            self.atlas.write(im.tobytes(), viewport=(self.px, self.py, w, h), alignment=1)
            g = self.gl[key] = (
                self.px / ATLAS,
                self.py / ATLAS,
                (self.px + w) / ATLAS,
                (self.py + h) / ATLAS,
                x0 - 1,
                y0 - 1,
                w,
                h,
                F.getlength(ch),
            )
            self.px += w + 1
            self.row = max(self.row, h)
        return g

    def _layout(self, t, size, f, sp):
        k = (t, size, f, sp, self.size)
        L = self.lay.get(k)
        if L is None:
            x = 0.0
            out = []
            ik = 1 / self.k
            for ch in t:
                g = self._glyph(f, size, ch)
                if ch != " ":
                    out.append((x + g[4] * ik, g[5] * ik, g[6] * ik, g[7] * ik, *g[:4]))
                x += g[8] * ik + sp
            L = self.lay[k] = (np.array(out, "f4").reshape(-1, 8), x - sp if t else 0.0)
        return L

    def measure(self, t, size, f="r", sp=0.0):
        return self._layout(t, size, f, sp)[1]

    def text(self, x, y, t, size, c=WHITE, a=1.0, f="r", align=0.0, sp=0.0, shadow=0.55, n=None, c2=None):
        """y 为基线；align 0 左 .5 中 1 右；n 只显示前 n 个字形；返回宽度"""
        if not t or a <= 0.003:
            return 0.0
        G, w = self._layout(t, size, f, sp)
        G = G if n is None else G[:n]
        m = len(G)
        if m:
            snap = lambda v: round(v * self.k) / self.k
            d = np.zeros((m, 24), "f4")
            d[:, :8] = G
            d[:, 0] += snap(x + self.ox - w * align)
            d[:, 1] += snap(y + self.oy)
            d[:, 8:12] = (*c, a * self.alpha)
            d[:, 12:16] = (*(c2 or c), a * self.alpha)
            d[:, 16] = float(c2 is not None)
            d[:, 20] = 1
            if shadow > 0:
                h = d.copy()
                h[:, 0] += 1.5
                h[:, 1] += 1.5
                h[:, 8:16] = (0, 0, 0, a * self.alpha * shadow) * 2
                self.q.append(h)
            self.q.append(d)
        return w

    def glitch(self, x, y, t, size, c, a=1.0, f="b", align=0.0, k=1.0, sp=0.0):
        """色散错位文字"""
        import random

        r = random.Random(int(self.t * 18))
        on = r.random() < 0.5 * k
        j = (r.uniform(-5, 5) if on else 0) * k
        self.text(x - 2.5 * k + j, y, t, size, MAG, a * 0.75, f, align, sp, 0)
        self.text(x + 2.5 * k - j * 0.6, y, t, size, CYAN, a * 0.75, f, align, sp, 0)
        return self.text(x + (j * 0.3), y, t, size, c, a, f, align, sp, 0.4)

    def wrap(self, t, size, width, f="r", sp=0.0):
        k = ("w", t, size, width, f, sp, self.size)
        o = self.lay.get(k)
        if o is None:
            o = []
            for para in t.split("\n"):
                cur = ""
                w = 0.0
                for ch in para:
                    q = self._glyph(f, size, ch)[8] / self.k + sp
                    if w + q > width and cur:
                        if ch in "，。！？、；：”’）》」…—,.!?":
                            o.append(cur + ch)
                            cur, w = "", 0.0
                            continue
                        o.append(cur)
                        cur, w = "", 0.0
                    cur += ch
                    w += q
                o.append(cur)
            o = [x for i, x in enumerate(o) if x or i < len(o) - 1]
            self.lay[k] = o
        return o

    def para(self, x, y, t, size, width, c=WHITE, a=1.0, f="r", lh=1.55, align=0.0, n=None, maxl=None):
        """自动换行段落，返回下一行基线"""
        L = self.wrap(t, size, width, f)
        L = L[:maxl] if maxl else L
        for ln in L:
            m = None if n is None else max(0, n)
            if m != 0:
                self.text(x, y, ln, size, c, a, f, align, n=m)
            if n is not None:
                n -= len(ln.replace(" ", ""))
            y += size * lh
        return y

    # ---------------------------------------------------------------- 提交
    def flush(self):
        if not self.q:
            return
        d = np.concatenate(self.q)
        self.q.clear()
        self.p.set(uScreen=(1 / self.W, 1 / self.H, 1 / self.k, 0.0), uUi=(self.t, self.back_k, 0.0, 0.0)).tex(
            tAtlas=self.atlas, tImg=self.img or self.white, tBack=self.back or self.white
        )
        self.ctx.enable_only(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        for i in range(0, len(d), 8192):
            b = d[i : i + 8192]
            self.buf.write(b.tobytes())
            self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(b))
