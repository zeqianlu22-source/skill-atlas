"""HUD 与对话界面：罗盘、小地图、任务追踪、交互提示、头顶短句、通知、对白字幕、选项面板"""

import math
import numpy as np
from PIL import Image, ImageDraw
from engine.ui.canvas import YEL, CYAN, MAG, RED, WHITE, GREY, DARK, GREEN, hexc
from engine.audio.theme import sung
from game.story import QUESTS, SHARDS, LAST, CLUES

AREAS = {
    "方圆便利": "FANGYUAN MART",
    "老K义体诊所": "NO-LICENSE CLINIC",
    "莫记当铺": "MO'S PAWNSHOP",
    "听雨面馆": "RAIN NOODLE",
    "SUA INK": "TATTOO PARLOR",
    "周野改装": "ZHOU GARAGE",
    "蓝时酒吧": "BLUE HOUR",
    "地下通道": "UNDERPASS",
    "回声广场": "ECHO PLAZA",
    "哑巷": "MUTE ALLEY",
    "弥音大道": "MIYIN AVENUE",
    "静水横街": "STILLWATER ST.",
    "旧高架": "OLD OVERPASS",
    "东巷": "EAST LANE",
    "连廊": "LINK LANE",
}
MAPBOX = (-90.0, -125.0, 180.0, 250.0)  # x0, z0, 宽, 深
ease = lambda x: (lambda y: 1 - (1 - y) ** 3)(min(max(x, 0.0), 1.0))


def area_of(info, p):
    x, y, z = p
    if y < -1:
        return "地下通道"
    for n, x0, z0, x1, z1 in info["zones"]:
        if n != "地下通道" and min(x0, x1) <= x <= max(x0, x1) and min(z0, z1) <= z <= max(z0, z1):
            return n
    if -86 < z < -73:
        return "旧高架"
    if -50.5 < x < -41.5:
        return "哑巷"
    if abs(z) <= 9 and abs(x) > 12.5:
        return "静水横街"
    if x < -12.5:
        return "连廊"
    if x > 12.5:
        return "东巷"
    return "弥音大道"


def build_map(ctx, info):
    """由碰撞与地面数据绘制俯视导航图（1 米 = 5 像素）"""
    k = 5
    x0, z0, w, d = MAPBOX
    im = Image.new("RGB", (int(w * k), int(d * k)), (22, 32, 50))
    g = ImageDraw.Draw(im)
    T = lambda x, z: ((x - x0) * k, (z - z0) * k)
    for a, b, c, e, y0, y1, ax in info["ground"]:
        if min(y0, y1) < -1 or max(y0, y1) > 1:
            continue
        road = max(y0, y1) < 0.1
        g.rectangle([T(a, b), T(c, e)], fill=(13, 18, 28) if road else (9, 12, 20))
    for a, b, c, e, y0, y1, ax in info["ground"]:
        if min(y0, y1) < -1 or (ax and abs(y0 - y1) > 0.5):
            g.rectangle([T(a, b), T(c, e)], outline=(26, 84, 104))
    for x in np.arange(-6.6, 6.7, 1.1):
        for z in (-7.4, 7.4, -62, 62):
            g.rectangle([T(x - 0.3, z - 1.6), T(x + 0.3, z + 1.6)], fill=(58, 70, 86))
    for z in np.arange(-4.6, 4.7, 1.1):
        for x in (-9.4, 9.4):
            g.rectangle([T(x - 1.6, z - 0.3), T(x + 1.6, z + 0.3)], fill=(58, 70, 86))
    for cx, cz, hx, hz, yaw, y0, y1 in info["colliders"]:
        if y0 > 2 or y1 < 0.3:
            continue
        c, s = math.cos(yaw), math.sin(yaw)
        q = [T(cx + a * c + b * s, cz - a * s + b * c) for a, b in ((-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz))]
        big = hx * hz > 3
        g.polygon(q, fill=(24, 36, 56) if big else (36, 52, 74))
        g.line(q + q[:1], fill=(30, 120, 146) if big else (30, 70, 90), width=1)
    t = ctx.texture(im.size, 3, im.tobytes())
    t.build_mipmaps()
    return t


def key(c, x, y, k, a=1.0, col=YEL, s=22):
    w = max(s * 1.5, c.measure(k, s, "j") + s * 0.7)
    c.panel(x, y - s * 1.12, w, s * 1.5, (0.03, 0.03, 0.02), 0.75 * a, col, 0.9 * a, (0, 6, 0, 0), 1.3, 0.0)
    c.text(x + w / 2, y - s * 0.02, k, s, col, a, "j", 0.5, shadow=0)
    return w


class Hud:
    """行走时的屏幕信息：罗盘、小地图、任务、提示与通知"""

    def __init__(self, game):
        self.g = game
        self.toasts = []
        self.area = None
        self.area_t = 9.0
        self.route = []
        self.rt = 0.0
        self.map = build_map(game.ctx, game.info)
        self.barks = {}
        self.hint = 0.0
        self.target_a = 0.0
        self.last_t = None
        self.optk = []
        self.opt_rects = []
        self.sel_y = None
        self.mode_a = 1.0
        self.flash = 0.0

    def toast(self, kind, title, sub="", col=CYAN, d=5.5):
        self.toasts.append([0.0, d, kind, title, sub, col])
        del self.toasts[:-5]

    def say(self, npc, text):
        self.barks[npc.i] = [0.0, 2.2 + len(text) * 0.13, text]

    # ---------------------------------------------------------------- 逻辑
    def update(self, dt):
        g = self.g
        self.rt -= dt
        self.hint += dt
        self.flash = max(0.0, self.flash - dt * 1.4)
        for t in self.toasts:
            t[0] += dt
        self.toasts = [t for t in self.toasts if t[0] < t[1]]
        for k in list(self.barks):
            self.barks[k][0] += dt
            if self.barks[k][0] > self.barks[k][1]:
                del self.barks[k]
        a = area_of(g.info, g.player.p)
        self.area_t += dt
        if a != self.area:
            self.area_new = a if self.area is not None else a
            self.area = a
            self.area_t = 0.0
        if self.rt <= 0:  # 每秒重算导航路线
            self.rt = 1.0
            self.route = []
            t = g.track_pos()
            if t is not None:
                n = g.crowd.nav
                ly = lambda p: 1 if p[1] < -1.6 else 0
                A, B = n.nearest(g.player.p[0], g.player.p[2], ly(g.player.p)), n.nearest(t[0], t[2], ly(t))
                pa = n.path(A, B, 0, ()) if A is not None and B is not None else []
                self.route = [(q[0], q[1]) for q in pa]

    # ---------------------------------------------------------------- 漫游 HUD
    def draw(self, c, a=1.0):
        g = self.g
        c.alpha = a
        if a < 0.01:
            return
        self._world_tags(c)
        self._compass(c)
        self._minimap(c)
        self._quest(c)
        self._progress(c)
        self._toasts(c)
        self._area(c)
        x, y = c.W / 2, c.H / 2
        t = g.target
        self.target_a += ((1.0 if t else 0.0) - self.target_a) * 0.25
        if self.target_a > 0.05:
            c.ring(x, y, 5 + 7 * self.target_a, 1.6, YEL, 0.8 * self.target_a)
        c.ring(x, y, 1.6, 2.2, WHITE, 0.65)
        if t:
            self.last_t = t
        if self.last_t and self.target_a > 0.05:
            self._prompt(c, self.last_t, self.target_a)
        k = max(0.0, min(1.0, (26 - self.hint) / 2)) if self.hint < 26 else 0.0
        if k > 0:
            X = c.W - 44
            Y = c.H - 46
            for t_, n in (("ESC", "菜单"), ("TAB", "档案"), ("F", "互动"), ("SHIFT", "奔跑"), ("WASD", "移动")):
                w = c.measure(n, 20)
                X -= w
                c.text(X, Y, n, 20, WHITE, 0.85 * k)
                kw = max(33, c.measure(t_, 20, "j") + 14)
                X -= kw + 8
                key(c, X, Y, t_, k, CYAN, 20)
                X -= 22
        if g.set["fps"]:
            c.text(
                c.W - 44,
                c.H - 90,
                f"{g.fps:.0f} FPS  {g.r.res[0]}x{g.r.res[1]}  灯 {g.r.stats.get('lights', 0)}",
                20,
                GREEN,
                0.9,
                "j",
                1.0,
            )
        c.alpha = 1.0

    def _marks(self):
        """(世界坐标, 颜色, 种类, 名字)"""
        g = self.g
        out = []
        for n in g.crowd.n:
            if n.id == "ting" and not g.stage.ting:
                continue
            h = g.story.hot(n.id)
            out.append((g.crowd.rig.pos[n.i], (YEL if h == 2 else CYAN) if h else GREY, "npc", n))
        return out

    def _compass(self, c):
        g = self.g
        W, cx, y = 560, c.W / 2, 40
        yaw = g.player.yaw
        f = 1.55
        c.rect(cx - W / 2, y + 16, W / 2, 1.4, CYAN, 0.0, CYAN, 0.6, True)
        c.rect(cx, y + 16, W / 2, 1.4, CYAN, 0.6, CYAN, 0.0, True)
        for d in range(0, 360, 15):
            e = (math.radians(d) - yaw + math.pi) % (2 * math.pi) - math.pi
            u = e / f
            if abs(u) > 1:
                continue
            x = cx + u * W / 2
            k = 1 - abs(u) ** 3
            n = {0: "北", 90: "东", 180: "南", 270: "西"}.get(d)
            if n:
                c.text(x, y + 6, n, 24, YEL if d == 0 else WHITE, k, "b", 0.5)
            elif d % 45 == 0:
                c.text(x, y + 4, str(d), 16, WHITE, k * 0.7, "j", 0.5)
            else:
                c.rect(x - 0.7, y + 4, 1.4, 9, WHITE, k * 0.45)
        t = g.track_pos()
        c.poly(cx, y + 23, 5, 3, 0.0, YEL, 0.95)
        if t is not None:
            e = (math.atan2(t[0] - g.player.p[0], -(t[2] - g.player.p[2])) - yaw + math.pi) % (2 * math.pi) - math.pi
            u = max(-1, min(1, e / f))
            c.poly(cx + u * W / 2, y + 16, 8, 4, math.pi / 4 * 0, YEL, 1.0, 0, 0.5)

    def _minimap(self, c):
        g = self.g
        S = 252
        x, y = c.W - S - 40, 36
        p = g.player.p
        x0, z0, w, d = MAPBOX
        yaw = g.player.yaw
        sc = 62.0 / S * (1 + 0.25 * g.player.fov)
        M = self.map  # sc：每虚拟像素多少米
        self._map_quad(c, M, x, y, S, S, (p[0] - x0) / w, (p[2] - z0) / d, yaw, sc)
        cx, cy = x + S / 2, y + S / 2
        cs, sn = math.cos(-yaw), math.sin(-yaw)

        def T(q):
            dx, dz = (q[0] - p[0]) / sc, (q[-1] - p[2]) / sc
            return cx + dx * cs - dz * sn, cy + dx * sn + dz * cs

        lim = S / 2 - 12
        ins = lambda X, Y: abs(X - cx) < lim and abs(Y - cy) < lim
        if self.route:
            pts = [(p[0], p[2])] + self.route
            acc = 0.0
            for a, b in zip(pts, pts[1:]):
                L = math.dist(a, b)
                if L < 0.01:
                    continue
                u = (3 - acc) % 3
                while u < L:
                    X, Y = T((a[0] + (b[0] - a[0]) * u / L, a[1] + (b[1] - a[1]) * u / L))
                    if ins(X, Y):
                        c.rect(X - 1.6, Y - 1.6, 3.2, 3.2, YEL, 0.85)
                    u += 3
                acc = (acc + L) % 3
        for q, col, k, n in self._marks():
            if abs(q[1] - p[1]) > 2:
                continue
            X, Y = T(q)
            if ins(X, Y):
                c.poly(X, Y, 4.2 if col != GREY else 3, 12, 0, col, 0.95 if col != GREY else 0.55)
        for car in g.traffic.cars:
            X, Y = T(car.p)
            if ins(X, Y):
                c.rect(X - 2, Y - 2, 4, 4, RED, 0.55)
        t = g.track_pos()
        if t is not None:
            X, Y = T(t)
            r = max(abs(X - cx), abs(Y - cy)) / lim
            X, Y = (cx + (X - cx) / r, cy + (Y - cy) / r) if r > 1 else (X, Y)
            c.poly(X, Y, 8, 4, 0, YEL, 1.0, 0, 0.6)
        c.poly(cx, cy, 5.5, 3, math.pi, WHITE, 1.0)
        c.ring(cx, cy, 46, 34, CYAN, 0.13, -0.6, 0.6)
        a = -yaw
        c.text(cx + math.sin(a) * (lim - 2), cy - math.cos(a) * (lim - 2) + 7, "N", 18, YEL, 1, "o", 0.5)
        Y = y + S + 32
        c.rect(x - 90, Y - 28, 80, 62, DARK, 0, DARK, 0.62, True)
        c.rect(x - 10, Y - 28, S + 50, 62, DARK, 0.62)
        c.text(x + S, Y, self.area or "", 26, WHITE, 1, "b", 1.0)
        c.text(x + S, Y + 24, AREAS.get(self.area, ""), 15, CYAN, 0.8, "o", 1.0, 1.2)
        c.text(x, Y, g.clock_text(), 25, YEL, 1, "o")
        c.text(x, Y + 25, g.weather_text(), 18, WHITE, 0.8)

    def _map_quad(self, c, M, x, y, S, SH, cu, cv, yaw, sc, border=0.75):
        """非正方形地图：在着色器里以米为单位旋转后再换算 uv"""
        x0, z0, w, d = MAPBOX
        c.flush()
        c.img = M
        c.p.set(uMapK=(1 / w, 1 / d, sc, 1.0))
        c._add((x, y, S, SH), (1, 1, 1, 0.90), (*CYAN, border), (cu, cv, yaw, 1.0), (5, 0, 24, 60))
        c.flush()

    def _quest(self, c):
        g = self.g
        k = g.tracked
        q = g.story.d["quests"]
        if k not in q or q[k] < 0:
            return
        n, typ, st, _ = QUESTS[k]
        v = q[k]
        if v >= LAST[k]:
            return
        x, y = 44, 54
        main = typ == "主线"
        col = YEL if main else CYAN
        o = st[v] or "继续打听"
        c.rect(0, 0, 470, 168 + 31 * (len(c.wrap(o, 20, 360)) - 1), DARK, 0.55, DARK, 0, True)  # 衬底：背后是亮招牌时也看得清
        c.rect(x - 14, y - 18, 3, 74, col, 1.0)
        c.text(x, y, f"{typ} // {'MAIN' if main else 'SIDE'}", 17, col, 1, "b", sp=1.0)
        c.text(x, y + 32, n, 29, WHITE, 1, "b")
        yy = c.para(x, y + 63, o, 20, 360, WHITE, 0.86)
        t = g.track_pos()
        if t is not None:
            d = math.dist(t, g.player.p)
            c.poly(x + 7, yy - 3, 6, 4, 0, col, 1.0)
            c.text(x + 22, yy + 4, f"{d:.0f} m", 22, col, 1, "j")
            c.text(x + 22 + c.measure(f"{d:.0f} m", 22, "j") + 10, yy + 3, g.track_name(), 18, WHITE, 0.75)

    def _progress(self, c):
        g = self.g
        x, y = 44, c.H - 48
        n = g.story.d["shards"]
        st = g.story.stats()
        c.text(x, y - 26, "声片", 19, WHITE, 0.85, "b")
        c.text(x + 46, y - 26, f"{len(n)}/12", 21, YEL, 1, "j")
        for i in range(12):
            on = i + 1 in n
            c.poly(x + 8 + i * 21, y - 6, 7, 4, 0, YEL if on else GREY, 1 if on else 0.5, 0 if on else 1.0, 0.35 if on else 0)
        c.text(x, y + 20, f"分支 {st['branches']}/{st['total']}   街坊 {st['met']}/36   线索 {st['clues']}", 18, WHITE, 0.62, "j")
        c.rect(x, y + 28, 252, 2, WHITE, 0.16)
        c.rect(x, y + 28, 252 * st["branches"] / st["total"], 2, CYAN, 0.9)

    def _toasts(self, c):
        y = 392
        for t, d, k, title, sub, col in self.toasts:
            u = ease(t / 0.4) * ease((d - t) / 0.5)
            w = 392
            x = c.W - 40 - w * u
            L = c.wrap(sub, 18, w - 74) if sub else []
            L = L[:3]
            h = 58 + len(L) * 25
            c.panel(x, y, w, h, DARK, 0.84 * u, col, 0.8 * u, (16, 0, 0, 0))
            c.rect(x, y + 16, 3, h - 16, col, u)
            c.text(x + 22, y + 24, k, 15, col, u, "b", sp=1.5)
            c.text(x + 22, y + 48, title, 22, WHITE, u, "b")
            yy = y + 74
            for ln in L:
                c.text(x + 22, yy, ln, 18, WHITE, 0.8 * u)
                yy += 25
            y += (h + 10) * u

    def _area(self, c):
        t = self.area_t
        if t > 4.4 or not self.area:
            return
        u = ease(t / 0.6) * ease((4.4 - t) / 0.8)
        x, y = c.W / 2, 168
        w = 300 * u
        c.rect(x - w, y + 18, w, 1.5, YEL, 0, YEL, 0.9 * u, True)
        c.rect(x, y + 18, w, 1.5, YEL, 0.9 * u, YEL, 0, True)
        (c.glitch if t < 0.5 else c.text)(x, y, self.area, 46, WHITE, u, "b", 0.5)
        c.text(x, y + 44, AREAS.get(self.area, ""), 19, CYAN, u * 0.9, "o", 0.5, 6)

    def lyric(self, c, y):
        """歌词字幕：整句先以暗色出现，随旋律逐字点亮"""
        q = self.g.audio.singing()
        if not q:
            return
        i, b = q
        tx = SHARDS[i][1]
        a = min(1.0, b * 1.5 + 0.4) * min(1.0, max(0.0, (9 - b) * 1.2))
        c.text(c.W / 2, y, tx, 36, WHITE, 0.45 * a, "s", 0.5, 9, 0.95)
        c.text(c.W / 2, y, tx, 36, YEL, a, "s", 0.5, 9, n=sung(tx, i, b))

    def _world_tags(self, c):
        g = self.g
        r = g.crowd.rig
        eye = g.cam.eye
        for n in g.crowd.n:
            if n.id == "ting" and not g.stage.ting:
                continue
            d = math.dist(r.pos[n.i], eye)
            bk = self.barks.get(n.i)
            if d > 26 or (d > 13 and not bk):
                continue
            v = g.project(
                r.pos[n.i] + (0, r.J[n.i, 5, 1] + 0.34 if hasattr(r, "J") else 2.05, 0)
                if r.sit[n.i] < 0.3
                else r.P[n.i, 5] + (0, 0.36, 0)
            )
            if v is None:
                continue
            x, y = v
            f = min(1, (13 - d) / 4) if d < 13 else 0.0
            vis = n.__dict__.setdefault("vis", 0.0)
            f *= vis
            if f > 0.02 and g.target is not n:
                h = g.story.hot(n.id)
                sz = 20 if d < 7 else 17
                c.text(x, y, n.d["name"] if n.id in g.story.d["met"] else n.d["job"], sz, WHITE, 0.85 * f, "b", 0.5)
                h and c.poly(x, y - sz - 7, 5, 4, 0, YEL if h == 2 else CYAN, f, 0, 0.3)
            if bk and vis > 0.05:
                u = ease(bk[0] / 0.25) * ease((bk[1] - bk[0]) / 0.4) * vis
                L = c.wrap(bk[2], 20, 330)
                w = max(c.measure(l, 20) for l in L) + 30
                h = 27 * len(L) + 15
                yy = y - 34 - h
                xx = min(max(x - w / 2, 10), c.W - w - 10)
                c.panel(xx, yy, w, h, DARK, 0.74 * u, hexc(n.d["col"]), 0.65 * u, (0, 10, 0, 10))
                c.poly(x, yy + h + 4, 4, 3, math.pi, hexc(n.d["col"]), 0.8 * u)
                [c.text(xx + w / 2, yy + 26 + 27 * i, l, 20, WHITE, u, "r", 0.5) for i, l in enumerate(L)]
        t = g.track_pos()
        if t is not None:
            d = math.dist(t, eye)
            v = g.project(np.array(t) + (0, 2.35, 0))
            if v is not None and d > 5:
                x, y = v
                y = max(150, y)
                b = 1 + 0.1 * math.sin(g.t * 3)
                c.poly(x, y - 8, 9 * b, 4, 0, YEL, 0.95, 0, 0.7)
                c.text(x, y + 18, f"{d:.0f}m", 18, YEL, 0.95, "j", 0.5)

    def _prompt(self, c, t, a):
        """靠近可互动对象：身份卡 + F 键"""
        g = self.g
        npc = hasattr(t, "d")
        p = g.crowd.rig.head(t.i) if npc else t.p
        v = g.project(p)
        x, y = v if v is not None else (c.W / 2, c.H / 2)
        x = min(max(x + 88, 60), c.W - 480)
        y = min(max(y - 30, 140), c.H - 330)
        col = hexc(t.d["col"]) if npc else CYAN
        w = 356
        k = ease(a)
        c.line(x - 60, y + 58, x, y + 40, col, 0.8 * a, 1.4)
        c.ring(x - 64, y + 60, 4, 1.4, col, 0.9 * a)
        if npc:
            st = [ch for nd in g.story.S[t.id].values() for ch in nd.choices if ch.to != "bye"]
            rd = sum(g.story.is_read(z) for z in st)
            met = t.id in g.story.d["met"]
            c.panel(x, y, w * k, 152, DARK, 0.82 * a, col, 0.75 * a, (0, 20, 0, 0))
            c.rect(x, y, 4, 152, col, a)
            c.text(x + 22, y + 40, t.d["name"], 30, WHITE, a, "b")
            nw = c.measure(t.d["name"], 30, "b")
            c.text(x + 34 + nw, y + 38, t.d["job"], 19, col, a, "b")
            c.text(x + 22, y + 68, t.d["tag"], 18, WHITE, 0.72 * a)
            c.text(x + w - 18, y + 68, f"{rd}/{len(st)}", 18, YEL if rd < len(st) else GREEN, 0.9 * a, "j", 1.0)
            c.rect(x + 22, y + 82, w - 40, 1, WHITE, 0.2 * a)
            kw = key(c, x + 22, y + 124, "F", a)
            c.text(x + 34 + kw, y + 123, "对话" if g.story.hot(t.id) or not met else "再聊聊（已全部探索）", 22, WHITE, a, "b")
        else:
            c.panel(x, y, w * k, 118, DARK, 0.82 * a, col, 0.75 * a, (0, 20, 0, 0))
            c.rect(x, y, 4, 118, col, a)
            c.text(x + 22, y + 36, t.name, 24, WHITE, a, "b")
            c.text(x + 22, y + 59, t.sub, 16, WHITE, 0.65 * a)
            kw = key(c, x + 22, y + 100, "F", a)
            c.text(x + 34 + kw, y + 99, t.hint, 21, WHITE, a, "b")

    # ---------------------------------------------------------------- 对话界面
    def shade(self, c, y, y1, a):
        """字幕底：由 y1 向上渐隐到 y，没有硬边"""
        c.rect(0, y, c.W, y1 - y, (0, 0, 0), 0, (0, 0, 0), a)

    def dialog(self, c, T, inp):
        g = self.g
        m = T.mix if T.phase in ("enter", "exit") else 1.0
        bar = 78 * m
        c.rect(0, 0, c.W, bar, (0, 0, 0), 0.96)
        c.rect(0, c.H - bar, c.W, bar, (0, 0, 0), 0.96)
        n = T.n
        col = hexc(n.d["col"])
        sz = g.set["subsize"]
        if T.phase == "line" and T.line:
            l = T.line
            u = ease(T.pt / 0.25)
            if l.who == "*":  # 旁白
                L = c.wrap(l.text, 27 * sz, 900, "s")
                y = c.H - bar - 46 - (len(L) - 1) * 42 * sz
                k = int(T.reveal)
                self.shade(c, y - 144, c.H - bar, 0.55)
                for ln in L:
                    c.text(c.W / 2, y, ln, 27 * sz, (0.86, 0.92, 1.0), 0.95 * u, "s", 0.5, n=k)
                    k -= len(ln.replace(" ", ""))
                    y += 42 * sz
                    k = max(k, 0)
            else:
                me = l.who == "me"
                cc = YEL if me else col
                L = c.wrap(l.text, 34 * sz, 1060)
                h = 58 + 50 * sz * len(L)
                y = c.H - bar - 30 - h
                self.shade(c, y - 116, c.H - bar, 0.75 * u)
                nm = "采声人（你）" if me else n.d["name"]
                sb = "代号 回声" if me else f"{n.d['job']} / {n.d['tag']}"
                nw, sw = c.measure(nm, 25, "b"), c.measure(sb, 17)
                x = c.W / 2 - (nw + 14 + sw) / 2
                c.text(x, y + 24, nm, 25, cc, u, "b")
                c.text(x + nw + 14, y + 23, sb, 17, WHITE, 0.65 * u)
                lv = 0.10 + 0.95 * T.a.mouth if not me else 0.10
                for s in (-1, 1):  # 名字两侧的声纹随口型起伏
                    c.wave(c.W / 2 + s * ((nw + 14 + sw) / 2 + 100) - 70, y + 3, 140, 26, 24, lv, cc, 0.8 * u)
                k = int(T.reveal)
                yy = y + 76 * sz
                for ln in L:
                    c.text(c.W / 2, yy, ln, 34 * sz, WHITE, u, "r", 0.5, shadow=0.95, n=max(0, k))
                    k -= len(ln.replace(" ", ""))
                    yy += 50 * sz
                if T.reveal >= len(l.text):
                    b = 4 * math.sin(g.t * 5)
                    c.poly(c.W / 2 + 560, y + h - 26 + b, 7, 3, math.pi, cc, 0.95)
            if T.gname and T.gt > 0:
                q = min(1, T.gt * 3) * u
                x = c.W / 2 - 560
                y = c.H - bar - 30 - 58 - 50 * sz * max(1, len(c.wrap(l.text, 34 * sz, 1060))) - 24
                c.ring(x + 10, y - 7, 6, 2, CYAN, q, 0, 6.28 * min(1, T.gt / 3))
                c.text(x + 28, y, f"动作识别  {T.gname}", 18, CYAN, q, "b", sp=1)
        if T.phase == "choice" and T.opts:
            self._choices(c, T, inp, col)
        if T.phase in ("line", "choice"):
            X = c.W - 60
            c.text(
                X,
                c.H - 28,
                "空格 / 左键 继续    1-9 选择    ESC 离开" if T.phase == "choice" else "空格 / 左键 继续    ESC 离开",
                17,
                WHITE,
                0.5,
                "r",
                1.0,
            )

    def _choices(self, c, T, inp, col):
        g = self.g
        O = T.opts
        n = T.n
        w = min(650, c.W * 0.43)
        x = c.W - w - 70
        H = [max(1, len(c.wrap(o.text, 24, w - 170))) * 33 + 29 for o in O]
        tot = sum(H) + 9 * (len(O) - 1)
        y = max(250, c.H - 150 - tot)
        y0 = y
        self.opt_rects = []
        self.card(c, n, 62, 112, ease(T.pt / 0.5), T.pt)
        c.text(x, y - 20, "选择回应", 18, YEL, ease(T.pt / 0.3), "b", sp=2)
        c.rect(x + 96, y - 26, w - 96, 1.2, YEL, 0.5 * ease(T.pt / 0.3), YEL, 0, True)
        mx, my = inp.mouse[0] / c.k, inp.mouse[1] / c.k
        for i, (o, h) in enumerate(zip(O, H)):
            u = ease((T.pt - 0.05 * i) / 0.32)
            X = x + 60 * (1 - u)
            hov = X <= mx <= X + w and y <= my <= y + h
            if hov and inp.moved and T.sel != i:
                T.sel = i
                g.audio.ui("move")
            on = T.sel == i
            rd = g.story.is_read(o)
            sp = bool(o.cond) and not rd
            cc = YEL if on else MAG if sp else CYAN
            c.panel(
                X,
                y,
                w,
                h,
                (0.10, 0.09, 0.01) if on else DARK,
                (0.90 if on else 0.74) * u,
                cc,
                (1.0 if on else 0.42) * u,
                (0, 16, 0, 0),
                1.8 if on else 1.0,
            )
            on and c.rect(X, y, 6, h, YEL, u)
            c.text(X + 34, y + h / 2 + 9, str(i + 1), 25, cc, u, "o", 0.5)
            c.rect(X + 58, y + 11, 1, h - 22, WHITE, 0.2 * u)
            for j, ln in enumerate(c.wrap(o.text, 24, w - 170)):
                c.text(X + 76, y + 37 + 33 * j, ln, 24, WHITE if not rd or on else (0.62, 0.68, 0.74), u, "b" if on else "r")
            tag, tc = ("已探索", GREY) if rd else ("线索", MAG) if sp else ("未读", CYAN)
            c.text(X + w - 20, y + h / 2 + 6, tag, 16, tc, 0.9 * u, "b", 1.0)
            (not rd) and c.poly(X + w - 28 - c.measure(tag, 16, "b"), y + h / 2, 4, 4, 0, tc, u, 0, 0.3)
            self.opt_rects.append((X, y, w, h))
            if hov and inp.click and T.pt > 0.2:
                T.sel = i
                T.choose(i)
                inp.click = False
                return
            y += h + 9

    def card(self, c, n, x, y, u, t):
        """全息身份卡"""
        g = self.g
        col = hexc(n.d["col"])
        w, h = 330, 250
        k = ease(t / 0.45)
        c.panel(x, y + h * (1 - k) / 2, w, h * k, DARK, 0.70 * u, col, 0.7 * u, (22, 0, 22, 0))
        if k < 0.9:
            return
        a = u * ease((t - 0.3) / 0.3)
        c.text(x + 24, y + 44, n.d["name"], 32, WHITE, a, "b")
        c.text(x + 24, y + 72, n.d["job"], 19, col, a, "b")
        c.text(x + w - 20, y + 42, f"No.{n.i + 1:02d}", 17, col, 0.8 * a, "o", 1.0)
        c.rect(x + 24, y + 86, w - 44, 1, col, 0.5 * a)
        yy = c.para(x + 24, y + 112, n.d["bio"], 17, w - 46, WHITE, 0.82 * a, lh=1.5, maxl=4)
        tr = g.story.d["trust"].get(n.id, 0)
        c.text(x + 24, y + h - 24, "信任", 17, WHITE, 0.7 * a)
        for i in range(8):
            c.rect(x + 68 + i * 19, y + h - 36, 14, 11, YEL if i < tr else WHITE, (0.95 if i < tr else 0.14) * a)
        c.wave(x + w - 88, y + h - 44, 68, 26, 14, 0.5, col, 0.8 * a)
