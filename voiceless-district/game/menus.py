"""菜单系统：标题、暂停、设置、存读档、Tab 档案（任务/人物/声片与线索/地图/记录/结局）、终端阅读器、确认框。键鼠均可操作"""

import math, os
import numpy as np
from PIL import Image
from engine.core.gl import ASSETS
from engine.ui.canvas import YEL, CYAN, MAG, RED, WHITE, GREY, DARK, GREEN, hexc
from game.hud import ease, key, MAPBOX, area_of
from game.story import QUESTS, SHARDS, CLUES, ENDINGS, LAST
from game.things import TERMINALS

TABS = ["任务日志", "人物档案", "声片与线索", "街区地图", "剧情记录", "结局"]
SLOT_NAME = {"auto": "自动存档", "final": "终局之前"}
ROWS = [
    ("画面", None, None),
    ("画质", "quality", ["自动", "低", "中", "高", "极致"]),
    ("动态分辨率", "dynres", "bool"),
    ("窗口尺寸", "resolution", ["窗口", "1280x720", "1600x900", "1920x1080", "2560x1440", "3840x2160"]),
    ("全屏", "fullscreen", "bool"),
    ("垂直同步", "vsync", "bool"),
    ("亮度", "bright", (0.6, 1.6, 0.05)),
    ("雨量", "rain", (0.2, 1.5, 0.1)),
    ("显示性能信息", "fps", "bool"),
    ("操作", None, None),
    ("视野 FOV", "fov", (55, 95, 1)),
    ("鼠标灵敏度", "sens", (0.2, 3.0, 0.1)),
    ("反转 Y 轴", "invert", "bool"),
    ("镜头起伏", "bob", (0.0, 1.5, 0.1)),
    ("声音", None, None),
    ("主音量", "master", (0.0, 1.0, 0.05)),
    ("音乐", "music", (0.0, 1.0, 0.05)),
    ("音效", "sfx", (0.0, 1.0, 0.05)),
    ("环境声", "ambient", (0.0, 1.0, 0.05)),
    ("对话", None, None),
    ("字幕大小", "subsize", (0.8, 1.4, 0.1)),
    ("字幕速度", "subspeed", (0.5, 2.0, 0.1)),
    ("自动播放对白", "autoplay", "bool"),
]


class Menus:
    """菜单栈与各页面"""

    def __init__(self, game):
        self.g = game
        self.stack = []
        self.sel = {}
        self.t = 0.0
        self.tab = 0
        self.scroll = {}
        self.pick = {}
        self.tex = {}
        self.drag = None
        self.ask = None
        self.term = 0
        self.page = 0
        self.slots = None
        self.note = None

    @property
    def top(self):
        return self.stack[-1] if self.stack else None

    def open(self, n):
        self.stack.append(n)
        self.t = 0.0
        self.slots = None
        self.g.audio.ui("open")

    def close(self):
        if self.stack:
            self.stack.pop()
            self.t = 0.0
            self.slots = None
            self.g.audio.ui("back")

    def clear(self):
        self.stack.clear()
        self.ask = None

    def image(self, path):
        """小图缓存（头像、存档缩略图）"""
        m = os.path.getmtime(path)
        t, old = self.tex.get(path, (None, None))
        if m != old:  # 存档覆盖后内容变了：写回同一张纹理
            im = Image.open(path).convert("RGB")
            px = im.transpose(Image.FLIP_TOP_BOTTOM).tobytes()
            if t is None:
                t = self.g.ctx.texture(im.size, 3, px, alignment=1)
            else:
                t.write(px, alignment=1)
            t.build_mipmaps()
            self.tex[path] = t, m
        return t

    def hit(self, x, y, w, h):
        i = self.inp
        mx, my = i.mouse[0] / self.g.cv.k, i.mouse[1] / self.g.cv.k
        return x <= mx <= x + w and y <= my <= y + h

    # ---------------------------------------------------------------- 主入口
    def frame(self, c, inp, dt):
        self.inp = inp
        self.t += dt
        n = self.top
        if not n:
            return
        if self.ask:
            q, self.inp = self.inp, type(inp)()
            getattr(self, "_" + n)(c)
            self.inp = q
            self._confirm(c)
            return
        if "escape" in inp.keys and n not in ("title",) or ("tab" in inp.keys and n == "panel"):
            self.close()
            inp.keys.clear()
            return
        getattr(self, "_" + n)(c)

    def _list(self, c, items, x, y, w=420, h=58, size=30):
        """竖排按钮；items: (文字, 说明, 可用, 回调)"""
        k = self.top
        i0 = self.sel.get(k, next((i for i, q in enumerate(items) if q[2]), 0))
        i0 = min(i0, len(items) - 1)
        I = self.inp
        for d in (-1, 1):
            if (({"up", "w"} if d < 0 else {"down", "s"}) & I.keys) or (I.wheel and (I.wheel > 0) == (d < 0)):
                j = i0
                for _ in items:
                    j = (j + d) % len(items)
                    if items[j][2]:
                        break
                i0 = j
                self.g.audio.ui("move")
        for i, (t, sub, ok, fn) in enumerate(items):
            u = ease((self.t - 0.05 * i) / 0.35)
            X = x - 40 * (1 - u)
            yy = y + i * h
            hv = self.hit(X, yy, w, h - 6)
            if hv and I.moved and ok and i != i0:
                i0 = i
                self.g.audio.ui("move")
            on = i == i0
            if on:
                c.rect(X, yy, w, h - 6, YEL, 0.95 * u, YEL, 0.0, True)
                c.rect(X, yy, 7, h - 6, YEL, u)
            col = (0.03, 0.03, 0.02) if on and w else WHITE if ok else GREY
            c.text(
                X + 26,
                yy + h / 2 + size * 0.33 - 3,
                t,
                size,
                (0.04, 0.04, 0.03) if on else col,
                u * (1 if ok else 0.55),
                "b",
                shadow=0 if on else 0.5,
            )
            if sub:
                c.text(
                    X + 26 + c.measure(t, size, "b") + 16,
                    yy + h / 2 + size * 0.33 - 4,
                    sub,
                    18,
                    (0.1, 0.1, 0.05) if on else WHITE,
                    0.75 * u,
                    shadow=0 if on else 0.5,
                )
            if ok and ((on and I.keys & {"return", "space", "f"}) or (hv and I.click)):
                self.sel[k] = i
                I.click = False
                I.keys.clear()
                self.g.audio.ui("select")
                fn()
                return
        self.sel[k] = i0

    def _bg(self, c, title, en, a=0.72):
        c.rect(0, 0, c.W, c.H, (0.012, 0.018, 0.034), a * ease(self.t / 0.25))
        c.rect(0, 0, c.W, 118, (0.02, 0.035, 0.06), 0.6, (0.02, 0.035, 0.06), 0)
        c.glitch(64, 82, title, 46, WHITE, 1, "b", k=max(0.0, 1 - self.t * 2))
        c.text(66 + c.measure(title, 46, "b") + 22, 80, en, 20, CYAN, 0.85, "o", sp=4)
        c.rect(64, 100, c.W - 128, 1.4, CYAN, 0.8, CYAN, 0.1, True)
        c.rect(64, 98, 120, 5, YEL, 1.0)
        X = c.W - 64
        k = key(c, X - 44, 82, "ESC", 1.0, CYAN, 20)
        c.text(X - 56, 81, "返回", 20, WHITE, 0.8, "r", 1.0)

    # ---------------------------------------------------------------- 标题
    def _title(self, c):
        g = self.g
        lt = g.store.latest() if self.slots is None else self.slots
        self.slots = lt or ""
        u = ease(self.t / 1.2)
        c.rect(0, 0, c.W * 0.62, c.H, (0.008, 0.012, 0.024), 0.88 * u, (0.008, 0.012, 0.024), 0, True)
        x, y = 110, 300
        c.text(x + 4, y - 128, "MIYIN CITY // SECTOR 07 // 2091", 19, YEL, u, "o", sp=4)
        c.glitch(x, y, "失声区", 138, WHITE, u, "b", k=1.6 if (g.t % 5.2) < 0.35 or self.t < 0.8 else 0.25, sp=10)
        c.text(x + 6, y + 48, "VOICELESS DISTRICT", 38, CYAN, u, "O", sp=9)
        c.rect(x + 4, y + 70, 560 * u, 2.5, YEL, 1, MAG, 0.2, True)
        c.text(x + 6, y + 108, "雨停之前，请先开口。", 27, WHITE, 0.85 * u, "s", sp=3)
        it = [("继续", "读取最近的存档", bool(lt), lambda: g.load(self.slots))] if lt else []
        it += [
            (
                "新游戏",
                "",
                True,
                lambda: self._ask("开始新的故事？\n当前未保存的进度会丢失。", g.new_game) if g.started else g.new_game(),
            ),
            ("读取存档", "", bool(lt), lambda: self.open("load")),
            ("设置", "", True, lambda: self.open("settings")),
            ("结局收藏", f"{len(g.store.profile['endings'])}/4", True, lambda: self.open("ends")),
            ("制作说明", "", True, lambda: self.open("about")),
            ("退出", "", True, g.quit),
        ]
        self._list(c, it, x, y + 168)
        c.text(x + 6, c.H - 48, "WASD 移动   鼠标 视角   Shift 奔跑   F 互动   Tab 档案   Esc 菜单", 19, WHITE, 0.55 * u)

    def _about(self, c):
        self._bg(c, "制作说明", "ABOUT")
        c.para(
            110,
            190,
            "《失声区》是一款原创的第一人称叙事探索游戏。城市、人物、招牌广告、剧情与音乐均为本项目原创，由 Python 程序生成或组织；画面由自研的 ModernGL 延迟渲染引擎实时绘制。\n\n字体：Noto Sans/Serif CJK、Orbitron、Rajdhani（SIL Open Font License）。人体基础网格与皮肤贴图来自 MakeHuman 社区（CC0）。走路与跑步的姿态由 CMU 动作捕捉库的真人数据驱动（mocap.cs.cmu.edu，经 dm_control 整理，Apache 2.0）。配乐用 MuseScore General 音色库（MIT）与 Sonic Pi 采样（CC0）制作。全部对白以字幕呈现，没有配音。\n\n技术栈：Python、ModernGL、pygame-ce、NumPy、Pillow。",
            25,
            1150,
            WHITE,
            0.92,
            lh=1.75,
        )

    def _ends(self, c):
        self._bg(c, "结局收藏", "ENDINGS")
        self._tab5(c, 150)

    # ---------------------------------------------------------------- 暂停
    def _pause(self, c):
        g = self.g
        c.rect(0, 0, c.W, c.H, (0.012, 0.018, 0.034), 0.55 * ease(self.t / 0.25))
        u = ease(self.t / 0.4)
        c.panel(80, 120, 520, c.H - 240, DARK, 0.78 * u, CYAN, 0.5 * u, (0, 40, 0, 40))
        c.glitch(118, 200, "已暂停", 48, WHITE, u, k=max(0, 1 - self.t * 2))
        c.text(120, 230, f"{g.clock_text()}  {area_of(g.info, g.player.p)}", 21, CYAN, u, "b")
        st = g.story.stats()
        self._list(
            c,
            [
                ("继续游戏", "", True, self.close),
                ("档案", "Tab", True, lambda: self.open("panel")),
                ("保存", "", True, lambda: self.open("save")),
                ("读取", "", True, lambda: self.open("load")),
                ("设置", "", True, lambda: self.open("settings")),
                ("回到标题", "", True, lambda: self._ask("回到标题画面？\n进度会先自动保存。", g.to_title)),
                ("退出游戏", "", True, lambda: self._ask("退出游戏？\n进度会先自动保存。", g.quit)),
            ],
            110,
            270,
            440,
        )
        X, w = c.W - 620, 540
        c.panel(X, 120, w, 330, DARK, 0.74 * u, YEL, 0.5 * u, (0, 24, 0, 0))
        c.text(X + 30, 168, "本次记录", 26, YEL, u, "b")
        for i, (a, b) in enumerate(
            (
                ("游玩时间", f"{int(g.played // 3600)} 小时 {int(g.played % 3600 // 60)} 分"),
                ("剧情分支", f"{st['branches']} / {st['total']}"),
                ("结识街坊", f"{st['met']} / 36"),
                ("声片", f"{st['shards']} / 12"),
                ("线索", f"{st['clues']} / {len(CLUES)}"),
                ("步行距离", f"{g.player.dist / 1000:.2f} km"),
            )
        ):
            c.text(X + 30, 212 + i * 38, a, 21, WHITE, 0.75 * u)
            c.text(X + w - 30, 212 + i * 38, b, 23, WHITE, u, "j", 1.0)

    # ---------------------------------------------------------------- 设置
    def _settings(self, c):
        g = self.g
        S = g.set
        self._bg(c, "设置", "SETTINGS")
        I = self.inp
        x, w = 110, min(1040, c.W - 480)
        rh = 37
        act = [i for i, r in enumerate(ROWS) if r[1]]
        k = self.sel.get("settings", act[0])
        y0 = 142
        for d, ks in ((-1, {"up", "w"}), (1, {"down", "s"})):
            if ks & I.keys:
                k = act[(act.index(k) + d) % len(act)]
                g.audio.ui("move")
        y = y0
        ch = None
        for i, (n, kk, kind) in enumerate(ROWS):
            if not kk:
                y += 12
                c.text(x, y + 25, n, 20, YEL, 1, "b", sp=2)
                c.rect(x + 66, y + 19, w - 66, 1, YEL, 0.4, YEL, 0, True)
                y += rh
                continue
            hv = self.hit(x, y, w, rh - 4)
            if hv and I.moved and k != i:
                k = i
            on = k == i
            v = S[kk]
            c.rect(x, y, w, rh - 4, CYAN, 0.17 if on else 0.05, CYAN, 0.02, True)
            on and c.rect(x, y, 4, rh - 4, YEL, 1)
            c.text(x + 22, y + 24, n, 21, WHITE, 1 if on else 0.8, "b" if on else "r")
            X, W = x + w - 420, 400
            d = (("right" in I.keys or "d" in I.keys) - ("left" in I.keys or "a" in I.keys)) if on else 0
            cl = hv and I.click
            if kind == "bool":
                c.panel(
                    X + W - 74,
                    y + 4,
                    60,
                    rh - 13,
                    (0.16, 0.15, 0.02) if v else DARK,
                    0.9,
                    YEL if v else GREY,
                    0.9,
                    (6, 0, 6, 0),
                    1.2,
                    0,
                )
                c.rect(X + W - 74 + (32 if v else 5), y + 9, 23, rh - 23, YEL if v else GREY, 1)
                c.text(X + W - 92, y + 24, "开" if v else "关", 19, WHITE, 0.8, "r", 1.0)
                if d or cl or (on and I.keys & {"return", "space"}):
                    ch = (kk, not v)
            elif isinstance(kind, list):
                j = kind.index(v) if v in kind else 0
                t = f"{v}（{g.r.qname}）" if kk == "quality" and v == "自动" else v
                c.text(X + W / 2, y + 24, str(t), 21, YEL if on else WHITE, 1, "b", 0.5)
                [c.poly(X + W / 2 + q * 150, y + 16, 5, 3, q * math.pi / 2, WHITE, 0.9 if on else 0.4) for q in (-1, 1)]
                if cl:
                    d = 1 if I.mouse[0] / c.k > X + W / 2 else -1
                if d:
                    ch = (kk, kind[(j + d) % len(kind)])
            else:
                a, b, st = kind
                f = (v - a) / (b - a)
                bx, bw = X + 40, W - 120
                c.rect(bx, y + 15, bw, 4, WHITE, 0.2)
                c.rect(bx, y + 15, bw * f, 4, CYAN, 1.0)
                c.poly(bx + bw * f, y + 17, 8, 4, 0, YEL if on else CYAN, 1, 0, 0.4)
                c.text(X + W - 14, y + 24, f"{v:.0f}" if st >= 1 else f"{v * 100:.0f}%", 21, WHITE, 1, "j", 1.0)
                if hv and I.click:
                    self.drag = kk
                if self.drag == kk and I.down:
                    q = a + max(0, min(1, (I.mouse[0] / c.k - bx) / bw)) * (b - a)
                    q = round(q / st) * st
                    ch = (kk, q) if abs(q - v) > 1e-6 else ch
                elif d:
                    ch = (kk, min(b, max(a, round((v + d * st) / st) * st)))
            y += rh
        if not I.down:
            self.drag = None
        self.sel["settings"] = k
        if ch:
            g.apply_setting(*ch)
            self.drag or g.audio.ui("move")
        X = x + w + 40
        c.para(
            X,
            180,
            {
                "quality": "自动：首次运行按实测帧时间选档，并持续微调分辨率。\n低档关闭环境光遮蔽与景深。",
                "dynres": "帧时间过长时降低内部渲染分辨率，界面保持原生清晰度。",
                "bob": "行走时的视线起伏。容易眩晕时可调到 0。",
                "fov": "视野越大越不容易眩晕，画面边缘会有拉伸。",
                "resolution": "窗口模式下的窗口大小，“窗口”可自由拖动。",
                "rain": "只影响雨丝密度与雨声，不影响剧情。",
            }.get(ROWS[k][1], "左右键或鼠标调整，立即生效并自动保存。"),
            20,
            max(200, c.W - X - 60),
            WHITE,
            0.8,
            lh=1.7,
        )

    # ---------------------------------------------------------------- 存读档
    def _save(self, c):
        self._slots(c, True)

    def _load(self, c):
        self._slots(c, False)

    def _slots(self, c, sv):
        g = self.g
        self._bg(c, "保存" if sv else "读取", "SAVE" if sv else "LOAD")
        I = self.inp
        names = g.store.SLOTS[2:] if sv else g.store.SLOTS
        cols = 4 if not sv else 3
        m = 110
        gap = 26
        w = (c.W - 2 * m - gap * (cols - 1)) / cols
        ih = w * 9 / 16 * 0.92
        h = ih + 104
        k = self.sel.get("slots", 0) % len(names)
        if self.slots is None or not isinstance(self.slots, dict):
            self.slots = g.store.slots()
        for d, ks in ((-1, {"left", "a"}), (1, {"right", "d"}), (-cols, {"up", "w"}), (cols, {"down", "s"})):
            if ks & I.keys:
                k = (k + d) % len(names)
                g.audio.ui("move")
        for i, n in enumerate(names):
            u = ease((self.t - 0.03 * i) / 0.3)
            x, y = m + (i % cols) * (w + gap), 160 + (i // cols) * (h + gap)
            d = self.slots.get(n)
            hv = self.hit(x, y, w, h)
            if hv and I.moved:
                k = i
            on = i == k
            col = YEL if on else CYAN
            c.panel(x, y, w, h, DARK, 0.85 * u, col, (1 if on else 0.35) * u, (0, 20, 0, 0), 1.8 if on else 1)
            p = g.store.thumb(n) if d else None
            if p:
                c.image(self.image(p), x + 8, y + 8, w - 16, ih, u, (0, 14, 0, 0))
            else:
                c.text(x + w / 2, y + ih / 2 + 8, "空", 34, GREY, 0.6 * u, "b", 0.5)
            c.text(x + 16, y + ih + 38, SLOT_NAME.get(n, f"存档 {n}"), 22, col, u, "b")
            if d:
                st = d["info"]
                c.text(x + w - 16, y + ih + 38, d["stamp"], 17, WHITE, 0.8 * u, "j", 1.0)
                c.text(x + 16, y + ih + 64, f"{st['area']}   声片 {st['shards']}/12   分支 {st['branches']}", 17, WHITE, 0.85 * u)
                c.text(x + 16, y + ih + 88, f"游玩 {int(d['played'] // 60)} 分钟", 16, WHITE, 0.6 * u)
            if (hv and I.click) or (on and I.keys & {"return", "space", "f"}):
                I.click = False
                I.keys.clear()
                g.audio.ui("select")
                if sv:
                    self._ask(f"覆盖存档 {n}？", lambda n=n: self._do_save(n)) if d else self._do_save(n)
                elif d:
                    g.load(n)
                break
        self.sel["slots"] = k
        if self.note and self.g.t - self.note[1] < 2:
            c.text(c.W / 2, c.H - 50, self.note[0], 26, GREEN, 1, "b", 0.5)

    def _do_save(self, n):
        self.g.save(n)
        self.slots = None
        self.note = (f"已写入存档 {n}", self.g.t)

    def _ask(self, t, fn):
        self.ask = [t, fn, 1]
        self.t0 = self.t

    def _confirm(self, c):
        I = self.inp
        c.rect(0, 0, c.W, c.H, (0, 0, 0), 0.55)
        L = self.ask[0].split("\n")
        w, h = 620, 210 + 34 * len(L)
        x, y = (c.W - w) / 2, (c.H - h) / 2
        c.panel(x, y, w, h, DARK, 0.96, YEL, 0.9, (0, 28, 0, 28), 1.6)
        c.text(x + 40, y + 50, "确认", 20, YEL, 1, "b", sp=3)
        [
            c.text(x + 40, y + 96 + 34 * i, l, 25 if i == 0 else 21, WHITE, 1 if i == 0 else 0.8, "b" if i == 0 else "r")
            for i, l in enumerate(L)
        ]
        if I.keys & {"left", "right", "a", "d", "tab", "up", "down"}:
            self.ask[2] ^= 1
            self.g.audio.ui("move")
        for i, t in enumerate(("确定", "取消")):
            X, Y = x + 40 + i * 280, y + h - 84
            hv = self.hit(X, Y, 260, 52)
            if hv and I.moved:
                self.ask[2] = i
            on = self.ask[2] == i
            c.panel(X, Y, 260, 52, YEL if on else DARK, 1 if on else 0.8, YEL, 0.9, (0, 12, 0, 0), 1.2, 0)
            c.text(X + 130, Y + 35, t, 25, (0.05, 0.05, 0.02) if on else WHITE, 1, "b", 0.5, shadow=0)
            if (hv and I.click) or (on and I.keys & {"return", "space", "f"}):
                fn = self.ask[1]
                self.ask = None
                I.click = False
                I.keys.clear()
                self.g.audio.ui("select" if i == 0 else "back")
                i == 0 and fn()
                return
        if "escape" in I.keys:
            self.ask = None
            I.keys.clear()

    # ---------------------------------------------------------------- Tab 档案
    def _panel(self, c):
        self._bg(c, "档案", "ARCHIVE", 0.80)
        I = self.inp
        x = 64
        n = len(TABS)
        if I.keys & {"q"}:
            self.tab = (self.tab - 1) % n
            self.t = 0.3
            self.g.audio.ui("move")
        if I.keys & {"e"}:
            self.tab = (self.tab + 1) % n
            self.t = 0.3
            self.g.audio.ui("move")
        for i, t in enumerate(TABS):
            w = c.measure(t, 23, "b") + 44
            hv = self.hit(x, 116, w, 44)
            on = i == self.tab
            if hv and I.click and not on:
                self.tab = i
                I.click = False
                self.g.audio.ui("select")
            on and c.rect(x, 116, w, 44, YEL, 0.95)
            c.text(
                x + w / 2,
                147,
                t,
                23,
                (0.04, 0.04, 0.03) if on else WHITE,
                1 if on or hv else 0.7,
                "b",
                0.5,
                shadow=0 if on else 0.5,
            )
            x += w + 6
        c.text(x + 14, 146, "Q / E 切换", 17, WHITE, 0.5)
        getattr(self, f"_tab{self.tab}")(c, 190)

    def _side(self, c, items, x, y, w, h, rh, draw, tag):
        """可滚动的左侧列表，返回选中项下标"""
        I = self.inp
        n = len(items)
        k = min(self.pick.get(tag, 0), max(n - 1, 0))
        sc = self.scroll.get(tag, 0.0)
        vis = int(h // rh)
        if not n:
            return 0
        for d, ks in ((-1, {"up", "w"}), (1, {"down", "s"})):
            if ks & I.keys:
                k = (k + d) % n
                self.g.audio.ui("move")
                sc = min(max(sc, k - vis + 1), k)
        if self.hit(x, y, w, h) and I.wheel:
            sc = sc - I.wheel * 2
        sc = min(max(sc, 0), max(0, n - vis))
        a = int(round(sc))
        for j in range(a, min(n, a + vis)):
            yy = y + (j - a) * rh
            hv = self.hit(x, yy, w, rh - 4)
            if hv and I.click:
                k = j
                I.click = False
                self.g.audio.ui("move")
            c.rect(x, yy, w, rh - 4, YEL if j == k else CYAN, 0.20 if j == k else 0.10 if hv else 0.045, CYAN, 0.01, True)
            j == k and c.rect(x, yy, 4, rh - 4, YEL, 1)
            draw(items[j], x + 18, yy, j == k)
        if n > vis:
            c.rect(x + w + 6, y, 2, h, WHITE, 0.12)
            c.rect(x + w + 6, y + h * a / n, 2, h * vis / n, CYAN, 0.9)
        self.pick[tag] = k
        self.scroll[tag] = sc
        return k

    def _tab0(self, c, y):
        g = self.g
        q = g.story.d["quests"]
        it = sorted(QUESTS, key=lambda k: (k not in q, q.get(k, 0) >= LAST[k], QUESTS[k][1] != "主线"))
        H = c.H - y - 70

        def draw(k, x, yy, on):
            n, ty, _, _ = QUESTS[k]
            kn = k in q
            dn = kn and q[k] >= LAST[k]
            c.text(x, yy + 32, n if kn else "？？？", 23, WHITE if kn else GREY, 1 if not dn else 0.55, "b")
            c.text(
                x + 370,
                yy + 31,
                "追踪中" if g.tracked == k and not dn else "完成" if dn else ty if kn else "未发现",
                16,
                YEL if g.tracked == k and not dn else GREEN if dn else CYAN,
                0.9,
                "b",
                1.0,
            )

        k = it[self._side(c, it, 64, y, 400, H, 52, draw, "q")]
        n, ty, st, _ = QUESTS[k]
        X = 530
        W = c.W - X - 70
        c.panel(X, y, W, H, DARK, 0.66, CYAN, 0.35, (0, 26, 0, 0))
        if k not in q:
            c.text(X + 40, y + 60, "尚未发现", 34, GREY, 1, "b")
            c.text(X + 40, y + 100, "多和街坊聊聊，也许有人需要帮忙。", 22, WHITE, 0.7)
            return
        c.text(X + 40, y + 38, f"{ty} // {'MAIN' if ty == '主线' else 'SIDE'}", 18, YEL, 1, "b", sp=2)
        c.text(X + 40, y + 84, n, 40, WHITE, 1, "b")
        yy = y + 140
        for i, t in enumerate(st[: q[k] + 1]):
            if not t:
                continue
            cur = i == q[k] and q[k] < LAST[k]
            c.poly(X + 50, yy - 7, 7, 4, 0, YEL if cur else GREEN, 1, 0 if not cur else 1.4)
            yy = c.para(X + 74, yy, t, 23, W - 130, WHITE, 1 if cur else 0.6, "b" if cur else "r") + 10
        ta = g.story.targets(k)
        if ta and q[k] < LAST[k]:
            c.text(
                X + 40,
                yy + 22,
                "相关人物：" + "、".join(g.crowd.by[a].d["name"] for a in ta[:6]) + ("……" if len(ta) > 6 else ""),
                20,
                CYAN,
                1,
            )
            yy += 40
        if q[k] < LAST[k]:
            on = g.tracked == k
            bx, by = X + 40, y + H - 80
            hv = self.hit(bx, by, 240, 50)
            c.panel(bx, by, 240, 50, YEL if hv or on else DARK, 0.95, YEL, 1, (0, 12, 0, 0), 1.2, 0)
            c.text(
                bx + 120,
                by + 34,
                "正在追踪" if on else "追踪任务  F",
                23,
                (0.05, 0.05, 0.02) if hv or on else WHITE,
                1,
                "b",
                0.5,
                shadow=0,
            )
            if (hv and self.inp.click) or self.inp.keys & {"f", "return"}:
                g.tracked = k
                g.hud.rt = 0
                g.audio.ui("select")

    def _tab1(self, c, y):
        g = self.g
        it = [n for n in g.crowd.n]
        H = c.H - y - 70
        met = set(g.story.d["met"])
        it.sort(key=lambda n: n.id not in met)

        def draw(n, x, yy, on):
            kn = n.id in met
            c.rect(x, yy + 11, 5, 22, hexc(n.d["col"]), 1 if kn else 0.3)
            c.text(x + 16, yy + 32, n.d["name"] if kn else "未结识", 22, WHITE if kn else GREY, 1, "b")
            c.text(x + 370, yy + 31, n.d["job"], 16, hexc(n.d["col"]) if kn else GREY, 0.9, "r", 1.0)

        n = it[self._side(c, it, 64, y, 400, H, 48, draw, "n")]
        kn = n.id in met
        X = 530
        W = c.W - X - 70
        col = hexc(n.d["col"])
        c.panel(X, y, W, H, DARK, 0.66, col, 0.45, (0, 26, 0, 0))
        p = os.path.join(ASSETS, "tex", "portraits", n.id + ".webp")
        ph = min(H - 60, 560)
        pw = ph * 0.75
        if os.path.exists(p):
            c.image(
                self.image(p),
                X + 30,
                y + 30,
                pw,
                ph,
                1,
                (20, 0, 20, 0),
                (1, 1, 1) if kn else (0.05, 0.07, 0.10),
                None if kn else (0.2, 0.5, 0.7),
            )
        x = X + pw + 70
        w = W - pw - 110
        c.text(x, y + 74, n.d["name"] if kn else "？？？", 44, WHITE, 1, "b")
        c.text(x, y + 110, f"{n.d['job']}  /  {n.d['tag']}", 22, col, 1, "b")
        c.rect(x, y + 126, w, 1.2, col, 0.7, col, 0, True)
        if not kn:
            c.para(x, y + 166, "还没有说过话。" + n.d["look"] + "。", 22, w, WHITE, 0.75)
            return
        yy = c.para(x, y + 164, n.d["bio"], 22, w, WHITE, 0.95, lh=1.6)
        yy = c.para(x, yy + 8, "外观：" + n.d["look"], 19, w, WHITE, 0.65)
        tr = g.story.d["trust"].get(n.id, 0)
        c.text(x, yy + 26, "信任", 20, WHITE, 0.8)
        for i in range(8):
            c.rect(x + 58 + i * 26, yy + 11, 20, 14, YEL if i < tr else WHITE, 0.95 if i < tr else 0.14)
        ch = [(k, o) for k, nd in g.story.S[n.id].items() for o in nd.choices if o.to != "bye"]
        rd = [o for _, o in ch if g.story.is_read(o)]
        yy += 66
        c.text(x, yy, f"已探索分支  {len(rd)}/{len(ch)}", 20, CYAN, 1, "b")
        c.rect(x, yy + 12, w, 3, WHITE, 0.14)
        c.rect(x, yy + 12, w * len(rd) / max(1, len(ch)), 3, CYAN, 1)
        yy += 44
        lim = int((y + H - 30 - yy) / 31)
        for o in rd[-max(0, lim) :]:
            c.poly(x + 6, yy - 6, 4, 4, 0, GREEN, 1)
            c.text(x + 20, yy, c.wrap(o.text, 19, w - 30)[0], 19, WHITE, 0.75)
            yy += 31

    def _tab2(self, c, y):
        g = self.g
        sh = g.story.d["shards"]
        H = c.H - y - 70
        W = (c.W - 128 - 30) / 2
        c.panel(64, y, W, H, DARK, 0.66, YEL, 0.4, (0, 26, 0, 0))
        c.text(94, y + 44, f"声片  {len(sh)}/12", 28, YEL, 1, "b")
        c.text(64 + W - 30, y + 43, "点击已收集的声片可重放", 17, WHITE, 0.55, "r", 1.0)
        rh = (H - 76) / 12
        for i in range(1, 13):
            on = i in sh
            yy = y + 66 + (i - 1) * rh
            hv = on and self.hit(84, yy, W - 40, rh - 4)
            hv and c.rect(84, yy, W - 40, rh - 4, YEL, 0.14)
            c.poly(108, yy + rh / 2, 9, 4, 0, YEL if on else GREY, 1 if on else 0.5, 0 if on else 1.2, 0.4 if on else 0)
            c.text(130, yy + rh / 2 + 7, f"{i:02d}", 19, YEL if on else GREY, 0.9, "o")
            c.text(176, yy + rh / 2 + 8, SHARDS[i][1] if on else "……", 21, WHITE if on else GREY, 1, "s")
            c.text(64 + W - 30, yy + rh / 2 + 7, SHARDS[i][0] if on else "尚未找到", 17, WHITE, 0.7 if on else 0.35, "r", 1.0)
            if hv and self.inp.click:
                g.audio.shard(i)
        X = 94 + W
        cl = g.story.d["clues"][::-1]
        c.panel(X, y, W, H, DARK, 0.66, CYAN, 0.4, (0, 26, 0, 0))
        c.text(X + 30, y + 44, f"线索  {len(cl)}/{len(CLUES)}", 28, CYAN, 1, "b")
        yy = y + 90
        a = int(self.scroll.get("cl", 0))
        if self.hit(X, y, W, H) and self.inp.wheel:
            a = min(max(0, a - self.inp.wheel), max(0, len(cl) - 3))
            self.scroll["cl"] = a
        if not cl:
            c.text(X + 30, yy, "还没有线索。去街上走走，和人说话。", 20, WHITE, 0.6)
        for k in cl[a:]:
            L = c.wrap(CLUES[k], 19, W - 90)
            if yy + 29 * len(L) > y + H - 20:
                break
            c.poly(X + 38, yy - 6, 4, 4, 0, CYAN, 1)
            for l in L:
                c.text(X + 54, yy, l, 19, WHITE, 0.9)
                yy += 29
            yy += 12

    def _tab3(self, c, y):
        g = self.g
        H = c.H - y - 70
        W = c.W - 128
        x0, z0, w, d = MAPBOX
        p = g.player.p
        sc = d / H * 0.84
        cx, cy = 64 + W * 0.40, y + H / 2
        mw = W * 0.80
        z = min(1.0, max(0.35, self.scroll.get("mz", 1.0) - self.inp.wheel * 0.08))
        self.scroll["mz"] = z
        sc *= z
        ox, oz = (p[0] * (1 - z), p[2] * (1 - z))
        g.hud._map_quad(c, g.hud.map, 64, y, mw, H, (ox - x0) / w, (oz - z0) / d, 0.0, sc)
        T = lambda q: (cx + (q[0] - ox) / sc, cy + (q[-1] - oz) / sc)
        ins = lambda X, Y: 74 < X < 54 + mw and y + 10 < Y < y + H - 10
        for a, zx0, zz0, zx1, zz1 in g.info["zones"]:
            X, Y = T(((zx0 + zx1) / 2, (zz0 + zz1) / 2))
            al = 1.0 if zx0 + zx1 < -100 else 0.0 if zx0 + zx1 < -60 else 0.5  # 哑巷两侧的店名往外排，互不重叠
            ins(X, Y) and c.text(X, Y, a, 17, CYAN, 0.9, "b", al)
        for t, q in (("弥音大道", (0, 88)), ("哑巷", (-46, 58)), ("静水横街", (62, 0)), ("旧高架", (0, -79))):
            X, Y = T(q)
            ins(X, Y) and c.text(X, Y, t, 18, WHITE, 0.75, "b", 0.5)
        for a, b in zip(g.hud.route, g.hud.route[1:]):
            (X, Y), (X2, Y2) = T(a), T(b)
            ins(X, Y) and ins(X2, Y2) and c.line(X, Y, X2, Y2, YEL, 0.8, 2)
        for t in g.things:
            X, Y = T(t.p)
            ins(X, Y) and c.rect(
                X - 2.5, Y - 2.5, 5, 5, GREEN if t.kind == "terminal" else MAG if t.kind == "vending" else WHITE, 0.8
            )
        for q, col, _, n in g.hud._marks():
            X, Y = T(q)
            if ins(X, Y):
                c.poly(X, Y, 5, 12, 0, col, 1)
                self.hit(X - 9, Y - 9, 18, 18) and c.text(
                    X, Y - 12, n.d["name"] if n.id in g.story.d["met"] else n.d["job"], 19, WHITE, 1, "b", 0.5
                )
        t = g.track_pos()
        if t is not None:
            X, Y = T(t)
            ins(X, Y) and c.poly(X, Y, 9, 4, 0, YEL, 1, 1.6, 0.5)
        X, Y = T(p)
        c.poly(X, Y, 10, 3, math.pi - g.player.yaw, WHITE, 1, 0, 0.5)
        X = 64 + mw + 34
        yy = y + 30
        c.text(X, yy, "图例", 24, YEL, 1, "b")
        yy += 44
        for col, n, k in (
            (WHITE, "你的位置", 3),
            (YEL, "未交谈", 12),
            (CYAN, "有未读分支", 12),
            (GREY, "已全部探索", 12),
            (GREEN, "信息终端", 0),
            (MAG, "自动售货机", 0),
            (YEL, "追踪目标", 4),
        ):
            (c.poly(X + 8, yy - 7, 6, k, math.pi if k == 3 else 0, col, 1) if k else c.rect(X + 4, yy - 11, 8, 8, col, 1))
            c.text(X + 28, yy, n, 19, WHITE, 0.85)
            yy += 34
        c.text(X, yy + 16, "滚轮缩放", 17, WHITE, 0.55)

    def _tab4(self, c, y):
        g = self.g
        L = g.story.d["log"]
        H = c.H - y - 70
        W = c.W - 128
        c.panel(64, y, W, H, DARK, 0.66, CYAN, 0.35, (0, 26, 0, 0))
        a = int(self.scroll.get("lg", 0))
        if self.inp.wheel or self.inp.keys & {"up", "down", "w", "s"}:
            a = min(
                max(
                    0, a + self.inp.wheel * 2 + (1 if self.inp.keys & {"up", "w"} else -1 if self.inp.keys & {"down", "s"} else 0)
                ),
                max(0, len(L) - 6),
            )
            self.scroll["lg"] = a
        if not L:
            c.text(104, y + 60, "还没有对话记录。", 22, WHITE, 0.6)
            return
        yy = y + H - 34
        c.text(64 + W - 30, y + 36, f"{len(L)} 条  滚轮翻阅", 17, WHITE, 0.5, "r", 1.0)
        for npc, who, t in reversed(L[: len(L) - a]):
            ln = c.wrap(t, 20, W - 330)
            hh = 30 * len(ln) + 6
            if yy - hh < y + 30:
                break
            yy -= hh
            d = g.crowd.by[npc].d
            me = who == "me"
            nm = "你" if me else "旁白" if who == "*" else d["name"]
            col = YEL if me else GREY if who == "*" else hexc(d["col"])
            c.text(104, yy + 24, nm, 19, col, 1, "b")
            [c.text(300, yy + 24 + 30 * i, l, 20, WHITE, 0.72 if who == "*" else 0.95) for i, l in enumerate(ln)]

    def _tab5(self, c, y):
        g = self.g
        E = list(ENDINGS)
        W = (c.W - 128 - 60) / 4
        H = c.H - y - 120
        seen = set(g.store.profile["endings"]) | set(g.story.d["seen_end"])
        hint = {
            "return": "去广场，把它交还给沈听。",
            "air": "声片达到八片后，去找阿零拿钥匙。",
            "sell": "米娅的报价，声片达到五片后可以听到。",
            "duet": "学会一句手语，让欧文吹完那段过门，再替「听」问一句话。",
        }
        for i, k in enumerate(E):
            x = 64 + i * (W + 20)
            on = k in seen
            col = (CYAN, YEL, GREY, MAG)[i]
            c.panel(x, y, W, H, DARK, 0.72, col, 0.8 if on else 0.25, (0, 26, 0, 26))
            c.text(x + 26, y + 46, f"结局 {i + 1}", 18, col, 1, "b", sp=2)
            c.text(x + 26, y + 96, ENDINGS[k][0] if on else "未解锁", 36, WHITE if on else GREY, 1, "b")
            c.para(
                x + 26,
                y + 146,
                ENDINGS[k][1] if on else "提示：" + hint[k],
                19,
                W - 50,
                WHITE,
                0.88 if on else 0.6,
                lh=1.75,
                maxl=int((H - 170) / 33),
            )
        c.text(
            66, y + H + 40, "结局记录跨存档保留。每次做最终选择前会自动写入“终局之前”存档，可以回去走另一条路。", 19, WHITE, 0.65
        )

    # ---------------------------------------------------------------- 终端
    def _term(self, c):
        t, pg = TERMINALS[self.term]
        n = len(pg)
        I = self.inp
        d = (
            (I.keys & {"right", "d", "f", "space", "return"} != set())
            - (I.keys & {"left", "a"} != set())
            + (1 if I.click else 0)
            - I.wheel
        )
        if d:
            self.page = (self.page + d) % n
            self.t = 0.2
            self.g.audio.ui("move")
        w, h = 1000, 600
        x, y = (c.W - w) / 2, (c.H - h) / 2
        u = ease(self.t / 0.35)
        c.rect(0, 0, c.W, c.H, (0, 0, 0), 0.45 * u)
        c.panel(x, y, w, h, (0.01, 0.05, 0.06), 0.90 * u, CYAN, 0.9 * u, (0, 34, 0, 34), 1.8, 2.2)
        c.text(x + 40, y + 52, t, 23, CYAN, u, "b", sp=1)
        c.text(x + w - 40, y + 52, f"{self.page + 1} / {n}", 20, CYAN, u, "j", 1.0)
        c.rect(x + 40, y + 68, w - 80, 1.4, CYAN, 0.7 * u)
        a, b = pg[self.page]
        c.text(x + 40, y + 134, a, 36, WHITE, u, "b")
        c.para(x + 40, y + 200, b, 26, w - 90, (0.80, 1.0, 0.98), u, lh=1.8, n=int(self.t * 90))
        c.text(x + 40, y + h - 34, "左右键 / 点击 翻页    Esc 关闭", 18, WHITE, 0.6 * u)
