"""游戏主体：把模拟、剧情、镜头、渲染、界面、音频串成一个可步进的对象。窗口版（main.py）与离屏录制/测试共用同一套代码"""

import json, math, os, random, time
import numpy as np
from PIL import Image
from engine.core.mathx import norm, perspective, view_dir, yaw_pitch_dir
from engine.gfx.renderer import Renderer, Scene, Camera, QUALITY
from engine.physics.world import World, obb
from engine.ui.canvas import Canvas, YEL, CYAN, MAG, RED, WHITE, GREEN
from game.cast import CAST
from game.crowd import Crowd
from game.hud import Hud, area_of, ease
from game.menus import Menus
from game.nav import Nav
from game.player import Player, EYE
from game.stage import Stage
from game.story import Story, QUESTS, SHARDS, CLUES, ENDINGS, LAST
from game.talk import Talk
from game.things import ROOT, build, CLUE_OF, TEXT_OF, DRINKS, EVENTS, AFTER, Store
from game.traffic import Traffic

STEP = 1 / 30
START = ((-10.9, 0.15, 27.5), 0.16)
CLOCK0 = 21.62
CLOCK_K = 6 / 3600
TIERS = ["低", "中", "高", "极致"]


def auto_tier(ctx):
    """按显卡型号给出起始画质档，运行中再由 adapt() 按实测帧时间调整"""
    n = ctx.info["GL_RENDERER"].lower()
    return (
        "低"
        if any(k in n for k in ("llvmpipe", "softpipe", "swiftshader", "basic render", "gdi"))
        else "中" if "intel" in n and "arc" not in n else "高"
    )


def city_sounds():
    """固定声源位置：(通风口/蒸汽, 会闪烁的霓虹)"""
    d = json.load(open(os.path.join(ROOT, "assets", "world", "city.json"), encoding="utf-8"))
    return [e["p"] for e in d["emitters"] if e["kind"] == "steam"], [
        l[:3] for l in d["lights"] if l[13] > 0 or (l[14] > 0 and l[1] < 5)
    ]


class Inp:
    """一帧输入。keys 为本帧刚按下的键名"""

    def __init__(
        self, fx=0.0, fz=0.0, run=False, dx=0.0, dy=0.0, keys=(), mouse=(0, 0), moved=False, click=False, down=False, wheel=0
    ):
        self.fx, self.fz, self.run, self.dx, self.dy, self.keys, self.mouse, self.moved, self.click, self.down, self.wheel = (
            fx,
            fz,
            run,
            dx,
            dy,
            set(keys),
            mouse,
            moved,
            click,
            down,
            wheel,
        )


class Ending:
    """结局演出：实时渲染的镜头组 + 旁白字幕"""

    SHOTS = {
        "plaza": ((31.6, 1.75, 31.4), (36.0, 2.0, 26.0), 40, (0.25, 0.02, -0.1)),
        "plaza2": ((39.6, 1.2, 29.2), (36.0, 1.95, 26.0), 34, (-0.12, 0.03, 0.10)),
        "avenue": ((3.4, 1.5, 58.0), (-0.5, 7.0, -20.0), 58, (0, 0.10, -0.5)),
        "alley": ((-46.4, 1.6, -58.0), (-46.0, 2.4, -10.0), 46, (0, 0.02, 0.5)),
        "noodle": ((-49.0, 1.62, -16.6), (-52.2, 1.25, -18.9), 40, (-0.03, 0, -0.05)),
        "sky": ((-2.0, 24.0, 60.0), (4.0, 14.0, -60.0), 62, (0, 0.3, -0.8)),
        "tower": ((9.5, 1.5, 20.0), (2.0, 30.0, -60.0), 60, (-0.1, 0.05, 0)),
    }
    PLAN = {
        "return": ("noodle", "alley", "avenue", "tower"),
        "air": ("tower", "avenue", "alley", "plaza"),
        "sell": ("sky", "plaza", "tower", "avenue"),
        "duet": ("plaza2", "plaza", "avenue", "alley"),
    }

    def __init__(self, g, kind):
        self.g, self.kind, self.t = g, kind, 0.0
        tx = [x + "。" for x in ENDINGS[kind][1].split("。") if x]
        n = len(self.PLAN[kind])
        self.pages = [""] * n
        for i, x in enumerate(tx):
            self.pages[min(n - 1, i * n // len(tx))] += x
        self.len = [max(8.0, len(p) * 0.17 + 2.4) for p in self.pages]
        self.k = 0
        self.u = 0.0
        self.done = False
        g.audio.song(kind)

    def update(self, dt, inp):
        self.t += dt
        self.u += dt
        if self.k < len(self.pages) and (
            self.u > self.len[self.k] or (inp.keys & {"space", "return", "f"} or inp.click) and self.u > 1.2
        ):
            self.k += 1
            self.u = 0.0
            self.g.sc.cut = True
        if self.k >= len(self.pages):
            self.done = True

    def camera(self):
        k = min(self.k, len(self.pages) - 1)
        e, a, fov, d = self.SHOTS[self.PLAN[self.kind][k]]
        e = np.array(e) + np.array(d) * self.u * 0.35
        return e, norm(np.array(a) - e), math.radians(fov)

    def draw(self, c):
        c.rect(0, 0, c.W, 96, (0, 0, 0), 1)
        c.rect(0, c.H - 96, c.W, 96, (0, 0, 0), 1)
        k = min(self.k, len(self.pages) - 1)
        L = self.len[k]
        a = min(1, self.u / 0.8) * min(1, max(0, (L - self.u) / 0.8))
        c.rect(0, 0, c.W, c.H, (0, 0, 0), 1 - min(1, self.u / 0.7) * min(1, max(0, (L - self.u) / 0.6)))
        if self.k == 0 and self.u < 4.5:
            q = min(1, self.u) * min(1, 4.5 - self.u)
            c.text(c.W / 2, 210, "结局", 22, YEL, q, "b", 0.5, 10)
            c.text(c.W / 2, 280, ENDINGS[self.kind][0], 66, WHITE, q, "s", 0.5, 14)
        W = c.wrap(self.pages[k], 29, 1080, "s")
        y = c.H - 150 - 46 * (len(W) - 1)
        self.g.hud.shade(c, y - 150, c.H - 96, 0.7 * a)
        n = int(self.u * 11)
        for l in W:
            c.text(c.W / 2, y, l, 29, (0.90, 0.95, 1.0), a, "s", 0.5, n=max(0, n))
            n -= len(l)
            y += 46


class Game:
    """整局游戏：step 推进世界，draw 画一帧"""

    INTRO = [
        "2091 年。雾港，第七区。",
        "七年前的一个晚上，全城忽然没有了声音。",
        "后来每个人都领到一副面具，用别人的嗓子说话。",
        "你替人收集剩下的真声。今晚的委托只有一句：找到《雨停之前》。",
    ]

    def __init__(
        self, ctx, size, store=None, audio=None, target=None, quality=None, seed=7, progress=lambda *_: None, canvas=None
    ):
        self.ctx, self.size, self.target = ctx, tuple(size), target
        self.store = store or Store()
        self.set = self.store.settings
        self.auto_q = quality is None and self.set["quality"] == "自动"
        q = quality or (auto_tier(ctx) if self.auto_q else self.set["quality"])
        self.r = Renderer(ctx, size, q, target, progress)
        self.info = self.r.assets.info
        self.world = World(self.info)
        self.seed = seed
        self.nav = Nav()
        self.cv = canvas or Canvas(ctx)
        self.story = Story()
        if audio is None:
            from engine.audio.audio import NullAudio

            audio = NullAudio()
        self.audio = audio
        self.things = build(self.info)
        self.sc = Scene()
        self.cam = Camera()
        self.t = self.sdt = 0.0
        self.inp = Inp()
        self.new_q = None
        self.shot = None
        self.thumb_q = set()
        self.fps = 60.0
        self.real = 1 / 60
        self.on_window = lambda k: None
        self.running = True
        self.started = False
        self._sim()
        self.hud = Hud(self)
        self.menus = Menus(self)
        self.to_title(False)

    # ---------------------------------------------------------------- 会话
    def _sim(self):
        self.traffic = Traffic(self.seed)
        self.crowd = Crowd(
            self.world,
            self.nav,
            {c: self.r.assets.char(c) for c in CAST},
            {k: dict(v) for k, v in CAST.items()},
            self.info,
            self.traffic,
            self.seed,
        )
        self.stage = Stage(self.r, self.info, self.crowd, self.traffic)
        self.player = Player(self.world, *START)
        self.acc = 0.0
        self.rnd = random.Random(self.seed)
        self.clock = CLOCK0
        self.day = 1
        self.played = 0.0
        self.tracked = "main"
        self.target_ = self.target
        self.target = None
        self.talk = None
        self.ending = None
        self.dip = 9.0
        self.intro = None
        self.fade = 0.0
        self.autot = 0.0
        self.pend = []
        self.reader = None
        self.rain_k = 1.0
        self.stage_scan = None
        self.last_bark = 0.0
        self.fbo = self.target_
        self._snap()

    def _fresh(self):
        fbo = self.fbo
        self.target = fbo
        self._sim()
        self.hud.g = self
        self.hud.toasts, self.hud.barks, self.hud.area, self.hud.route, self.hud.hint = [], {}, None, [], 0.0
        self.story.new()

    def new_game(self):
        self.store.profile["plays"] += 1
        self.store.save_profile()
        self._fresh()
        self.menus.clear()
        self.mode = "play"
        self.started = True
        self.intro = 0.0
        self.sc.cut = True
        self.r.expo = None
        self.audio.music("street")

    def to_title(self, save=True):
        if save and self.started and self.mode != "ending":
            self.save("auto")
        self.mode = "title"
        self.menus.clear()
        self.menus.stack = ["title"]
        self.menus.t = 0.0
        self.menus.slots = None
        self.talk = None
        self.ending = None
        self.tt = 0.0
        self.sc.cut = True
        self.audio.music("title")

    def quit(self):
        if self.started and self.mode == "play":
            self.save("auto")
        self.running = False

    def state(self):
        c = self.crowd
        return dict(
            story=self.story.d,
            player=[*map(float, self.player.p), self.player.yaw, self.player.pitch, self.player.dist],
            clock=self.clock,
            day=self.day,
            played=self.played,
            tracked=self.tracked,
            seed=self.seed,
            rnd=self.traffic.t,
            npc={n.id: [int(n.plan), *map(float, c.rig.pos[n.i]), float(c.rig.yaw[n.i]), n.state] for n in c.n},
            info=dict(
                area=area_of(self.info, self.player.p),
                shards=len(self.story.d["shards"]),
                branches=self.story.stats()["branches"],
            ),
        )

    def save(self, slot):
        """缩略图取不含界面的场景画面：菜单里用打开菜单那一刻的，其余在下一帧渲染后补写"""
        self.store.save(slot, self.state(), self.shot)
        self.saved_t = self.t
        if self.shot is None:
            self.thumb_q.add(slot)

    def load(self, slot):
        d = self.store.load(slot)
        if not d:
            self.hud.toast("读取失败", "存档不存在或已损坏", "", RED)
            return False
        self._fresh()
        self.story.restore(d["story"])
        p = d["player"]
        self.player.p[:] = p[:3]
        self.player.eye_y = p[1] + EYE
        self.player.yaw, self.player.pitch, self.player.dist = p[3:6]
        self.clock, self.day, self.played, self.tracked = d["clock"], d["day"], d["played"], d["tracked"]
        self.traffic.t = d["rnd"]
        for f in self.story.d["flags"]:
            if f in EVENTS:
                [self.crowd.set_plan(k, v, True) for k, v in EVENTS[f][1].items()]
        for cid, q in d["npc"].items():
            self.crowd.restore(cid, q)
        self._after()
        self._snap()
        self.menus.clear()
        self.mode = "play"
        self.started = True
        self.sc.cut = True
        self.r.expo = None
        self.audio.music("street")
        self.hud.toast("读取完成", f"{d['stamp']}  {d['info']['area']}", "", GREEN, 3.0)
        return True

    def _after(self):
        """结局对街区的长期影响"""
        e = self.story.d["ending"]
        self.stage.ting = e != "sell"
        self.rain_t = 0.0 if e == "duet" else 1.0
        self.rain_k = self.rain_t
        for k, v in AFTER.get(e, {}).items():
            n = self.crowd.by[k]
            n.d = dict(n.d, barks=list(v))

    def apply_setting(self, k, v):
        self.set[k] = v
        if k == "quality":
            self.auto_q = v == "自动"
            self.new_q = auto_tier(self.ctx) if v == "自动" else v  # 界面绘制途中不能重建贴图，留到下一帧开头
        elif k == "dynres" and not v:
            self.r.dyn = 1.0
        elif k in ("master", "music", "sfx", "ambient"):
            self.audio.volumes(self.set)
        elif k in ("fullscreen", "resolution", "vsync"):
            self.on_window(k)
        self.store.save_settings()

    # ---------------------------------------------------------------- 剧情回调
    def on_met(self, cid):
        p = self.store.profile
        if cid not in p["met"]:
            p["met"].append(cid)

    def _story_events(self):
        for e in self.story.events:
            k = e[0]
            if k == "shard":
                i = e[1]
                self.stage.shard_fx = dict(t=0.0, d=6.5)
                self.audio.shard(i)
                self.hud.toast(f"声片 {len(self.story.d['shards'])}/12", SHARDS[i][0], f"“{SHARDS[i][1]}”", YEL, 8.0)
                self.hud.flash = 1.0
            elif k == "clue":
                self.hud.toast("新线索", "已收录到档案", CLUES[e[1]], CYAN)
                self.audio.ui("clue")
            elif k == "quest":
                q = QUESTS[e[1]]
                self.hud.toast(
                    "任务更新" if e[2] > 1 or e[1] == "main" else "发现支线", q[0], q[2][e[2]], YEL if q[1] == "主线" else MAG
                )
                self.audio.ui("quest")
                self.hud.rt = 0.0
                self.tracked = (
                    e[1]
                    if self.tracked not in self.story.d["quests"] or self.story.d["quests"][self.tracked] >= LAST[self.tracked]
                    else self.tracked
                )
            elif k == "done":
                self.hud.toast("任务完成", QUESTS[e[1]][0], "", GREEN, 7.0)
                self.audio.ui("done")
                self.hud.rt = 0.0
                if self.tracked == e[1]:
                    self.tracked = "main"
            elif k == "ending":
                self.pend.append(("ending", e[1]))
        self.story.events.clear()
        for f in self.story.d["flags"]:
            if f in EVENTS and f not in self.story.d.setdefault("events", []):
                self.story.d["events"].append(f)
                self.pend.append(("event", f))

    def _flush_pend(self):
        """对话结束后才执行：特殊事件与结局"""
        for k, v in self.pend:
            if k == "event":
                t, pl = EVENTS[v]
                self.hud.toast("街区变化", t, "", MAG, 7.0)
                [self.crowd.set_plan(n, p) for n, p in pl.items()]
            elif k == "ending":
                self._start_ending(v)
        self.pend.clear()

    def _start_ending(self, k):
        self.mode = "ending"
        self._after()
        if k == "duet":
            self.crowd.set_plan("shen_mo", [("holo_view:1", "idle", (999, 999))], True)
            self.crowd.set_plan("owen", [("holo_view:2", "sax", (999, 999))], True)
            self.stage.duet = 1.0
            self._snap()
            self.rain_k = 1.0
        self.ending = Ending(self, k)
        p = self.store.profile
        p["endings"] = sorted(set(p["endings"]) | {k})
        self.store.save_profile()
        self.sc.cut = True

    # ---------------------------------------------------------------- 查询
    def clock_text(self):
        h = self.clock % 24
        return f"{int(h):02d}:{int(h % 1 * 60):02d}"

    def weather_text(self):
        r = self.rain_k
        return "雨停了" if r < 0.05 else "小雨" if r < 0.6 else "中雨" if r < 1.0 else "大雨"

    def track_ids(self):
        return self.story.targets(self.tracked)

    def track_npc(self):
        t = [self.crowd.by[k] for k in self.track_ids() if k in self.crowd.by]
        return min(t, key=lambda n: math.dist(self.crowd.rig.pos[n.i], self.player.p)) if t else None

    def track_pos(self):
        n = self.track_npc()
        return None if n is None else self.crowd.rig.pos[n.i]

    def track_name(self):
        n = self.track_npc()
        return "" if n is None else n.d["name"] if n.id in self.story.d["met"] else n.d["job"]

    def project(self, p):
        """世界坐标 → 虚拟屏幕坐标；在镜头后方返回 None"""
        q = self.vp @ np.array([*p, 1.0])
        if q[3] < 0.15:
            return None
        x, y = q[0] / q[3], q[1] / q[3]
        return None if abs(x) > 1.15 or abs(y) > 1.15 else ((x * 0.5 + 0.5) * self.cv.W, (0.5 - y * 0.5) * self.cv.H)

    # ---------------------------------------------------------------- 逻辑步
    def _snap(self):
        r = self.crowd.rig
        self.prev = (
            [np.array(a) for a in (r.pos, r.yaw, r.bones, r.morph, r.P, r.G)]
            if hasattr(r, "bones") and r.bones is not None
            else None
        )

    def _advance(self, dt, player=True):
        """人群固定 30 Hz（渲染时插值），车流每帧更新"""
        P = self.crowd.rig.pos
        st = P[P[:, 1] > -1][:, [0, 2]]
        if player and self.player.p[1] > -1:
            st = np.vstack([st, self.player.p[[0, 2]]])
        self.traffic.update(dt, st)
        self.acc += dt
        while self.acc >= STEP - 1e-7:
            self._snap()
            self.crowd.update(STEP, self.player.p if player else None, self.player.v if player else None)
            self.acc -= STEP
            self._crowd_events()

    def _crowd_events(self):
        for k, n in self.crowd.events:
            if k == "bump":
                self.crowd.act[n.i].gesture("refuse")
                self.hud.say(
                    n, self.rnd.choice(["看路。", "慢点！", "……小心。", "哎。"]) if n.id != "shen_mo" else "（她侧身让开了。）"
                )
                self.audio.play("bump", self.crowd.rig.pos[n.i], 0.5)

    def _barks(self):
        if self.t - self.last_bark < 5.0:
            return
        for n in self.crowd.n:
            d = math.dist(self.crowd.rig.pos[n.i], self.player.p)
            if (
                d < 5.5
                and self.t - n.barked > 48
                and n.d["barks"]
                and n.__dict__.get("vis", 0) > 0.7
                and n.state != "talk"
                and not (n.id == "ting" and not self.stage.ting)
            ):
                n.barked = self.t
                self.last_bark = self.t
                b = self.rnd.choice(n.d["barks"])
                self.hud.say(n, b)
                break

    def _targets(self, dt):
        """交互检测：距离 + 视线夹角 + 遮挡"""
        e = self.player.eye(0.0)
        f = self.player.fwd()
        best, bs = None, 9.0
        k = int(self.t * 60)
        for n in self.crowd.n:
            h = self.crowd.rig.head(n.i)
            d = h - e
            L = np.linalg.norm(d)
            if L < 27 and (k + n.i) % 12 == 0 or not hasattr(n, "see"):
                n.see = L < 27 and self.world.los(e, h)
            n.vis = n.__dict__.get("vis", 0.0) + ((1.0 if n.see and L < 27 else 0.0) - n.__dict__.get("vis", 0.0)) * min(
                1, dt * 7
            )
            if L > (3.3 if n.id != "ting" else 4.6) or (n.id == "ting" and not self.stage.ting):
                continue
            a = math.acos(max(-1, min(1, float(d @ f) / L)))
            if a < 0.55 and a * 1.4 + L * 0.16 < bs and self.world.los(e, h, 0.5):
                best, bs = n, a * 1.4 + L * 0.16
        for q in self.things:
            d = q.p - e
            L = np.linalg.norm(d)
            if L > q.r + 0.4:
                continue
            a = math.acos(max(-1, min(1, float(d @ f) / L)))
            if a < 0.50 and a * 1.4 + L * 0.22 + 0.12 < bs:
                best, bs = q, a * 1.4 + L * 0.22 + 0.12
        self.target = best

    def _use(self, q):
        d = self.story.d
        if q.kind == "terminal":
            self.menus.term, self.menus.page = q.i, 0
            self.menus.open("term")
            q.i == 1 and self.story.apply(["clue:world_board"], "")
        elif q.kind == "vending":
            used = d.setdefault("vend", {})
            n = used.get(str(q.i), 0)
            used[str(q.i)] = n + 1
            nm, tx = DRINKS[(q.i * 3 + n) % len(DRINKS)]
            self.stage.vglow[q.i] = 1.0
            self.audio.play("vend", q.p, 1.0)
            self.hud.toast(q.name, nm, tx if n < 3 else "屏幕上闪了一行小字：“你又来了。这罐不收钱。”", YEL)
        else:
            c = CLUE_OF[q.kind]
            t, x = TEXT_OF[q.kind]
            self.reader = [0.0, t, x]
            self.audio.ui("open")
            self.story.apply(["clue:" + c], "")
            if q.kind == "phone":
                self.audio.play("phone", q.p, 0.8)
        self._story_events()

    def step(self, dt, inp):
        """推进一帧逻辑"""
        self.t += dt
        self.inp = inp
        self.sdt = dt
        m = self.menus
        paused = m.top in ("pause", "panel", "settings", "save", "load", "about", "ends", "term") and self.mode != "title"
        if self.mode == "title":
            self.tt += dt
            self._advance(dt, False)
        elif paused:
            pass
        else:
            if self.mode == "play":
                self._play(dt, inp)
            elif self.mode == "talk":
                self._advance(dt)
                T = self.talk
                if "escape" in inp.keys:
                    T.abort()
                    inp.keys.discard("escape")
                T.update(dt, inp)
                self._story_events()
                if T.over:
                    self._end_talk()
            elif self.mode == "ending":
                self._advance(dt, False)
                self.ending.update(dt, inp)
                if self.ending.done:
                    self.mode = "play"
                    k = self.ending.kind
                    self.ending = None
                    self.fade = 1.0
                    self.sc.cut = True
                    self.save("auto")
                    self.audio.music("street")
                    self.hud.toast(
                        "结局已收录", ENDINGS[k][0], "可以继续在街上走走，或从“终局之前”存档尝试另一种选择。", YEL, 10.0
                    )
            self.clock += dt * CLOCK_K if self.mode != "ending" else 0
            if self.clock >= 29.5:
                self.clock = 20.0
                self.day += 1
            if (self.clock % 24 - 22.1167) * (self.clock % 24 - dt * CLOCK_K - 22.1167) <= 0 and self.mode != "ending":
                self.dip = 0.0
                self.audio.play("dip", None, 1.0)
            self.played += dt
            self.autot += dt
        self.dip += dt
        tr = getattr(self, "rain_t", 1.0)
        wave = 0.82 + 0.30 * math.sin(self.t * 0.021 + 1) + 0.16 * math.sin(self.t * 0.053)
        g = tr * wave if self.mode != "title" else 1.0
        self.rain_k += (g - self.rain_k) * (1 - math.exp(-dt * (0.12 if self.mode == "ending" else 0.4)))
        self.fade = max(0.0, self.fade - dt / 1.6)
        self.hud.update(dt if not paused else 0.0)
        self._audio(dt, paused)

    def _play(self, dt, inp):
        p = self.player
        if self.intro is not None:
            self.intro += dt
            self._advance(dt)
            if (
                self.intro > len(self.INTRO) * 3.3
                or (inp.keys & {"space", "return", "f", "escape"} or inp.click)
                and self.intro > 0.5
            ):
                self.intro = None
                self.fade = 1.0
                self.save("auto")
                self.hud.toast("主线", "雨停之前", "去哑巷的听雨面馆，找林阿婆。小地图上的黄点是路线。", YEL, 9.0)
            return
        if self.reader:
            self.reader[0] += dt
            self._advance(dt)
            if self.reader[0] > 0.4 and (inp.keys & {"f", "space", "return", "escape"} or inp.click):
                self.reader = None
                self.audio.ui("back")
            return
        if "escape" in inp.keys:
            self.menus.open("pause")
            inp.keys.clear()
            return
        if "tab" in inp.keys:
            self.menus.open("panel")
            inp.keys.clear()
            return
        k = 0.0021 * self.set["sens"]
        p.look(inp.dx, inp.dy * (-1 if self.set["invert"] else 1), k)
        r = self.crowd.rig
        near = np.nonzero((np.abs(r.pos[:, 0] - p.p[0]) < 3) & (np.abs(r.pos[:, 2] - p.p[2]) < 3) & self.crowd.free)[0]
        dyn = (
            [b for b in self.traffic.box if abs(b[0][0] - p.p[0]) < 6 and abs(b[0][1] - p.p[2]) < 6]
            + [
                obb(r.pos[i, 0], r.pos[i, 2], 0.20 * r.width[i], 0.13, r.yaw[i], r.pos[i, 1], r.pos[i, 1] + 1.8)
                for i in near
                if r.sit[i] < 0.5
            ]
            + [obb(-9.45, -79.4, 2.05, 0.3, 0.0, 0.0, 0.7)]
        )
        p.update(dt, inp.fx, inp.fz, inp.run, dyn)
        self._advance(dt)
        self._targets(dt)
        self._barks()
        for q, v in p.steps:
            self.audio.step(q, v, self._surface(q))
        if "t" in inp.keys:
            a = [q for q, v in self.story.d["quests"].items() if v < LAST[q]]
            self.tracked = a[(a.index(self.tracked) + 1) % len(a)] if self.tracked in a else "main"
            self.hud.rt = 0.0
            self.audio.ui("move")
        if inp.keys & {"f"} and self.target is not None:
            self.begin(self.target)
        if self.autot > 180:
            self.autot = 0.0
            self.save("auto")

    def begin(self, t):
        """与人物或物件互动"""
        if hasattr(t, "d"):
            if t.id == "ting" and len(self.story.d["shards"]) >= 12 and not self.story.d["ending"]:
                self.save("final")
            self.talk = Talk(self, t)
            self.mode = "talk"
            self.target = None
            self.audio.ui("talk")
            self.audio.duck(True)
            self.hud.barks.pop(t.i, None)
        else:
            self._use(t)

    def _end_talk(self):
        r = self.crowd.rig
        h = r.head(self.talk.n.i)
        e = self.player.eye(0.0)
        d = h - e
        self.player.yaw = math.atan2(d[0], -d[2])
        self.player.pitch = max(-0.35, min(0.35, math.atan2(d[1], math.hypot(d[0], d[2])) * 0.6))
        self.talk = None
        self.mode = "play"
        self.audio.duck(False)
        self._flush_pend()
        if self.mode == "play":
            self.save("auto")

    def _surface(self, p):
        return (
            "tunnel"
            if p[1] < -1
            else (
                "in"
                if area_of(self.info, p) in ("方圆便利", "老K义体诊所", "莫记当铺", "听雨面馆", "SUA INK", "周野改装", "蓝时酒吧")
                else "wet"
            )
        )

    # ---------------------------------------------------------------- 相机
    TITLE = [
        ((2.6, 1.5, 34.0), (0.4, 5.4, -30.0), 56, (0, 0.03, -0.55)),
        ((-46.2, 1.55, -62.0), (-46.0, 2.3, -10.0), 50, (0.02, 0, 0.5)),
        ((25.5, 1.9, 37.0), (37.0, 3.2, 22.0), 52, (0.35, 0.03, -0.22)),
        ((-6.5, 2.2, -16.0), (3.0, 6.5, 40.0), 58, (0.12, 0.06, 0.45)),
    ]

    def _camera(self):
        self.look_fov = math.radians(self.set["fov"])
        cut = False
        if self.mode == "title":
            u = self.tt / 13
            k = int(u) % len(self.TITLE)
            e, a, f, d = self.TITLE[k]
            x = (u % 1) * 13
            e = np.array(e) + np.array(d) * x
            cut = k != getattr(self, "_tk", None)
            self._tk = k
            self.tf = 1 - min(1, x / 1.1) * min(1, (13 - x) / 1.1)
            return e, norm(np.array(a) - e), math.radians(f), 0.0, cut
        if self.mode == "ending" and self.ending:
            return (*self.ending.camera(), 0.0, False)
        b = self.set["bob"]
        p = self.player
        e, f, fov = p.eye(b), p.fwd(), 2 * math.atan(math.tan(self.look_fov / 2) * (1 + 0.07 * p.fov))
        fy = fov * 0.78
        if self.mode == "talk" and self.talk:
            self.view0 = getattr(self, "view0", None)
            e, f, fy = self.talk.camera(e, f, fy)
        return e, f, fy, p.roll(b), False

    def _lerp(self):
        """渲染插值：把上一逻辑步与当前步混合，返回还原函数"""
        r = self.crowd.rig
        if self.prev is None:
            return lambda: None
        k = min(1.0, self.acc / STEP)
        cur = (r.pos, r.yaw, r.bones, r.morph, r.P, r.G)
        m = [a + (b - a) * k for a, b in zip(self.prev, cur)]
        m[1] = self.prev[1] + ((cur[1] - self.prev[1] + math.pi) % (2 * math.pi) - math.pi) * k
        jump = np.abs(cur[0] - self.prev[0]).max(1) > 1.0
        [m[j].__setitem__(jump, cur[j][jump]) for j in range(6)]
        r.pos, r.yaw, r.bones, r.morph, r.P, r.G = m

        def back():
            r.pos, r.yaw, r.bones, r.morph, r.P, r.G = cur

        return back

    # ---------------------------------------------------------------- 绘制
    def draw(self, target=None):
        tg = target or self.fbo
        back = self._prepare()
        self.r.render(self.cam, self.sc, tg)
        self.sc.cut = False
        back()
        m = self.menus.top
        if self.mode == "play" and (self.thumb_q or m and self.shot is None):
            im = self._thumb(tg)
            [self.store.save_thumb(k, im) for k in self.thumb_q]
            self.thumb_q.clear()
            self.shot = im if m else None
        elif not m:
            self.shot = None
        self._ui(tg)

    def _prepare(self):
        """相机与本帧场景数据；返回撤销插值的函数"""
        if self.new_q:
            self.r.set_quality(self.new_q)
            self.r.dyn = 1.0
            self.new_q = None
            self.sc.cut = True
        back = self._lerp()
        sc = self.sc
        e, f, fov, roll, cut = self._camera()
        sc.cut = sc.cut or cut
        self.cam = cam = Camera(e, f, fov, roll=roll)
        W, H = self.size
        self.vp = perspective(fov, W / H, 0.08, 1400.0) @ view_dir(e, f, roll=roll)
        self.stage.power = p = (
            1 - 0.75 * math.exp(-(((self.dip - 0.25) / 0.16) ** 2)) - 0.35 * math.exp(-(((self.dip - 0.62) / 0.06) ** 2))
        )
        sc.scan = self.stage_scan if self.mode == "talk" else None
        sc.pulse = (
            self.talk.a.mouth
            if self.talk and self.talk.id == "ting"
            else 0.5 + 0.5 * math.sin(self.t * 2) if self.mode == "ending" else 0.0
        )
        self.stage.compose(sc, cam, self.t, self.sdt, self.player, self.talk)
        sc.rain = max(0.0, self.rain_k) * self.set["rain"]
        sc.wet = 1.0 if self.rain_k > 0.05 else 0.75
        sc.expo = self.set["bright"] * max(0.12, p)
        sc.dof = (3.0, 1.0, 0.0, 0.0)
        sc.fade = (0, 0, 0, 0)
        sc.glitch = max(0.0, 0.55 * self.hud.flash, 0.8 * (1 - p))
        sc.wind = (0.35 + 0.15 * math.sin(self.t * 0.3), 0.15)
        sc.wb = (1.0, 1.0, 1.0)
        sc.focus = self.crowd.rig.head(self.talk.n.i) if self.talk and self.talk.mix > 0.5 else None
        if self.talk:
            z, k = self.talk.dof(e)
            sc.dof = (z, 0.28 + z * 0.10, 15.0, k)
            h = self.crowd.rig.head(self.talk.n.i)
            rr = norm(np.cross(f, (0, 1, 0)))
            q = 0 if self.talk.id == "ting" else k
            gain, expo, wb = self.meter(h)
            sc.key = (h - f * 1.1 + rr * 0.75 + (0, 0.55, 0), np.array([1.02, 0.98, 1.10]) * 0.34 * q * gain)
            if self.talk.id != "ting":
                sc.expo *= 1 + (expo - 1) * k
                sc.wb = tuple(1 + (wb - 1) * k)
        return back

    def meter(self, h):
        """对脸测光：返回补光强度、曝光倍率、白平衡。脸已经够亮就收光，单色光下轻度校正，保证肤色与五官可读"""
        c = np.maximum(self.stage._light_at(h), 1e-3)
        e = self.r.expo or 1.0
        m = (
            float(c @ (0.2126, 0.7152, 0.0722)) * e * self.talk.n.d.get("shade", 1.0)
        )  # 曝光后的面部受光，0.2 左右最合适；shade 为帽檐遮光
        gain = (0.55 + 1.9 * (1 - c.min() / c.max()) ** 2) / max(0.35, min(2.2, 1.4 / e))
        wb = np.clip((c.mean() / c) ** 0.3, 0.8, 1.3)
        return gain * min(1.0, max(0.4, 0.24 / m)), min(1.15, max(0.6, (0.2 / m) ** 0.6)), wb / (wb @ (0.2126, 0.7152, 0.0722))

    def _ui(self, tg):
        c = self.cv
        tg.use()
        self.ctx.viewport = (0, 0, *self.size)
        c.begin(self.size, self.t, self.r.bl[2][0], (self.r.expo or 1.0) * 0.12)
        m = self.menus
        if self.mode == "title" and self.tf > 0:
            c.rect(0, 0, c.W, c.H, (0.008, 0.012, 0.024), self.tf)
        if self.mode == "play" and self.intro is None:
            if not self.reader and m.top not in ("pause", "panel", "settings", "save", "load"):
                self.hud.draw(c)
                c.alpha = 1.0
            if self.reader:
                self._reader(c)
        elif self.mode == "talk":
            k = self.talk.mix if self.talk.phase in ("enter", "exit") else 1.0
            k < 0.5 and self.hud.draw(c, 1 - k * 2)
            c.alpha = 1.0
            self.hud.dialog(c, self.talk, self.inp)
            self.talk and self.talk.phase in ("line", "choice") and self.hud._toasts(c)
        elif self.mode == "ending" and self.ending:
            self.ending.draw(c)
        if self.mode == "play" and self.intro is not None:
            self._intro(c)
        if not m.top:
            self.hud.lyric(c, dict(ending=172, talk=150).get(self.mode, 320))
        if self.fade > 0:
            c.rect(0, 0, c.W, c.H, (0, 0, 0), self.fade)
        if m.top:
            m.frame(c, self.inp, self.sdt)
            self.hud.lyric(c, c.H - 34)
        c.flush()

    def _intro(self, c):
        c.rect(0, 0, c.W, c.H, (0, 0, 0), 1.0)
        k = min(len(self.INTRO) - 1, int(self.intro / 3.3))
        u = self.intro - k * 3.3
        a = min(1, u / 0.6) * min(1, (3.3 - u) / 0.5)
        c.text(c.W / 2, c.H / 2, self.INTRO[k], 36, WHITE, a, "s", 0.5, 3)
        c.wave(c.W / 2 - 160, c.H / 2 + 50, 320, 26, 44, 0.55 * a, CYAN, 0.8 * a)
        c.text(c.W - 60, c.H - 50, "空格 跳过", 18, WHITE, 0.4, "r", 1.0)

    def _reader(self, c):
        t, a, b = self.reader
        u = ease(t / 0.35)
        w = 860
        L = c.wrap(b, 25, w - 100)
        h = 170 + 44 * len(L)
        x, y = (c.W - w) / 2, (c.H - h) / 2 + 40
        c.rect(0, 0, c.W, c.H, (0, 0, 0), 0.35 * u)
        c.panel(x, y, w, h, (0.02, 0.03, 0.05), 0.90 * u, YEL, 0.7 * u, (0, 26, 0, 26))
        c.text(x + 44, y + 58, a, 30, YEL, u, "b")
        n = int(t * 42)
        for i, l in enumerate(L):
            c.text(x + 44, y + 112 + 44 * i, l, 25, WHITE, u, "r", n=max(0, n))
            n -= len(l)
        c.text(x + w - 40, y + h - 24, "F 收起", 18, WHITE, 0.6 * u, "r", 1.0)

    def _thumb(self, f):
        try:
            f.use()
            im = Image.frombytes("RGB", f.size, f.read(components=3, alignment=1)).transpose(Image.FLIP_TOP_BOTTOM)
            w, h = im.size
            k = min(w / 16, h / 9)
            im = im.crop(((w - k * 16) / 2, (h - k * 9) / 2, (w + k * 16) / 2, (h + k * 9) / 2))
            return im.resize((480, 270), Image.LANCZOS)
        except Exception:
            return None

    def resize(self, size):
        self.size = tuple(size)
        self.r.resize(size)
        self.sc.cut = True

    # ---------------------------------------------------------------- 性能自适应
    def adapt(self, real):
        """real：真实帧耗时（秒）。自动模式先按实测选档，再持续微调内部分辨率"""
        self.real += (real - self.real) * 0.06
        self.fps = 1 / max(self.real, 1e-4)
        self.at = getattr(self, "at", 0.0) + real
        if self.at < (1.2 if self.r.dyn > 0.55 else 3.0):
            return
        self.at = 0.0
        f = self.real
        if self.set["dynres"]:
            if f > 1 / 48 and self.r.dyn > 0.55:
                self.r.dyn = max(0.55, self.r.dyn - (0.12 if f > 1 / 30 else 0.06))
                return
            if f < 1 / 57 and self.r.dyn < 1.0:
                self.r.dyn = min(1.0, self.r.dyn + 0.04)
                return
        i = TIERS.index(self.r.qname)
        if self.auto_q and f > 1 / 30 and i > 0:
            self.r.set_quality(TIERS[i - 1])
            self.r.dyn = 0.8 if self.set["dynres"] else 1.0
            self.real = 1 / 45
            self.hud.toast("画质已自动调整", f"当前：{TIERS[i - 1]}", "可在设置里手动指定。", CYAN, 4.0)

    # ---------------------------------------------------------------- 音频状态
    def _audio(self, dt, paused):
        a = area_of(self.info, self.player.p)
        e = self.cam.eye
        self.audio.update(
            dt,
            e,
            self.cam.fwd,
            dict(
                mode=self.mode,
                area=a,
                roof=self.stage._roofed(e - (0, 1.5, 0)) if e[1] < 6 else False,
                under=e[1] < -0.8,
                rain=self.rain_k * self.set["rain"],
                paused=paused,
                cars=self.traffic.cars,
                train=self.traffic.train_u,
                events=self.traffic.events,
                crowd=self.crowd,
                info=self.info,
                dip=self.dip,
                run=self.player.run and self.mode == "play",
                shards=self.story.d["shards"],
                tone=self.talk.tone if self.talk else None,
            ),
        )
