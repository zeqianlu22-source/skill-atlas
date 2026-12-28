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

STEP = 1 / 30; START = ((-10.9, .15, 27.5), 0.16); CLOCK0 = 21.62; CLOCK_K = 6 / 3600
TIERS = ["低", "中", "高", "极致"]


def auto_tier(ctx):
    """按显卡型号给出起始画质档，运行中再由 adapt() 按实测帧时间调整"""
    n = ctx.info["GL_RENDERER"].lower(); return "低" if any(k in n for k in ("llvmpipe", "softpipe", "swiftshader", "basic render", "gdi")) else "中" if "intel" in n and "arc" not in n else "高"


def city_sounds():
    """固定声源位置：(通风口/蒸汽, 会闪烁的霓虹)"""
    d = json.load(open(os.path.join(ROOT, "assets", "world", "city.json"), encoding="utf-8")); return [e["p"] for e in d["emitters"] if e["kind"] == "steam"], [l[:3] for l in d["lights"] if l[13] > 0 or (l[14] > 0 and l[1] < 5)]


class Inp:
    """一帧输入。keys 为本帧刚按下的键名"""
    def __init__(s, fx=0., fz=0., run=False, dx=0., dy=0., keys=(), mouse=(0, 0), moved=False, click=False, down=False, wheel=0): s.fx, s.fz, s.run, s.dx, s.dy, s.keys, s.mouse, s.moved, s.click, s.down, s.wheel = fx, fz, run, dx, dy, set(keys), mouse, moved, click, down, wheel


class Ending:
    """结局演出：实时渲染的镜头组 + 旁白字幕"""
    SHOTS = {"plaza": ((31.6, 1.75, 31.4), (36., 2.0, 26.), 40, (.25, .02, -.1)), "plaza2": ((39.6, 1.2, 29.2), (36., 1.95, 26.), 34, (-.12, .03, .10)), "avenue": ((3.4, 1.5, 58.), (-.5, 7., -20.), 58, (0, .10, -.5)), "alley": ((-46.4, 1.6, -58.), (-46., 2.4, -10.), 46, (0, .02, .5)), "noodle": ((-49.0, 1.62, -16.6), (-52.2, 1.25, -18.9), 40, (-.03, 0, -.05)), "sky": ((-2., 24., 60.), (4., 14., -60.), 62, (0, .3, -.8)), "tower": ((9.5, 1.5, 20.), (2., 30., -60.), 60, (-.1, .05, 0))}
    PLAN = {"return": ("noodle", "alley", "avenue", "tower"), "air": ("tower", "avenue", "alley", "plaza"), "sell": ("sky", "plaza", "tower", "avenue"), "duet": ("plaza2", "plaza", "avenue", "alley")}

    def __init__(s, g, kind):
        s.g, s.kind, s.t = g, kind, 0.; tx = [x + "。" for x in ENDINGS[kind][1].split("。") if x]; n = len(s.PLAN[kind]); s.pages = [""] * n
        for i, x in enumerate(tx): s.pages[min(n - 1, i * n // len(tx))] += x
        s.len = [max(8., len(p) * .17 + 2.4) for p in s.pages]; s.k = 0; s.u = 0.; s.done = False; g.audio.song(kind)

    def update(s, dt, inp):
        s.t += dt; s.u += dt
        if s.k < len(s.pages) and (s.u > s.len[s.k] or (inp.keys & {"space", "return", "f"} or inp.click) and s.u > 1.2): s.k += 1; s.u = 0.; s.g.sc.cut = True
        if s.k >= len(s.pages): s.done = True

    def camera(s):
        k = min(s.k, len(s.pages) - 1); e, a, fov, d = s.SHOTS[s.PLAN[s.kind][k]]; e = np.array(e) + np.array(d) * s.u * .35; return e, norm(np.array(a) - e), math.radians(fov)

    def draw(s, c):
        c.rect(0, 0, c.W, 96, (0, 0, 0), 1); c.rect(0, c.H - 96, c.W, 96, (0, 0, 0), 1); k = min(s.k, len(s.pages) - 1); L = s.len[k]; a = min(1, s.u / .8) * min(1, max(0, (L - s.u) / .8)); c.rect(0, 0, c.W, c.H, (0, 0, 0), 1 - min(1, s.u / .7) * min(1, max(0, (L - s.u) / .6)))
        if s.k == 0 and s.u < 4.5: q = min(1, s.u) * min(1, 4.5 - s.u); c.text(c.W / 2, 210, "结局", 22, YEL, q, "b", .5, 10); c.text(c.W / 2, 280, ENDINGS[s.kind][0], 66, WHITE, q, "s", .5, 14)
        W = c.wrap(s.pages[k], 29, 1080, "s"); y = c.H - 150 - 46 * (len(W) - 1); c.rect(c.W / 2 - 660, y - 60, 660, 46 * len(W) + 60, (0, 0, 0), 0, (0, 0, 0), .55 * a, True); c.rect(c.W / 2, y - 60, 660, 46 * len(W) + 60, (0, 0, 0), .55 * a, (0, 0, 0), 0, True); n = int(s.u * 11)
        for l in W: c.text(c.W / 2, y, l, 29, (.90, .95, 1.), a, "s", .5, n=max(0, n)); n -= len(l); y += 46


class Game:
    INTRO = ["2091 年。雾港，第七区。", "七年前的一个晚上，全城忽然没有了声音。", "后来每个人都领到一副面具，用别人的嗓子说话。", "你替人收集剩下的真声。今晚的委托只有一句：找到《雨停之前》。"]

    def __init__(s, ctx, size, store=None, audio=None, target=None, quality=None, seed=7, progress=lambda *_: None, canvas=None):
        s.ctx, s.size, s.target = ctx, tuple(size), target; s.store = store or Store(); s.set = s.store.settings; s.auto_q = quality is None and s.set["quality"] == "自动"; q = quality or (auto_tier(ctx) if s.auto_q else s.set["quality"]); s.r = Renderer(ctx, size, q, target, progress); s.info = s.r.assets.info; s.world = World(s.info); s.seed = seed; s.nav = Nav(); s.cv = canvas or Canvas(ctx); s.story = Story()
        if audio is None: from engine.audio.audio import NullAudio; audio = NullAudio()
        s.audio = audio; s.things = build(s.info); s.sc = Scene(); s.cam = Camera(); s.t = s.sdt = 0.; s.inp = Inp(); s.new_q = None; s.fps = 60.; s.real = 1 / 60; s.on_window = lambda k: None; s.running = True; s.started = False; s._sim(); s.hud = Hud(s); s.menus = Menus(s); s.to_title(False)

    # ---------------------------------------------------------------- 会话
    def _sim(s):
        s.traffic = Traffic(s.seed); s.crowd = Crowd(s.world, s.nav, {c: s.r.assets.char(c) for c in CAST}, {k: dict(v) for k, v in CAST.items()}, s.info, s.traffic, s.seed); s.stage = Stage(s.r, s.info, s.crowd, s.traffic); s.player = Player(s.world, *START); s.acc = 0.; s.rnd = random.Random(s.seed); s.clock = CLOCK0; s.day = 1; s.played = 0.; s.tracked = "main"; s.target_ = s.target; s.target = None; s.talk = None; s.ending = None; s.dip = 9.; s.intro = None; s.fade = 0.; s.autot = 0.; s.pend = []; s.reader = None; s.rain_k = 1.; s.stage_scan = None; s.last_bark = 0.; s.fbo = s.target_; s._snap()

    def _fresh(s): fbo = s.fbo; s.target = fbo; s._sim(); s.hud.g = s; s.hud.toasts, s.hud.barks, s.hud.area, s.hud.route, s.hud.hint = [], {}, None, [], 0.; s.story.new()

    def new_game(s):
        s.store.profile["plays"] += 1; s.store.save_profile(); s._fresh(); s.menus.clear(); s.mode = "play"; s.started = True; s.intro = 0.; s.sc.cut = True; s.r.expo = None; s.audio.music("street")

    def to_title(s, save=True):
        if save and s.started and s.mode != "ending": s.save("auto")
        s.mode = "title"; s.menus.clear(); s.menus.stack = ["title"]; s.menus.t = 0.; s.menus.slots = None; s.talk = None; s.ending = None; s.tt = 0.; s.sc.cut = True; s.audio.music("title")

    def quit(s):
        if s.started and s.mode == "play": s.save("auto")
        s.running = False

    def state(s):
        c = s.crowd; return dict(story=s.story.d, player=[*map(float, s.player.p), s.player.yaw, s.player.pitch, s.player.dist], clock=s.clock, day=s.day, played=s.played, tracked=s.tracked, seed=s.seed, rnd=s.traffic.t, npc={n.id: [int(n.plan), *map(float, c.rig.pos[n.i]), float(c.rig.yaw[n.i]), n.state] for n in c.n}, info=dict(area=area_of(s.info, s.player.p), shards=len(s.story.d["shards"]), branches=s.story.stats()["branches"]))

    def save(s, slot): s.store.save(slot, s.state(), s._thumb()); s.saved_t = s.t

    def load(s, slot):
        d = s.store.load(slot)
        if not d: s.hud.toast("读取失败", "存档不存在或已损坏", "", RED); return False
        s._fresh(); s.story.restore(d["story"]); p = d["player"]; s.player.p[:] = p[:3]; s.player.eye_y = p[1] + EYE; s.player.yaw, s.player.pitch, s.player.dist = p[3:6]; s.clock, s.day, s.played, s.tracked = d["clock"], d["day"], d["played"], d["tracked"]; s.traffic.t = d["rnd"]
        for f in s.story.d["flags"]:
            if f in EVENTS: [s.crowd.set_plan(k, v, True) for k, v in EVENTS[f][1].items()]
        for cid, q in d["npc"].items(): s.crowd.restore(cid, q)
        s._after(); s._snap(); s.menus.clear(); s.mode = "play"; s.started = True; s.sc.cut = True; s.r.expo = None; s.audio.music("street"); s.hud.toast("读取完成", f"{d['stamp']}  {d['info']['area']}", "", GREEN, 3.); return True

    def _after(s):
        """结局对街区的长期影响"""
        e = s.story.d["ending"]; s.stage.ting = e != "sell"; s.rain_t = 0. if e == "duet" else 1.; s.rain_k = s.rain_t
        for k, v in AFTER.get(e, {}).items(): n = s.crowd.by[k]; n.d = dict(n.d, barks=list(v))

    def apply_setting(s, k, v):
        s.set[k] = v
        if k == "quality": s.auto_q = v == "自动"; s.new_q = auto_tier(s.ctx) if v == "自动" else v          # 界面绘制途中不能重建贴图，留到下一帧开头
        elif k == "dynres" and not v: s.r.dyn = 1.
        elif k in ("master", "music", "sfx", "voice", "ambient"): s.audio.volumes(s.set)
        elif k in ("fullscreen", "resolution", "vsync"): s.on_window(k)
        s.store.save_settings()

    # ---------------------------------------------------------------- 剧情回调
    def on_met(s, cid):
        p = s.store.profile
        if cid not in p["met"]: p["met"].append(cid)

    def _story_events(s):
        for e in s.story.events:
            k = e[0]
            if k == "shard": i = e[1]; s.stage.shard_fx = dict(t=0., d=6.5); s.audio.shard(i); s.hud.toast(f"声片 {len(s.story.d['shards'])}/12", SHARDS[i][0], f"“{SHARDS[i][1]}”", YEL, 8.); s.hud.flash = 1.
            elif k == "clue": s.hud.toast("新线索", "已收录到档案", CLUES[e[1]], CYAN); s.audio.ui("clue")
            elif k == "quest": q = QUESTS[e[1]]; s.hud.toast("任务更新" if e[2] > 1 or e[1] == "main" else "发现支线", q[0], q[2][e[2]], YEL if q[1] == "主线" else MAG); s.audio.ui("quest"); s.hud.rt = 0.; s.tracked = e[1] if s.tracked not in s.story.d["quests"] or s.story.d["quests"][s.tracked] >= LAST[s.tracked] else s.tracked
            elif k == "done":
                s.hud.toast("任务完成", QUESTS[e[1]][0], "", GREEN, 7.); s.audio.ui("done"); s.hud.rt = 0.
                if s.tracked == e[1]: s.tracked = "main"
            elif k == "ending": s.pend.append(("ending", e[1]))
        s.story.events.clear()
        for f in s.story.d["flags"]:
            if f in EVENTS and f not in s.story.d.setdefault("events", []): s.story.d["events"].append(f); s.pend.append(("event", f))

    def _flush_pend(s):
        """对话结束后才执行：特殊事件与结局"""
        for k, v in s.pend:
            if k == "event": t, pl = EVENTS[v]; s.hud.toast("街区变化", t, "", MAG, 7.); [s.crowd.set_plan(n, p) for n, p in pl.items()]
            elif k == "ending": s._start_ending(v)
        s.pend.clear()

    def _start_ending(s, k):
        s.mode = "ending"; s._after()
        if k == "duet": s.crowd.set_plan("shen_mo", [("holo_view:1", "idle", (999, 999))], True); s.crowd.set_plan("owen", [("holo_view:2", "sax", (999, 999))], True); s.stage.duet = 1.; s._snap(); s.rain_k = 1.
        s.ending = Ending(s, k); p = s.store.profile; p["endings"] = sorted(set(p["endings"]) | {k}); s.store.save_profile(); s.sc.cut = True

    # ---------------------------------------------------------------- 查询
    def clock_text(s): h = s.clock % 24; return f"{int(h):02d}:{int(h % 1 * 60):02d}"
    def weather_text(s): r = s.rain_k; return "雨停了" if r < .05 else "小雨" if r < .6 else "中雨" if r < 1. else "大雨"
    def track_ids(s): return s.story.targets(s.tracked)
    def track_npc(s):
        t = [s.crowd.by[k] for k in s.track_ids() if k in s.crowd.by]; return min(t, key=lambda n: math.dist(s.crowd.rig.pos[n.i], s.player.p)) if t else None
    def track_pos(s): n = s.track_npc(); return None if n is None else s.crowd.rig.pos[n.i]
    def track_name(s): n = s.track_npc(); return "" if n is None else n.d["name"] if n.id in s.story.d["met"] else n.d["job"]

    def project(s, p):
        """世界坐标 → 虚拟屏幕坐标；在镜头后方返回 None"""
        q = s.vp @ np.array([*p, 1.])
        if q[3] < .15: return None
        x, y = q[0] / q[3], q[1] / q[3]; return None if abs(x) > 1.15 or abs(y) > 1.15 else ((x * .5 + .5) * s.cv.W, (.5 - y * .5) * s.cv.H)

    # ---------------------------------------------------------------- 逻辑步
    def _snap(s): r = s.crowd.rig; s.prev = [np.array(a) for a in (r.pos, r.yaw, r.bones, r.morph, r.P, r.G)] if hasattr(r, "bones") and r.bones is not None else None

    def _advance(s, dt, player=True):
        """人群固定 30 Hz（渲染时插值），车流每帧更新"""
        P = s.crowd.rig.pos; st = P[P[:, 1] > -1][:, [0, 2]]
        if player and s.player.p[1] > -1: st = np.vstack([st, s.player.p[[0, 2]]])
        s.traffic.update(dt, st); s.acc += dt
        while s.acc >= STEP - 1e-7: s._snap(); s.crowd.update(STEP, s.player.p if player else None, s.player.v if player else None); s.acc -= STEP; s._crowd_events()

    def _crowd_events(s):
        for k, n in s.crowd.events:
            if k == "bump": s.crowd.act[n.i].gesture("refuse"); s.hud.say(n, s.rnd.choice(["看路。", "慢点！", "……小心。", "哎。"]) if n.id != "shen_mo" else "（她侧身让开了。）"); s.audio.play("bump", s.crowd.rig.pos[n.i], .5)

    def _barks(s):
        if s.t - s.last_bark < 5.: return
        for n in s.crowd.n:
            d = math.dist(s.crowd.rig.pos[n.i], s.player.p)
            if d < 5.5 and s.t - n.barked > 48 and n.d["barks"] and n.__dict__.get("vis", 0) > .7 and n.state != "talk" and not (n.id == "ting" and not s.stage.ting): n.barked = s.t; s.last_bark = s.t; b = s.rnd.choice(n.d["barks"]); s.hud.say(n, b); b.startswith("（") or s.audio.voice(n.id, b, lambda n=n: s.crowd.rig.head(n.i), .8); break

    def _targets(s, dt):
        """交互检测：距离 + 视线夹角 + 遮挡"""
        e = s.player.eye(0.); f = s.player.fwd(); best, bs = None, 9.; k = int(s.t * 60)
        for n in s.crowd.n:
            h = s.crowd.rig.head(n.i); d = h - e; L = np.linalg.norm(d)
            if L < 27 and (k + n.i) % 12 == 0 or not hasattr(n, "see"): n.see = L < 27 and s.world.los(e, h)
            n.vis = n.__dict__.get("vis", 0.) + ((1. if n.see and L < 27 else 0.) - n.__dict__.get("vis", 0.)) * min(1, dt * 7)
            if L > (3.3 if n.id != "ting" else 4.6) or (n.id == "ting" and not s.stage.ting): continue
            a = math.acos(max(-1, min(1, float(d @ f) / L)))
            if a < .55 and a * 1.4 + L * .16 < bs and s.world.los(e, h, .5): best, bs = n, a * 1.4 + L * .16
        for q in s.things:
            d = q.p - e; L = np.linalg.norm(d)
            if L > q.r + .4: continue
            a = math.acos(max(-1, min(1, float(d @ f) / L)))
            if a < .50 and a * 1.4 + L * .22 + .12 < bs: best, bs = q, a * 1.4 + L * .22 + .12
        s.target = best

    def _use(s, q):
        d = s.story.d
        if q.kind == "terminal": s.menus.term, s.menus.page = q.i, 0; s.menus.open("term"); q.i == 1 and s.story.apply(["clue:world_board"], "")
        elif q.kind == "vending":
            used = d.setdefault("vend", {}); n = used.get(str(q.i), 0); used[str(q.i)] = n + 1; nm, tx = DRINKS[(q.i * 3 + n) % len(DRINKS)]; s.stage.vglow[q.i] = 1.; s.audio.play("vend", q.p, 1.); s.hud.toast(q.name, nm, tx if n < 3 else "屏幕上闪了一行小字：“你又来了。这罐不收钱。”", YEL)
        else:
            c = CLUE_OF[q.kind]; t, x = TEXT_OF[q.kind]; s.reader = [0., t, x]; s.audio.ui("open"); s.story.apply(["clue:" + c], "")
            if q.kind == "phone": s.audio.play("phone", q.p, .8)
        s._story_events()

    def step(s, dt, inp):
        """推进一帧逻辑"""
        s.t += dt; s.inp = inp; s.sdt = dt; m = s.menus; paused = m.top in ("pause", "panel", "settings", "save", "load", "about", "ends", "term") and s.mode != "title"
        if s.mode == "title": s.tt += dt; s._advance(dt, False)
        elif paused: pass
        else:
            if s.mode == "play": s._play(dt, inp)
            elif s.mode == "talk":
                s._advance(dt); T = s.talk
                if "escape" in inp.keys: T.abort(); inp.keys.discard("escape")
                T.update(dt, inp); s._story_events()
                if T.over: s._end_talk()
            elif s.mode == "ending":
                s._advance(dt, False); s.ending.update(dt, inp)
                if s.ending.done: s.mode = "play"; k = s.ending.kind; s.ending = None; s.fade = 1.; s.sc.cut = True; s.save("auto"); s.audio.music("street"); s.hud.toast("结局已收录", ENDINGS[k][0], "可以继续在街上走走，或从“终局之前”存档尝试另一种选择。", YEL, 10.)
            s.clock += dt * CLOCK_K if s.mode != "ending" else 0
            if s.clock >= 29.5: s.clock = 20.; s.day += 1
            if (s.clock % 24 - 22.1167) * (s.clock % 24 - dt * CLOCK_K - 22.1167) <= 0 and s.mode != "ending": s.dip = 0.; s.audio.play("dip", None, 1.)
            s.played += dt; s.autot += dt
        s.dip += dt; tr = getattr(s, "rain_t", 1.); wave = .82 + .30 * math.sin(s.t * .021 + 1) + .16 * math.sin(s.t * .053); g = tr * wave if s.mode != "title" else 1.; s.rain_k += (g - s.rain_k) * (1 - math.exp(-dt * (.12 if s.mode == "ending" else .4))); s.fade = max(0., s.fade - dt / 1.6); s.hud.update(dt if not paused else 0.); s._audio(dt, paused)

    def _play(s, dt, inp):
        p = s.player
        if s.intro is not None:
            s.intro += dt; s._advance(dt)
            if s.intro > len(s.INTRO) * 3.3 or (inp.keys & {"space", "return", "f", "escape"} or inp.click) and s.intro > .5: s.intro = None; s.fade = 1.; s.save("auto"); s.hud.toast("主线", "雨停之前", "去哑巷的听雨面馆，找林阿婆。小地图上的黄点是路线。", YEL, 9.)
            return
        if s.reader:
            s.reader[0] += dt; s._advance(dt)
            if s.reader[0] > .4 and (inp.keys & {"f", "space", "return", "escape"} or inp.click): s.reader = None; s.audio.ui("back")
            return
        if "escape" in inp.keys: s.menus.open("pause"); inp.keys.clear(); return
        if "tab" in inp.keys: s.menus.open("panel"); inp.keys.clear(); return
        k = .0021 * s.set["sens"]; p.look(inp.dx, inp.dy * (-1 if s.set["invert"] else 1), k); r = s.crowd.rig; near = np.nonzero((np.abs(r.pos[:, 0] - p.p[0]) < 3) & (np.abs(r.pos[:, 2] - p.p[2]) < 3) & s.crowd.free)[0]; dyn = [b for b in s.traffic.box if abs(b[0][0] - p.p[0]) < 6 and abs(b[0][1] - p.p[2]) < 6] + [obb(r.pos[i, 0], r.pos[i, 2], .20 * r.width[i], .13, r.yaw[i], r.pos[i, 1], r.pos[i, 1] + 1.8) for i in near if r.sit[i] < .5] + [obb(-9.45, -79.4, 2.05, .3, 0., 0., .7)]
        p.update(dt, inp.fx, inp.fz, inp.run, dyn); s._advance(dt); s._targets(dt); s._barks()
        for q, v in p.steps: s.audio.step(q, v, s._surface(q))
        if "t" in inp.keys: a = [q for q, v in s.story.d["quests"].items() if v < LAST[q]]; s.tracked = a[(a.index(s.tracked) + 1) % len(a)] if s.tracked in a else "main"; s.hud.rt = 0.; s.audio.ui("move")
        if inp.keys & {"f"} and s.target is not None: s.begin(s.target)
        if s.autot > 180: s.autot = 0.; s.save("auto")

    def begin(s, t):
        """与人物或物件互动"""
        if hasattr(t, "d"):
            if t.id == "ting" and len(s.story.d["shards"]) >= 12 and not s.story.d["ending"]: s.save("final")
            s.talk = Talk(s, t); s.mode = "talk"; s.target = None; s.audio.ui("talk"); s.audio.duck(True); s.hud.barks.pop(t.i, None)
        else: s._use(t)

    def _end_talk(s):
        r = s.crowd.rig; h = r.head(s.talk.n.i); e = s.player.eye(0.); d = h - e; s.player.yaw = math.atan2(d[0], -d[2]); s.player.pitch = max(-.35, min(.35, math.atan2(d[1], math.hypot(d[0], d[2])) * .6)); s.talk = None; s.mode = "play"; s.audio.duck(False); s._flush_pend()
        if s.mode == "play": s.save("auto")

    def _surface(s, p): return "tunnel" if p[1] < -1 else "in" if area_of(s.info, p) in ("方圆便利", "老K义体诊所", "莫记当铺", "听雨面馆", "SUA INK", "周野改装", "蓝时酒吧") else "wet"

    # ---------------------------------------------------------------- 相机
    TITLE = [((2.6, 1.5, 34.), (.4, 5.4, -30.), 56, (0, .03, -.55)), ((-46.2, 1.55, -62.), (-46., 2.3, -10.), 50, (.02, 0, .5)), ((25.5, 1.9, 37.), (37., 3.2, 22.), 52, (.35, .03, -.22)), ((-6.5, 2.2, -16.), (3., 6.5, 40.), 58, (.12, .06, .45))]

    def _camera(s):
        s.look_fov = math.radians(s.set["fov"]); cut = False
        if s.mode == "title": u = s.tt / 13; k = int(u) % len(s.TITLE); e, a, f, d = s.TITLE[k]; x = (u % 1) * 13; e = np.array(e) + np.array(d) * x; cut = k != getattr(s, "_tk", None); s._tk = k; s.tf = 1 - min(1, x / 1.1) * min(1, (13 - x) / 1.1); return e, norm(np.array(a) - e), math.radians(f), 0., cut
        if s.mode == "ending" and s.ending: return (*s.ending.camera(), 0., False)
        b = s.set["bob"]; p = s.player; e, f, fov = p.eye(b), p.fwd(), 2 * math.atan(math.tan(s.look_fov / 2) * (1 + .07 * p.fov))
        fy = fov * .78
        if s.mode == "talk" and s.talk: s.view0 = getattr(s, "view0", None); e, f, fy = s.talk.camera(e, f, fy)
        return e, f, fy, p.roll(b), False

    def _lerp(s):
        """渲染插值：把上一逻辑步与当前步混合，返回还原函数"""
        r = s.crowd.rig
        if s.prev is None: return lambda: None
        k = min(1., s.acc / STEP); cur = (r.pos, r.yaw, r.bones, r.morph, r.P, r.G); m = [a + (b - a) * k for a, b in zip(s.prev, cur)]; m[1] = s.prev[1] + ((cur[1] - s.prev[1] + math.pi) % (2 * math.pi) - math.pi) * k; jump = np.abs(cur[0] - s.prev[0]).max(1) > 1.; [m[j].__setitem__(jump, cur[j][jump]) for j in range(6)]; r.pos, r.yaw, r.bones, r.morph, r.P, r.G = m
        def back(): r.pos, r.yaw, r.bones, r.morph, r.P, r.G = cur
        return back

    # ---------------------------------------------------------------- 绘制
    def draw(s, target=None):
        if s.new_q: s.r.set_quality(s.new_q); s.r.dyn = 1.; s.new_q = None; s.sc.cut = True
        tg = target or s.fbo; back = s._lerp(); sc = s.sc; e, f, fov, roll, cut = s._camera(); sc.cut = sc.cut or cut; s.cam = cam = Camera(e, f, fov, roll=roll); W, H = s.size; s.vp = perspective(fov, W / H, .08, 1400.) @ view_dir(e, f, roll=roll); s.stage.power = p = 1 - .75 * math.exp(-((s.dip - .25) / .16) ** 2) - .35 * math.exp(-((s.dip - .62) / .06) ** 2)
        sc.scan = s.stage_scan if s.mode == "talk" else None; sc.pulse = s.talk.a.mouth if s.talk and s.talk.id == "ting" else .5 + .5 * math.sin(s.t * 2) if s.mode == "ending" else 0.; s.stage.compose(sc, cam, s.t, s.sdt, s.player, s.talk); sc.rain = max(0., s.rain_k) * s.set["rain"]; sc.wet = 1. if s.rain_k > .05 else .75; sc.expo = s.set["bright"] * max(.12, p); sc.dof = (3., 1., 0., 0.); sc.fade = (0, 0, 0, 0); sc.glitch = max(0., .55 * s.hud.flash, .8 * (1 - p)); sc.wind = (.35 + .15 * math.sin(s.t * .3), .15); sc.focus = s.crowd.rig.head(s.talk.n.i) if s.talk and s.talk.mix > .5 else None
        if s.talk: z, k = s.talk.dof(e); sc.dof = (z, .28 + z * .10, 15., k); h = s.crowd.rig.head(s.talk.n.i); rr = norm(np.cross(f, (0, 1, 0))); q = 0 if s.talk.id == "ting" else k; sc.key = (h - f * 1.1 + rr * .75 + (0, .55, 0), np.array([1.02, .98, 1.10]) * .34 * q * s.key_gain())
        s.r.render(cam, sc, tg); sc.cut = False; back()
        s._ui(tg)

    def key_gain(s):
        """对话补光随环境亮度自适应；现场光颜色越单一，中性补光越强，保证五官可读"""
        c = np.maximum(s.stage._light_at(s.crowd.rig.head(s.talk.n.i)), 1e-3); return (.55 + 1.9 * (1 - c.min() / c.max()) ** 2) / max(.35, min(2.2, 1.4 / (s.r.expo or 1.)))

    def _ui(s, tg):
        c = s.cv; tg.use(); s.ctx.viewport = (0, 0, *s.size); c.begin(s.size, s.t, s.r.bl[2][0], (s.r.expo or 1.) * .12); m = s.menus
        if s.mode == "title" and s.tf > 0: c.rect(0, 0, c.W, c.H, (.008, .012, .024), s.tf)
        if s.mode == "play" and s.intro is None:
            if not s.reader and m.top not in ("pause", "panel", "settings", "save", "load"): s.hud.draw(c); c.alpha = 1.
            if s.reader: s._reader(c)
        elif s.mode == "talk": k = s.talk.mix if s.talk.phase in ("enter", "exit") else 1.; k < .5 and s.hud.draw(c, 1 - k * 2); c.alpha = 1.; s.hud.dialog(c, s.talk, s.inp); s.talk and s.talk.phase in ("line", "choice") and s.hud._toasts(c)
        elif s.mode == "ending" and s.ending: s.ending.draw(c)
        if s.mode == "play" and s.intro is not None: s._intro(c)
        if s.fade > 0: c.rect(0, 0, c.W, c.H, (0, 0, 0), s.fade)
        if m.top: m.frame(c, s.inp, s.sdt)
        c.flush()

    def _intro(s, c):
        c.rect(0, 0, c.W, c.H, (0, 0, 0), 1.); k = min(len(s.INTRO) - 1, int(s.intro / 3.3)); u = s.intro - k * 3.3; a = min(1, u / .6) * min(1, (3.3 - u) / .5); c.text(c.W / 2, c.H / 2, s.INTRO[k], 36, WHITE, a, "s", .5, 3); c.wave(c.W / 2 - 160, c.H / 2 + 50, 320, 26, 44, .55 * a, CYAN, .8 * a); c.text(c.W - 60, c.H - 50, "空格 跳过", 18, WHITE, .4, "r", 1.)

    def _reader(s, c):
        t, a, b = s.reader; u = ease(t / .35); w = 860; L = c.wrap(b, 25, w - 100); h = 170 + 44 * len(L); x, y = (c.W - w) / 2, (c.H - h) / 2 + 40; c.rect(0, 0, c.W, c.H, (0, 0, 0), .35 * u); c.panel(x, y, w, h, (.02, .03, .05), .90 * u, YEL, .7 * u, (0, 26, 0, 26)); c.text(x + 44, y + 58, a, 30, YEL, u, "b"); n = int(t * 42)
        for i, l in enumerate(L): c.text(x + 44, y + 112 + 44 * i, l, 25, WHITE, u, "r", n=max(0, n)); n -= len(l)
        c.text(x + w - 40, y + h - 24, "F 收起", 18, WHITE, .6 * u, "r", 1.)

    def _thumb(s):
        try: f = s.fbo; f.use(); im = Image.frombytes("RGB", f.size, f.read(components=3, alignment=1)).transpose(Image.FLIP_TOP_BOTTOM); w, h = im.size; k = min(w / 16, h / 9); im = im.crop(((w - k * 16) / 2, (h - k * 9) / 2, (w + k * 16) / 2, (h + k * 9) / 2)); return im.resize((480, 270), Image.LANCZOS)
        except Exception: return None

    def resize(s, size): s.size = tuple(size); s.r.resize(size); s.sc.cut = True

    # ---------------------------------------------------------------- 性能自适应
    def adapt(s, real):
        """real：真实帧耗时（秒）。自动模式先按实测选档，再持续微调内部分辨率"""
        s.real += (real - s.real) * .06; s.fps = 1 / max(s.real, 1e-4); s.at = getattr(s, "at", 0.) + real
        if s.at < (1.2 if s.r.dyn > .55 else 3.): return
        s.at = 0.; f = s.real
        if s.set["dynres"]:
            if f > 1 / 48 and s.r.dyn > .55: s.r.dyn = max(.55, s.r.dyn - (.12 if f > 1 / 30 else .06)); return
            if f < 1 / 57 and s.r.dyn < 1.: s.r.dyn = min(1., s.r.dyn + .04); return
        i = TIERS.index(s.r.qname)
        if s.auto_q and f > 1 / 30 and i > 0: s.r.set_quality(TIERS[i - 1]); s.r.dyn = .8 if s.set["dynres"] else 1.; s.real = 1 / 45; s.hud.toast("画质已自动调整", f"当前：{TIERS[i - 1]}", "可在设置里手动指定。", CYAN, 4.)

    # ---------------------------------------------------------------- 音频状态
    def _audio(s, dt, paused):
        a = area_of(s.info, s.player.p); e = s.cam.eye; s.audio.update(dt, e, s.cam.fwd, dict(mode=s.mode, area=a, roof=s.stage._roofed(e - (0, 1.5, 0)) if e[1] < 6 else False, under=e[1] < -.8, rain=s.rain_k * s.set["rain"], paused=paused, cars=s.traffic.cars, train=s.traffic.train_u, events=s.traffic.events, crowd=s.crowd, info=s.info, dip=s.dip))
