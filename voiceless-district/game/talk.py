"""对话导演：靠近→让 NPC 停步转身→镜头平滑推进→对白/手势/口型→选项→分支→平滑交还第一人称"""
import math
import numpy as np
from engine.anim.actions import DUR, ACT, GEST, ZH
from engine.core.mathx import norm

WIDE = {"bow", "kneel", "salute", "guide", "point", "point_l", "wave", "dance", "sing", "cross", "terminal", "holo", "give", "arm", "arm_l", "scan", "clap", "sign", "preach", "grill"}
ease = lambda x: (lambda y: y * y * y * (y * (6 * y - 15) + 10))(min(max(x, 0.), 1.))


class Shot:
    """机位：眼睛、注视点、垂直视场"""
    __slots__ = ("eye", "at", "fov")
    def __init__(s, eye, at, fov): s.eye, s.at, s.fov = np.array(eye, float), np.array(at, float), fov


def lerp_shot(a, b, k):
    """绕注视点插值，避免镜头穿过人物"""
    at = a.at + (b.at - a.at) * k; u, v = a.eye - at, b.eye - at; lu, lv = np.linalg.norm(u), np.linalg.norm(v); w = u / max(lu, 1e-6) * (1 - k) + v / max(lv, 1e-6) * k; n = np.linalg.norm(w); return Shot(at + (w / n if n > .15 else v / lv) * (lu + (lv - lu) * k), at, a.fov + (b.fov - a.fov) * k)


class Talk:
    def __init__(s, game, npc):
        g = s.g = game; s.n = npc; s.id = npc.id; s.a = g.crowd.act[npc.i]; s.st = g.story; s.first = npc.id not in s.st.d["met"]; s.t = 0.; s.phase = "enter"; s.pt = 0.; s.sel = 0; s.opts = []; s.line = None; s.k = 0; s.reveal = 0.; s.hubbed = False; s.mix = 0.; s.shot = s.goal = s.src = None; s.sk = 1.; s.side = 1; s.beat = 0; s.voice = None; s.auto = 0.; s.gname = ""; s.gt = 0.; s.over = False; s.dur = 1.; s.hist = []; s.end_after = None; s.hold = 0.
        g.crowd.begin_talk(npc); g.player.v[:] = 0; entry = s.st.entry(npc.id); s.node = None; s.next = entry
        if s.first: s.st.d["met"].append(npc.id); g.on_met(npc.id)

    # ---------------------------------------------------------------- 剧本推进
    def _goto(s, nid):
        s.node = s.st.S[s.id][nid]; s.k = 0; s.st.apply(s.node.eff, s.id); L = [l for l in s.node.lines]
        if nid == "hub" and s.hubbed: L = []                    # 重复回到枢纽时直接给选项
        if nid == "hub": s.hubbed = True
        s.lines = L; s.nid = nid; s._advance()

    def _advance(s):
        s.stop_voice()
        if s.k < len(s.lines): s._say(s.lines[s.k]); s.k += 1; return
        o = s.st.options(s.id, s.nid)
        if o: s.opts = o; s.sel = next((i for i, c in enumerate(o) if not s.st.is_read(c)), 0); s.phase = "choice"; s.pt = 0.; s.line = None; s._cut("choice")
        elif s.node.next: s._goto(s.node.next)
        else: s._leave()

    def _say(s, l):
        s.line = l; s.phase = "line"; s.pt = 0.; s.reveal = 0.; s.auto = 0.; s.st.apply(l.eff, s.id); g = s.g; a = s.a
        if l.who == s.id:
            a.mood = None if l.mood == "calm" else l.mood; s.gname = ""
            if l.gest in GEST: a.gesture(l.gest); g.audio.gesture(l.gest, g.crowd.rig.head(s.n.i)); s.gname, s.gt = ZH.get(l.gest, ""), DUR[l.gest]
            elif l.gest in ACT: a.set(l.gest); s.gname, s.gt = {"sign": "手语", "dance": "起舞", "preach": "布道", "cards": "翻牌", "write": "书写", "grill": "翻烤"}.get(l.gest, ""), 3.
            if l.gest not in ACT and a.act in ("sign", "dance", "preach", "cards", "write", "grill"): a.set("idle")
            silent = l.text.startswith("（"); s.voice = None if silent else g.audio.voice(s.id, l.text, lambda: g.crowd.rig.head(s.n.i)); s.dur = s.voice.dur if s.voice else max(1.2, len(l.text) * .15); s._cut("wide" if l.gest in WIDE else "line")
        else: s.dur = max(1.4, len(l.text) * .14); a.mood = a.mood if l.who == "*" else None; s.gname = ""; s._cut("*" if l.who == "*" else "me")
        s.hist.append((l.who, l.text)); s.st.d["log"].append([s.id, l.who, l.text]); del s.st.d["log"][:-600]

    def stop_voice(s):
        if s.voice: s.voice.stop(.08); s.voice = None

    def choose(s, i):
        if s.phase != "choice" or not 0 <= i < len(s.opts) or s.pt < .15: return
        c = s.opts[i]; s.st.choose(s.id, c); s.g.audio.ui("select"); s.st.d["log"].append([s.id, "me", c.text]); s.hist.append(("me", c.text)); s.opts = []; s.a.mood = None; s._goto(c.to)

    def _leave(s): s.phase = "exit"; s.pt = 0.; s.line = None; s.stop_voice(); s.src = s.shot; s.a.g = None if s.a.gt < .3 else s.a.g; s.a.mood = None; s.g.crowd.end_talk(s.n)

    def abort(s):
        """Esc 跳出对话：同样走平滑退出"""
        if s.phase != "exit": s._leave()

    def confirm(s):
        if s.phase == "line":
            if s.reveal < len(s.line.text) and s.pt > .12: s.reveal = len(s.line.text)
            elif s.pt > .25: s._advance()
        elif s.phase == "choice": s.choose(s.sel)

    # ---------------------------------------------------------------- 机位
    def _head(s): return s.g.crowd.rig.head(s.n.i)

    def _base(s):
        """NPC 正面基准方向：从 NPC 指向玩家，且不偏离其身体朝向过多"""
        p = s.g.crowd.rig.pos[s.n.i]; q = s.g.player.p; a = math.atan2(q[0] - p[0], q[2] - p[2])
        if s.g.crowd.rig.sit[s.n.i] > .3 or hasattr(s.n, "fixed"): y = s.n.home_yaw if not hasattr(s.n, "fixed") else a; d = (a - y + math.pi) % (2 * math.pi) - math.pi; a = y + max(-.9, min(.9, d))
        return a

    def _clear(s, h, eye):
        g = s.g
        if not g.world.los(h, eye, .0) or g.world.ground1(eye[0], eye[1], eye[2], 0.) < eye[1] - 6: return False
        x, z, hit = g.world.push(eye[0], eye[2], eye[1] - .3, .14, 0., .5)
        if hit: return False
        O = g.crowd.rig.P[:, 5]; d = eye - h; L = np.linalg.norm(d); t = np.clip((O - h) @ d / (L * L), .15, 1.05); q = np.linalg.norm(O - (h + d * t[:, None]), axis=1); q[s.n.i] = 9; return q.min() > .30

    def _cut(s, kind):
        h = s._head() if s.shot is None or s.phase != "enter" else s._head(); b = s._base(); s.beat += 1
        if kind == "line": s.side = -s.side if s.beat % 2 else s.side
        spec = dict(line=(.40, 1.18 + .16 * (s.beat % 3), 31, .02), wide=(.34, 2.35, 38, -.22), choice=(.42, 1.75, 35, -.08), me=(.50, 1.9, 36, -.10), **{"*": (.30, 1.35, 30, .0)})[kind]; an, dist, fov, dy = spec; best = None
        for sd in (s.side, -s.side):
            for da, kd in ((0, 1), (-.2, 1), (.35, 1), (-.4, .85), (0, .72), (.8, .8), (1.15, .7), (0, .5)):
                a = b + sd * max(.06, an + da); e = h + np.array([math.sin(a) * dist * kd, dy * .5 + .015, math.cos(a) * dist * kd])
                if s._clear(h, e): best = (sd, a, e, dist * kd); break
            if best: break
        if best is None: a = b; e = h + np.array([math.sin(a), .02, math.cos(a)]) * .75; best = (s.side, a, e, .75)
        sd, a, e, dist = best; s.side = sd; r = np.array([math.cos(a), 0, -math.sin(a)])      # 人物放在画面三分线，选项时更靠左
        off = {"choice": .26, "wide": .10, "me": .16}.get(kind, .13) * dist * math.tan(math.radians(fov) / 2) * 1.78; at = h + (0, dy, 0) + r * off; ns = Shot(e, at, math.radians(fov))
        s.src = s.shot; s.goal = ns; s.sk = 0. if s.shot is not None else 1.; s.sd = 1.0 if kind in ("choice", "me") else 1.15; s.hh = h
        if s.shot is None: s.shot = ns

    # ---------------------------------------------------------------- 每帧
    def update(s, dt, inp):
        s.t += dt; s.pt += dt; g, a = s.g, s.a; rig = g.crowd.rig; i = s.n.i
        if s.phase == "enter":
            s.mix = ease(s.pt / 1.05)
            if s.goal is None and s.pt > .12: s._cut("choice")
            if s.pt > 1.05: s._goto(s.next)
        elif s.phase == "line":
            n = len(s.line.text); s.reveal = min(n, s.reveal + dt * n / max(.4, s.dur * .92)); done = s.reveal >= n and (s.voice is None or s.voice.done()); s.auto += dt if done else 0.
            if g.set["autoplay"] and s.auto > 1.1: s._advance()
        elif s.phase == "exit":
            s.mix = 1 - ease(s.pt / .95); a.talk = max(0., a.talk - dt * 4)
            if s.pt > .95: s.over = True; a.talk = 0.; a.mouth = 0.
        # 口型：语音包络优先；无语音时按字形节奏
        sp = s.phase == "line" and s.line and s.line.who == s.id; tg = 0.
        if sp and not s.line.text.startswith("（"):
            if s.voice: tg = s.voice.level()
            elif s.reveal < len(s.line.text): c = s.line.text[min(int(s.reveal), len(s.line.text) - 1)]; tg = 0. if c in "，。！？…—：" else .45 + .5 * abs(math.sin(s.t * 13))
        if s.phase != "exit": a.talk += ((1. if sp else 0.) - a.talk) * (1 - math.exp(-dt * 9)); a.mouth += (tg - a.mouth) * (1 - math.exp(-dt * 30))
        s.gt = max(0., s.gt - dt)
        if s.phase != "exit":                                       # 眼神：说话时看玩家，偶尔移开
            e = g.player.eye(0.); w = (s.t * .23 + s.n.i * .37) % 1; a.look = e if w < .86 or s.phase == "choice" else e + (0.55, -.25, .3); g.stage_scan = e - (0, .45, 0)
        if s.goal is not None and s.phase != "exit":
            s.sk = min(1., s.sk + dt / s.sd); h = s._head(); d = (h - s.hh) * .85; G = Shot(s.goal.eye + d * (1, .6, 1), s.goal.at + d, s.goal.fov); s.shot = lerp_shot(s.src, G, ease(s.sk)) if s.src is not None and s.sk < 1 else G
        if s.phase == "choice":
            if inp.wheel: s.sel = (s.sel - inp.wheel) % len(s.opts); g.audio.ui("move")
            for k, d in (("up", -1), ("down", 1), ("w", -1), ("s", 1)):
                if k in inp.keys: s.sel = (s.sel + d) % len(s.opts); g.audio.ui("move")
            for k in range(min(9, len(s.opts))):
                if str(k + 1) in inp.keys: s.sel = k; s.choose(k); return
        if s.phase in ("line", "choice") and (inp.keys & {"f", "space", "return"} or (inp.click and s.phase == "line")): s.confirm()

    def camera(s, eye, fwd, fov):
        """与第一人称相机混合"""
        if s.shot is None: return eye, fwd, fov
        k = s.mix if s.phase in ("enter", "exit") else 1.; t = s.t; sh = s.shot
        if k < 1: d = max(1.2, float(np.linalg.norm(sh.at - eye))); q = lerp_shot(Shot(eye, eye + norm(fwd) * d, fov), sh, k)
        else: q = sh
        w = k * .0045; e = q.eye + np.array([math.sin(t * .53) + .4 * math.sin(t * 1.31), .8 * math.sin(t * .71 + 1), math.cos(t * .47)]) * w; return e, norm(q.at - e), q.fov

    def dof(s, eye):
        """景深：对焦在眼睛"""
        return float(np.linalg.norm(s._head() - eye)), s.mix if s.phase in ("enter", "exit") else 1.
