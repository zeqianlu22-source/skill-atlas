"""对话导演：靠近→让 NPC 停步转身→镜头平滑推进→对白/手势/口型→选项→分支→平滑交还第一人称"""

import math
import numpy as np
from engine.anim.actions import DUR, ACT, GEST, ZH
from engine.core.mathx import norm

WIDE = {
    "bow",
    "kneel",
    "salute",
    "guide",
    "point",
    "point_l",
    "wave",
    "dance",
    "sing",
    "cross",
    "terminal",
    "holo",
    "give",
    "arm",
    "arm_l",
    "scan",
    "clap",
    "sign",
    "preach",
    "grill",
}
ease = lambda x: (lambda y: y * y * y * (y * (6 * y - 15) + 10))(min(max(x, 0.0), 1.0))


class Shot:
    """机位：眼睛、注视点、垂直视场"""

    __slots__ = ("eye", "at", "fov")

    def __init__(self, eye, at, fov):
        self.eye, self.at, self.fov = np.array(eye, float), np.array(at, float), fov


def lerp_shot(a, b, k):
    """绕注视点插值，避免镜头穿过人物"""
    at = a.at + (b.at - a.at) * k
    u, v = a.eye - at, b.eye - at
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    w = u / max(lu, 1e-6) * (1 - k) + v / max(lv, 1e-6) * k
    n = np.linalg.norm(w)
    return Shot(at + (w / n if n > 0.15 else v / lv) * (lu + (lv - lu) * k), at, a.fov + (b.fov - a.fov) * k)


class Talk:
    """一次对话的完整过程，从靠近到交还视角"""

    def __init__(self, game, npc):
        g = self.g = game
        self.n = npc
        self.id = npc.id
        self.a = g.crowd.act[npc.i]
        self.st = g.story
        self.first = npc.id not in self.st.d["met"]
        self.t = 0.0
        self.phase = "enter"
        self.pt = 0.0
        self.sel = 0
        self.opts = []
        self.line = None
        self.k = 0
        self.reveal = 0.0
        self.hubbed = False
        self.mix = 0.0
        self.shot = self.goal = self.src = None
        self.sk = 1.0
        self.side = 1
        self.beat = 0
        self.voice = None
        self.auto = 0.0
        self.gname = ""
        self.gt = 0.0
        self.over = False
        self.dur = 1.0
        self.hist = []
        self.end_after = None
        self.hold = 0.0
        g.crowd.begin_talk(npc)
        g.player.v[:] = 0
        entry = self.st.entry(npc.id)
        self.node = None
        self.next = entry
        if self.first:
            self.st.d["met"].append(npc.id)
            g.on_met(npc.id)

    # ---------------------------------------------------------------- 剧本推进
    def _goto(self, nid):
        self.node = self.st.S[self.id][nid]
        self.k = 0
        self.st.apply(self.node.eff, self.id)
        L = [l for l in self.node.lines]
        if nid == "hub" and self.hubbed:
            L = []  # 重复回到枢纽时直接给选项
        if nid == "hub":
            self.hubbed = True
        self.lines = L
        self.nid = nid
        self._advance()

    def _advance(self):
        self.stop_voice()
        if self.k < len(self.lines):
            self._say(self.lines[self.k])
            self.k += 1
            return
        o = self.st.options(self.id, self.nid)
        if o:
            self.opts = o
            self.sel = next((i for i, c in enumerate(o) if not self.st.is_read(c)), 0)
            self.phase = "choice"
            self.pt = 0.0
            self.line = None
            self._cut("choice")
        elif self.node.next:
            self._goto(self.node.next)
        else:
            self._leave()

    def _say(self, l):
        self.line = l
        self.phase = "line"
        self.pt = 0.0
        self.reveal = 0.0
        self.auto = 0.0
        self.st.apply(l.eff, self.id)
        g = self.g
        a = self.a
        if l.who == self.id:
            a.mood = None if l.mood == "calm" else l.mood
            self.gname = ""
            if l.gest in GEST:
                a.gesture(l.gest)
                g.audio.gesture(l.gest, g.crowd.rig.head(self.n.i))
                self.gname, self.gt = ZH.get(l.gest, ""), DUR[l.gest]
            elif l.gest in ACT:
                a.set(l.gest)
                self.gname, self.gt = {
                    "sign": "手语",
                    "dance": "起舞",
                    "preach": "布道",
                    "cards": "翻牌",
                    "write": "书写",
                    "grill": "翻烤",
                }.get(l.gest, ""), 3.0
            if l.gest not in ACT and a.act in ("sign", "dance", "preach", "cards", "write", "grill"):
                a.set("idle")
            silent = l.text.startswith("（")
            self.voice = None if silent else g.audio.voice(self.id, l.text, lambda: g.crowd.rig.head(self.n.i))
            self.dur = self.voice.dur if self.voice else max(1.2, len(l.text) * 0.15)
            self._cut("wide" if l.gest in WIDE else "line")
        else:
            self.dur = max(1.4, len(l.text) * 0.14)
            a.mood = a.mood if l.who == "*" else None
            self.gname = ""
            self._cut("*" if l.who == "*" else "me")
        self.hist.append((l.who, l.text))
        self.st.d["log"].append([self.id, l.who, l.text])
        del self.st.d["log"][:-600]

    def stop_voice(self):
        if self.voice:
            self.voice.stop(0.08)
            self.voice = None

    def choose(self, i):
        if self.phase != "choice" or not 0 <= i < len(self.opts) or self.pt < 0.15:
            return
        c = self.opts[i]
        self.st.choose(self.id, c)
        self.g.audio.ui("select")
        self.st.d["log"].append([self.id, "me", c.text])
        self.hist.append(("me", c.text))
        self.opts = []
        self.a.mood = None
        self._goto(c.to)

    def _leave(self):
        self.phase = "exit"
        self.pt = 0.0
        self.line = None
        self.stop_voice()
        self.src = self.shot
        self.a.g = None if self.a.gt < 0.3 else self.a.g
        self.a.mood = None
        self.g.crowd.end_talk(self.n)

    def abort(self):
        """Esc 跳出对话：同样走平滑退出"""
        if self.phase != "exit":
            self._leave()

    def confirm(self):
        if self.phase == "line":
            if self.reveal < len(self.line.text) and self.pt > 0.12:
                self.reveal = len(self.line.text)
            elif self.pt > 0.25:
                self._advance()
        elif self.phase == "choice":
            self.choose(self.sel)

    # ---------------------------------------------------------------- 机位
    def _head(self):
        return self.g.crowd.rig.head(self.n.i)

    def _base(self):
        """NPC 正面基准方向：从 NPC 指向玩家，且不偏离其身体朝向过多"""
        p = self.g.crowd.rig.pos[self.n.i]
        q = self.g.player.p
        a = math.atan2(q[0] - p[0], q[2] - p[2])
        if self.g.crowd.rig.sit[self.n.i] > 0.3 or hasattr(self.n, "fixed"):
            y = self.n.home_yaw if not hasattr(self.n, "fixed") else a
            d = (a - y + math.pi) % (2 * math.pi) - math.pi
            a = y + max(-0.9, min(0.9, d))
        return a

    def _clear(self, h, eye):
        """这个机位能用：视线通畅，且镜头不在墙里或悬空处"""
        w = self.g.world
        return (
            self._open(h, eye)
            and w.ground1(eye[0], eye[1], eye[2], 0.0) > eye[1] - 6
            and not w.push(eye[0], eye[2], eye[1] - 0.3, 0.14, 0.0, 0.5)[2]
        )

    def _open(self, h, eye):
        """镜头与人物头部之间没有建筑、行人或车辆"""
        g = self.g
        if not g.world.los(h, eye, 0.0):
            return False
        O = g.crowd.rig.P[:, 5]
        d = eye - h
        L = np.linalg.norm(d)
        t = np.clip((O - h) @ d / (L * L), 0.15, 1.05)
        q = np.linalg.norm(O - (h + d * t[:, None]), axis=1)
        q[self.n.i] = 9
        if q.min() < 0.30:
            return False
        s = h + d * np.linspace(0.3, 1.05, 6)[:, None]
        for c in g.traffic.cars:
            x, z, sn, cs = s[:, 0] - c.p[0], s[:, 2] - c.p[1], math.sin(c.yaw), math.cos(c.yaw)
            top = dict(truck=3.4, van=2.5).get(c.kind, 1.7)
            in_car = (np.abs(x * cs - z * sn) < c.hx + 0.3) & (np.abs(x * sn + z * cs) < c.hz + 0.3)
            if (in_car & (s[:, 1] < top) & (s[:, 1] > 0)).any():
                return False
        return True

    def _cut(self, kind, recut=False):
        """换机位。recut：说话途中镜头被挡住时重选，找不到更好的就保持不动"""
        h = self._head()
        b = self._base()
        g = self.g
        self.beat += 1
        if kind == "line":
            self.side = -self.side if self.beat % 2 else self.side
        spec = dict(
            line=(0.40, 1.18 + 0.16 * (self.beat % 3), 31, 0.02),
            wide=(0.34, 2.35, 38, -0.22),
            choice=(0.42, 1.75, 35, -0.08),
            me=(0.50, 1.9, 36, -0.10),
            **{"*": (0.30, 1.35, 30, 0.0)}
        )[kind]
        an, dist, fov, dy = spec
        best = None
        road = lambda p: p[1] > 0 and (abs(p[0]) < 7 or abs(p[2]) < 5)
        for sd, lane in ((self.side, False), (-self.side, False), (self.side, True), (-self.side, True)):
            for da, kd in ((0, 1), (-0.2, 1), (0.35, 1), (-0.4, 0.85), (0, 0.72), (0.8, 0.8), (1.15, 0.7), (0, 0.5)):
                a = b + sd * max(0.06, an + da)
                e = h + np.array([math.sin(a) * dist * kd, dy * 0.5 + 0.015, math.cos(a) * dist * kd])
                if (lane or not road(e) or road(h)) and self._clear(h, e):  # 人在路边时，机位尽量不放在车道上
                    best = (sd, a, e, dist * kd)
                    break
            if best:
                break
        if best is None:
            if recut:
                return
            a = b
            e = h + np.array([math.sin(a), 0.02, math.cos(a)]) * 0.75
            best = (self.side, a, e, 0.75)
        sd, a, e, dist = best
        self.side = sd
        if dy < 0 and not self.g.world.los(h - (0, 0.42, 0), e, 0.0):
            fov, dy = fov * 0.66, 0.02  # 柜台挡住身体时收紧取景，避免半幅画面都是台面
        r = np.array([math.cos(a), 0, -math.sin(a)])  # 人物放在画面三分线，选项时更靠左
        off = {"choice": 0.26, "wide": 0.10, "me": 0.16}.get(kind, 0.13) * dist * math.tan(math.radians(fov) / 2) * 1.78
        at = h + (0, dy, 0) + r * off
        ns = Shot(e, at, math.radians(fov))
        self.src = self.shot
        self.goal = ns
        self.sk = 0.0 if self.shot is not None else 1.0
        self.sd = 1.0 if kind in ("choice", "me") else 1.15
        self.hh = h
        self.kind, self.blocked = kind, 0.0
        if self.shot is None:
            self.shot = ns
        elif recut or not all(self._open(h, lerp_shot(self.shot, ns, k).eye) for k in (0.2, 0.4, 0.6, 0.8)):
            self.sk, self.shot, g.sc.cut = 1.0, ns, True  # 平移途中会被挡住时直接切镜

    # ---------------------------------------------------------------- 每帧
    def update(self, dt, inp):
        self.t += dt
        self.pt += dt
        g, a = self.g, self.a
        rig = g.crowd.rig
        i = self.n.i
        if self.phase == "enter":
            self.mix = ease(self.pt / 1.05)
            if self.goal is None and self.pt > 0.12:
                self._cut("choice")
            if self.pt > 1.05:
                self._goto(self.next)
        elif self.phase == "line":
            n = len(self.line.text)
            self.reveal = min(n, self.reveal + dt * n / max(0.4, self.dur * 0.92))
            done = self.reveal >= n and (self.voice is None or self.voice.done())
            self.auto += dt if done else 0.0
            if g.set["autoplay"] and self.auto > 1.1:
                self._advance()
        elif self.phase == "exit":
            self.mix = 1 - ease(self.pt / 0.95)
            a.talk = max(0.0, a.talk - dt * 4)
            if self.pt > 0.95:
                self.over = True
                a.talk = 0.0
                a.mouth = 0.0
        # 口型：语音包络优先；无语音时按字形节奏
        sp = self.phase == "line" and self.line and self.line.who == self.id
        tg = 0.0
        if sp and not self.line.text.startswith("（"):
            if self.voice:
                tg = self.voice.level()
            elif self.reveal < len(self.line.text):
                c = self.line.text[min(int(self.reveal), len(self.line.text) - 1)]
                tg = 0.0 if c in "，。！？…—：" else 0.45 + 0.5 * abs(math.sin(self.t * 13))
        if self.phase != "exit":
            a.talk += ((1.0 if sp else 0.0) - a.talk) * (1 - math.exp(-dt * 9))
            a.mouth += (tg - a.mouth) * (1 - math.exp(-dt * 30))
        self.gt = max(0.0, self.gt - dt)
        if self.phase != "exit":  # 眼神：说话时看玩家，偶尔移开
            e = g.player.eye(0.0)
            w = (self.t * 0.23 + self.n.i * 0.37) % 1
            a.look = e if w < 0.86 or self.phase == "choice" else e + (0.55, -0.25, 0.3)
            g.stage_scan = e - (0, 0.45, 0)
        if self.goal is not None and self.phase != "exit":
            self.sk = min(1.0, self.sk + dt / self.sd)
            h = self._head()
            d = (h - self.hh) * 0.85
            G = Shot(self.goal.eye + d * (1, 0.6, 1), self.goal.at + d, self.goal.fov)
            self.shot = lerp_shot(self.src, G, ease(self.sk)) if self.src is not None and self.sk < 1 else G
            if self.phase != "enter":
                self.blocked = 0.0 if self._open(h, self.shot.eye) else self.blocked + dt
                if self.blocked > 0.35:
                    self.blocked = 0.0
                    self._cut(self.kind, True)
        if self.phase == "choice":
            if inp.wheel:
                self.sel = (self.sel - inp.wheel) % len(self.opts)
                g.audio.ui("move")
            for k, d in (("up", -1), ("down", 1), ("w", -1), ("s", 1)):
                if k in inp.keys:
                    self.sel = (self.sel + d) % len(self.opts)
                    g.audio.ui("move")
            for k in range(min(9, len(self.opts))):
                if str(k + 1) in inp.keys:
                    self.sel = k
                    self.choose(k)
                    return
        if self.phase in ("line", "choice") and (inp.keys & {"f", "space", "return"} or (inp.click and self.phase == "line")):
            self.confirm()

    def camera(self, eye, fwd, fov):
        """与第一人称相机混合"""
        if self.shot is None:
            return eye, fwd, fov
        k = self.mix if self.phase in ("enter", "exit") else 1.0
        t = self.t
        sh = self.shot
        if k < 1:
            d = max(1.2, float(np.linalg.norm(sh.at - eye)))
            q = lerp_shot(Shot(eye, eye + norm(fwd) * d, fov), sh, k)
        else:
            q = sh
        w = k * 0.0045
        e = (
            q.eye
            + np.array([math.sin(t * 0.53) + 0.4 * math.sin(t * 1.31), 0.8 * math.sin(t * 0.71 + 1), math.cos(t * 0.47)]) * w
        )
        return e, norm(q.at - e), q.fov

    def dof(self, eye):
        """景深：对焦在眼睛"""
        return float(np.linalg.norm(self._head() - eye)), self.mix if self.phase in ("enter", "exit") else 1.0
