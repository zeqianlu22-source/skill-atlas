"""单个人物的动画状态：活动/手势分层与交叉淡入、道具、表情、口型、眨眼、视线"""

import math
import numpy as np
from engine.anim.actions import ACT, GEST, DUR, FACE, sm
from engine.anim.rig import MORPHS

MI = {k: i for i, k in enumerate(MORPHS)}
KEEP = {"umbrella", "umbrella_text", "cane", "paperlamp", "parcel"}
MIR = np.array([1, -1, -1] * 5 + [-1, 1, 1], float)


def mirror(p):
    p.L, p.R, p.wl, p.wr = p.R, p.L, p.wr, p.wl
    if p.torso is not None:
        p.torso = p.torso * MIR
    p.props = [(n, 1 - k if k < 2 else k, m) for n, k, m in p.props]
    return p


class Actor:
    """单个人物的动画状态"""

    def __init__(self, rig, i, seed=0.5, brow=0.0):
        self.rig, self.i, self.sd = rig, i, seed
        self.acts = {"idle": 1.0}
        self.act = "idle"
        self.t = seed * 31
        self.g = None
        self.gq = []
        self.gt = 0.0
        self.face = np.zeros(10)
        self.mood = None
        self.mouth = 0.0
        self.mouth_w = 0.0
        self.talk = 0.0
        self.blink = 1 + seed * 3
        self.brow = brow
        self.props, self.fx = [], []
        self.look = None
        self.gl = False
        self.sing = 0.0

    def set(self, act):
        if act != self.act:
            self.act = act
            self.acts.setdefault(act, 0.0)

    def gesture(self, name, queue=False):
        if name not in GEST:
            return
        if queue and self.g:
            self.gq.append(name)
        else:
            self.g, self.gt = name, 0.0

    def busy(self):
        return self.g is not None

    def update(self, dt, active=True):
        r, i = self.rig, self.i
        self.t += dt
        k = dt / 0.55
        for a in list(self.acts):
            self.acts[a] = min(1.0, self.acts[a] + k) if a == self.act else self.acts[a] - k
            if self.acts[a] <= 0 and a != self.act:
                del self.acts[a]
        C = np.zeros((2, 18))
        W = np.zeros(2)
        tor = np.zeros(18)
        self.props, self.fx = [], []
        face = self.mood
        look = self.look
        spd = float(np.hypot(*r.vel[i, [0, 2]]))
        hold = [False, False]

        def lay(p, w):
            nonlocal tor
            if p.torso is not None:
                tor = tor + p.torso * w
            for q, (a, wa) in enumerate(((p.L, p.wl), (p.R, p.wr))):
                if a is not None:
                    x = w * wa
                    C[q] = C[q] * (1 - x) + a * x
                    W[q] = W[q] * (1 - x) + x
            for n, h, m in p.props:
                v = sm((w - 0.35) / 0.35)
                if v > 0.02:
                    self.props.append((n, h, m, v))

        for a, w in self.acts.items():
            if a == "idle":
                continue
            p = ACT[a](self.t, self.sd, spd)
            lay(p, sm(w))
            face = face or (p.face if w > 0.5 else None)
            if p.fx:
                self.fx.append(p.fx)
            if a in KEEP and w > 0.3:
                hold = [any(h in (0, 2) for _, h, _ in p.props), any(h in (1, 2) for _, h, _ in p.props)]
            if p.look is False:
                look = None
        if self.g is None and self.gq:
            self.g, self.gt = self.gq.pop(0), 0.0
        if self.g:
            self.gt += dt
            d = DUR[self.g]
            if self.gt >= d:
                self.g = None
            else:
                p = GEST[self.g](self.gt, d)
                one = p.R is not None and p.L is None
                if hold[1] and one:
                    p = mirror(p)
                if hold[0]:
                    p.L = None
                    p.props = [q for q in p.props if q[1] != 0]
                if hold[1]:
                    p.R = None
                    p.props = [q for q in p.props if q[1] != 1]
                e = (
                    max(p.wl if p.L is not None else 0, p.wr if p.R is not None else 0)
                    if (p.L is not None or p.R is not None)
                    else 1.0
                )
                pr = p.props
                p.props = []
                lay(p, 1.0)
                self.props += [(n, h, m, sm((e - 0.5) / 0.3)) for n, h, m in pr if e > 0.52]
                face = face if self.talk > 0.3 else (p.face or face)
                p.fx and self.fx.append(p.fx)
        o = np.zeros(54)
        o[18:36], o[36:54] = C
        w = np.zeros(54)
        w[18:36], w[36:54] = W
        r.over[i], r.ow[i] = o, w
        r.add[i, :18] = tor
        r.look[i] = np.nan if look is None else look
        # 表情
        tg = np.zeros(10)
        tg[MI["browUp"]] = self.brow + 0.10
        tg[MI["smile"]] = 0.10
        for n, v in FACE.get(face, {}).items():
            tg[MI[n]] += v
        m = self.mouth * self.talk
        tt = self.t * 9.3
        wide = 0.5 + 0.5 * math.sin(tt * 0.83 + self.sd * 9)
        tg[MI["open"]] += m * 0.50
        tg[MI["ooh"]] += m * 0.45 * (1 - wide)
        tg[MI["eeh"]] += m * 0.40 * wide
        self.blink -= dt
        b = 0.0
        if self.blink < 0.16:
            b = math.sin(max(self.blink, 0) / 0.16 * math.pi) if self.blink > 0 else 0.0
        if self.blink <= 0:
            self.blink = 1.6 + 3.8 * ((self.t * 7.13 + self.sd) % 1.0)
        k = 1 - np.exp(-dt * np.array([40, 40, 26, 7, 7, 8, 8, 24, 24, 8.0]))
        self.face += (tg - self.face) * k
        f = self.face.copy()
        f[0] = max(f[0], b)
        f[1] = max(f[1], b)
        f[2] = min(f[2], 0.55 - 0.28 * f[3])
        r.morph[i] = np.clip(f, 0, 1)  # 笑着说话时少张口，舌头不外露
