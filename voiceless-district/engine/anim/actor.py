"""单个人物的动画状态：活动/手势分层与交叉淡入、道具、表情、口型、眨眼、视线"""
import math
import numpy as np
from engine.anim.actions import ACT, GEST, DUR, FACE, sm
from engine.anim.rig import MORPHS

MI = {k: i for i, k in enumerate(MORPHS)}; KEEP = {"umbrella", "umbrella_text", "cane", "paperlamp", "parcel"}; MIR = np.array([1, -1, -1] * 5 + [-1, 1, 1], float)


def mirror(p):
    p.L, p.R, p.wl, p.wr = p.R, p.L, p.wr, p.wl
    if p.torso is not None: p.torso = p.torso * MIR
    p.props = [(n, 1 - k if k < 2 else k, m) for n, k, m in p.props]; return p


class Actor:
    def __init__(s, rig, i, seed=.5, brow=.0):
        s.rig, s.i, s.sd = rig, i, seed; s.acts = {"idle": 1.}; s.act = "idle"; s.t = seed * 31; s.g = None; s.gq = []; s.gt = 0.; s.face = np.zeros(10); s.mood = None; s.mouth = 0.; s.mouth_w = 0.; s.talk = 0.; s.blink = 1 + seed * 3; s.brow = brow; s.props, s.fx = [], []; s.look = None; s.gl = False; s.sing = 0.

    def set(s, act):
        if act != s.act: s.act = act; s.acts.setdefault(act, 0.)

    def gesture(s, name, queue=False):
        if name not in GEST: return
        if queue and s.g: s.gq.append(name)
        else: s.g, s.gt = name, 0.

    def busy(s): return s.g is not None

    def update(s, dt, active=True):
        r, i = s.rig, s.i; s.t += dt; k = dt / .55
        for a in list(s.acts):
            s.acts[a] = min(1., s.acts[a] + k) if a == s.act else s.acts[a] - k
            if s.acts[a] <= 0 and a != s.act: del s.acts[a]
        C = np.zeros((2, 18)); W = np.zeros(2); tor = np.zeros(18); s.props, s.fx = [], []; face = s.mood; look = s.look; spd = float(np.hypot(*r.vel[i, [0, 2]])); hold = [False, False]
        def lay(p, w):
            nonlocal tor
            if p.torso is not None: tor = tor + p.torso * w
            for q, (a, wa) in enumerate(((p.L, p.wl), (p.R, p.wr))):
                if a is not None: x = w * wa; C[q] = C[q] * (1 - x) + a * x; W[q] = W[q] * (1 - x) + x
            for n, h, m in p.props:
                v = sm((w - .35) / .35)
                if v > .02: s.props.append((n, h, m, v))
        for a, w in s.acts.items():
            if a == "idle": continue
            p = ACT[a](s.t, s.sd, spd); lay(p, sm(w)); face = face or (p.face if w > .5 else None)
            if p.fx: s.fx.append(p.fx)
            if a in KEEP and w > .3: hold = [any(h in (0, 2) for _, h, _ in p.props), any(h in (1, 2) for _, h, _ in p.props)]
            if p.look is False: look = None
        if s.g is None and s.gq: s.g, s.gt = s.gq.pop(0), 0.
        if s.g:
            s.gt += dt; d = DUR[s.g]
            if s.gt >= d: s.g = None
            else:
                p = GEST[s.g](s.gt, d); one = p.R is not None and p.L is None
                if hold[1] and one: p = mirror(p)
                if hold[0]: p.L = None; p.props = [q for q in p.props if q[1] != 0]
                if hold[1]: p.R = None; p.props = [q for q in p.props if q[1] != 1]
                e = max(p.wl if p.L is not None else 0, p.wr if p.R is not None else 0) if (p.L is not None or p.R is not None) else 1.; pr = p.props; p.props = []; lay(p, 1.); s.props += [(n, h, m, sm((e - .5) / .3)) for n, h, m in pr if e > .52]; face = face if s.talk > .3 else (p.face or face); p.fx and s.fx.append(p.fx)
        o = np.zeros(54); o[18:36], o[36:54] = C; w = np.zeros(54); w[18:36], w[36:54] = W; r.over[i], r.ow[i] = o, w; r.add[i, :18] = tor; r.look[i] = np.nan if look is None else look
        # 表情
        tg = np.zeros(10); tg[MI["browUp"]] = s.brow + .10; tg[MI["smile"]] = .10
        for n, v in FACE.get(face, {}).items(): tg[MI[n]] += v
        m = s.mouth * s.talk; tt = s.t * 9.3; wide = .5 + .5 * math.sin(tt * .83 + s.sd * 9); tg[MI["open"]] += m * .50; tg[MI["ooh"]] += m * .45 * (1 - wide); tg[MI["eeh"]] += m * .40 * wide; s.blink -= dt; b = 0.
        if s.blink < .16: b = math.sin(max(s.blink, 0) / .16 * math.pi) if s.blink > 0 else 0.
        if s.blink <= 0: s.blink = 1.6 + 3.8 * ((s.t * 7.13 + s.sd) % 1.)
        k = 1 - np.exp(-dt * np.array([40, 40, 26, 7, 7, 8, 8, 24, 24, 8.])); s.face += (tg - s.face) * k; f = s.face.copy(); f[0] = max(f[0], b); f[1] = max(f[1], b); f[2] = min(f[2], .55 - .28 * f[3]); r.morph[i] = np.clip(f, 0, 1)   # 笑着说话时少张口，舌头不外露
