"""批量人物骨骼动画：落脚点锁定步态 + 双骨 IK + 分层姿势通道。

坐标：人物面向 +Z，左侧为 +X，朝向角 yaw 使 +Z 转到 (sin yaw, 0, cos yaw)。
每根骨骼保存“相对绑定姿势的全局旋转” G，蒙皮矩阵为 G·(x-J)+p，因此关节不需要局部坐标轴。

姿势通道（每人 54 维，线性混合后再求解，任何切换都连续）：
  0:3 骨盆  3:6 腰  6:9 胸  9:12 颈  12:15 头（均为旋转向量）  15:18 骨盆位移(体坐标)
  18:36 左臂 / 36:54 右臂：手位置3(以臂长为单位, x 向外为正) 肘朝向3 手指方向3 掌心方向3 五指弯曲5 耸肩1
"""
import json, os
import numpy as np
from engine.core.gl import ASSETS

_S = json.load(open(os.path.join(ASSETS, "char", "skeleton.json"))); BONES, PARENT, MORPHS = _S["bones"], _S["parent"], _S["morphs"]; BI = {n: i for i, n in enumerate(BONES)}; NB = len(BONES)
ROOT_T = (0, 0, 0); G_ = 9.81
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def nrm(v, eps=1e-9): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def rotvec(v):
    """旋转向量 → 矩阵（批量 Rodrigues）"""
    a = np.linalg.norm(v, axis=-1)[..., None, None]; k = v / np.maximum(a[..., 0], 1e-9); K = np.zeros(v.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]; return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def tovec(R):
    """矩阵 → 旋转向量"""
    t = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1); a = np.arccos(t); w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1); s = np.linalg.norm(w, axis=-1, keepdims=True); return w / np.maximum(s, 1e-7) * a[..., None]


def roty(a): c, s = np.cos(a), np.sin(a); R = np.zeros(np.shape(a) + (3, 3)); R[..., 0, 0], R[..., 0, 2], R[..., 1, 1], R[..., 2, 0], R[..., 2, 2] = c, s, 1, -s, c; return R


def rotx(a): c, s = np.cos(a), np.sin(a); R = np.zeros(np.shape(a) + (3, 3)); R[..., 0, 0], R[..., 1, 1], R[..., 1, 2], R[..., 2, 1], R[..., 2, 2] = 1, c, -s, s, c; return R


def frame(y, z):
    """以 y 为主轴、z 为参考构造正交基（列向量 X,Y,Z）"""
    Y = nrm(y); X = nrm(np.cross(Y, z)); return np.stack([X, Y, np.cross(X, Y)], -1)


def ik2(a, t, l1, l2, pole):
    """双骨 IK：返回中间关节、末端与弯曲参考方向。伸直前做软限幅，避免关节突然绷直"""
    d = t - a; D = np.linalg.norm(d, axis=-1, keepdims=True); u = d / np.maximum(D, 1e-6); L = (l1 + l2)[..., None]; k = .97 * L; soft = np.where(D > k, k + (L * .9985 - k) * (1 - np.exp(-(D - k) / (L * .9985 - k))), D); D2 = np.maximum(soft, np.abs(l1 - l2)[..., None] + .02)
    c = np.clip((l1[..., None] ** 2 + D2 ** 2 - l2[..., None] ** 2) / (2 * l1[..., None] * D2), -1, 1); p = nrm(pole - (pole * u).sum(-1, keepdims=True) * u); return a + u * l1[..., None] * c + p * l1[..., None] * np.sqrt(1 - c * c), a + u * D2, p


def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


class Rig:
    """N 个人物共用一套数组。调用方每帧写入 pos/yaw/vel/look/pose 覆盖层，再调用 update"""
    def __init__(s, meshes, seeds=None):
        N = s.N = len(meshes); s.J = J = np.stack([m.J for m in meshes]); s.sole = np.array([m.sole for m in meshes]); b = BI; s.par = np.array(PARENT); s.lv = []; depth = np.zeros(NB, int)
        for i, p in enumerate(PARENT): depth[i] = 0 if p < 0 else depth[p] + 1
        g = lambda n: J[:, b[n]]; ln = lambda p, q: np.linalg.norm(g(q) - g(p), axis=1); sd = ("L", "R"); s.thigh, s.calf, s.foot, s.toe = [[b[k + x] for x in sd] for k in ("thigh", "calf", "foot", "toe")]; s.uarm, s.larm, s.hand, s.ftw, s.clav = [[b[k + x] for x in sd] for k in ("uarm", "larm", "hand", "ftwist", "clav")]
        s.l1, s.l2 = np.stack([ln("thigh" + x, "calf" + x) for x in sd], 1), np.stack([ln("calf" + x, "foot" + x) for x in sd], 1); s.a1, s.a2 = np.stack([ln("uarm" + x, "larm" + x) for x in sd], 1), np.stack([ln("larm" + x, "hand" + x) for x in sd], 1); s.arm = s.a1 + s.a2; s.leg = (s.l1 + s.l2).mean(1); s.ankle = J[:, s.foot, 1].mean(1) - s.sole; s.stand = J[:, s.thigh, 1].mean(1) - s.sole
        jt, jc, jf = J[:, s.thigh], J[:, s.calf], J[:, s.foot]; z = np.array([0, 0, 1.]); s.Bt, s.Bc = [np.swapaxes(frame(q, z), -1, -2) for q in (jc - jt, jf - jc)]
        ja, jl, jh = J[:, s.uarm], J[:, s.larm], J[:, s.hand]; u = nrm(jh - ja); e = jl - ja; ref = nrm(e - (e * u).sum(-1, keepdims=True) * u); s.Bu, s.Bl = [np.swapaxes(frame(q, ref), -1, -2) for q in (jl - ja, jh - jl)]; s.fdir = nrm(jh - jl)
        f = nrm(J[:, [b["middle1L"], b["middle1R"]]] - jh); n = nrm(np.cross(J[:, [b["index1L"], b["index1R"]]] - jh, J[:, [b["pinky1L"], b["pinky1R"]]] - jh)); n *= np.where(n[..., 1:2] < 0, 1, -1); s.hf, s.hn = f, nrm(n - (n * f).sum(-1, keepdims=True) * f); s.Bh = np.swapaxes(frame(s.hf, s.hn), -1, -2); side = np.array([1., -1.]); s.side = side
        s.grip = (J[:, [b["middle1L"], b["middle1R"]]] + jh) / 2 - jh + s.hn * .032 + s.hf * .018; th = np.cross(s.hn, s.hf); th *= np.sign(((J[:, [b["thumb2L"], b["thumb2R"]]] - jh) * th).sum(-1, keepdims=True)); s.Bprop = np.stack([np.cross(th, s.hf), th, s.hf], -1)
        # 手指弯曲轴
        s.fing = []; s.faxis = []
        for k, fn in enumerate(FINGERS):
            for q in (1, 2, 3):
                ids = [b[f"{fn}{q}{x}"] for x in sd]; ch = [b[f"{fn}{min(q + 1, 3)}{x}"] for x in sd]; pr = [b[f"{fn}{max(q - 1, 1)}{x}"] for x in sd]; d = nrm(J[:, ch] - J[:, ids] if q < 3 else J[:, ids] - J[:, pr]); ax = nrm(np.cross(d, s.hn + (0 if k else .6) * nrm(np.cross(s.hn, th)))); s.fing.append((ids, k, (.95, 1.15, .75)[q - 1] if k else (.35, .5, .55)[q - 1])); s.faxis.append(ax)
        s.skirt = [b[k] for k in ("skirtFL", "skirtFR", "skirtSL", "skirtSR", "skirtBL", "skirtBR")]
        # 状态
        r = np.random.default_rng(11); s.seed = r.random((N, 8)) if seeds is None else seeds; z2 = lambda *a: np.zeros((N, *a)); s.pos, s.yaw, s.vel, s.omega = z2(3), z2(), z2(3), z2(); s.phase = s.seed[:, 0].copy(); s.t = s.seed[:, 1] * 50; s.gy = z2(); s.fp, s.fyaw = z2(2, 3), z2(2); s.sw = np.full((N, 2), -1.); s.sdur = np.full((N, 2), .4); s.f0, s.f1, s.fy0, s.fy1 = z2(2, 3), z2(2, 3), z2(2), z2(2); s.fh = z2(2); s.pitch = z2(2); s.early = np.zeros((N, 2), bool); s.gm = np.zeros((N, 2), bool); s.gv = z2(2); s.move = z2(); s.lean = z2(2); s.skv = z2(6); s.sk = z2(6)
        s.look = np.full((N, 3), np.nan); s.lookw = z2(); s.la = z2(2); s.eye = z2(2); s.tempo = np.ones(N); s.sit, s.seat = z2(), np.full(N, .46); s.width = np.ones(N); s.pose = z2(54); s.over = z2(54); s.ow = z2(54); s.add = z2(54); s.morph = z2(10); s.G = np.tile(np.eye(3), (N, NB, 1, 1)); s.P = J.copy(); s.bones = np.zeros((N, NB, 3, 4)); s.first = True; s.first_w = True; s.ground = lambda p: np.zeros(len(p)); s.swing_amp = np.ones(N); s.energy = np.ones(N); s.events = []; s.stoop = z2(); s.reset()

    def reset(s, i=None):
        """把脚放到理想站位（传送/初始化时使用）"""
        k = np.arange(s.N) if i is None else np.atleast_1d(i); s.fp[k] = s._ideal()[k]; s.fyaw[k] = s.yaw[k, None] + np.array([.12, -.12]); s.sw[k] = -1; s.gy[k] = s.pos[k, 1]; s.pitch[k] = 0; s.move[k] = 0; s.first = True

    def _ideal(s, lead=0., yaw=None):
        y = s.yaw if yaw is None else yaw; w = (.082 + .022 * (1 - s.move)) * s.width; r = np.stack([np.cos(y), 0 * y, -np.sin(y)], -1); f = np.stack([np.sin(y), 0 * y, np.cos(y)], -1); st = (.03 * (1 - s.move) * (s.seed[:, 2] * 2 - 1)); return s.pos[:, None] + r[:, None] * (w[:, None] * s.side)[..., None] + f[:, None] * (st[:, None] * s.side)[..., None]

    # ---------------------------------------------------------------- 步态
    def _feet(s, dt):
        N = s.N; hv = s.vel.copy(); hv[:, 1] = 0; v = np.linalg.norm(hv, axis=1); s.speed = v; mv = v > .12; s.move += (np.clip(v / .55, 0, 1) - s.move) * (1 - np.exp(-dt * 7)); run = smooth((v - 1.95) / .7); s.run = run; L = s.leg; f = (1.0 * np.sqrt(np.maximum(v, .25) / 1.3) * (.80 / L) ** .5) * (1 - run) + (1.32 + .07 * np.maximum(v - 2, 0)) * run; f *= s.tempo; duty = .625 - .265 * run; s.f, s.duty = f, duty; off = np.array([0., .5]); landed = np.zeros((N, 2), bool)
        planted = s.sw < 0
        # 起步：让落后的那只脚先迈
        start = mv & ~getattr(s, "was", np.zeros(N, bool)); fw = np.stack([np.sin(s.yaw), 0 * v, np.cos(s.yaw)], -1); al = ((s.fp - s.pos[:, None]) * fw[:, None]).sum(-1); lag = np.where(al[:, 0] <= al[:, 1], 0, 1); s.phase = np.where(start, (duty - .004 - off[lag]) % 1, s.phase); s.was = mv
        s.phase = np.where(mv, (s.phase + f * dt) % 1, s.phase); ph = (s.phase[:, None] + off) % 1; s.ph = ph; s.early &= ph >= duty[:, None]
        want = mv[:, None] & planted & (ph >= duty[:, None]) & ~s.early & (planted[:, ::-1] | (run > .35)[:, None])                                 # 相位到达离地点
        # 伸展过度时提前抬脚
        ank = s.fp - s.pos[:, None]; far = np.linalg.norm(ank[..., [0, 2]], axis=-1); early = mv[:, None] & planted & (far > (.72 * L)[:, None]) & planted[:, ::-1]; early &= far >= far[:, ::-1]; early |= mv[:, None] & planted & (far > (.72 * L)[:, None]) & (run > .2)[:, None]; only = want.all(1) & (run < .35); want[only, 1] = False; go = want | early
        ideal = s._ideal(); ey = np.abs((s.fyaw - s.yaw[:, None] - np.array([.12, -.12]) + np.pi) % (2 * np.pi) - np.pi); ed = np.linalg.norm((s.fp - ideal)[..., [0, 2]], axis=-1); err = ed / .085 + ey / .55; idle = ~mv[:, None] & planted & planted[:, ::-1] & (err > 1.) & (err >= err[:, ::-1]); idle[:, 1] &= ~idle[:, 0]; s.idle_step = idle
        go |= idle; go &= ~(go[:, ::-1] & ~want) | want; T = np.where(mv, (1 - duty) / f, .36 + .05 * s.seed[:, 3]); s.f0[go], s.fy0[go], s.sw[go] = s.fp[go], s.fyaw[go], 0; s.sdur[go] = np.broadcast_to(T[:, None], (N, 2))[go]; s.p0 = getattr(s, "p0", np.zeros((N, 2))); s.p0[go] = s.pitch[go]; s.gm[go] = np.broadcast_to(mv[:, None], (N, 2))[go]; s.gv[go] = np.broadcast_to(v[:, None], (N, 2))[go]
        # 摆动
        sw = s.sw >= 0; s.sdur = np.where(sw & mv[:, None], np.minimum(s.sdur, np.broadcast_to(T[:, None], (N, 2))), s.sdur); hurry = 1 + 2.2 * np.clip((far[:, ::-1] / L[:, None] - .56) / .22, 0, 1) * (mv & (run < .5))[:, None]; s.sw[sw] += (dt / s.sdur * hurry)[sw]; k = np.clip(s.sw, 0, 1); rem = (1 - k) * s.sdur; lead = np.where(mv[:, None], rem + .5 * (duty / f)[:, None] * (.86 - .16 * run)[:, None], 0.); lead = np.minimum(lead, .62 * L[:, None] / np.maximum(v, .1)[:, None] + rem); turn = np.clip(s.omega[:, None] * rem, -1.0, 1.0); yy = s.yaw[:, None] + turn; c, sn = np.cos(turn * .5), np.sin(turn * .5); vx, vz = hv[:, None, 0], hv[:, None, 2]; vp = np.stack([vx * c + vz * sn, 0 * c, -vx * sn + vz * c], -1); tgt = s._ideal() + vp * lead[..., None]; free = sw & (k < .72); new = np.linalg.norm(s.f1 - s.f0, axis=-1) < 1e-9; kf = np.where(go | new, 1., 1 - np.exp(-dt * 24))[..., None]; s.f1 = np.where(free[..., None], s.f1 + (tgt - s.f1) * kf, s.f1); s.fy1[free] = (yy + np.array([.10, -.10]))[free]
        gh = s.ground(s.f1.reshape(-1, 3) + (0, .45, 0)).reshape(N, 2); s.f1[..., 1] = np.where(np.abs(gh - s.pos[:, 1:2]) < .55, gh, s.pos[:, 1:2]); e = np.where(s.gm, smooth(k) * .80 + (1 - (1 - k) ** 2) * .20, smooth(k)); q = s.f0 + (s.f1 - s.f0) * e[..., None]; up = np.maximum(s.f1[..., 1] - s.f0[..., 1], 0); q[..., 1] = s.f0[..., 1] + (s.f1[..., 1] - s.f0[..., 1]) * smooth(np.where(up > .02, k * 1.6, k * 1.15 - .1)); dy = (s.fy1 - s.fy0 + np.pi) % (2 * np.pi) - np.pi; amp = np.where(s.gm, .035 + .022 * s.gv + .13 * smooth((s.gv - 1.95) / .7), .045) + np.abs(s.f1[..., 1] - s.f0[..., 1]) * .35; s.fh = np.where(sw, np.sin(np.pi * k ** .85) * amp * (1 - .25 * k), 0.); s.fp = np.where(sw[..., None], q, s.fp); s.fyaw = np.where(sw, s.fy0 + dy * smooth(k), s.fyaw)
        # 支撑脚在身体转向时以前脚掌为轴碾转，不与身体拧成麻花
        yd = (s.fyaw - s.yaw[:, None] + np.pi) % (2 * np.pi) - np.pi; s.fyaw = np.where(s.sw < 0, s.fyaw - (yd - np.clip(yd, -.62, .62)), s.fyaw)
        done = sw & (s.sw >= 1); s.fp[done], s.fyaw[done], s.fh[done], s.sw[done] = s.f1[done], s.fy1[done], 0, -1; s.early |= done & (ph >= duty[:, None]) & mv[:, None]
        for i, j in zip(*np.nonzero(done)): s.events.append((int(i), int(j), float(v[i])))
        # 脚掌俯仰：脚跟着地 → 放平 → 脚跟离地 → 摆动中回勾
        w = s.move[:, None]; st = np.where(s.early, 0, ph / duty[:, None]); hs, to = (.30 - .24 * run)[:, None] * np.minimum(v / 1.2, 1.2)[:, None], (.62 + .25 * run)[:, None] * np.minimum(v / 1.2, 1.15)[:, None]; stance = -hs * np.clip(1 - st / .17, 0, 1) ** 1.5 + to * smooth((st - .60) / .40) ** 1.3; swing = s.p0 * np.clip(1 - k / .45, 0, 1) ** 1.6 - hs * smooth((k - .45) / .5); tg = np.where(s.sw >= 0, np.where(mv[:, None], swing, s.p0 * (1 - k) + .18 * np.sin(np.pi * k)), np.where(mv[:, None], stance, 0.)); s.pitch += (tg - s.pitch) * (1 - np.exp(-dt * np.where(s.sw >= 0, 60., 34.)))

    # ---------------------------------------------------------------- 主更新
    def update(s, dt):
        N, J = s.N, s.J; dt = min(max(dt, 1e-4), .1); s.t += dt; s.events.clear()
        if not s.first: s._feet(dt)
        else: s.speed = np.zeros(N); s.run = np.zeros(N); s.f = np.full(N, .9); s.duty = np.full(N, .62); s.first = False
        t, sd, m, run = s.t, s.seed, s.move, s.run; ph = s.phase * 2 * np.pi; w = m * np.clip(.35 + s.speed / 1.6, 0, 1.5); idle = 1 - m; n1 = lambda a, k: np.sin(t * a * (1 + .3 * sd[:, k]) + sd[:, k] * 40) * .6 + np.sin(t * a * 2.3 + sd[:, (k + 3) % 8] * 60) * .4; st = s.sit
        # ---- 基础姿势通道
        b = np.zeros((N, 54)); ws = n1(.42, 4); shift = np.tanh(ws * 2.4) * idle * (1 - st); br = np.sin(t * 1.55 + sd[:, 5] * 6); c, c2 = np.cos(ph), np.cos(2 * ph)
        b[:, 1] = -.085 * c * w + .02 * n1(.2, 1) * idle; b[:, 2] = (.040 * np.cos(ph - 1.95)) * w - .055 * shift; b[:, 0] = (.035 + .10 * run) * m + s.lean[:, 0] * .5; b[:, 5] = -.6 * b[:, 2] + .015 * n1(.3, 2) * idle; b[:, 4] = .055 * c * w; b[:, 3] = (.01 + .06 * run) * m + .012 * br + s.lean[:, 0] * .3 + s.stoop * .5; b[:, 7] = .120 * c * w + .03 * n1(.17, 6) * idle; b[:, 6] = .014 * br * (1 + run) + s.stoop * .5; b[:, 8] = -.4 * b[:, 2] + s.lean[:, 1]; b[:, 13] = -.06 * c * w; b[:, 9] = -s.stoop * .45; b[:, 12] = -b[:, 0] * .6 - s.stoop * .45 - .012 * c2 * w
        bob = (.016 * np.cos(2 * ph - 3.9) * (1 - run) + .035 * np.cos(2 * ph - .6) * run) * w; b[:, 15] = .020 * np.cos(ph - 1.95) * w * (1 - .5 * run) + .032 * shift; b[:, 16] = bob - .040 * np.minimum(s.speed / 1.3, 1.25) ** 1.5 * m * (1 - run) - .055 * run - .010 * np.abs(shift); b[:, 17] = 0
        for a in (0, 1):
            o = 18 + 18 * a; sg = 1 if a == 0 else -1; sg2 = -sg * c; A = (.23 + .10 * run) * w * s.swing_amp; fl = .035 + .55 * run; fw = A * sg2 + .06 + .10 * run; h = np.stack([.13 + .02 * n1(.3, a) * idle - .05 * run, -.955 + .32 * run + .05 * np.maximum(sg2, 0) * w + np.abs(fw) * .10, fw + .02 * n1(.23, 2 + a) * idle], 1); b[:, o:o + 3] = h; b[:, o + 3:o + 6] = [.30, -.1, -1.]; b[:, o + 6:o + 9] = np.stack([-.05 + 0 * c, -1 + .55 * run, .22 + .25 * np.maximum(sg2, 0) * w + .7 * run], 1); b[:, o + 9:o + 12] = [-1., -.05, -.18]; b[:, o + 12:o + 17] = np.array([.35, .28, .36, .42, .46]) + .35 * run[:, None] + .04 * n1(.5, a + 3)[:, None]; b[:, o + 17] = .01 * br + .03 * run
        # ---- 坐姿：手放腿上
        if st.any():
            sp = np.zeros(54); sp[3], sp[6] = .10, .06
            for a in (0, 1): o = 18 + 18 * a; sp[o:o + 3] = (-.02, -.60, .55); sp[o + 3:o + 6] = (.7, -.2, -.7); sp[o + 6:o + 9] = (-.35, -.25, 1); sp[o + 9:o + 12] = (-.1, -1, -.2); sp[o + 12:o + 17] = (.3, .3, .3, .35, .4)
            b = b * (1 - st[:, None]) + (sp + b * np.r_[np.ones(18) * .5, np.zeros(36)]) * st[:, None]
        tg = b * (1 - s.ow) + s.over + s.add; k = 1 - np.exp(-dt * np.r_[np.full(18, 16.), np.full(36, 17.)]); s.pose = tg.copy() if getattr(s, "snap", True) else s.pose + (tg - s.pose) * k; s.snap = False; s._solve(dt)

    def _solve(s, dt):
        N, J, q = s.N, s.J, s.pose; I = np.arange(N); Ry = roty(s.yaw); G, P = s.G, s.P; R = [rotvec(q[:, k:k + 3]) for k in (0, 3, 6, 9, 12)]
        s.gy += (s.pos[:, 1] - s.gy) * (1 - np.exp(-dt * 9)); gy = s.gy + (s.fp[..., 1].min(1) - s.gy) * .35 * (np.abs(s.fp[..., 1].min(1) - s.gy) < .5); st = smooth(s.sit)
        # 脚踝目标（绕脚跟/前脚掌转动）
        ja, jt = J[:, s.foot], J[:, s.toe]; ah = ja[..., 1] - s.sole[:, None]; ball = np.stack([jt[..., 0] - ja[..., 0], -ah, jt[..., 2] - ja[..., 2]], -1); heel = np.stack([0 * ah, -ah, -.055 + 0 * ah], -1); RyF = roty(s.fyaw)
        def ankle(pit): Rf = RyF @ rotx(pit); pv = np.where(pit[..., None] > 0, ball, heel); return Rf, s.fp + np.stack([0 * ah, ah + s.fh, 0 * ah], -1) + np.einsum("nsij,nsj->nsi", RyF, pv) - np.einsum("nsij,nsj->nsi", Rf, pv)
        Rf, an = ankle(s.pitch)
        # 骨盆高度：不允许把支撑腿拉直过头
        Rh = Ry @ R[0]; jh = J[:, 0]; off = q[:, 15:18].copy(); seat = np.stack([0 * st, 0 * st, -.42 * np.minimum(st * 1.15, 1)], -1); base = s.pos + np.einsum("nij,nj->ni", Ry, np.stack([off[:, 0], 0 * st, off[:, 2] + jh[:, 2]], -1) + seat); hip_h = jh[:, 1] - J[:, s.thigh, 1].mean(1); y = gy + s.stand * .992 + off[:, 1] + hip_h; y = y * (1 - st) + (s.pos[:, 1] + s.seat + .085 * (s.stand / .85) + hip_h) * st; hp = np.stack([base[:, 0], y, base[:, 2]], -1); hl = np.einsum("nij,nsj->nsi", Rh, J[:, s.thigh] - jh[:, None]); th = hp[:, None] + hl; hd = np.linalg.norm((an - th)[..., [0, 2]], axis=-1); LL = s.l1 + s.l2; reach = LL * .985 + np.where(s.sw >= 0, .6 * np.sin(np.pi * np.clip(s.sw, 0, 1)), 0.); lim = an[..., 1] + np.sqrt(np.maximum(reach ** 2 - hd ** 2, (.80 * LL) ** 2)) - hl[..., 1]; a_, b_ = lim[:, 0], lim[:, 1]; d = np.minimum(np.minimum(a_, b_) - hp[:, 1], 0) * (1 - st); s.drop = getattr(s, "drop", d * 1.); s.drop += (d - s.drop) * (1 - np.exp(-dt * 21)); hp[:, 1] += s.drop; th = hp[:, None] + hl
        # 后脚够不到时继续抬脚跟（真实步态的蹬离），避免脚踝被扯离地面
        D = np.linalg.norm(an - th, axis=-1); ex = np.clip((D - .975 * LL) / .10, 0, .8) * (s.sw < 0) * (s.pitch > -.02); s.xp = getattr(s, "xp", ex * 0); s.xp += (ex - s.xp) * (1 - np.exp(-dt * 45)); s.pt = s.pitch + s.xp * (s.pitch > -.02); Rf, an = ankle(s.pt)
        s.hip_y = hp[:, 1]
        G[:, 0], P[:, 0] = Rh, hp; fk = lambda c, p, L: (G.__setitem__((slice(None), c), G[:, p] @ L), P.__setitem__((slice(None), c), P[:, p] + np.einsum("nij,nj->ni", G[:, p], J[:, c] - J[:, p]))); half = rotvec(q[:, 3:6] * .5); fk(1, 0, half); fk(2, 1, half); fk(3, 2, R[2])
        # 视线：胸 12%、颈 38%、头 50%，眼球先行
        has = np.isfinite(s.look[:, 0]); ne = P[:, 3] + np.einsum("nij,nj->ni", G[:, 3], J[:, 5] - J[:, 3]) + (0, .08, 0); dl = np.where(has[:, None], s.look - ne, 0.) + (~has)[:, None] * np.stack([np.sin(s.yaw), 0 * s.yaw, np.cos(s.yaw)], -1); yb = (np.arctan2(dl[:, 0], dl[:, 2]) - s.yaw + np.pi) % (2 * np.pi) - np.pi; pb = np.arctan2(dl[:, 1], np.hypot(dl[:, 0], dl[:, 2])); near = np.abs(yb) < 2.3; ga = np.stack([np.clip(yb, -1.25, 1.25), np.clip(pb, -.6, .6)], 1) * (has & near)[:, None]; s.la += (ga - s.la) * (1 - np.exp(-dt * 5.5)); e = np.clip((ga - s.la), -.42, .42); s.eye += (e - s.eye) * (1 - np.exp(-dt * 26)); cy = np.stack([-s.la[:, 1], s.la[:, 0], 0 * s.la[:, 0]], 1)
        yc = np.stack([0 * s.la[:, 0], s.la[:, 0], 0 * s.la[:, 0]], 1) * .14; G[:, 3] = G[:, 3] @ rotvec(yc); up = np.swapaxes(Ry, 1, 2) @ G[:, 3]; stab = tovec(up) * np.array([1, 0, 1.]) * -.62; own = tovec(up) * [0, -1, 0] * .0; fk(4, 3, R[3] @ rotvec(cy * .36 + stab * .4 + own)); fk(5, 4, R[4] @ rotvec(cy * .50 + stab * .6)); hd_ = np.array([-1., 1.]); er = rotvec(np.stack([-s.eye[:, 1], s.eye[:, 0], 0 * s.eye[:, 0]], 1)); fk(6, 5, np.eye(3)); fk(7, 5, er); fk(8, 5, er)
        # 腿
        fwd = np.stack([np.sin(s.fyaw) * .75 + np.sin(s.yaw)[:, None] * .5 + np.cos(s.yaw)[:, None] * s.side * .06, 0 * s.fyaw + .15 * st[:, None], np.cos(s.fyaw) * .75 + np.cos(s.yaw)[:, None] * .5 - np.sin(s.yaw)[:, None] * s.side * .06], -1); kn, en, pp = ik2(th, an, s.l1, s.l2, fwd); s.foot_err = np.linalg.norm(en - an, axis=-1); G[:, s.thigh], P[:, s.thigh] = frame(kn - th, pp) @ s.Bt, th; G[:, s.calf], P[:, s.calf] = frame(en - kn, pp) @ s.Bc, kn; G[:, s.foot], P[:, s.foot] = Rf, en; tp = np.minimum(s.pt, 0); G[:, s.toe], P[:, s.toe] = RyF @ rotx(tp + np.maximum(s.pt, 0) * np.where(s.sw >= 0, .35, 0.)), en + np.einsum("nsij,nsj->nsi", Rf, jt - ja)
        # 臂
        a = np.stack([q[:, 18:36], q[:, 36:54]], 1); sg = np.stack([s.side, np.ones(2), np.ones(2)], 1); v3 = lambda k: a[..., k:k + 3] * sg; ch = G[:, 3][:, None]; rz = np.zeros((N, 2, 3)); lift = np.clip(a[..., 1] + .25, 0, 1.) * .42 + a[..., 17]; rz[..., 2] = lift * s.side; rz[..., 1] = -np.clip(a[..., 2] - .3, 0, .6) * .30 * s.side * np.where(a[..., 0] < .1, 1.3, .7); Gc = ch @ rotvec(rz); pc = P[:, 3][:, None] + np.einsum("nij,nsj->nsi", G[:, 3], J[:, s.clav] - J[:, 3][:, None]); G[:, s.clav], P[:, s.clav] = Gc, pc; sh = pc + np.einsum("nsij,nsj->nsi", Gc, J[:, s.uarm] - J[:, s.clav]); cw = lambda v: np.einsum("nij,nsj->nsi", G[:, 3], v); h3 = v3(0).copy(); zb = .36 * np.exp(-(h3[..., 0] ** 2 + h3[..., 1] ** 2) / .055); h3[..., 2] += np.maximum(zb - h3[..., 2], 0) ** 2 / np.maximum(zb - h3[..., 2] + .04, .04); ht = sh + cw(h3) * s.arm[..., None]
        u_ = nrm(ht - sh); po = nrm(cw(v3(3))); po = po - (po * u_).sum(-1, keepdims=True) * u_; mg = np.linalg.norm(po, axis=-1, keepdims=True); old = getattr(s, "epole", None)
        if old is not None and not s.first_w: old = Ry[:, None] @ old[..., None]; old = old[..., 0]; old = old - (old * u_).sum(-1, keepdims=True) * u_; po = nrm(old) + (po / np.maximum(mg, 1e-6) - nrm(old)) * (1 - np.exp(-dt * 26 * np.clip(mg * 1.6, .05, 1)))
        s.epole = (np.swapaxes(Ry, 1, 2)[:, None] @ nrm(po)[..., None])[..., 0]; el, he, pa = ik2(sh, ht, s.a1, s.a2, po); G[:, s.uarm], P[:, s.uarm] = frame(el - sh, pa) @ s.Bu, sh; Gl = frame(he - el, pa) @ s.Bl; G[:, s.larm], P[:, s.larm] = Gl, el; Gh = frame(cw(v3(6)), cw(v3(9))) @ s.Bh; rel = np.swapaxes(Gl, -1, -2) @ Gh; ax = s.fdir; sw, tw = s._wrist(rel, ax, dt)
        G[:, s.hand] = Gl @ rotvec(sw) @ rotvec(tw * ax); P[:, s.hand] = he; G[:, s.ftw] = Gl @ rotvec(tw * ax * .5); P[:, s.ftw] = el + np.einsum("nsij,nsj->nsi", Gl, J[:, s.ftw] - J[:, s.larm])
        for (ids, k, amt), axf in zip(s.fing, s.faxis): pr = s.par[ids]; G[:, ids] = G[:, pr] @ rotvec(axf * (a[..., 12 + k] * amt)[..., None]); P[:, ids] = P[:, pr] + np.einsum("nsij,nsj->nsi", G[:, pr], J[:, ids] - J[:, pr])
        # 衣摆：随大腿前后摆动，并带弹簧滞后
        inv = np.swapaxes(Ry, 1, 2)[:, None]; dn = (inv @ G[:, s.thigh]) @ np.array([0, -1, 0.]); fa = np.arctan2(dn[..., 2], -dn[..., 1]); L, Rr = fa[:, 0], fa[:, 1]; mean = (L + Rr) / 2; drag = -np.clip(s.speed, 0, 3) * .05; tgt = np.stack([np.maximum(L, 0) * .85 + np.maximum(mean, 0) * .1, np.maximum(Rr, 0) * .85 + np.maximum(mean, 0) * .1, mean * .5 + L * .2, mean * .5 + Rr * .2, np.minimum(L, 0) * .85 + drag, np.minimum(Rr, 0) * .85 + drag], 1); acc = (tgt - s.sk) * 190 - s.skv * 19; s.skv += acc * dt * (dt < .05); s.sk = np.where(dt < .05, s.sk + s.skv * dt, tgt); lo = tgt.copy(); s.sk[:, :2] = np.maximum(s.sk[:, :2], lo[:, :2] * .96); s.sk[:, 4:] = np.minimum(s.sk[:, 4:], np.minimum(L, Rr)[:, None] * .0 + lo[:, 4:] * .9)
        for k, i in enumerate(s.skirt): G[:, i] = Ry @ rotx(-s.sk[:, k]); P[:, i] = P[:, 0] + np.einsum("nij,nj->ni", G[:, 0], J[:, i] - J[:, 0])
        B = s.bones; B[..., :3] = G; B[..., 3] = P - s.pos[:, None] - np.einsum("nbij,nbj->nbi", G, J)

    def _wrist(s, rel, ax, dt):
        w = np.sqrt(np.maximum(1 + rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2], 0)) / 2; v = np.stack([rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]], -1) / np.maximum(4 * w, .02)[..., None]; tw = 2 * np.arctan2((v * ax).sum(-1), w); old = getattr(s, "wtw", None); tw = (tw + np.pi) % (2 * np.pi) - np.pi
        if old is not None: tw = np.where(np.abs(tw) > 2.2, np.where(old < 0, -np.abs(tw), np.abs(tw)), tw)
        sw = tovec(rel @ rotvec(-tw[..., None] * ax)); ms = np.linalg.norm(sw, axis=-1, keepdims=True); sw = sw * np.minimum(1, 1.05 / np.maximum(ms, 1e-6)); tw = np.clip(tw, -1.7, 1.7)
        if old is None or s.first_w: s.wtw, s.wsw, s.first_w = tw, sw, False
        else:
            k = 1 - np.exp(-dt * 28); lim = 9 * dt; s.wtw = old + np.clip((tw - old) * k, -lim, lim); d = (sw - s.wsw) * k; m = np.linalg.norm(d, axis=-1, keepdims=True); s.wsw = s.wsw + d * np.minimum(1, lim / np.maximum(m, 1e-6))
        return s.wsw, s.wtw[..., None]

    # ---------------------------------------------------------------- 查询
    def prop(s, i, side, mode="up"):
        """道具矩阵。grip: +Y 拇指方向 +Z 手指方向；palm: +Y 手指方向 −Z 掌心方向；其余为双手/竖直等特殊握法"""
        M = np.eye(4)
        if side == 2: M[:3, :3] = roty(s.yaw[i]) @ rotx(.10); M[:3, 3] = sum(s.P[i, h] + s.G[i, h] @ s.grip[i, k] for k, h in enumerate(s.hand)) / 2 + (0, -.01, 0); return M
        h = s.hand[side]; G = s.G[i, h]; f, n = G @ s.hf[i, side], G @ s.hn[i, side]; M[:3, 3] = s.P[i, h] + G @ s.grip[i, side]
        if mode in ("screen", "ear", "show", "paper", "tab"): M[:3, :3] = np.stack([np.cross(f, -n), f, -n], 1); M[:3, 3] += -n * .012 + f * (.02 if mode != "tab" else .05) + (n * .03 if mode == "tab" else 0)
        elif mode in ("palm", "bowl"): M[:3, :3] = np.stack([np.cross(n, f), n, f], 1); M[:3, 3] += n * (.045 if mode == "bowl" else .0) + f * .02
        elif mode in ("cane", "hang"): M[:3, :3] = roty(s.yaw[i])
        elif mode == "two": o = s.hand[1 - side]; y = nrm(M[:3, 3] - (s.P[i, o] + s.G[i, o] @ s.grip[i, 1 - side])); M[:3, :3] = frame(y, np.array([np.sin(s.yaw[i]), 0, np.cos(s.yaw[i])]))
        elif mode == "sax": R = s.G[i, 3] @ rotvec(np.array([-.12, 0, -.12])); m = s.P[i, 5] + s.G[i, 5] @ np.array([0, .018, .125]); M[:3, :3] = R; M[:3, 3] = m - R @ np.array([0, .325, -.17])
        else:
            M[:3, :3] = G @ s.Bprop[i, side]
            if mode == "cig": M[:3, 3] += f * .055 + M[:3, 1] * .012
        return M

    def head(s, i): return s.P[i, 5] + s.G[i, 5] @ np.array([0, .075, .05])
