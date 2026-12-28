"""批量人物骨骼动画：落脚点锁定步态 + 双骨 IK + 分层姿势通道。

走路与跑步的全身曲线来自 CMU 动作捕捉库的真人周期（assets/anim/gait.npz，见 tools/build_gait.py），
按归一化速度 v/√(gL) 在三档之间插值；落脚点锁定与 IK 保证脚不滑、膝不反折。

坐标：人物面向 +Z，左侧为 +X，朝向角 yaw 使 +Z 转到 (sin yaw, 0, cos yaw)。
每根骨骼保存“相对绑定姿势的全局旋转” G，蒙皮矩阵为 G·(x-J)+p，因此关节不需要局部坐标轴。

姿势通道（每人 54 维，线性混合后再求解，任何切换都连续）：
  0:3 骨盆  3:6 腰  6:9 胸  9:12 颈  12:15 头（均为旋转向量）  15:18 骨盆位移(体坐标)
  18:36 左臂 / 36:54 右臂：手位置3(以臂长为单位, x 向外为正) 肘朝向3 手指方向3 掌心方向3 五指弯曲5 耸肩1
"""

import json, os
import numpy as np
from engine.core.gl import ASSETS

_S = json.load(open(os.path.join(ASSETS, "char", "skeleton.json")))
BONES, PARENT, MORPHS = _S["bones"], _S["parent"], _S["morphs"]
BI = {n: i for i, n in enumerate(BONES)}
NB = len(BONES)
ROOT_T = (0, 0, 0)
G_ = 9.81
_g = np.load(os.path.join(ASSETS, "anim", "gait.npz"))
GAIT = {k: _g[k].astype(float) if k != "names" else [str(n) for n in _g[k]] for k in _g.files}
GK, GS = GAIT["body"].shape[2], GAIT["feet"].shape[2]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def nrm(v, eps=1e-9):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def rotvec(v):
    """旋转向量 → 矩阵（批量 Rodrigues）"""
    a = np.linalg.norm(v, axis=-1)[..., None, None]
    k = v / np.maximum(a[..., 0], 1e-9)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = (
        -k[..., 2],
        k[..., 1],
        k[..., 2],
        -k[..., 0],
        -k[..., 1],
        k[..., 0],
    )
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def tovec(R):
    """矩阵 → 旋转向量"""
    t = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    a = np.arccos(t)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.linalg.norm(w, axis=-1, keepdims=True)
    return w / np.maximum(s, 1e-7) * a[..., None]


def roty(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0], R[..., 0, 2], R[..., 1, 1], R[..., 2, 0], R[..., 2, 2] = c, s, 1, -s, c
    return R


def rotx(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0], R[..., 1, 1], R[..., 1, 2], R[..., 2, 1], R[..., 2, 2] = 1, c, -s, s, c
    return R


def frame(y, z):
    """以 y 为主轴、z 为参考构造正交基（列向量 X,Y,Z）"""
    Y = nrm(y)
    X = nrm(np.cross(Y, z))
    return np.stack([X, Y, np.cross(X, Y)], -1)


def ik2(a, t, l1, l2, pole):
    """双骨 IK：返回中间关节、末端与弯曲参考方向。伸直前做软限幅，避免关节突然绷直"""
    d = t - a
    D = np.linalg.norm(d, axis=-1, keepdims=True)
    u = d / np.maximum(D, 1e-6)
    L = (l1 + l2)[..., None]
    k = 0.98 * L
    soft = np.where(D > k, k + (L * 0.9985 - k) * (1 - np.exp(-(D - k) / (L * 0.9985 - k))), D)
    D2 = np.maximum(soft, np.abs(l1 - l2)[..., None] + 0.02)
    c = np.clip((l1[..., None] ** 2 + D2**2 - l2[..., None] ** 2) / (2 * l1[..., None] * D2), -1, 1)
    p = nrm(pole - (pole * u).sum(-1, keepdims=True) * u)
    return a + u * l1[..., None] * c + p * l1[..., None] * np.sqrt(1 - c * c), a + u * D2, p


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def mirror_gait(A):
    """步态曲线左右互换（最后两维：相位 × 通道）"""
    A = np.roll(A, -(GK // 2), -2)
    c = A[..., :18] * np.r_[np.tile([1.0, -1, -1], 5), -1, 1, 1]
    return np.concatenate([c, A[..., 28:38], A[..., 18:28]], -1)


class Rig:
    """N 个人物共用一套数组。调用方每帧写入 pos/yaw/vel/look/pose 覆盖层，再调用 update"""

    def __init__(self, meshes, seeds=None):
        N = self.N = len(meshes)
        self.J = J = np.stack([m.J for m in meshes])
        self.sole = np.array([m.sole for m in meshes])
        b = BI
        self.par = np.array(PARENT)
        self.lv = []
        depth = np.zeros(NB, int)
        for i, p in enumerate(PARENT):
            depth[i] = 0 if p < 0 else depth[p] + 1
        g = lambda n: J[:, b[n]]
        ln = lambda p, q: np.linalg.norm(g(q) - g(p), axis=1)
        sd = ("L", "R")
        self.thigh, self.calf, self.foot, self.toe = [[b[k + x] for x in sd] for k in ("thigh", "calf", "foot", "toe")]
        self.uarm, self.larm, self.hand, self.ftw, self.clav = [
            [b[k + x] for x in sd] for k in ("uarm", "larm", "hand", "ftwist", "clav")
        ]
        self.l1, self.l2 = np.stack([ln("thigh" + x, "calf" + x) for x in sd], 1), np.stack(
            [ln("calf" + x, "foot" + x) for x in sd], 1
        )
        self.a1, self.a2 = np.stack([ln("uarm" + x, "larm" + x) for x in sd], 1), np.stack(
            [ln("larm" + x, "hand" + x) for x in sd], 1
        )
        self.arm = self.a1 + self.a2
        self.leg = (self.l1 + self.l2).mean(1)
        self.ankle = J[:, self.foot, 1].mean(1) - self.sole
        self.stand = J[:, self.thigh, 1].mean(1) - self.sole
        jt, jc, jf = J[:, self.thigh], J[:, self.calf], J[:, self.foot]
        z = np.array([0, 0, 1.0])
        self.Bt, self.Bc = [np.swapaxes(frame(q, z), -1, -2) for q in (jc - jt, jf - jc)]
        ja, jl, jh = J[:, self.uarm], J[:, self.larm], J[:, self.hand]
        u = nrm(jh - ja)
        e = jl - ja
        ref = nrm(e - (e * u).sum(-1, keepdims=True) * u)
        self.Bu, self.Bl = [np.swapaxes(frame(q, ref), -1, -2) for q in (jl - ja, jh - jl)]
        self.fdir = nrm(jh - jl)
        f = nrm(J[:, [b["middle1L"], b["middle1R"]]] - jh)
        n = nrm(np.cross(J[:, [b["index1L"], b["index1R"]]] - jh, J[:, [b["pinky1L"], b["pinky1R"]]] - jh))
        n *= np.where(n[..., 1:2] < 0, 1, -1)
        self.hf, self.hn = f, nrm(n - (n * f).sum(-1, keepdims=True) * f)
        self.Bh = np.swapaxes(frame(self.hf, self.hn), -1, -2)
        side = np.array([1.0, -1.0])
        self.side = side
        self.grip = (J[:, [b["middle1L"], b["middle1R"]]] + jh) / 2 - jh + self.hn * 0.032 + self.hf * 0.018
        th = np.cross(self.hn, self.hf)
        th *= np.sign(((J[:, [b["thumb2L"], b["thumb2R"]]] - jh) * th).sum(-1, keepdims=True))
        self.Bprop = np.stack([np.cross(th, self.hf), th, self.hf], -1)
        # 手指弯曲轴
        self.fing = []
        self.faxis = []
        for k, fn in enumerate(FINGERS):
            for q in (1, 2, 3):
                ids = [b[f"{fn}{q}{x}"] for x in sd]
                ch = [b[f"{fn}{min(q + 1, 3)}{x}"] for x in sd]
                pr = [b[f"{fn}{max(q - 1, 1)}{x}"] for x in sd]
                d = nrm(J[:, ch] - J[:, ids] if q < 3 else J[:, ids] - J[:, pr])
                ax = nrm(np.cross(d, self.hn + (0 if k else 0.6) * nrm(np.cross(self.hn, th))))
                self.fing.append((ids, k, (0.95, 1.15, 0.75)[q - 1] if k else (0.35, 0.5, 0.55)[q - 1]))
                self.faxis.append(ax)
        self.skirt = [b[k] for k in ("skirtFL", "skirtFR", "skirtSL", "skirtSR", "skirtBL", "skirtBR")]
        # 状态
        r = np.random.default_rng(11)
        self.seed = r.random((N, 8)) if seeds is None else seeds
        z2 = lambda *a: np.zeros((N, *a))
        self.pos, self.yaw, self.vel, self.omega = z2(3), z2(), z2(3), z2()
        self.phase = self.seed[:, 0].copy()
        self.t = self.seed[:, 1] * 50
        self.gy = z2()
        self.fp, self.fyaw = z2(2, 3), z2(2)
        self.sw = np.full((N, 2), -1.0)
        self.sdur = np.full((N, 2), 0.4)
        self.f0, self.f1, self.fy0, self.fy1 = z2(2, 3), z2(2, 3), z2(2), z2(2)
        self.fh = z2(2)
        self.pitch = z2(2)
        self.early = np.zeros((N, 2), bool)
        self.gm = np.zeros((N, 2), bool)
        self.gv = z2(2)
        self.move = z2()
        self.lean = z2(2)
        self.skv = z2(6)
        self.sk = z2(6)
        self.look = np.full((N, 3), np.nan)
        self.lookw = z2()
        self.la = z2(2)
        self.eye = z2(2)
        self.tempo = np.ones(N)
        self.sit, self.seat = z2(), np.full(N, 0.46)
        self.width = np.ones(N)
        self.pose = z2(54)
        self.over = z2(54)
        self.ow = z2(54)
        self.add = z2(54)
        self.morph = z2(10)
        self.G = np.tile(np.eye(3), (N, NB, 1, 1))
        self.P = J.copy()
        self.bones = np.zeros((N, NB, 3, 4))
        self.first = True
        self.ph, self.pushed = np.zeros((N, 2)), np.zeros((N, 2))
        self.first_w = True
        self.ground = lambda p: np.zeros(len(p))
        self.swing_amp = np.ones(N)
        self.energy = np.ones(N)
        self.events = []
        self.stoop = z2()
        self.gu, self.gw, self.pcor = z2(), z2(54), z2()
        nm = GAIT["names"]
        self.set_gait([nm[int(q * len(nm)) % len(nm)] for q in self.seed[:, 6]], self.seed[:, 7] > 0.5)
        self.reset()

    def set_gait(self, names, mirror=None):
        """给每个人指定一种真人走法；mirror 为左右互换，同一走法也能有两种惯用侧"""
        k = [GAIT["names"].index(n) for n in names]
        m = np.zeros(self.N, bool) if mirror is None else np.asarray(mirror)
        W, R = GAIT["body"][k], GAIT["rbody"][[int(q * 2) for q in self.seed[:, 4]]]
        self.gb = np.concatenate(
            [np.where(m[:, None, None, None], mirror_gait(W), W), np.where(m[:, None, None], mirror_gait(R), R)[:, None]], 1
        )
        # 手臂均值：贴体宽度与肘部外展留出衣物余量
        o = np.r_[18, 28]
        self.gb[..., o] = (
            np.maximum(self.gb[..., o].mean(-2, keepdims=True), 0.11)
            + (self.gb[..., o] - self.gb[..., o].mean(-2, keepdims=True)) * 0.6
        )
        self.gb[..., o + 3] += 0.22
        self.gm0 = self.gb.mean(2)
        self.gf = np.concatenate([GAIT["feet"][k], GAIT["rfeet"][[int(q * 2) for q in self.seed[:, 4]]][:, None]], 1)
        self.gp = np.concatenate([GAIT["par"][k], GAIT["rpar"][[int(q * 2) for q in self.seed[:, 4]]][:, None]], 1)
        self.toeout = np.clip(0.11 + 0.6 * (self.gp[:, 1, 2] + 0.05), 0.04, 0.20)

    def _gait(self):
        """当前速度在 慢/中/快/跑 四档上的权重与超档幅度"""
        u, kn = self.gu, GAIT["knots"]
        w = np.zeros((self.N, 4))
        a = np.clip((u - kn[0]) / (kn[1] - kn[0]), 0, 1)
        c = np.clip((u - kn[1]) / (kn[2] - kn[1]), 0, 1)
        w[:, 0], w[:, 1], w[:, 2] = 1 - a, a * (1 - c), c
        w[:, :3] *= (1 - self.run)[:, None]
        w[:, 3] = self.run
        amp = np.where(u < kn[0], np.clip(u / kn[0], 0.25, 1) ** 0.8, np.clip(u / kn[2], 1, 1.25)) * (1 - self.run) + self.run
        return w, amp

    def reset(self, i=None):
        """把脚放到理想站位（传送/初始化时使用）"""
        k = np.arange(self.N) if i is None else np.atleast_1d(i)
        self.fp[k] = self._ideal()[k]
        self.fyaw[k] = self.yaw[k, None] + np.array([0.12, -0.12])
        self.sw[k] = -1
        self.gy[k] = self.pos[k, 1]
        self.pitch[k] = 0
        self.move[k] = 0
        self.first = True

    def _ideal(self, lead=0.0, yaw=None):
        y = self.yaw if yaw is None else yaw
        w = (0.064 + 0.036 * (1 - self.move)) * self.width
        r = np.stack([np.cos(y), 0 * y, -np.sin(y)], -1)
        f = np.stack([np.sin(y), 0 * y, np.cos(y)], -1)
        st = 0.03 * (1 - self.move) * (self.seed[:, 2] * 2 - 1)
        return (
            self.pos[:, None]
            + r[:, None] * (w[:, None] * self.side)[..., None]
            + f[:, None] * (st[:, None] * self.side)[..., None]
        )

    # ---------------------------------------------------------------- 步态
    def _feet(self, dt):
        N = self.N
        hv = self.vel.copy()
        hv[:, 1] = 0
        v = np.linalg.norm(hv, axis=1)
        self.speed = v
        mv = v > 0.12
        self.move += (np.clip(v / 0.55, 0, 1) - self.move) * (1 - np.exp(-dt * 7))
        run = smooth((v - 1.95) / 0.7)
        self.run = run
        L = self.leg
        self.gu += (v / np.sqrt(G_ * L) - self.gu) * (1 - np.exp(-dt * 8))
        gw, ga = self._gait()
        par = (self.gp * gw[..., None]).sum(1)
        cv = (self.gf * gw[..., None, None]).sum(1)
        cv[..., [0, 1, 3, 4]] *= ga[:, None, None]

        def foot(x, c):  # 单脚曲线取样
            q = np.clip(x, 0, 1) * (GS - 1)
            j = np.minimum(q.astype(int), GS - 2)
            e = q - j
            I = np.arange(N)[:, None]
            return cv[I, j, c] * (1 - e) + cv[I, j + 1, c] * e

        f = (1.0 * np.sqrt(np.maximum(v, 0.25) / 1.3) * (0.80 / L) ** 0.5) * np.clip(par[:, 4] / 0.272, 0.95, 1.12) * (1 - run)
        f += (par[:, 4] * np.sqrt(G_ / L) * np.clip(self.gu / 0.95, 0.9, 1.5) ** 0.45) * run
        f *= self.tempo * (1 + 1.5 * np.maximum(v / np.sqrt(9.8 * L) - 0.5, 0) * (1 - run))  # 相对腿长走得快时步频再高一些
        duty = np.clip(par[:, 0], 0.585, 0.64) * (1 - run) + 0.36 * run
        self.f, self.duty = f, duty
        off = np.array([0.0, 0.5])
        landed = np.zeros((N, 2), bool)
        planted = self.sw < 0
        # 起步：让落后的那只脚先迈
        start = mv & ~getattr(self, "was", np.zeros(N, bool))
        fw = np.stack([np.sin(self.yaw), 0 * v, np.cos(self.yaw)], -1)
        al = ((self.fp - self.pos[:, None]) * fw[:, None]).sum(-1)
        lag = np.where(al[:, 0] <= al[:, 1], 0, 1)
        self.phase = np.where(start, (duty - 0.004 - off[lag]) % 1, self.phase)
        self.was = mv
        fix = self.pcor * (1 - np.exp(-dt * 11)) * mv  # 提前离地/落地后，把全身相位平滑追上脚的真实相位
        self.pcor = np.where(mv, self.pcor - fix, 0.0)
        self.phase = np.where(mv, (self.phase + f * dt + fix) % 1, self.phase)
        ph = (self.phase[:, None] + off) % 1
        self.ph = ph
        self.early &= ph >= duty[:, None]
        want = (
            mv[:, None] & planted & (ph >= duty[:, None]) & ~self.early & (planted[:, ::-1] | (run > 0.35)[:, None])
        )  # 相位到达离地点
        # 伸展过度时提前抬脚
        ank = self.fp - self.pos[:, None]
        far = np.linalg.norm(ank[..., [0, 2]], axis=-1)
        early = mv[:, None] & planted & (far > (0.72 * L)[:, None]) & planted[:, ::-1]
        early &= far >= far[:, ::-1]
        early |= mv[:, None] & planted & (far > (0.72 * L)[:, None]) & (run > 0.2)[:, None]
        only = want.all(1) & (run < 0.35)
        want[only, 1] = False
        go = want | early
        ideal = self._ideal()
        ey = np.abs((self.fyaw - self.yaw[:, None] - self.toeout[:, None] * self.side + np.pi) % (2 * np.pi) - np.pi)
        ed = np.linalg.norm((self.fp - ideal)[..., [0, 2]], axis=-1)
        err = ed / 0.085 + ey / 0.55
        idle = ~mv[:, None] & planted & planted[:, ::-1] & (err > 1.0) & (err >= err[:, ::-1])
        idle[:, 1] &= ~idle[:, 0]
        self.idle_step = idle
        go |= idle
        go &= ~(go[:, ::-1] & ~want) | want
        lag = np.where(go & mv[:, None] & (ph < duty[:, None]), duty[:, None] - ph, 0.0).max(1)
        self.pcor = np.where((lag > 0) & (np.abs(self.omega) < 0.8), np.minimum(lag, 0.25), self.pcor)
        T = np.where(mv, (1 - duty) / f, 0.36 + 0.05 * self.seed[:, 3])
        self.f0[go], self.fy0[go], self.sw[go] = self.fp[go], self.fyaw[go], 0
        self.sdur[go] = np.broadcast_to(T[:, None], (N, 2))[go]
        self.p0 = getattr(self, "p0", np.zeros((N, 2)))
        self.p0[go] = self.pitch[go]
        self.gm[go] = np.broadcast_to(mv[:, None], (N, 2))[go]
        self.gv[go] = np.broadcast_to(v[:, None], (N, 2))[go]
        # 摆动
        sw = self.sw >= 0
        self.sdur = np.where(sw & mv[:, None], np.minimum(self.sdur, np.broadcast_to(T[:, None], (N, 2))), self.sdur)
        hurry = 1 + 2.2 * np.clip((far[:, ::-1] / L[:, None] - 0.56) / 0.22, 0, 1) * (mv & (run < 0.5))[:, None]
        self.sw[sw] += (dt / self.sdur * hurry)[sw]
        k = np.clip(self.sw, 0, 1)
        rem = (1 - k) * self.sdur
        lead = np.where(mv[:, None], rem + (par[:, 1] / f)[:, None], 0.0)
        lead = np.minimum(lead, 0.62 * L[:, None] / np.maximum(v, 0.1)[:, None] + rem)
        turn = np.clip(self.omega[:, None] * rem, -1.0, 1.0)
        yy = self.yaw[:, None] + turn
        c, sn = np.cos(turn * 0.5), np.sin(turn * 0.5)
        vx, vz = hv[:, None, 0], hv[:, None, 2]
        vp = np.stack([vx * c + vz * sn, 0 * c, -vx * sn + vz * c], -1)
        tgt = self._ideal() + vp * lead[..., None]
        free = sw & (k < 0.72)
        new = np.linalg.norm(self.f1 - self.f0, axis=-1) < 1e-9
        kf = np.where(go | new, 1.0, 1 - np.exp(-dt * 24))[..., None]
        self.f1 = np.where(free[..., None], self.f1 + (tgt - self.f1) * kf, self.f1)
        self.fy1[free] = (yy + self.toeout[:, None] * self.side)[free]
        gh = self.ground(self.f1.reshape(-1, 3) + (0, 0.45, 0)).reshape(N, 2)
        self.f1[..., 1] = np.where(np.abs(gh - self.pos[:, 1:2]) < 0.55, gh, self.pos[:, 1:2])
        e = np.where(self.gm, foot(k, 2), smooth(k))
        q = self.f0 + (self.f1 - self.f0) * e[..., None]
        up = np.maximum(self.f1[..., 1] - self.f0[..., 1], 0)
        q[..., 1] = self.f0[..., 1] + (self.f1[..., 1] - self.f0[..., 1]) * smooth(np.where(up > 0.02, k * 1.6, k * 1.15 - 0.1))
        dy = (self.fy1 - self.fy0 + np.pi) % (2 * np.pi) - np.pi
        arc = np.sin(np.pi * k**0.85) * (1 - 0.25 * k)
        lift = np.where(self.gm, foot(k, 3) * L[:, None] + 0.010 * np.sin(np.pi * k), arc * 0.045)
        self.fh = np.where(sw, lift + arc * np.abs(self.f1[..., 1] - self.f0[..., 1]) * 0.35, 0.0)
        self.fp = np.where(sw[..., None], q, self.fp)
        self.fyaw = np.where(sw, self.fy0 + dy * smooth(k), self.fyaw)
        # 支撑脚在身体转向时以前脚掌为轴碾转，不与身体拧成麻花
        yd = (self.fyaw - self.yaw[:, None] + np.pi) % (2 * np.pi) - np.pi
        self.fyaw = np.where(self.sw < 0, self.fyaw - (yd - np.clip(yd, -0.62, 0.62)), self.fyaw)
        done = sw & (self.sw >= 1)
        self.fp[done], self.fyaw[done], self.fh[done], self.sw[done] = self.f1[done], self.fy1[done], 0, -1
        self.early |= done & (ph >= duty[:, None]) & mv[:, None]
        lag = np.where(done & mv[:, None] & (ph >= duty[:, None]), 1.0 - ph, 0.0).max(1)
        self.pcor = np.where((lag > 0) & (np.abs(self.omega) < 0.8), np.minimum(lag, 0.25), self.pcor)
        for i, j in zip(*np.nonzero(done)):
            self.events.append((int(i), int(j), float(v[i])))
        # 脚掌俯仰：脚跟着地 → 放平 → 脚跟离地 → 摆动中回勾
        st = np.where(self.early, 0, ph / duty[:, None])
        stance = foot(st, 0)
        swing = foot(k, 1) + (self.p0 - foot(0 * k, 1)) * np.clip(1 - k / 0.4, 0, 1) ** 1.5
        tg = np.where(
            self.sw >= 0,
            np.where(self.gm, swing, self.p0 * (1 - k) + 0.18 * np.sin(np.pi * k)),
            np.where(mv[:, None], stance, 0.0),
        )
        self.pitch += (tg - self.pitch) * (1 - np.exp(-dt * np.where(self.sw >= 0, 60.0, 34.0)))

    # ---------------------------------------------------------------- 主更新
    def update(self, dt):
        N, J = self.N, self.J
        dt = min(max(dt, 1e-4), 0.1)
        self.t += dt
        self.events.clear()
        if not self.first:
            self._feet(dt)
        else:
            self.speed = np.zeros(N)
            self.run = np.zeros(N)
            self.f = np.full(N, 0.9)
            self.duty = np.full(N, 0.62)
            self.first = False
        t, sd, m, run = self.t, self.seed, self.move, self.run
        idle = 1 - m
        n1 = (
            lambda a, k: np.sin(t * a * (1 + 0.3 * sd[:, k]) + sd[:, k] * 40) * 0.6
            + np.sin(t * a * 2.3 + sd[:, (k + 3) % 8] * 60) * 0.4
        )
        st = self.sit
        # ---- 基础姿势通道
        b = np.zeros((N, 54))
        ws = n1(0.42, 4)
        shift = np.tanh(ws * 2.4) * idle * (1 - st)
        br = np.sin(t * 1.55 + sd[:, 5] * 6)
        # 真人步态：均值进基础姿势（参与平滑），周期起伏在平滑之后叠加，相位不滞后
        gk, ga = self._gait()
        x = self.phase * GK
        j = x.astype(int) % GK
        e = (x - np.floor(x))[:, None]
        I = np.arange(N)
        Gm = (self.gm0 * gk[..., None]).sum(1)
        Gd = ((self.gb[I, :, j] * (1 - e)[..., None] + self.gb[I, :, (j + 1) % GK] * e[..., None]) * gk[..., None]).sum(1) - Gm
        va = 1 + 0.10 * np.stack([n1(0.35, 0), n1(0.29, 1), n1(0.31, 2)], 1)  # 步与步之间的自然差异
        Gd = (
            Gd
            * ga[:, None]
            * np.concatenate([np.repeat(va[:, :1], 18, 1), np.repeat(va[:, 1:2], 10, 1), np.repeat(va[:, 2:], 10, 1)], 1)
        )
        cyc = np.zeros((N, 54))
        cyc[:, :15] = Gd[:, :15]
        cyc[:, 15:18] = Gd[:, 15:18] * self.leg[:, None]
        b[:, 1] = 0.02 * n1(0.2, 1) * idle
        b[:, 2] = -0.055 * shift
        b[:, 0] = (0.035 + 0.10 * run) * m + self.lean[:, 0] * 0.5
        b[:, 5] = -0.6 * b[:, 2] + 0.015 * n1(0.3, 2) * idle
        b[:, 3] = (0.01 + 0.06 * run) * m + 0.012 * br + self.lean[:, 0] * 0.3 + self.stoop * 0.5
        b[:, 7] = 0.03 * n1(0.17, 6) * idle
        b[:, 6] = 0.014 * br * (1 + run) + self.stoop * 0.5
        b[:, 8] = -0.4 * b[:, 2] + self.lean[:, 1]
        b[:, 9] = -self.stoop * 0.45
        b[:, 12] = -b[:, 0] * 0.6 - self.stoop * 0.45
        b[:, 15] = 0.032 * shift
        # 动捕骨架拟合使支撑膝比真人多弯约 15°，这里把骨盆均高校回临床步态的水平，只保留各走法之间的差异
        hm = (0.014 + 0.35 * (Gm[:, 16] + 0.05)) * (1 - run) + (Gm[:, 16] + 0.03) * run
        hm = hm - 0.02 * smooth(np.abs(self.omega) / 1.6)  # 转身时重心略降
        b[:, 16] = hm * self.leg * m - 0.006 * np.abs(shift)
        for a in (0, 1):
            o = 18 + 18 * a
            q = 18 + 10 * a
            h = np.stack([0.13 + 0.02 * n1(0.3, a), -0.945 + 0 * m, 0.06 + 0.02 * n1(0.23, 2 + a)], 1)
            b[:, o : o + 9] = (
                np.c_[h, np.tile([0.30, -0.1, -1.0, -0.05, -1, 0.22], (N, 1))] * idle[:, None] + Gm[:, q : q + 9] * m[:, None]
            )
            cyc[:, o : o + 9] = Gd[:, q : q + 9] * self.swing_amp[:, None]
            cyc[:, o + 17] = Gd[:, q + 9] * 0.6
            b[:, o + 9 : o + 12] = [-1.0, -0.05, -0.18]
            b[:, o + 12 : o + 17] = (
                np.array([0.35, 0.28, 0.36, 0.42, 0.46]) + 0.35 * run[:, None] + 0.04 * n1(0.5, a + 3)[:, None]
            )
            b[:, o + 17] = 0.01 * br + 0.03 * run
        # ---- 坐姿：手放腿上
        if st.any():
            sp = np.zeros(54)
            sp[3], sp[6] = 0.10, 0.06
            for a in (0, 1):
                o = 18 + 18 * a
                sp[o : o + 3] = (-0.02, -0.60, 0.55)
                sp[o + 3 : o + 6] = (0.7, -0.2, -0.7)
                sp[o + 6 : o + 9] = (-0.35, -0.25, 1)
                sp[o + 9 : o + 12] = (-0.1, -1, -0.2)
                sp[o + 12 : o + 17] = (0.3, 0.3, 0.3, 0.35, 0.4)
            b = b * (1 - st[:, None]) + (sp + b * np.r_[np.ones(18) * 0.5, np.zeros(36)]) * st[:, None]
        tg = b * (1 - self.ow) + self.over + self.add
        k = 1 - np.exp(-dt * np.r_[np.full(18, 16.0), np.full(36, 17.0)])
        snap = getattr(self, "snap", True)
        self.base = tg.copy() if snap else self.base + (tg - self.base) * k
        self.gw += ((m * (1 - st))[:, None] * (1 - self.ow) - self.gw) * (1 if snap else k)
        self.pose = self.base + cyc * self.gw
        self.snap = False
        self._solve(dt)

    def _solve(self, dt):
        N, J, q = self.N, self.J, self.pose
        I = np.arange(N)
        Ry = roty(self.yaw)
        G, P = self.G, self.P
        R = [rotvec(q[:, k : k + 3]) for k in (0, 3, 6, 9, 12)]
        self.gy += (self.pos[:, 1] - self.gy) * (1 - np.exp(-dt * 9))
        gy = self.gy + (self.fp[..., 1].min(1) - self.gy) * 0.35 * (np.abs(self.fp[..., 1].min(1) - self.gy) < 0.5)
        st = smooth(self.sit)
        # 脚踝目标（绕脚跟/前脚掌转动）
        ja, jt = J[:, self.foot], J[:, self.toe]
        ah = ja[..., 1] - self.sole[:, None]
        ball = np.stack([jt[..., 0] - ja[..., 0], -ah, jt[..., 2] - ja[..., 2]], -1)
        heel = np.stack([0 * ah, -ah, -0.055 + 0 * ah], -1)
        RyF = roty(self.fyaw)

        def ankle(pit):
            Rf = RyF @ rotx(pit)
            pv = np.where(pit[..., None] > 0, ball, heel)
            return Rf, self.fp + np.stack([0 * ah, ah + self.fh, 0 * ah], -1) + np.einsum("nsij,nsj->nsi", RyF, pv) - np.einsum(
                "nsij,nsj->nsi", Rf, pv
            )

        Rf, an = ankle(self.pitch)
        # 骨盆高度：不允许把支撑腿拉直过头
        Rh = Ry @ R[0]
        jh = J[:, 0]
        off = q[:, 15:18].copy()
        seat = np.stack([0 * st, 0 * st, -0.42 * np.minimum(st * 1.15, 1)], -1)
        base = self.pos + np.einsum("nij,nj->ni", Ry, np.stack([off[:, 0], 0 * st, off[:, 2] + jh[:, 2]], -1) + seat)
        hip_h = jh[:, 1] - J[:, self.thigh, 1].mean(1)
        y = gy + self.stand + off[:, 1] + hip_h
        y = y * (1 - st) + (self.pos[:, 1] + self.seat + 0.085 * (self.stand / 0.85) + hip_h) * st
        hp = np.stack([base[:, 0], y, base[:, 2]], -1)
        hl = np.einsum("nij,nsj->nsi", Rh, J[:, self.thigh] - jh[:, None])
        th = hp[:, None] + hl
        hd = np.linalg.norm((an - th)[..., [0, 2]], axis=-1)
        LL = self.l1 + self.l2
        # 蹬离：脚跟抬起后，后腿的有效长度变长
        push = 0.09 * smooth((self.ph / self.duty[:, None] - 0.34) / 0.35) * (self.move * (1 - self.run))[:, None]
        self.pushed = np.where(self.sw < 0, push, self.pushed)
        k = np.clip(self.sw, 0, 1)
        reach = LL * 0.997 + np.where(self.sw >= 0, 0.2 * np.sin(np.pi * k) + self.pushed * (1 - k), push)
        lim = an[..., 1] + np.sqrt(np.maximum(reach**2 - hd**2, (0.80 * LL) ** 2)) - hl[..., 1]
        a_, b_ = lim[:, 0], lim[:, 1]
        d = np.minimum(np.minimum(a_, b_) - hp[:, 1], 0) * (1 - st)
        self.drop = getattr(self, "drop", d * 1.0)
        self.drop += (d - self.drop) * (1 - np.exp(-dt * np.where(d < self.drop, 36, 14)))
        hp[:, 1] += self.drop
        th = hp[:, None] + hl
        # 后脚够不到时继续抬脚跟（真实步态的蹬离），避免脚踝被扯离地面
        D = np.linalg.norm(an - th, axis=-1)
        # 直行的支撑前中段允许腿接近伸直，后段和转身时才提前起脚跟；增益按脚踝到前脚掌约 0.13 m 标定，给大了脚跟抬过头、膝盖反而被顶弯
        late = np.maximum(smooth((self.ph / self.duty[:, None] - 0.45) / 0.25), smooth(np.abs(self.omega[:, None]) / 0.8))
        ex = np.clip((D - (0.997 - 0.002 * late) * LL) / 0.13, 0, 0.8) * (self.sw < 0) * self.move[:, None] * (self.pitch > -0.02)
        self.xp = getattr(self, "xp", ex * 0)
        self.xp += (ex - self.xp) * (1 - np.exp(-dt * np.where(self.sw < 0, 45, 16)))
        self.pt = self.pitch + self.xp * (self.pitch > -0.02)
        Rf, an = ankle(self.pt)
        self.hip_y = hp[:, 1]
        G[:, 0], P[:, 0] = Rh, hp
        fk = lambda c, p, L: (
            G.__setitem__((slice(None), c), G[:, p] @ L),
            P.__setitem__((slice(None), c), P[:, p] + np.einsum("nij,nj->ni", G[:, p], J[:, c] - J[:, p])),
        )
        half = rotvec(q[:, 3:6] * 0.5)
        fk(1, 0, half)
        fk(2, 1, half)
        fk(3, 2, R[2])
        # 视线：胸 12%、颈 38%、头 50%，眼球先行
        has = np.isfinite(self.look[:, 0])
        ne = P[:, 3] + np.einsum("nij,nj->ni", G[:, 3], J[:, 5] - J[:, 3]) + (0, 0.08, 0)
        dl = np.where(has[:, None], self.look - ne, 0.0) + (~has)[:, None] * np.stack(
            [np.sin(self.yaw), 0 * self.yaw, np.cos(self.yaw)], -1
        )
        yb = (np.arctan2(dl[:, 0], dl[:, 2]) - self.yaw + np.pi) % (2 * np.pi) - np.pi
        pb = np.arctan2(dl[:, 1], np.hypot(dl[:, 0], dl[:, 2]))
        near = np.abs(yb) < 2.3
        ga = np.stack([np.clip(yb, -1.25, 1.25), np.clip(pb, -0.6, 0.6)], 1) * (has & near)[:, None]
        self.la += (ga - self.la) * (1 - np.exp(-dt * 5.5))
        e = np.clip((ga - self.la), -0.42, 0.42)
        self.eye += (e - self.eye) * (1 - np.exp(-dt * 26))
        cy = np.stack([-self.la[:, 1], self.la[:, 0], 0 * self.la[:, 0]], 1)
        yc = np.stack([0 * self.la[:, 0], self.la[:, 0], 0 * self.la[:, 0]], 1) * 0.14
        G[:, 3] = G[:, 3] @ rotvec(yc)
        up = np.swapaxes(Ry, 1, 2) @ G[:, 3]
        stab = tovec(up) * np.array([1, 0, 1.0]) * -0.62
        own = tovec(up) * [0, -1, 0] * 0.0
        fk(4, 3, R[3] @ rotvec(cy * 0.36 + stab * 0.4 + own))
        fk(5, 4, R[4] @ rotvec(cy * 0.50 + stab * 0.6))
        hd_ = np.array([-1.0, 1.0])
        er = rotvec(np.stack([-self.eye[:, 1], self.eye[:, 0], 0 * self.eye[:, 0]], 1))
        fk(6, 5, np.eye(3))
        fk(7, 5, er)
        fk(8, 5, er)
        # 腿
        fwd = np.stack(
            [
                np.sin(self.fyaw) * 0.75 + np.sin(self.yaw)[:, None] * 0.5 + np.cos(self.yaw)[:, None] * self.side * 0.06,
                0 * self.fyaw + 0.15 * st[:, None],
                np.cos(self.fyaw) * 0.75 + np.cos(self.yaw)[:, None] * 0.5 - np.sin(self.yaw)[:, None] * self.side * 0.06,
            ],
            -1,
        )
        kn, en, pp = ik2(th, an, self.l1, self.l2, fwd)
        self.foot_err = np.linalg.norm(en - an, axis=-1)
        G[:, self.thigh], P[:, self.thigh] = frame(kn - th, pp) @ self.Bt, th
        G[:, self.calf], P[:, self.calf] = frame(en - kn, pp) @ self.Bc, kn
        G[:, self.foot], P[:, self.foot] = Rf, en
        tp = np.minimum(self.pt, 0)
        G[:, self.toe], P[:, self.toe] = RyF @ rotx(
            tp + np.maximum(self.pt, 0) * np.where(self.sw >= 0, 0.35, 0.0)
        ), en + np.einsum("nsij,nsj->nsi", Rf, jt - ja)
        # 臂
        a = np.stack([q[:, 18:36], q[:, 36:54]], 1)
        sg = np.stack([self.side, np.ones(2), np.ones(2)], 1)
        v3 = lambda k: a[..., k : k + 3] * sg
        ch = G[:, 3][:, None]
        rz = np.zeros((N, 2, 3))
        lift = np.clip(a[..., 1] + 0.25, 0, 1.0) * 0.42 + a[..., 17]
        rz[..., 2] = lift * self.side
        rz[..., 1] = -np.clip(a[..., 2] - 0.3, 0, 0.6) * 0.30 * self.side * np.where(a[..., 0] < 0.1, 1.3, 0.7)
        Gc = ch @ rotvec(rz)
        pc = P[:, 3][:, None] + np.einsum("nij,nsj->nsi", G[:, 3], J[:, self.clav] - J[:, 3][:, None])
        G[:, self.clav], P[:, self.clav] = Gc, pc
        sh = pc + np.einsum("nsij,nsj->nsi", Gc, J[:, self.uarm] - J[:, self.clav])
        cw = lambda v: np.einsum("nij,nsj->nsi", G[:, 3], v)
        h3 = v3(0).copy()
        zb = 0.36 * np.exp(-(h3[..., 0] ** 2 + h3[..., 1] ** 2) / 0.055)
        h3[..., 2] += np.maximum(zb - h3[..., 2], 0) ** 2 / np.maximum(zb - h3[..., 2] + 0.04, 0.04)
        ht = sh + cw(h3) * self.arm[..., None]
        u_ = nrm(ht - sh)
        po = nrm(cw(v3(3)))
        po = po - (po * u_).sum(-1, keepdims=True) * u_
        mg = np.linalg.norm(po, axis=-1, keepdims=True)
        old = getattr(self, "epole", None)
        if old is not None and not self.first_w:
            old = Ry[:, None] @ old[..., None]
            old = old[..., 0]
            old = old - (old * u_).sum(-1, keepdims=True) * u_
            po = nrm(old) + (po / np.maximum(mg, 1e-6) - nrm(old)) * (1 - np.exp(-dt * 26 * np.clip(mg * 1.6, 0.05, 1)))
        self.epole = (np.swapaxes(Ry, 1, 2)[:, None] @ nrm(po)[..., None])[..., 0]
        el, he, pa = ik2(sh, ht, self.a1, self.a2, po)
        G[:, self.uarm], P[:, self.uarm] = frame(el - sh, pa) @ self.Bu, sh
        Gl = frame(he - el, pa) @ self.Bl
        G[:, self.larm], P[:, self.larm] = Gl, el
        Gh = frame(cw(v3(6)), cw(v3(9))) @ self.Bh
        rel = np.swapaxes(Gl, -1, -2) @ Gh
        ax = self.fdir
        sw, tw = self._wrist(rel, ax, dt)
        G[:, self.hand] = Gl @ rotvec(sw) @ rotvec(tw * ax)
        P[:, self.hand] = he
        G[:, self.ftw] = Gl @ rotvec(tw * ax * 0.5)
        P[:, self.ftw] = el + np.einsum("nsij,nsj->nsi", Gl, J[:, self.ftw] - J[:, self.larm])
        for (ids, k, amt), axf in zip(self.fing, self.faxis):
            pr = self.par[ids]
            G[:, ids] = G[:, pr] @ rotvec(axf * (a[..., 12 + k] * amt)[..., None])
            P[:, ids] = P[:, pr] + np.einsum("nsij,nsj->nsi", G[:, pr], J[:, ids] - J[:, pr])
        # 衣摆：随大腿前后摆动，并带弹簧滞后
        inv = np.swapaxes(Ry, 1, 2)[:, None]
        dn = (inv @ G[:, self.thigh]) @ np.array([0, -1, 0.0])
        fa = np.arctan2(dn[..., 2], -dn[..., 1])
        L, Rr = fa[:, 0], fa[:, 1]
        mean = (L + Rr) / 2
        drag = -np.clip(self.speed, 0, 3) * 0.05
        tgt = np.stack(
            [
                np.maximum(L, 0) * 1.02 + np.maximum(mean, 0) * 0.1,
                np.maximum(Rr, 0) * 1.02 + np.maximum(mean, 0) * 0.1,
                mean * 0.2 + L * 0.6,
                mean * 0.2 + Rr * 0.6,
                np.minimum(L, 0) + drag,
                np.minimum(Rr, 0) + drag,
            ],
            1,
        )
        acc = (tgt - self.sk) * 190 - self.skv * 19
        self.skv += acc * dt * (dt < 0.05)
        self.sk = np.where(dt < 0.05, self.sk + self.skv * dt, tgt)
        lo = tgt.copy()
        self.sk[:, :2] = np.maximum(self.sk[:, :2], lo[:, :2])
        self.sk[:, 4:] = np.minimum(self.sk[:, 4:], np.minimum(L, Rr)[:, None] * 0.0 + lo[:, 4:] * 0.9)
        for k, i in enumerate(self.skirt):
            G[:, i] = Ry @ rotx(-self.sk[:, k])
            P[:, i] = P[:, 0] + np.einsum("nij,nj->ni", G[:, 0], J[:, i] - J[:, 0])
        B = self.bones
        B[..., :3] = G
        B[..., 3] = P - self.pos[:, None] - np.einsum("nbij,nbj->nbi", G, J)

    def _wrist(self, rel, ax, dt):
        w = np.sqrt(np.maximum(1 + rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2], 0)) / 2
        v = (
            np.stack([rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]], -1)
            / np.maximum(4 * w, 0.02)[..., None]
        )
        tw = 2 * np.arctan2((v * ax).sum(-1), w)
        old = getattr(self, "wtw", None)
        tw = (tw + np.pi) % (2 * np.pi) - np.pi
        if old is not None:
            tw = np.where(np.abs(tw) > 2.2, np.where(old < 0, -np.abs(tw), np.abs(tw)), tw)
        sw = tovec(rel @ rotvec(-tw[..., None] * ax))
        ms = np.linalg.norm(sw, axis=-1, keepdims=True)
        sw = sw * np.minimum(1, 1.05 / np.maximum(ms, 1e-6))
        tw = np.clip(tw, -1.7, 1.7)
        if old is None or self.first_w:
            self.wtw, self.wsw, self.first_w = tw, sw, False
        else:
            k = 1 - np.exp(-dt * 28)
            lim = 9 * dt
            self.wtw = old + np.clip((tw - old) * k, -lim, lim)
            d = (sw - self.wsw) * k
            m = np.linalg.norm(d, axis=-1, keepdims=True)
            self.wsw = self.wsw + d * np.minimum(1, lim / np.maximum(m, 1e-6))
        return self.wsw, self.wtw[..., None]

    # ---------------------------------------------------------------- 查询
    def prop(self, i, side, mode="up"):
        """道具矩阵。grip: +Y 拇指方向 +Z 手指方向；palm: +Y 手指方向 −Z 掌心方向；其余为双手/竖直等特殊握法"""
        M = np.eye(4)
        if side == 2:
            M[:3, :3] = roty(self.yaw[i]) @ rotx(0.10)
            M[:3, 3] = sum(self.P[i, h] + self.G[i, h] @ self.grip[i, k] for k, h in enumerate(self.hand)) / 2 + (0, -0.01, 0)
            return M
        h = self.hand[side]
        G = self.G[i, h]
        f, n = G @ self.hf[i, side], G @ self.hn[i, side]
        M[:3, 3] = self.P[i, h] + G @ self.grip[i, side]
        if mode in ("screen", "ear", "show", "paper", "tab"):
            M[:3, :3] = np.stack([np.cross(f, -n), f, -n], 1)
            M[:3, 3] += -n * 0.012 + f * (0.02 if mode != "tab" else 0.05) + (n * 0.03 if mode == "tab" else 0)
        elif mode in ("palm", "bowl"):
            M[:3, :3] = np.stack([np.cross(n, f), n, f], 1)
            M[:3, 3] += n * (0.045 if mode == "bowl" else 0.0) + f * 0.02
        elif mode in ("cane", "hang"):
            M[:3, :3] = roty(self.yaw[i])
        elif mode == "two":
            o = self.hand[1 - side]
            y = nrm(M[:3, 3] - (self.P[i, o] + self.G[i, o] @ self.grip[i, 1 - side]))
            M[:3, :3] = frame(y, np.array([np.sin(self.yaw[i]), 0, np.cos(self.yaw[i])]))
        elif mode == "sax":
            R = self.G[i, 3] @ rotvec(np.array([-0.12, 0, -0.12]))
            m = self.P[i, 5] + self.G[i, 5] @ np.array([0, 0.018, 0.125])
            M[:3, :3] = R
            M[:3, 3] = m - R @ np.array([0, 0.325, -0.17])
        else:
            M[:3, :3] = G @ self.Bprop[i, side]
            if mode == "cig":
                M[:3, 3] += f * 0.055 + M[:3, 1] * 0.012
        return M

    def head(self, i):
        return self.P[i, 5] + self.G[i, 5] @ np.array([0, 0.075, 0.05])
