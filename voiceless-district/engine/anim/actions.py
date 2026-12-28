"""动作库：持续活动(activity) 与一次性手势(gesture)。
手臂姿势用“相对肩部的手位置(以臂长为单位，x 向外)+肘朝向+手指方向+掌心方向+五指弯曲”描述，由 IK 求解，因此肘腕不会反折。
每个动作返回 Pose：torso(18, 叠加)、L/R(18, 覆盖)、props、look 覆盖、表情。"""

import math
import numpy as np

S = math.sin
C = math.cos


def A(pos, pole=(0.45, -0.6, -0.7), f=(0, 0, 1), n=(-1, 0, 0), curl=(0.3, 0.25, 0.3, 0.35, 0.4), clav=0.0):
    if np.isscalar(curl):
        curl = (curl * 0.8,) + (curl,) * 4
    return np.array([*pos, *pole, *f, *n, *curl, clav], float)


def T(hips=(0, 0, 0), spine=(0, 0, 0), chest=(0, 0, 0), neck=(0, 0, 0), head=(0, 0, 0), off=(0, 0, 0)):
    return np.array([*hips, *spine, *chest, *neck, *head, *off], float)


class Pose:
    """54 维姿势通道的命名写入器"""

    __slots__ = ("torso", "L", "R", "props", "look", "face", "wl", "wr", "fx")

    def __init__(self, torso=None, L=None, R=None, props=(), look=None, face=None, wl=1.0, wr=1.0, fx=None):
        self.torso, self.L, self.R, self.props, self.look, self.face, self.wl, self.wr, self.fx = (
            torso,
            L,
            R,
            props,
            look,
            face,
            wl,
            wr,
            fx,
        )


Z = np.zeros(18)
GRIP = (0.95, 1.2, 1.25, 1.3, 1.3)
FLAT = (0.15, 0.02, 0.02, 0.04, 0.08)
POINT = (0.9, 0.02, 1.45, 1.5, 1.5)
sm = lambda x: (lambda y: y * y * (3 - 2 * y))(min(max(x, 0.0), 1.0))
lp = lambda a, b, k: a + (b - a) * k


def keys(t, *ks):
    """(时间, 值) 关键帧，平滑插值"""
    if t <= ks[0][0]:
        return ks[0][1]
    for (t0, v0), (t1, v1) in zip(ks, ks[1:]):
        if t < t1:
            return lp(v0, v1, sm((t - t0) / (t1 - t0)))
    return ks[-1][1]


# ---------------------------------------------------------------- 常用手臂姿势
REST = A((0.13, -0.955, 0.06), (0.3, -0.1, -1), (-0.05, -1, 0.22), (-1, -0.05, -0.18), (0.35, 0.28, 0.36, 0.42, 0.46))
HOLD = A((-0.10, -0.48, 0.50), (0.6, -0.8, -0.3), (-0.45, 0.15, 1), (-0.4, 0.7, 0.5), GRIP)  # 胸前持物
PHONE = A(
    (-0.22, 0.16, 0.34), (0.6, -0.9, 0.15), (-0.2, 0.9, -0.35), (-0.95, -0.1, -0.25), (0.75, 0.75, 0.8, 0.85, 0.9), 0.05
)  # 电话贴耳
TEXT = A((-0.22, -0.36, 0.47), (0.55, -0.85, -0.25), (-0.4, 0.55, 0.75), (-0.2, 0.75, -0.65), (0.55, 0.75, 0.85, 0.9, 0.95))
BRO = A((0.02, -0.42, 0.42), (0.5, -0.85, -0.35), (-0.25, 0.05, 1), (-1, 0, -0.1), GRIP)  # 撑伞（拇指朝上）
CROSS_L, CROSS_R = A(
    (-0.42, -0.36, 0.40), (0.85, -0.55, 0.1), (-1, 0.10, -0.05), (-0.05, -0.2, -1), (0.3, 0.2, 0.25, 0.3, 0.35)
), A((-0.36, -0.42, 0.46), (0.85, -0.55, 0.15), (-1, 0.05, -0.10), (-0.05, -0.1, -1), (0.4, 0.5, 0.55, 0.6, 0.65))
HIP = A((0.36, -0.62, 0.02), (1, 0.05, -0.35), (-0.75, -0.55, 0.3), (-0.4, -0.35, -0.8), (0.5, 0.8, 0.9, 1, 1), 0.02)
CHIN = A((-0.24, 0.02, 0.40), (0.35, -1, 0.1), (-0.35, 0.9, -0.2), (-0.3, -0.35, -0.9), (0.5, 0.5, 1.0, 1.15, 1.2))
OPEN = A((0.22, -0.45, 0.50), (0.55, -0.8, -0.3), (0.35, 0.10, 1), (-0.25, 0.95, 0.1), (0.2, 0.12, 0.18, 0.25, 0.3))
PALM = A((0.02, -0.02, 0.72), (0.6, -0.75, -0.1), (0, 0.95, 0.3), (-0.05, -0.2, 1), FLAT)


# ================================================================ 活动（循环）。参数：t 时间, sd 0..1 随机种子, spd 当前速度
def idle(t, sd, spd):
    return Pose()


def idle_shift(t, sd, spd):
    """随机小动作：叉腰、整理衣领、看手腕、抱臂，自然回落"""
    P = 17.0 + 9 * sd
    k = int(t / P + sd * 10)
    u = (t / P + sd * 10) % 1 * P
    q = (k * 7 + int(sd * 50)) % 5
    e = sm(u / 1.1) * sm((8.5 - u) / 1.2)
    if e <= 0 or spd > 0.2:
        return Pose()
    if q == 0:
        return Pose(R=HIP, wr=e)
    if q == 1:
        return Pose(L=CROSS_L, R=CROSS_R, wl=e, wr=e)
    if q == 2:
        return Pose(
            L=A((-0.18, -0.30, 0.42), (0.7, -0.8, -0.2), (-1, 0.15, 0.2), (-0.1, -0.55, -0.9), 0.35),
            wl=e,
            torso=T(head=(0.28 * e, 0.22 * e, 0)),
        )
    if q == 3:
        return Pose(
            R=A((-0.32, 0.04, 0.30), (0.7, -0.8, 0), (-0.7, 0.5, -0.4), (-0.3, -0.3, -1), (0.5, 0.6, 0.7, 0.8, 0.8)), wr=e
        )
    return Pose(L=HIP, wl=e)


def call(t, sd, spd):
    return Pose(
        R=PHONE + 0.008 * S(t * 0.7) * np.eye(18)[1],
        L=lp(
            REST,
            A((0.10, -0.50, 0.42), f=(0.2, 0.2, 1), n=(-0.2, 0.9, 0), curl=(0.2, 0.15, 0.2, 0.3, 0.4)),
            sm(S(t * 0.55 + sd * 6) * 2.2 - 0.9),
        ),
        torso=T(head=(0.02, 0, -0.10), chest=(0, 0.03 * S(t * 0.4), 0)),
        props=[("phone", 1, "ear")],
        face="talk",
    )


def text(t, sd, spd):
    q = TEXT.copy()
    q[12] += 0.22 * S(t * 7 + sd) * (S(t * 0.9) > -0.2)
    return Pose(R=q, torso=T(neck=(0.16, 0, 0), head=(0.24, -0.10, 0)), props=[("phone", 1, "screen")], face="calm")


def tablet(t, sd, spd):
    k = S(t * 1.3 + sd * 5)
    return Pose(
        L=A((-0.22, -0.50, 0.52), (0.5, -0.9, -0.2), (-0.35, 0.35, 1), (0, 0.9, -0.4), (0.8, 0.25, 0.25, 0.3, 0.35)),
        R=A(
            (-0.26 + 0.05 * k, -0.36 + 0.03 * S(t * 2.1), 0.56),
            (0.6, -0.8, -0.2),
            (-0.55, -0.45, 0.8),
            (-0.3, -0.8, -0.4),
            (0.5, 0.1, 0.9, 1.0, 1.05),
        ),
        torso=T(neck=(0.14, 0, 0), head=(0.20, 0.05, 0)),
        props=[("tablet", 0, "tab")],
        face="calm",
    )


def umbrella(t, sd, spd):
    return Pose(R=BRO + 0.010 * S(t * 1.1 + sd * 5) * np.eye(18)[1], props=[("umbrella", 1, "up")])


def umbrella_text(t, sd, spd):
    q = TEXT.copy()
    q[12] += 0.2 * S(t * 7)
    return Pose(
        R=BRO,
        L=q,
        props=[("umbrella", 1, "up"), ("phone", 0, "screen")],
        torso=T(neck=(0.12, 0, 0), head=(0.20, 0.10, 0)),
        face="calm",
    )


def smoke(t, sd, spd):
    u = (t + sd * 9) % 9.5
    e = keys(u, (0, 0.0), (1.0, 1.0), (2.6, 1.0), (3.6, 0.0), (9.5, 0.0))
    lo = A((0.05, -0.68, 0.40), (0.6, -0.6, -0.6), (-0.1, -0.25, 1), (-0.9, -0.35, 0), (0.35, 0.30, 0.35, 0.9, 1.0))
    hi = A((-0.30, 0.06, 0.335), (0.7, -0.8, 0.05), (-0.55, 0.78, -0.25), (-0.55, -0.45, -0.8), (0.35, 0.28, 0.32, 0.8, 0.9))
    puff = sm((u - 3.2) / 0.5) * sm((6.0 - u) / 2.2)
    return Pose(
        R=lp(lo, hi, e),
        torso=T(head=(-0.14 * puff + 0.04 * e, 0, 0), chest=(-0.02 * puff, 0, 0)),
        props=[("cigarette", 1, "cig")],
        face="calm",
        fx=("smoke", puff, 1.0 if 1.2 < u < 2.5 else 0.35),
    )


def drink(t, sd, spd):
    u = (t + sd * 11) % 12
    e = keys(u, (0, 0.0), (1.0, 1.0), (2.4, 1.0), (3.4, 0.0), (12, 0.0))
    lo = A((-0.08, -0.42, 0.50), (0.55, -0.85, -0.2), (-0.5, 0.05, 1), (-1, 0, -0.4), (0.9, 0.8, 0.85, 0.9, 0.95))
    hi = A((-0.30, 0.02, 0.38), (0.75, -0.75, 0.1), (-0.85, 0.35, 0.15), (-0.4, 0.05, -1), (0.9, 0.8, 0.85, 0.9, 0.95))
    return Pose(R=lp(lo, hi, e), torso=T(head=(-0.20 * e, 0, 0)), props=[("glass", 1, "up")], face="calm")


def cook(t, sd, spd):
    a = t * 2.5
    return Pose(
        R=A((-0.10 + 0.07 * C(a), -0.46, 0.56 + 0.07 * S(a)), (0.7, -0.7, -0.2), (-0.35, -0.35, 1), (-0.9, -0.3, 0), GRIP),
        L=A((0.02, -0.50, 0.46), (0.6, -0.8, -0.3), (-0.4, 0.1, 1), (-0.3, -0.9, 0), (0.4, 0.3, 0.4, 0.5, 0.5)),
        torso=T(spine=(0.08, 0, 0), chest=(0.07, 0.04 * S(a), 0), head=(0.16, 0, 0)),
        props=[("ladle", 1, "tool")],
        face="calm",
    )


def wash(t, sd, spd):
    a = t * 3.1
    return Pose(
        L=A((-0.18, -0.52, 0.50), (0.6, -0.8, -0.2), (-0.5, -0.2, 1), (-0.4, 0.8, 0.2), (0.7, 0.6, 0.6, 0.6, 0.6)),
        R=A(
            (-0.22 + 0.05 * C(a), -0.47 + 0.02 * S(a), 0.52 + 0.05 * S(a)),
            (0.7, -0.7, -0.2),
            (-0.6, -0.25, 0.8),
            (-0.2, -0.9, -0.2),
            (0.5, 0.5, 0.6, 0.7, 0.7),
        ),
        torso=T(spine=(0.10, 0, 0), chest=(0.08, 0.02 * S(a), 0), neck=(0.1, 0, 0), head=(0.18, 0, 0)),
        props=[("glass", 0, "bowl")],
        face="sad",
    )


def shake(t, sd, spd):
    u = (t + sd * 7) % 11
    e = sm(u / 0.8) * sm((4.6 - u) / 0.7)
    j = 0.045 * S(t * 24) * e
    w = A((-0.05, -0.47, 0.50), (0.7, -0.7, -0.2), (-0.3, 0, 1), (-0.9, -0.1, 0), GRIP)
    return Pose(
        R=lp(w, A((-0.30, -0.12 + j, 0.46 + j), (0.8, -0.6, 0), (-0.7, 0.2, 0.6), (-0.4, -0.2, -0.9), GRIP), e),
        L=lp(
            A((-0.06, -0.50, 0.48), (0.6, -0.8, -0.3), (-0.5, -0.1, 0.9), (-0.2, -0.95, 0), (0.5, 0.4, 0.5, 0.55, 0.6)),
            A((-0.30, -0.24 + j, 0.46 + j), (0.8, -0.6, 0), (-0.7, 0.4, 0.5), (-0.3, 0.4, -0.9), GRIP),
            e,
        ),
        torso=T(chest=(0, 0.05 * S(t * 12) * e, 0), head=(0.05, 0, 0.04)),
        props=[("shaker", 1, "up")],
        face="smile",
    )


def sax(t, sd, spd):
    a = t * 1.45
    f = 0.5 + 0.5 * S(t * 9)
    return Pose(
        L=A(
            (-0.20, -0.28, 0.40),
            (0.7, -0.8, 0),
            (-0.55, 0.10, 0.8),
            (-0.7, -0.1, -0.6),
            (0.6, 0.5 + 0.3 * f, 0.7 - 0.2 * f, 0.6, 0.6),
        ),
        R=A(
            (-0.10, -0.66, 0.34),
            (0.7, -0.5, -0.4),
            (-0.4, 0.0, 0.9),
            (-0.8, -0.2, -0.4),
            (0.6, 0.6 - 0.2 * f, 0.5 + 0.3 * f, 0.6, 0.6),
        ),
        torso=T(
            hips=(0, 0.04 * S(a), 0.03 * S(a)),
            chest=(0.05 + 0.06 * S(a * 2), 0.05 * S(a), 0),
            head=(0.12 + 0.05 * S(a * 2 + 1), 0, 0),
            off=(0.02 * S(a), -0.012 * (1 + S(a * 2)), 0),
        ),
        props=[("sax", 0, "sax")],
        face="closed",
        look=False,
    )


def terminal(t, sd, spd):
    a, c = S(t * 6.1), S(t * 7.3 + 1)
    L = A(
        (-0.14 + 0.05 * S(t * 1.3), -0.36 + 0.02 * a, 0.62),
        (0.55, -0.85, -0.2),
        (-0.2, 0.1, 1),
        (-0.1, -0.95, 0.1),
        (0.3, 0.25 + 0.2 * a, 0.3, 0.35 - 0.2 * a, 0.4),
    )
    R = A(
        (-0.14 + 0.06 * S(t * 1.1 + 2), -0.34 + 0.02 * c, 0.62),
        (0.55, -0.85, -0.2),
        (-0.2, 0.1, 1),
        (-0.1, -0.95, 0.1),
        (0.3, 0.25 + 0.2 * c, 0.3, 0.35 - 0.2 * c, 0.4),
    )
    return Pose(L=L, R=R, torso=T(spine=(0.06, 0, 0), head=(0.10, 0.04 * S(t * 0.6), 0)), face="calm")


def sweep(t, sd, spd):
    a = S(t * 2.0)
    return Pose(
        R=A((-0.08 + 0.10 * a, -0.34, 0.42), (0.7, -0.7, -0.1), (-0.6, -0.1, 0.8), (-0.6, -0.2, -0.6), GRIP),
        L=A((-0.12 - 0.14 * a, -0.66, 0.46), (0.7, -0.6, -0.2), (-0.5, -0.2, 0.9), (-0.7, -0.2, -0.5), GRIP),
        torso=T(hips=(0.03, -0.06 * a, 0), spine=(0.10, -0.06 * a, 0), chest=(0.08, -0.10 * a, 0), head=(0.18, 0, 0)),
        props=[("broom", 1, "two")],
        face="calm",
    )


def arms_crossed(t, sd, spd):
    return Pose(L=CROSS_L, R=CROSS_R, torso=T(chest=(-0.03, 0, 0)), face="stern")


def hands_hip(t, sd, spd):
    return Pose(L=HIP, R=HIP, torso=T(chest=(-0.03, 0, 0)))


def lean(t, sd, spd):
    u = arms_crossed(t, sd, spd) if sd > 0.5 else smoke(t, sd, spd)
    tt = T(hips=(-0.10, 0, 0), spine=(0.02, 0, 0), head=(0.06, 0, 0), off=(0, -0.03, -0.13))
    u.torso = tt + (u.torso if u.torso is not None else 0) * 0.6
    return u


def talk(t, sd, spd):
    """闲聊时的随口比划"""
    k = int(t / 2.7 + sd * 9)
    u = (t / 2.7 + sd * 9) % 1
    e = S(math.pi * u) ** 0.7
    q = (k * 5 + int(sd * 31)) % 6
    hd = T(head=(0.05 * S(t * 2.3 + sd * 9), 0.03 * S(t * 1.1), 0.03 * S(t * 0.7)))
    if q == 0:
        return Pose(R=OPEN + 0.03 * S(t * 5) * np.eye(18)[1], wr=e, torso=hd, face="talk")
    if q == 1:
        return Pose(L=OPEN, R=OPEN, wl=e, wr=e * 0.9, torso=hd, face="talk")
    if q == 2:
        return Pose(R=A((0.0, -0.30, 0.58), f=(-0.1, 0.5, 0.9), n=(-0.8, -0.2, 0.3), curl=POINT), wr=e, torso=hd, face="talk")
    if q == 3:
        return Pose(R=HIP, wr=e, torso=hd, face="talk")
    return Pose(torso=hd + T(head=(0.10 * abs(S(t * 3)), 0, 0)), face="calm")


def sell(t, sd, spd):
    p = talk(t * 0.8, sd, spd)
    u = (t + sd * 8) % 13
    e = sm(u / 0.7) * sm((3.4 - u) / 0.7)
    return (
        Pose(
            R=lp(
                p.R if p.R is not None and p.wr > 0 else REST,
                A((0.12, 0.42, 0.42), (0.8, -0.4, 0), (0.05, 0.95, 0.3), (-0.1, -0.2, 1), FLAT),
                e,
            ),
            wr=max(p.wr if p.R is not None else 0, e),
            L=p.L,
            wl=p.wl,
            torso=p.torso,
            face="talk" if e > 0.3 else "smile",
        )
        if e > 0
        else p
    )


def grill(t, sd, spd):
    a = t * 1.8
    return Pose(
        R=A((-0.02 + 0.12 * S(a * 0.4), -0.47, 0.58), (0.7, -0.7, -0.2), (-0.2, -0.3, 1), (-0.7 + 0.5 * S(a), -0.6, 0), GRIP),
        L=A(
            (0.02, -0.36, 0.50), (0.7, -0.7, -0.1), (-0.3, 0.2, 1), (-0.2, -0.9 + 0.4 * S(t * 7), 0.1), (0.4, 0.6, 0.7, 0.8, 0.8)
        ),
        torso=T(spine=(0.06, 0, 0), chest=(0.06, 0, 0), head=(0.16, 0, 0)),
        props=[("skewer", 1, "tool")],
        face="smile",
    )


def cane(t, sd, spd):
    return Pose(
        R=A((0.10, -0.70, 0.22), (0.6, -0.3, -0.8), (-0.05, -0.15, 1), (0, -1, -0.1), GRIP),
        torso=T(spine=(0.05, 0, 0)),
        props=[("cane", 1, "cane")],
    )


def parcel(t, sd, spd):
    return Pose(
        L=A((-0.12, -0.58, 0.48), (0.6, -0.7, -0.4), (-0.15, -0.05, 1), (-0.95, 0.2, 0), (0.3, 0.5, 0.5, 0.5, 0.5)),
        R=A((-0.12, -0.58, 0.48), (0.6, -0.7, -0.4), (-0.15, -0.05, 1), (-0.95, 0.2, 0), (0.3, 0.5, 0.5, 0.5, 0.5)),
        torso=T(spine=(-0.03, 0, 0)),
        props=[("parcel", 2, "box")],
    )


def recorder(t, sd, spd):
    return Pose(
        R=A((-0.02, -0.22, 0.60), (0.6, -0.8, -0.2), (-0.1, 0.55, 0.85), (-0.75, 0.3, 0), GRIP),
        torso=T(head=(0, 0.05 * S(t * 0.5), 0.10)),
        props=[("recorder", 1, "up")],
        face="calm",
    )


def tattoo(t, sd, spd):
    return Pose(
        R=A(
            (-0.10 + 0.02 * S(t * 3), -0.42, 0.60 + 0.02 * S(t * 2.3)),
            (0.7, -0.7, -0.1),
            (-0.3, -0.6, 0.8),
            (-0.8, -0.3, -0.2),
            (0.7, 0.7, 0.75, 0.9, 0.95),
        ),
        L=A((-0.02, -0.46, 0.58), (0.6, -0.8, -0.2), (-0.3, -0.4, 0.9), (-0.1, -0.95, 0), (0.3, 0.2, 0.25, 0.3, 0.35)),
        torso=T(hips=(0.10, 0, 0), spine=(0.16, 0, 0), chest=(0.12, 0, 0), head=(0.10, 0, 0)),
        face="calm",
    )


def repair(t, sd, spd):
    a = S(t * 2.6)
    return Pose(
        R=A((-0.06, -0.20, 0.66), (0.8, -0.6, 0), (-0.2, 0.15, 1), (-0.8, -0.3 + 0.7 * a, 0), GRIP),
        L=A((0.06, -0.30, 0.62), (0.7, -0.7, 0), (0, 0.5, 0.9), (-0.1, -0.2, 1), FLAT),
        torso=T(spine=(0.05, 0, 0), chest=(0.05, 0.03 * a, 0), head=(0.05, 0, 0.05)),
        props=[("wrench", 1, "tool")],
        face="calm",
    )


def hold_flyer(t, sd, spd):
    u = (t + sd * 6) % 7
    e = sm(u / 0.8) * sm((3.8 - u) / 0.8)
    return Pose(
        R=lp(
            A((-0.08, -0.46, 0.44), (0.6, -0.8, -0.3), (-0.4, 0.5, 0.8), (-0.6, 0.3, -0.5), (0.8, 0.5, 0.5, 0.5, 0.5)),
            A((0.02, -0.24, 0.76), (0.6, -0.8, -0.2), (-0.05, 0.35, 1), (-0.7, 0.5, 0), (0.8, 0.5, 0.5, 0.5, 0.5)),
            e,
        ),
        L=A((-0.12, -0.52, 0.40), (0.6, -0.8, -0.3), (-0.6, 0.1, 0.8), (-0.4, 0.8, 0), (0.8, 0.5, 0.5, 0.5, 0.5)),
        props=[("flyer", 1, "paper")],
        face="talk" if e > 0.5 else "calm",
    )


def paperlamp(t, sd, spd):
    return Pose(
        L=A((0.08, -0.52, 0.46), (0.6, -0.7, -0.4), (-0.1, -0.1, 1), (-1, 0, 0), GRIP),
        torso=T(spine=(0.04, 0, 0)),
        props=[("paperlamp", 0, "hang")],
    )


def cards(t, sd, spd):
    a = S(t * 2.2)
    return Pose(
        L=A((-0.18, -0.40, 0.46), (0.6, -0.8, -0.2), (-0.6, 0.5, 0.6), (-0.3, 0.3, -0.9), (0.8, 0.5, 0.5, 0.5, 0.5)),
        R=A(
            (-0.18 + 0.08 * a, -0.40 + 0.02 * a, 0.48),
            (0.6, -0.8, -0.2),
            (-0.7, 0.2, 0.7),
            (-0.2, 0.3, -0.9),
            (0.6, 0.4, 0.4, 0.5, 0.5),
        ),
        torso=T(head=(0.14, 0, 0)),
        props=[("cards", 0, "tool")],
        face="calm",
    )


def write(t, sd, spd):
    return Pose(
        L=A((-0.22, -0.46, 0.46), (0.5, -0.9, -0.2), (-0.35, 0.30, 1), (0, 0.9, -0.35), (0.8, 0.4, 0.4, 0.45, 0.5)),
        R=A(
            (-0.24 + 0.03 * S(t * 5), -0.36, 0.48 + 0.015 * S(t * 11)),
            (0.7, -0.7, -0.2),
            (-0.5, -0.5, 0.7),
            (-0.6, -0.4, -0.5),
            (0.7, 0.6, 0.7, 0.9, 0.9),
        ),
        torso=T(head=(0.24, 0.04, 0)),
        props=[("notebook", 0, "tab")],
        face="calm",
    )


def sign(t, sd, spd):
    """手语：双手连续造型"""
    k = int(t / 0.85 + sd * 9)
    u = sm(((t / 0.85 + sd * 9) % 1) * 1.5)
    g = lambda i: [
        (
            A((-0.12, -0.22, 0.48), f=(-0.4, 0.7, 0.5), n=(-0.6, -0.2, -0.6), curl=FLAT),
            A((-0.12, -0.20, 0.50), f=(-0.4, 0.7, 0.5), n=(-0.6, -0.2, -0.6), curl=FLAT),
        ),
        (
            A((0.05, -0.10, 0.56), f=(0, 0.9, 0.4), n=(-0.2, 0, 1), curl=POINT),
            A((-0.20, -0.30, 0.44), f=(-0.8, 0.3, 0.4), n=(0, 0.8, -0.4), curl=0.2),
        ),
        (
            A((-0.26, -0.12, 0.44), f=(-0.7, 0.5, 0.3), n=(-0.2, -0.2, -1), curl=0.9),
            A((-0.05, -0.05, 0.52), f=(-0.2, 0.9, 0.3), n=(-0.3, 0, 0.9), curl=(0.1, 0.1, 1.3, 1.4, 0.1)),
        ),
        (
            A((0.16, -0.24, 0.54), f=(0.3, 0.5, 0.8), n=(-0.2, 0.9, 0.1), curl=0.15),
            A((0.16, -0.24, 0.54), f=(0.3, 0.5, 0.8), n=(-0.2, 0.9, 0.1), curl=0.15),
        ),
        (A((-0.30, -0.02, 0.36), f=(-0.4, 0.9, 0), n=(-0.4, 0, -0.9), curl=(0.8, 0.1, 0.1, 1.3, 1.4)), REST),
    ][i % 5]
    (l0, r0), (l1, r1) = g(k * 3), g((k + 1) * 3)
    return Pose(L=lp(l0, l1, u), R=lp(r0, r1, u), torso=T(head=(0.03 * S(t * 2), 0, 0.03 * S(t * 1.3))), face="talkless")


def dance(t, sd, spd):
    a = t * 2 * math.pi * 1.0
    s1, c1 = S(a), C(a)
    u = S(a / 4)
    return Pose(
        L=A((0.18 + 0.10 * s1, 0.10 + 0.34 * s1, 0.40), (0.9, -0.4, -0.1), (0.1, 0.8, 0.5), (-0.4, 0, 0.8), 0.25),
        R=A((0.18 - 0.10 * s1, 0.10 - 0.34 * s1, 0.40), (0.9, -0.4, -0.1), (0.1, 0.8, 0.5), (-0.4, 0, 0.8), 0.25),
        torso=T(
            hips=(0, 0.16 * u, 0.10 * s1),
            spine=(0, 0, -0.08 * s1),
            chest=(0.05 * abs(s1), -0.18 * u, -0.08 * s1),
            head=(0.06 * c1, 0.1 * u, 0.06 * s1),
            off=(0.05 * s1, -0.03 - 0.03 * abs(c1), 0),
        ),
        face="smile",
    )


def preach(t, sd, spd):
    k = S(t * 0.7 + sd * 4)
    return Pose(
        L=lp(
            A((-0.16, -0.30, 0.46), (0.6, -0.8, -0.1), (-0.45, 0.75, 0.4), (-0.9, 0, -0.2), FLAT),
            A((0.42, 0.10, 0.46), (0.7, -0.6, -0.2), (0.4, 0.75, 0.4), (-0.2, 0.5, 0.6), 0.15),
            sm(k),
        ),
        R=lp(
            A((-0.16, -0.30, 0.46), (0.6, -0.8, -0.1), (-0.45, 0.75, 0.4), (-0.9, 0, -0.2), FLAT),
            A((0.42, 0.10, 0.46), (0.7, -0.6, -0.2), (0.4, 0.75, 0.4), (-0.2, 0.5, 0.6), 0.15),
            sm(k),
        ),
        torso=T(head=(-0.08 * sm(k), 0, 0)),
        face="calm",
    )


def beg(t, sd, spd):
    return Pose(
        R=A((0.0, -0.50, 0.62), (0.6, -0.7, -0.2), (-0.1, 0.1, 1), (-0.1, 1, 0), (0.4, 0.4, 0.45, 0.5, 0.55)),
        L=A((-0.10, -0.60, 0.50), (0.6, -0.7, -0.2), (-0.6, 0, 0.8), (0, -1, 0), 0.4),
        torso=T(spine=(0.14, 0, 0), chest=(0.12, 0, 0), neck=(0.10, 0, 0)),
        face="sad",
    )


def drive(t, sd, spd):
    return Pose(
        L=A((-0.02, -0.30, 0.68), (0.6, -0.8, 0), (-0.2, 0.2, 1), (-0.6, -0.7, 0), GRIP),
        R=A((-0.02, -0.30, 0.68), (0.6, -0.8, 0), (-0.2, 0.2, 1), (-0.6, -0.7, 0), GRIP),
        torso=T(spine=(0.20, 0, 0), chest=(0.10, 0, 0), head=(-0.2, 0, 0)),
    )


def look_up(t, sd, spd):
    p = idle_shift(t, sd, spd)
    p.torso = (p.torso if p.torso is not None else 0) + T(neck=(-0.10, 0, 0))
    return p


ACT = {
    k: v
    for k, v in list(globals().items())
    if callable(v) and getattr(v, "__code__", None) is not None and v.__code__.co_varnames[:3] == ("t", "sd", "spd")
}


# ================================================================ 手势（一次性）：返回 (时长, 函数 t→Pose)
def env(t, d, a=0.58, b=0.62):
    return sm(t / a) * sm((d - t) / b)


def G_wave(t, d):
    e = env(t, d)
    return Pose(
        R=A((0.16 + 0.10 * S(t * 9.5), 0.34, 0.34), (0.9, -0.45, 0), (0.20 * S(t * 9.5), 1, 0.12), (-0.1, -0.05, 1), FLAT),
        wr=e,
        torso=T(head=(0, 0, 0.05 * e)),
        face="smile",
    )


def G_nod(t, d):
    e = env(t, d, 0.2, 0.3)
    return Pose(torso=T(neck=(0.09 * e * (1 - C(t * 7.5)) * 0.5, 0, 0), head=(0.24 * e * (1 - C(t * 7.5)) * 0.5, 0, 0)))


def G_shake(t, d):
    e = env(t, d, 0.25, 0.4)
    return Pose(torso=T(neck=(0, 0.10 * S(t * 7.2) * e, 0), head=(0.03 * e, 0.24 * S(t * 7.2) * e, 0)), face="frown")


def G_point(t, d):
    e = env(t, d)
    return Pose(
        R=A((0.20, -0.02, 0.96), (0.7, -0.7, -0.1), (0.12, 0.03, 1), (-0.6, -0.8, 0), POINT, 0.05),
        wr=e,
        torso=T(chest=(0, -0.10 * e, 0)),
    )


def G_point_l(t, d):
    e = env(t, d)
    return Pose(
        L=A((0.42, 0.02, 0.86), (0.7, -0.7, -0.1), (0.4, 0.05, 0.9), (-0.5, -0.8, 0.2), POINT, 0.05),
        wl=e,
        torso=T(chest=(0, 0.12 * e, 0)),
    )


def G_salute(t, d):
    e = env(t, d, 0.55, 0.6)
    return Pose(
        R=A((-0.02, 0.33, 0.24), (1, -0.15, 0), (-0.80, 0.52, 0.22), (-0.45, -0.70, 0.5), (0.25, 0, 0, 0, 0.02), 0.06),
        wr=e,
        torso=T(chest=(-0.06 * e, 0, 0), head=(-0.03 * e, 0, 0)),
        face="stern",
    )


def G_device(t, d):
    e = env(t, d)
    return Pose(
        R=A((-0.10, -0.18, 0.74), (0.6, -0.8, -0.2), (-0.35, 0.80, 0.35), (-0.2, -0.30, 0.95), (0.6, 0.6, 0.7, 0.75, 0.8)),
        L=A((-0.20, -0.26, 0.66), (0.6, -0.8, -0.2), (-0.6, 0.3, 0.7), (0, 0.2, 0.9), POINT),
        wr=e,
        wl=e * sm((t - 0.7) / 0.4) * sm((d - 0.5 - t) / 0.4),
        props=[("phone", 1, "show")],
        fx=("glow", e),
    )


def G_holo(t, d):
    e = env(t, d)
    k = S(t * 5) * (t > 0.9)
    return Pose(
        L=A((-0.30, -0.24, 0.46), (0.75, -0.75, -0.1), (-1, 0.08, 0.12), (0, -0.65, -0.75), (0.4, 0.25, 0.3, 0.35, 0.4)),
        R=A((-0.24 + 0.05 * S(t * 2.1), -0.14 + 0.025 * k, 0.52), (0.7, -0.7, 0), (-0.7, -0.30, 0.4), (-0.1, -0.9, -0.4), POINT),
        wl=e,
        wr=e,
        torso=T(neck=(0.08 * e, 0, 0), head=(0.16 * e, 0.10 * e, 0)),
        fx=("wrist", e),
    )


def G_scan(t, d):
    e = env(t, d)
    sw = S(t * 1.7)
    return Pose(
        R=A((0.02 + 0.06 * sw, -0.08 + 0.10 * sw, 0.82), (0.6, -0.8, -0.1), (-0.05, 0.55, 0.85), (-0.05, -0.5, 0.85), FLAT),
        wr=e,
        torso=T(chest=(0, -0.06 * e, 0), head=(0.04 * sw * e, 0, 0)),
        fx=("scan", e, sw),
        face="stern",
    )


def G_give(t, d):
    e = env(t, d, 0.7, 0.7)
    r = sm((t - 0.5) / 0.7) * sm((d - 0.4 - t) / 0.7)
    return Pose(
        R=lp(
            A((-0.10, -0.50, 0.40), (0.6, -0.8, -0.3), (-0.3, 0.2, 1), (-0.2, 0.9, 0), 0.7),
            A((-0.04, -0.30, 0.84), (0.6, -0.8, -0.1), (-0.05, 0.15, 1), (-0.1, 1, 0), (0.35, 0.3, 0.3, 0.35, 0.4)),
            r,
        ),
        wr=e,
        torso=T(spine=(0.05 * r, 0, 0), chest=(0.06 * r, -0.08 * r, 0)),
        props=[("chip", 1, "palm")],
        face="smile",
    )


def G_arm(t, d):
    e = env(t, d)
    c = 0.75 + 0.7 * S(t * 4.2)
    q = A(
        (-0.08, -0.12, 0.50),
        (0.7, -0.75, -0.2),
        (-0.15, 0.95, 0.2),
        (-0.6 * C(t * 1.6) - 0.1, 0.0, -S(t * 1.6) * 0.8 - 0.3),
        (c * 0.8, c, c * S(t * 4.2 + 0.5) ** 2 + 0.1, c, c),
    )
    return Pose(
        R=q,
        wr=e,
        L=A((-0.22, -0.30, 0.46), (0.6, -0.8, -0.2), (-0.9, 0.1, 0.3), (0.1, -0.2, -0.9), 0.4),
        wl=e * 0.8,
        torso=T(neck=(0.05 * e, 0, 0), head=(0.10 * e, -0.14 * e, 0)),
        fx=("servo", e),
    )


def G_arm_l(t, d):
    p = G_arm(t, d)
    p.L, p.R, p.wl, p.wr = p.R, p.L, p.wr, p.wl
    p.torso[13] *= -1
    return p


def G_terminal(t, d):
    e = env(t, d)
    p = terminal(t * 1.2, 0.3, 0)
    p.wl = p.wr = e
    p.torso = p.torso * e
    p.fx = ("panel", e)
    return p


def G_guide(t, d):
    e = env(t, d, 0.6, 0.7)
    k = sm((t - 0.3) / 0.9)
    return Pose(
        R=lp(
            A((-0.10, -0.44, 0.52), (0.6, -0.8, -0.3), (-0.2, 0.1, 1), (-0.4, 0.9, 0), FLAT),
            A((0.60, -0.18, 0.62), (0.7, -0.7, -0.3), (0.65, 0.08, 0.7), (-0.35, 0.85, 0.35), FLAT),
            k,
        ),
        wr=e,
        torso=T(hips=(0, -0.06 * e, 0), chest=(0.05 * e, -0.18 * k * e, 0), head=(0, -0.12 * k * e, 0)),
        face="smile",
    )


def G_shrug(t, d):
    e = env(t, d, 0.3, 0.45)
    q = A((0.30, -0.42, 0.46), (0.4, -0.9, -0.4), (0.55, 0.20, 0.8), (-0.1, 1, 0.1), 0.2, 0.30)
    return Pose(L=q, R=q, wl=e, wr=e, torso=T(head=(0, 0, 0.12 * e), chest=(0.03 * e, 0, 0)), face="up")


def G_think(t, d):
    e = env(t, d)
    return Pose(
        R=CHIN,
        L=A((-0.34, -0.40, 0.36), (0.8, -0.6, 0), (-1, 0.05, 0), (0, 0.2, -1), 0.3),
        wr=e,
        wl=e * 0.9,
        torso=T(neck=(0.04 * e, 0, 0), head=(0.06 * e, 0.10 * S(t * 0.9) * e, 0.06 * e)),
        face="calm",
    )


def G_laugh(t, d):
    e = env(t, d, 0.25, 0.6)
    j = abs(S(t * 9))
    return Pose(
        L=A((-0.22, -0.52, 0.30), (0.8, -0.6, 0), (-0.9, 0.05, 0.2), (0, 0, -1), 0.3),
        wl=e * 0.8,
        torso=T(
            spine=(-0.05 * e + 0.03 * j * e, 0, 0), chest=(-0.06 * e + 0.05 * j * e, 0, 0), head=(-0.10 * e + 0.04 * j * e, 0, 0)
        ),
        face="laugh",
    )


def G_cross(t, d):
    e = env(t, d)
    return Pose(L=CROSS_L, R=CROSS_R, wl=e, wr=e, face="stern")


def G_bow(t, d):
    e = env(t, d, 0.6, 0.7)
    return Pose(
        L=A((-0.02, -0.86, 0.22), n=(-0.6, 0, -0.8), f=(-0.1, -1, 0.2), curl=0.15),
        R=A((-0.02, -0.86, 0.22), n=(-0.6, 0, -0.8), f=(-0.1, -1, 0.2), curl=0.15),
        wl=e,
        wr=e,
        torso=T(
            hips=(0.26 * e, 0, 0), spine=(0.22 * e, 0, 0), neck=(0.12 * e, 0, 0), head=(0.10 * e, 0, 0), off=(0, 0, -0.05 * e)
        ),
    )


def G_heart(t, d):
    e = env(t, d)
    return Pose(
        R=A((-0.36, -0.24, 0.28), (0.85, -0.55, 0), (-0.9, 0.40, 0.05), (-0.1, -0.1, -1), (0.4, 0.1, 0.1, 0.12, 0.18)),
        wr=e,
        torso=T(neck=(0.05 * e, 0, 0), head=(0.08 * e, 0, 0.05 * e)),
        face="sad",
    )


def G_listen(t, d):
    e = env(t, d)
    return Pose(
        R=A((-0.06, 0.24, 0.16), (0.9, -0.45, 0.1), (-0.35, 0.92, -0.05), (-0.5, -0.1, 0.8), (0.4, 0.2, 0.22, 0.28, 0.35)),
        wr=e,
        torso=T(chest=(0.05 * e, -0.14 * e, 0), head=(0.02, -0.24 * e, -0.16 * e)),
    )


def G_refuse(t, d):
    e = env(t, d, 0.3, 0.5)
    return Pose(
        R=PALM + 0.06 * S(t * 7) * np.eye(18)[0],
        wr=e,
        torso=T(chest=(-0.04 * e, 0, 0), head=(-0.03 * e, 0.14 * S(t * 7) * e, 0)),
        face="frown",
    )


def G_beckon(t, d):
    e = env(t, d)
    c = 0.2 + 0.75 * (S(t * 6.5) * 0.5 + 0.5)
    return Pose(
        R=A((0.05, -0.16, 0.60), (0.6, -0.8, -0.1), (-0.05, 0.60, 0.8), (-0.1, 0.8, -0.6), (0.3, c, c, c, c)), wr=e, face="smile"
    )


def G_whisper(t, d):
    e = env(t, d)
    return Pose(
        R=A((-0.22, 0.16, 0.34), (0.8, -0.6, 0.1), (-0.35, 0.92, 0.1), (-0.75, -0.05, -0.1), FLAT),
        wr=e,
        torso=T(hips=(0.06 * e, 0, 0), spine=(0.10 * e, 0, 0), chest=(0.07 * e, 0, 0), head=(-0.06 * e, 0.05 * e, 0.08 * e)),
        face="calm",
    )


def G_facepalm(t, d):
    e = env(t, d)
    return Pose(
        R=A((-0.32, 0.20, 0.28), (0.6, -0.9, 0.2), (-0.6, 0.75, -0.1), (-0.25, -0.2, -1), (0.3, 0.15, 0.15, 0.2, 0.3)),
        wr=e,
        torso=T(neck=(0.10 * e, 0, 0), head=(0.24 * e, 0.04 * S(t * 4) * e, 0)),
        face="closed",
    )


def G_clap(t, d):
    e = env(t, d, 0.3, 0.4)
    k = 0.5 + 0.5 * S(t * 13)
    q = lambda: A((-0.20 - 0.10 * k, -0.24, 0.50), (0.7, -0.7, -0.1), (-0.35, 0.65, 0.6), (-1, 0, -0.2), FLAT)
    return Pose(L=q(), R=q(), wl=e, wr=e, face="smile")


def G_open(t, d):
    e = env(t, d)
    return Pose(L=OPEN, R=OPEN + 0.03 * S(t * 4) * np.eye(18)[1], wl=e, wr=e, torso=T(head=(0.04 * S(t * 3) * e, 0, 0)))


def G_count(t, d):
    e = env(t, d)
    c = [0.9] + [1.4 - 1.38 * sm((t - 0.5 - i * 0.55) / 0.25) for i in range(4)]
    return Pose(R=A((-0.02, -0.12, 0.54), (0.6, -0.8, -0.1), (-0.05, 0.95, 0.25), (-0.1, -0.1, 1), c), wr=e)


def G_fist(t, d):
    e = env(t, d, 0.3, 0.5)
    return Pose(
        R=A((-0.08, -0.20, 0.50), (0.6, -0.8, -0.2), (-0.1, 0.95, 0.1), (-0.5, 0, -0.8), 1.45),
        wr=e,
        torso=T(chest=(0.03 * e, 0, 0), head=(0.06 * e, 0, 0)),
        face="stern",
    )


def G_lookaway(t, d):
    e = env(t, d, 0.5, 0.8)
    return Pose(
        L=A((-0.26, -0.44, 0.30), (0.7, -0.7, -0.1), (-1, 0.1, 0.1), (0, 0.1, -1), 0.5),
        R=REST,
        wl=e * 0.9,
        wr=e * 0.5,
        torso=T(chest=(0.02, 0.08 * e, 0), neck=(0.05 * e, 0.18 * e, 0), head=(0.14 * e, 0.30 * e, 0.05 * e)),
        face="sad",
    )


def G_mask(t, d):
    e = env(t, d)
    return Pose(
        R=A((-0.33, -0.05, 0.28), (0.8, -0.65, 0), (-0.7, 0.7, -0.05), (-0.3, -0.2, -1), (0.4, 0.15, 0.3, 0.7, 0.8)),
        wr=e,
        torso=T(neck=(-0.04 * e, 0, 0), head=(-0.06 * e, 0, 0)),
        fx=("mask", e),
    )


def G_sing(t, d):
    e = env(t, d, 0.8, 1.0)
    return Pose(
        R=A((-0.34, -0.22, 0.30), (0.85, -0.55, 0), (-0.9, 0.4, 0.05), (-0.1, -0.1, -1), (0.4, 0.1, 0.1, 0.12, 0.18)),
        L=A((0.30 + 0.05 * S(t), -0.34 + 0.06 * S(t * 0.8), 0.56), (0.6, -0.8, -0.2), (0.3, 0.3, 0.9), (-0.1, 0.95, 0.1), 0.2),
        wr=e,
        wl=e,
        torso=T(
            chest=(-0.06 * e, 0.06 * S(t * 0.8) * e, 0.03 * S(t * 0.8) * e),
            neck=(-0.05 * e, 0, 0),
            head=(-0.08 * e, 0, 0.05 * S(t * 0.8) * e),
        ),
        face="sing",
    )


def G_kneel(t, d):
    e = env(t, d, 0.7, 0.8)
    return Pose(torso=T(hips=(0.10 * e, 0, 0), spine=(0.12 * e, 0, 0), off=(0, -0.16 * e, -0.05 * e)), face="smile")


DUR = dict(
    wave=2.6,
    nod=1.4,
    shake=1.6,
    point=2.6,
    point_l=2.6,
    salute=2.7,
    device=3.6,
    holo=4.2,
    scan=3.6,
    give=3.4,
    arm=4.0,
    arm_l=4.0,
    terminal=4.0,
    guide=3.4,
    shrug=1.9,
    think=3.6,
    laugh=2.4,
    cross=4.0,
    bow=2.4,
    heart=3.2,
    listen=3.2,
    refuse=2.0,
    beckon=2.4,
    whisper=3.4,
    facepalm=2.8,
    clap=2.4,
    open=2.8,
    count=3.4,
    fist=2.4,
    lookaway=3.8,
    mask=3.0,
    sing=9.0,
    kneel=3.0,
)
GEST = {k: globals()["G_" + k] for k in DUR}
ZH = dict(
    wave="挥手",
    nod="点头",
    shake="摇头",
    point="指向",
    point_l="指路",
    salute="敬礼",
    device="展示设备",
    holo="腕上全息",
    scan="扫描",
    give="递物",
    arm="操作义肢",
    arm_l="操作义肢",
    terminal="查看终端",
    guide="引导",
    shrug="耸肩",
    think="沉思",
    laugh="大笑",
    cross="抱臂",
    bow="鞠躬",
    heart="按住胸口",
    listen="侧耳倾听",
    refuse="拒绝",
    beckon="招手",
    whisper="低语",
    facepalm="捂脸",
    clap="鼓掌",
    open="摊手",
    count="掰手指",
    fist="握拳",
    lookaway="回避目光",
    mask="触碰声纹面具",
    sing="歌唱",
    kneel="俯身",
)

# 表情预设（形变权重）
FACE = {
    None: {},
    "calm": dict(browUp=0.12),
    "smile": dict(smile=0.55, squint=0.15, browUp=0.2),
    "laugh": dict(smile=0.9, open=0.35, squint=0.45, browUp=0.25),
    "sad": dict(browUp=0.45, frown=0.35, squint=0.1),
    "stern": dict(browDown=0.3, frown=0.12),
    "frown": dict(frown=0.35, browDown=0.3),
    "up": dict(browUp=0.75, frown=0.1),
    "closed": dict(blinkL=1, blinkR=1, smile=0.1),
    "talk": dict(browUp=0.2, smile=0.15),
    "talkless": dict(browUp=0.35, smile=0.3),
    "sing": dict(browUp=0.5, squint=0.35, open=0.35),
}
