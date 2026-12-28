"""动作库：持续活动(activity) 与一次性手势(gesture)。
手臂姿势用“相对肩部的手位置(以臂长为单位，x 向外)+肘朝向+手指方向+掌心方向+五指弯曲”描述，由 IK 求解，因此肘腕不会反折。
每个动作返回 Pose：torso(18, 叠加)、L/R(18, 覆盖)、props、look 覆盖、表情。"""
import math
import numpy as np

S = math.sin; C = math.cos


def A(pos, pole=(.45, -.6, -.7), f=(0, 0, 1), n=(-1, 0, 0), curl=(.3, .25, .3, .35, .4), clav=0.):
    if np.isscalar(curl): curl = (curl * .8,) + (curl,) * 4
    return np.array([*pos, *pole, *f, *n, *curl, clav], float)


def T(hips=(0, 0, 0), spine=(0, 0, 0), chest=(0, 0, 0), neck=(0, 0, 0), head=(0, 0, 0), off=(0, 0, 0)): return np.array([*hips, *spine, *chest, *neck, *head, *off], float)


class Pose:
    __slots__ = ("torso", "L", "R", "props", "look", "face", "wl", "wr", "fx")
    def __init__(s, torso=None, L=None, R=None, props=(), look=None, face=None, wl=1., wr=1., fx=None): s.torso, s.L, s.R, s.props, s.look, s.face, s.wl, s.wr, s.fx = torso, L, R, props, look, face, wl, wr, fx


Z = np.zeros(18); GRIP = (.95, 1.2, 1.25, 1.3, 1.3); FLAT = (.15, .02, .02, .04, .08); POINT = (.9, .02, 1.45, 1.5, 1.5)
sm = lambda x: (lambda y: y * y * (3 - 2 * y))(min(max(x, 0.), 1.))
lp = lambda a, b, k: a + (b - a) * k


def keys(t, *ks):
    """(时间, 值) 关键帧，平滑插值"""
    if t <= ks[0][0]: return ks[0][1]
    for (t0, v0), (t1, v1) in zip(ks, ks[1:]):
        if t < t1: return lp(v0, v1, sm((t - t0) / (t1 - t0)))
    return ks[-1][1]


# ---------------------------------------------------------------- 常用手臂姿势
REST = A((.13, -.955, .06), (.3, -.1, -1), (-.05, -1, .22), (-1, -.05, -.18), (.35, .28, .36, .42, .46))
HOLD = A((-.10, -.48, .50), (.6, -.8, -.3), (-.45, .15, 1), (-.4, .7, .5), GRIP)                 # 胸前持物
PHONE = A((-.22, .16, .34), (.6, -.9, .15), (-.2, .9, -.35), (-.95, -.1, -.25), (.75, .75, .8, .85, .9), .05)       # 电话贴耳
TEXT = A((-.22, -.36, .47), (.55, -.85, -.25), (-.4, .55, .75), (-.2, .75, -.65), (.55, .75, .85, .9, .95))
BRO = A((.02, -.42, .42), (.5, -.85, -.35), (-.25, .05, 1), (-1, 0, -.1), GRIP)              # 撑伞（拇指朝上）
CROSS_L, CROSS_R = A((-.42, -.36, .40), (.85, -.55, .1), (-1, .10, -.05), (-.05, -.2, -1), (.3, .2, .25, .3, .35)), A((-.36, -.42, .46), (.85, -.55, .15), (-1, .05, -.10), (-.05, -.1, -1), (.4, .5, .55, .6, .65))
HIP = A((.36, -.62, .02), (1, .05, -.35), (-.75, -.55, .3), (-.4, -.35, -.8), (.5, .8, .9, 1, 1), .02)
CHIN = A((-.24, .02, .40), (.35, -1, .1), (-.35, .9, -.2), (-.3, -.35, -.9), (.5, .5, 1., 1.15, 1.2))
OPEN = A((.22, -.45, .50), (.55, -.8, -.3), (.35, .10, 1), (-.25, .95, .1), (.2, .12, .18, .25, .3))
PALM = A((.02, -.02, .72), (.6, -.75, -.1), (0, .95, .3), (-.05, -.2, 1), FLAT)


# ================================================================ 活动（循环）。参数：t 时间, sd 0..1 随机种子, spd 当前速度
def idle(t, sd, spd): return Pose()


def idle_shift(t, sd, spd):
    """随机小动作：叉腰、整理衣领、看手腕、抱臂，自然回落"""
    P = 17. + 9 * sd; k = int(t / P + sd * 10); u = (t / P + sd * 10) % 1 * P; q = (k * 7 + int(sd * 50)) % 5; e = sm(u / 1.1) * sm((8.5 - u) / 1.2)
    if e <= 0 or spd > .2: return Pose()
    if q == 0: return Pose(R=HIP, wr=e)
    if q == 1: return Pose(L=CROSS_L, R=CROSS_R, wl=e, wr=e)
    if q == 2: return Pose(L=A((-.18, -.30, .42), (.7, -.8, -.2), (-1, .15, .2), (-.1, -.55, -.9), .35), wl=e, torso=T(head=(.28 * e, .22 * e, 0)))
    if q == 3: return Pose(R=A((-.32, .04, .30), (.7, -.8, 0), (-.7, .5, -.4), (-.3, -.3, -1), (.5, .6, .7, .8, .8)), wr=e)
    return Pose(L=HIP, wl=e)


def call(t, sd, spd): return Pose(R=PHONE + .008 * S(t * .7) * np.eye(18)[1], L=lp(REST, A((.10, -.50, .42), f=(.2, .2, 1), n=(-.2, .9, 0), curl=(.2, .15, .2, .3, .4)), sm(S(t * .55 + sd * 6) * 2.2 - .9)), torso=T(head=(.02, 0, -.10), chest=(0, .03 * S(t * .4), 0)), props=[("phone", 1, "ear")], face="talk")


def text(t, sd, spd): q = TEXT.copy(); q[12] += .22 * S(t * 7 + sd) * (S(t * .9) > -.2); return Pose(R=q, torso=T(neck=(.16, 0, 0), head=(.24, -.10, 0)), props=[("phone", 1, "screen")], face="calm")


def tablet(t, sd, spd):
    k = S(t * 1.3 + sd * 5); return Pose(L=A((-.22, -.50, .52), (.5, -.9, -.2), (-.35, .35, 1), (0, .9, -.4), (.8, .25, .25, .3, .35)), R=A((-.26 + .05 * k, -.36 + .03 * S(t * 2.1), .56), (.6, -.8, -.2), (-.55, -.45, .8), (-.3, -.8, -.4), (.5, .1, .9, 1., 1.05)), torso=T(neck=(.14, 0, 0), head=(.20, .05, 0)), props=[("tablet", 0, "tab")], face="calm")


def umbrella(t, sd, spd): return Pose(R=BRO + .010 * S(t * 1.1 + sd * 5) * np.eye(18)[1], props=[("umbrella", 1, "up")])


def umbrella_text(t, sd, spd): q = TEXT.copy(); q[12] += .2 * S(t * 7); return Pose(R=BRO, L=q, props=[("umbrella", 1, "up"), ("phone", 0, "screen")], torso=T(neck=(.12, 0, 0), head=(.20, .10, 0)), face="calm")


def smoke(t, sd, spd):
    u = (t + sd * 9) % 9.5; e = keys(u, (0, 0.), (1.0, 1.), (2.6, 1.), (3.6, 0.), (9.5, 0.)); lo = A((.05, -.68, .40), (.6, -.6, -.6), (-.1, -.25, 1), (-.9, -.35, 0), (.35, .30, .35, .9, 1.)); hi = A((-.30, .06, .335), (.7, -.8, .05), (-.55, .78, -.25), (-.55, -.45, -.8), (.35, .28, .32, .8, .9)); puff = sm((u - 3.2) / .5) * sm((6. - u) / 2.2); return Pose(R=lp(lo, hi, e), torso=T(head=(-.14 * puff + .04 * e, 0, 0), chest=(-.02 * puff, 0, 0)), props=[("cigarette", 1, "cig")], face="calm", fx=("smoke", puff, 1. if 1.2 < u < 2.5 else .35))


def drink(t, sd, spd):
    u = (t + sd * 11) % 12; e = keys(u, (0, 0.), (1., 1.), (2.4, 1.), (3.4, 0.), (12, 0.)); lo = A((-.08, -.42, .50), (.55, -.85, -.2), (-.5, .05, 1), (-1, 0, -.4), (.9, .8, .85, .9, .95)); hi = A((-.30, .02, .38), (.75, -.75, .1), (-.85, .35, .15), (-.4, .05, -1), (.9, .8, .85, .9, .95)); return Pose(R=lp(lo, hi, e), torso=T(head=(-.20 * e, 0, 0)), props=[("glass", 1, "up")], face="calm")


def cook(t, sd, spd):
    a = t * 2.5; return Pose(R=A((-.10 + .07 * C(a), -.46, .56 + .07 * S(a)), (.7, -.7, -.2), (-.35, -.35, 1), (-.9, -.3, 0), GRIP), L=A((.02, -.50, .46), (.6, -.8, -.3), (-.4, .1, 1), (-.3, -.9, 0), (.4, .3, .4, .5, .5)), torso=T(spine=(.08, 0, 0), chest=(.07, .04 * S(a), 0), head=(.16, 0, 0)), props=[("ladle", 1, "tool")], face="calm")


def wash(t, sd, spd):
    a = t * 3.1; return Pose(L=A((-.18, -.52, .50), (.6, -.8, -.2), (-.5, -.2, 1), (-.4, .8, .2), (.7, .6, .6, .6, .6)), R=A((-.22 + .05 * C(a), -.47 + .02 * S(a), .52 + .05 * S(a)), (.7, -.7, -.2), (-.6, -.25, .8), (-.2, -.9, -.2), (.5, .5, .6, .7, .7)), torso=T(spine=(.10, 0, 0), chest=(.08, .02 * S(a), 0), neck=(.1, 0, 0), head=(.18, 0, 0)), props=[("glass", 0, "bowl")], face="sad")


def shake(t, sd, spd):
    u = (t + sd * 7) % 11; e = sm(u / .8) * sm((4.6 - u) / .7); j = .045 * S(t * 24) * e; w = A((-.05, -.47, .50), (.7, -.7, -.2), (-.3, 0, 1), (-.9, -.1, 0), GRIP); return Pose(R=lp(w, A((-.30, -.12 + j, .46 + j), (.8, -.6, 0), (-.7, .2, .6), (-.4, -.2, -.9), GRIP), e), L=lp(A((-.06, -.50, .48), (.6, -.8, -.3), (-.5, -.1, .9), (-.2, -.95, 0), (.5, .4, .5, .55, .6)), A((-.30, -.24 + j, .46 + j), (.8, -.6, 0), (-.7, .4, .5), (-.3, .4, -.9), GRIP), e), torso=T(chest=(0, .05 * S(t * 12) * e, 0), head=(.05, 0, .04)), props=[("shaker", 1, "up")], face="smile")


def sax(t, sd, spd):
    a = t * 1.45; f = .5 + .5 * S(t * 9); return Pose(L=A((-.20, -.28, .40), (.7, -.8, 0), (-.55, .10, .8), (-.7, -.1, -.6), (.6, .5 + .3 * f, .7 - .2 * f, .6, .6)), R=A((-.10, -.66, .34), (.7, -.5, -.4), (-.4, .0, .9), (-.8, -.2, -.4), (.6, .6 - .2 * f, .5 + .3 * f, .6, .6)), torso=T(hips=(0, .04 * S(a), .03 * S(a)), chest=(.05 + .06 * S(a * 2), .05 * S(a), 0), head=(.12 + .05 * S(a * 2 + 1), 0, 0), off=(.02 * S(a), -.012 * (1 + S(a * 2)), 0)), props=[("sax", 0, "sax")], face="closed", look=False)


def terminal(t, sd, spd):
    a, c = S(t * 6.1), S(t * 7.3 + 1); L = A((-.14 + .05 * S(t * 1.3), -.36 + .02 * a, .62), (.55, -.85, -.2), (-.2, .1, 1), (-.1, -.95, .1), (.3, .25 + .2 * a, .3, .35 - .2 * a, .4)); R = A((-.14 + .06 * S(t * 1.1 + 2), -.34 + .02 * c, .62), (.55, -.85, -.2), (-.2, .1, 1), (-.1, -.95, .1), (.3, .25 + .2 * c, .3, .35 - .2 * c, .4)); return Pose(L=L, R=R, torso=T(spine=(.06, 0, 0), head=(.10, .04 * S(t * .6), 0)), face="calm")


def sweep(t, sd, spd):
    a = S(t * 2.0); return Pose(R=A((-.08 + .10 * a, -.34, .42), (.7, -.7, -.1), (-.6, -.1, .8), (-.6, -.2, -.6), GRIP), L=A((-.12 - .14 * a, -.66, .46), (.7, -.6, -.2), (-.5, -.2, .9), (-.7, -.2, -.5), GRIP), torso=T(hips=(.03, -.06 * a, 0), spine=(.10, -.06 * a, 0), chest=(.08, -.10 * a, 0), head=(.18, 0, 0)), props=[("broom", 1, "two")], face="calm")


def arms_crossed(t, sd, spd): return Pose(L=CROSS_L, R=CROSS_R, torso=T(chest=(-.03, 0, 0)), face="stern")
def hands_hip(t, sd, spd): return Pose(L=HIP, R=HIP, torso=T(chest=(-.03, 0, 0)))


def lean(t, sd, spd): u = arms_crossed(t, sd, spd) if sd > .5 else smoke(t, sd, spd); tt = T(hips=(-.10, 0, 0), spine=(.02, 0, 0), head=(.06, 0, 0), off=(0, -.03, -.13)); u.torso = tt + (u.torso if u.torso is not None else 0) * .6; return u


def talk(t, sd, spd):
    """闲聊时的随口比划"""
    k = int(t / 2.7 + sd * 9); u = (t / 2.7 + sd * 9) % 1; e = S(math.pi * u) ** .7; q = (k * 5 + int(sd * 31)) % 6; hd = T(head=(.05 * S(t * 2.3 + sd * 9), .03 * S(t * 1.1), .03 * S(t * .7)))
    if q == 0: return Pose(R=OPEN + .03 * S(t * 5) * np.eye(18)[1], wr=e, torso=hd, face="talk")
    if q == 1: return Pose(L=OPEN, R=OPEN, wl=e, wr=e * .9, torso=hd, face="talk")
    if q == 2: return Pose(R=A((.0, -.30, .58), f=(-.1, .5, .9), n=(-.8, -.2, .3), curl=POINT), wr=e, torso=hd, face="talk")
    if q == 3: return Pose(R=HIP, wr=e, torso=hd, face="talk")
    return Pose(torso=hd + T(head=(.10 * abs(S(t * 3)), 0, 0)), face="calm")


def sell(t, sd, spd): p = talk(t * .8, sd, spd); u = (t + sd * 8) % 13; e = sm(u / .7) * sm((3.4 - u) / .7); return Pose(R=lp(p.R if p.R is not None and p.wr > 0 else REST, A((.12, .42, .42), (.8, -.4, 0), (.05, .95, .3), (-.1, -.2, 1), FLAT), e), wr=max(p.wr if p.R is not None else 0, e), L=p.L, wl=p.wl, torso=p.torso, face="talk" if e > .3 else "smile") if e > 0 else p


def grill(t, sd, spd): a = t * 1.8; return Pose(R=A((-.02 + .12 * S(a * .4), -.47, .58), (.7, -.7, -.2), (-.2, -.3, 1), (-.7 + .5 * S(a), -.6, 0), GRIP), L=A((.02, -.36, .50), (.7, -.7, -.1), (-.3, .2, 1), (-.2, -.9 + .4 * S(t * 7), .1), (.4, .6, .7, .8, .8)), torso=T(spine=(.06, 0, 0), chest=(.06, 0, 0), head=(.16, 0, 0)), props=[("skewer", 1, "tool")], face="smile")
def cane(t, sd, spd): return Pose(R=A((.10, -.70, .22), (.6, -.3, -.8), (-.05, -.15, 1), (0, -1, -.1), GRIP), torso=T(spine=(.05, 0, 0)), props=[("cane", 1, "cane")])
def parcel(t, sd, spd): return Pose(L=A((-.12, -.58, .48), (.6, -.7, -.4), (-.15, -.05, 1), (-.95, .2, 0), (.3, .5, .5, .5, .5)), R=A((-.12, -.58, .48), (.6, -.7, -.4), (-.15, -.05, 1), (-.95, .2, 0), (.3, .5, .5, .5, .5)), torso=T(spine=(-.03, 0, 0)), props=[("parcel", 2, "box")])
def recorder(t, sd, spd): return Pose(R=A((-.02, -.22, .60), (.6, -.8, -.2), (-.1, .55, .85), (-.75, .3, 0), GRIP), torso=T(head=(0, .05 * S(t * .5), .10)), props=[("recorder", 1, "up")], face="calm")
def tattoo(t, sd, spd): return Pose(R=A((-.10 + .02 * S(t * 3), -.42, .60 + .02 * S(t * 2.3)), (.7, -.7, -.1), (-.3, -.6, .8), (-.8, -.3, -.2), (.7, .7, .75, .9, .95)), L=A((-.02, -.46, .58), (.6, -.8, -.2), (-.3, -.4, .9), (-.1, -.95, 0), (.3, .2, .25, .3, .35)), torso=T(hips=(.10, 0, 0), spine=(.16, 0, 0), chest=(.12, 0, 0), head=(.10, 0, 0)), face="calm")
def repair(t, sd, spd): a = S(t * 2.6); return Pose(R=A((-.06, -.20, .66), (.8, -.6, 0), (-.2, .15, 1), (-.8, -.3 + .7 * a, 0), GRIP), L=A((.06, -.30, .62), (.7, -.7, 0), (0, .5, .9), (-.1, -.2, 1), FLAT), torso=T(spine=(.05, 0, 0), chest=(.05, .03 * a, 0), head=(.05, 0, .05)), props=[("wrench", 1, "tool")], face="calm")
def hold_flyer(t, sd, spd): u = (t + sd * 6) % 7; e = sm(u / .8) * sm((3.8 - u) / .8); return Pose(R=lp(A((-.08, -.46, .44), (.6, -.8, -.3), (-.4, .5, .8), (-.6, .3, -.5), (.8, .5, .5, .5, .5)), A((.02, -.24, .76), (.6, -.8, -.2), (-.05, .35, 1), (-.7, .5, 0), (.8, .5, .5, .5, .5)), e), L=A((-.12, -.52, .40), (.6, -.8, -.3), (-.6, .1, .8), (-.4, .8, 0), (.8, .5, .5, .5, .5)), props=[("flyer", 1, "paper")], face="talk" if e > .5 else "calm")
def paperlamp(t, sd, spd): return Pose(L=A((.08, -.52, .46), (.6, -.7, -.4), (-.1, -.1, 1), (-1, 0, 0), GRIP), torso=T(spine=(.04, 0, 0)), props=[("paperlamp", 0, "hang")])
def cards(t, sd, spd): a = S(t * 2.2); return Pose(L=A((-.18, -.40, .46), (.6, -.8, -.2), (-.6, .5, .6), (-.3, .3, -.9), (.8, .5, .5, .5, .5)), R=A((-.18 + .08 * a, -.40 + .02 * a, .48), (.6, -.8, -.2), (-.7, .2, .7), (-.2, .3, -.9), (.6, .4, .4, .5, .5)), torso=T(head=(.14, 0, 0)), props=[("cards", 0, "tool")], face="calm")
def write(t, sd, spd): return Pose(L=A((-.22, -.46, .46), (.5, -.9, -.2), (-.35, .30, 1), (0, .9, -.35), (.8, .4, .4, .45, .5)), R=A((-.24 + .03 * S(t * 5), -.36, .48 + .015 * S(t * 11)), (.7, -.7, -.2), (-.5, -.5, .7), (-.6, -.4, -.5), (.7, .6, .7, .9, .9)), torso=T(head=(.24, .04, 0)), props=[("notebook", 0, "tab")], face="calm")


def sign(t, sd, spd):
    """手语：双手连续造型"""
    k = int(t / .85 + sd * 9); u = sm(((t / .85 + sd * 9) % 1) * 1.5); g = lambda i: [(A((-.12, -.22, .48), f=(-.4, .7, .5), n=(-.6, -.2, -.6), curl=FLAT), A((-.12, -.20, .50), f=(-.4, .7, .5), n=(-.6, -.2, -.6), curl=FLAT)), (A((.05, -.10, .56), f=(0, .9, .4), n=(-.2, 0, 1), curl=POINT), A((-.20, -.30, .44), f=(-.8, .3, .4), n=(0, .8, -.4), curl=.2)), (A((-.26, -.12, .44), f=(-.7, .5, .3), n=(-.2, -.2, -1), curl=.9), A((-.05, -.05, .52), f=(-.2, .9, .3), n=(-.3, 0, .9), curl=(.1, .1, 1.3, 1.4, .1))), (A((.16, -.24, .54), f=(.3, .5, .8), n=(-.2, .9, .1), curl=.15), A((.16, -.24, .54), f=(.3, .5, .8), n=(-.2, .9, .1), curl=.15)), (A((-.30, -.02, .36), f=(-.4, .9, 0), n=(-.4, 0, -.9), curl=(.8, .1, .1, 1.3, 1.4)), REST)][i % 5]; (l0, r0), (l1, r1) = g(k * 3), g((k + 1) * 3); return Pose(L=lp(l0, l1, u), R=lp(r0, r1, u), torso=T(head=(.03 * S(t * 2), 0, .03 * S(t * 1.3))), face="talkless")


def dance(t, sd, spd):
    a = t * 2 * math.pi * 1.0; s1, c1 = S(a), C(a); u = S(a / 4); return Pose(L=A((.18 + .10 * s1, .10 + .34 * s1, .40), (.9, -.4, -.1), (.1, .8, .5), (-.4, 0, .8), .25), R=A((.18 - .10 * s1, .10 - .34 * s1, .40), (.9, -.4, -.1), (.1, .8, .5), (-.4, 0, .8), .25), torso=T(hips=(0, .16 * u, .10 * s1), spine=(0, 0, -.08 * s1), chest=(.05 * abs(s1), -.18 * u, -.08 * s1), head=(.06 * c1, .1 * u, .06 * s1), off=(.05 * s1, -.03 - .03 * abs(c1), 0)), face="smile")


def preach(t, sd, spd): k = S(t * .7 + sd * 4); return Pose(L=lp(A((-.16, -.30, .46), (.6, -.8, -.1), (-.45, .75, .4), (-.9, 0, -.2), FLAT), A((.42, .10, .46), (.7, -.6, -.2), (.4, .75, .4), (-.2, .5, .6), .15), sm(k)), R=lp(A((-.16, -.30, .46), (.6, -.8, -.1), (-.45, .75, .4), (-.9, 0, -.2), FLAT), A((.42, .10, .46), (.7, -.6, -.2), (.4, .75, .4), (-.2, .5, .6), .15), sm(k)), torso=T(head=(-.08 * sm(k), 0, 0)), face="calm")
def beg(t, sd, spd): return Pose(R=A((.0, -.50, .62), (.6, -.7, -.2), (-.1, .1, 1), (-.1, 1, 0), (.4, .4, .45, .5, .55)), L=A((-.10, -.60, .50), (.6, -.7, -.2), (-.6, 0, .8), (0, -1, 0), .4), torso=T(spine=(.14, 0, 0), chest=(.12, 0, 0), neck=(.10, 0, 0)), face="sad")
def drive(t, sd, spd): return Pose(L=A((-.02, -.30, .68), (.6, -.8, 0), (-.2, .2, 1), (-.6, -.7, 0), GRIP), R=A((-.02, -.30, .68), (.6, -.8, 0), (-.2, .2, 1), (-.6, -.7, 0), GRIP), torso=T(spine=(.20, 0, 0), chest=(.10, 0, 0), head=(-.2, 0, 0)))
def look_up(t, sd, spd): p = idle_shift(t, sd, spd); p.torso = (p.torso if p.torso is not None else 0) + T(neck=(-.10, 0, 0)); return p


ACT = {k: v for k, v in list(globals().items()) if callable(v) and getattr(v, "__code__", None) is not None and v.__code__.co_varnames[:3] == ("t", "sd", "spd")}


# ================================================================ 手势（一次性）：返回 (时长, 函数 t→Pose)
def env(t, d, a=.58, b=.62): return sm(t / a) * sm((d - t) / b)


def G_wave(t, d): e = env(t, d); return Pose(R=A((.16 + .10 * S(t * 9.5), .34, .34), (.9, -.45, 0), (.20 * S(t * 9.5), 1, .12), (-.1, -.05, 1), FLAT), wr=e, torso=T(head=(0, 0, .05 * e)), face="smile")
def G_nod(t, d): e = env(t, d, .2, .3); return Pose(torso=T(neck=(.09 * e * (1 - C(t * 7.5)) * .5, 0, 0), head=(.24 * e * (1 - C(t * 7.5)) * .5, 0, 0)))
def G_shake(t, d): e = env(t, d, .25, .4); return Pose(torso=T(neck=(0, .10 * S(t * 7.2) * e, 0), head=(.03 * e, .24 * S(t * 7.2) * e, 0)), face="frown")
def G_point(t, d): e = env(t, d); return Pose(R=A((.20, -.02, .96), (.7, -.7, -.1), (.12, .03, 1), (-.6, -.8, 0), POINT, .05), wr=e, torso=T(chest=(0, -.10 * e, 0)))
def G_point_l(t, d): e = env(t, d); return Pose(L=A((.42, .02, .86), (.7, -.7, -.1), (.4, .05, .9), (-.5, -.8, .2), POINT, .05), wl=e, torso=T(chest=(0, .12 * e, 0)))
def G_salute(t, d): e = env(t, d, .55, .6); return Pose(R=A((-.02, .33, .24), (1, -.15, 0), (-.80, .52, .22), (-.45, -.70, .5), (.25, 0, 0, 0, .02), .06), wr=e, torso=T(chest=(-.06 * e, 0, 0), head=(-.03 * e, 0, 0)), face="stern")
def G_device(t, d): e = env(t, d); return Pose(R=A((-.10, -.18, .74), (.6, -.8, -.2), (-.35, .80, .35), (-.2, -.30, .95), (.6, .6, .7, .75, .8)), L=A((-.20, -.26, .66), (.6, -.8, -.2), (-.6, .3, .7), (0, .2, .9), POINT), wr=e, wl=e * sm((t - .7) / .4) * sm((d - .5 - t) / .4), props=[("phone", 1, "show")], fx=("glow", e))
def G_holo(t, d): e = env(t, d); k = S(t * 5) * (t > .9); return Pose(L=A((-.30, -.24, .46), (.75, -.75, -.1), (-1, .08, .12), (0, -.65, -.75), (.4, .25, .3, .35, .4)), R=A((-.24 + .05 * S(t * 2.1), -.14 + .025 * k, .52), (.7, -.7, 0), (-.7, -.30, .4), (-.1, -.9, -.4), POINT), wl=e, wr=e, torso=T(neck=(.08 * e, 0, 0), head=(.16 * e, .10 * e, 0)), fx=("wrist", e))
def G_scan(t, d): e = env(t, d); sw = S(t * 1.7); return Pose(R=A((.02 + .06 * sw, -.08 + .10 * sw, .82), (.6, -.8, -.1), (-.05, .55, .85), (-.05, -.5, .85), FLAT), wr=e, torso=T(chest=(0, -.06 * e, 0), head=(.04 * sw * e, 0, 0)), fx=("scan", e, sw), face="stern")
def G_give(t, d): e = env(t, d, .7, .7); r = sm((t - .5) / .7) * sm((d - .4 - t) / .7); return Pose(R=lp(A((-.10, -.50, .40), (.6, -.8, -.3), (-.3, .2, 1), (-.2, .9, 0), .7), A((-.04, -.30, .84), (.6, -.8, -.1), (-.05, .15, 1), (-.1, 1, 0), (.35, .3, .3, .35, .4)), r), wr=e, torso=T(spine=(.05 * r, 0, 0), chest=(.06 * r, -.08 * r, 0)), props=[("chip", 1, "palm")], face="smile")
def G_arm(t, d): e = env(t, d); c = .75 + .7 * S(t * 4.2); q = A((-.08, -.12, .50), (.7, -.75, -.2), (-.15, .95, .2), (-.6 * C(t * 1.6) - .1, .0, -S(t * 1.6) * .8 - .3), (c * .8, c, c * S(t * 4.2 + .5) ** 2 + .1, c, c)); return Pose(R=q, wr=e, L=A((-.22, -.30, .46), (.6, -.8, -.2), (-.9, .1, .3), (.1, -.2, -.9), .4), wl=e * .8, torso=T(neck=(.05 * e, 0, 0), head=(.10 * e, -.14 * e, 0)), fx=("servo", e))
def G_arm_l(t, d): p = G_arm(t, d); p.L, p.R, p.wl, p.wr = p.R, p.L, p.wr, p.wl; p.torso[13] *= -1; return p
def G_terminal(t, d): e = env(t, d); p = terminal(t * 1.2, .3, 0); p.wl = p.wr = e; p.torso = p.torso * e; p.fx = ("panel", e); return p
def G_guide(t, d): e = env(t, d, .6, .7); k = sm((t - .3) / .9); return Pose(R=lp(A((-.10, -.44, .52), (.6, -.8, -.3), (-.2, .1, 1), (-.4, .9, 0), FLAT), A((.60, -.18, .62), (.7, -.7, -.3), (.65, .08, .7), (-.35, .85, .35), FLAT), k), wr=e, torso=T(hips=(0, -.06 * e, 0), chest=(.05 * e, -.18 * k * e, 0), head=(0, -.12 * k * e, 0)), face="smile")
def G_shrug(t, d): e = env(t, d, .3, .45); q = A((.30, -.42, .46), (.4, -.9, -.4), (.55, .20, .8), (-.1, 1, .1), .2, .30); return Pose(L=q, R=q, wl=e, wr=e, torso=T(head=(0, 0, .12 * e), chest=(.03 * e, 0, 0)), face="up")
def G_think(t, d): e = env(t, d); return Pose(R=CHIN, L=A((-.34, -.40, .36), (.8, -.6, 0), (-1, .05, 0), (0, .2, -1), .3), wr=e, wl=e * .9, torso=T(neck=(.04 * e, 0, 0), head=(.06 * e, .10 * S(t * .9) * e, .06 * e)), face="calm")
def G_laugh(t, d): e = env(t, d, .25, .6); j = abs(S(t * 9)); return Pose(L=A((-.22, -.52, .30), (.8, -.6, 0), (-.9, .05, .2), (0, 0, -1), .3), wl=e * .8, torso=T(spine=(-.05 * e + .03 * j * e, 0, 0), chest=(-.06 * e + .05 * j * e, 0, 0), head=(-.10 * e + .04 * j * e, 0, 0)), face="laugh")
def G_cross(t, d): e = env(t, d); return Pose(L=CROSS_L, R=CROSS_R, wl=e, wr=e, face="stern")
def G_bow(t, d): e = env(t, d, .6, .7); return Pose(L=A((-.02, -.86, .22), n=(-.6, 0, -.8), f=(-.1, -1, .2), curl=.15), R=A((-.02, -.86, .22), n=(-.6, 0, -.8), f=(-.1, -1, .2), curl=.15), wl=e, wr=e, torso=T(hips=(.26 * e, 0, 0), spine=(.22 * e, 0, 0), neck=(.12 * e, 0, 0), head=(.10 * e, 0, 0), off=(0, 0, -.05 * e)))
def G_heart(t, d): e = env(t, d); return Pose(R=A((-.36, -.24, .28), (.85, -.55, 0), (-.9, .40, .05), (-.1, -.1, -1), (.4, .1, .1, .12, .18)), wr=e, torso=T(neck=(.05 * e, 0, 0), head=(.08 * e, 0, .05 * e)), face="sad")
def G_listen(t, d): e = env(t, d); return Pose(R=A((-.06, .24, .16), (.9, -.45, .1), (-.35, .92, -.05), (-.5, -.1, .8), (.4, .2, .22, .28, .35)), wr=e, torso=T(chest=(.05 * e, -.14 * e, 0), head=(.02, -.24 * e, -.16 * e)))
def G_refuse(t, d): e = env(t, d, .3, .5); return Pose(R=PALM + .06 * S(t * 7) * np.eye(18)[0], wr=e, torso=T(chest=(-.04 * e, 0, 0), head=(-.03 * e, .14 * S(t * 7) * e, 0)), face="frown")
def G_beckon(t, d): e = env(t, d); c = .2 + .75 * (S(t * 6.5) * .5 + .5); return Pose(R=A((.05, -.16, .60), (.6, -.8, -.1), (-.05, .60, .8), (-.1, .8, -.6), (.3, c, c, c, c)), wr=e, face="smile")
def G_whisper(t, d): e = env(t, d); return Pose(R=A((-.22, .16, .34), (.8, -.6, .1), (-.35, .92, .1), (-.75, -.05, -.1), FLAT), wr=e, torso=T(hips=(.06 * e, 0, 0), spine=(.10 * e, 0, 0), chest=(.07 * e, 0, 0), head=(-.06 * e, .05 * e, .08 * e)), face="calm")
def G_facepalm(t, d): e = env(t, d); return Pose(R=A((-.32, .20, .28), (.6, -.9, .2), (-.6, .75, -.1), (-.25, -.2, -1), (.3, .15, .15, .2, .3)), wr=e, torso=T(neck=(.10 * e, 0, 0), head=(.24 * e, .04 * S(t * 4) * e, 0)), face="closed")
def G_clap(t, d): e = env(t, d, .3, .4); k = .5 + .5 * S(t * 13); q = lambda: A((-.20 - .10 * k, -.24, .50), (.7, -.7, -.1), (-.35, .65, .6), (-1, 0, -.2), FLAT); return Pose(L=q(), R=q(), wl=e, wr=e, face="smile")
def G_open(t, d): e = env(t, d); return Pose(L=OPEN, R=OPEN + .03 * S(t * 4) * np.eye(18)[1], wl=e, wr=e, torso=T(head=(.04 * S(t * 3) * e, 0, 0)))
def G_count(t, d): e = env(t, d); c = [.9] + [1.4 - 1.38 * sm((t - .5 - i * .55) / .25) for i in range(4)]; return Pose(R=A((-.02, -.12, .54), (.6, -.8, -.1), (-.05, .95, .25), (-.1, -.1, 1), c), wr=e)
def G_fist(t, d): e = env(t, d, .3, .5); return Pose(R=A((-.08, -.20, .50), (.6, -.8, -.2), (-.1, .95, .1), (-.5, 0, -.8), 1.45), wr=e, torso=T(chest=(.03 * e, 0, 0), head=(.06 * e, 0, 0)), face="stern")
def G_lookaway(t, d): e = env(t, d, .5, .8); return Pose(L=A((-.26, -.44, .30), (.7, -.7, -.1), (-1, .1, .1), (0, .1, -1), .5), R=REST, wl=e * .9, wr=e * .5, torso=T(chest=(.02, .08 * e, 0), neck=(.05 * e, .18 * e, 0), head=(.14 * e, .30 * e, .05 * e)), face="sad")
def G_mask(t, d): e = env(t, d); return Pose(R=A((-.33, -.05, .28), (.8, -.65, 0), (-.7, .7, -.05), (-.3, -.2, -1), (.4, .15, .3, .7, .8)), wr=e, torso=T(neck=(-.04 * e, 0, 0), head=(-.06 * e, 0, 0)), fx=("mask", e))
def G_sing(t, d): e = env(t, d, .8, 1.); return Pose(R=A((-.34, -.22, .30), (.85, -.55, 0), (-.9, .4, .05), (-.1, -.1, -1), (.4, .1, .1, .12, .18)), L=A((.30 + .05 * S(t), -.34 + .06 * S(t * .8), .56), (.6, -.8, -.2), (.3, .3, .9), (-.1, .95, .1), .2), wr=e, wl=e, torso=T(chest=(-.06 * e, .06 * S(t * .8) * e, .03 * S(t * .8) * e), neck=(-.05 * e, 0, 0), head=(-.08 * e, 0, .05 * S(t * .8) * e)), face="sing")
def G_kneel(t, d): e = env(t, d, .7, .8); return Pose(torso=T(hips=(.10 * e, 0, 0), spine=(.12 * e, 0, 0), off=(0, -.16 * e, -.05 * e)), face="smile")


DUR = dict(wave=2.6, nod=1.4, shake=1.6, point=2.6, point_l=2.6, salute=2.7, device=3.6, holo=4.2, scan=3.6, give=3.4, arm=4., arm_l=4., terminal=4., guide=3.4, shrug=1.9, think=3.6, laugh=2.4, cross=4., bow=2.4, heart=3.2, listen=3.2, refuse=2., beckon=2.4, whisper=3.4, facepalm=2.8, clap=2.4, open=2.8, count=3.4, fist=2.4, lookaway=3.8, mask=3., sing=9., kneel=3.)
GEST = {k: globals()["G_" + k] for k in DUR}
ZH = dict(wave="挥手", nod="点头", shake="摇头", point="指向", point_l="指路", salute="敬礼", device="展示设备", holo="腕上全息", scan="扫描", give="递物", arm="操作义肢", arm_l="操作义肢", terminal="查看终端", guide="引导", shrug="耸肩", think="沉思", laugh="大笑", cross="抱臂", bow="鞠躬", heart="按住胸口", listen="侧耳倾听", refuse="拒绝", beckon="招手", whisper="低语", facepalm="捂脸", clap="鼓掌", open="摊手", count="掰手指", fist="握拳", lookaway="回避目光", mask="触碰声纹面具", sing="歌唱", kneel="俯身")

# 表情预设（形变权重）
FACE = {None: {}, "calm": dict(browUp=.12), "smile": dict(smile=.55, squint=.15, browUp=.2), "laugh": dict(smile=.9, open=.35, squint=.45, browUp=.25), "sad": dict(browUp=.45, frown=.35, squint=.1), "stern": dict(browDown=.3, frown=.12), "frown": dict(frown=.35, browDown=.3), "up": dict(browUp=.75, frown=.1), "closed": dict(blinkL=1, blinkR=1, smile=.1), "talk": dict(browUp=.2, smile=.15), "talkless": dict(browUp=.35, smile=.3), "sing": dict(browUp=.5, squint=.35, open=.35)}
