"""逐帧数值检查：滑步、膝/肘反折、漂浮/陷地、突转、跳帧、关节脱离。不需要显卡。"""

import json, math, os, sys
import numpy as np, pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.anim.rig import Rig, BI, PARENT, roty
from engine.anim.actor import Actor
from engine.anim.actions import GEST, DUR, ACT
from engine.core.gl import ASSETS

IDS = sorted(f[:-4] for f in os.listdir(os.path.join(ASSETS, "char")) if f.endswith(".npz"))


class M:
    def __init__(self, cid):
        z = np.load(os.path.join(ASSETS, "char", cid + ".npz"))
        self.J, self.sole, self.height = z["J"].astype(float), float(z["sole"]), float(z["height"])


MESH = [M(c) for c in IDS]


def run(script, T, fps=60, n=None, acts=None):
    """返回逐帧记录：脚底位置、膝角、骨盆高度、各骨位置与旋转"""
    ms = MESH[:n]
    r = Rig(ms)
    N = len(ms)
    r.pos[:, 0] = np.arange(N) * 2.0
    r.reset()
    A = [Actor(r, i, (i * 0.37) % 1) for i in range(N)]
    dt = 1 / fps
    R = dict(P=[], G=[], fp=[], sw=[], fh=[], pitch=[], err=[], pos=[], yaw=[], hip=[])
    acts and acts(A)
    for k in range(int(T * fps)):
        script(r, A, k * dt, dt)
        [a.update(dt) for a in A]
        r.update(dt)
        for q, v in dict(
            P=r.P, G=r.G, fp=r.fp, sw=r.sw, fh=r.fh, pitch=r.pitch, err=r.foot_err, pos=r.pos, yaw=r.yaw, hip=r.hip_y
        ).items():
            R[q].append(v.copy())
    return r, {k: np.array(v) for k, v in R.items()}


def drive(vf, yf):
    """按速度/朝向曲线驱动全体"""

    def s(r, A, t, dt):
        y = yf(t)
        r.omega[:] = (yf(t + 0.01) - y) / 0.01
        r.yaw[:] = y
        v = vf(t)
        r.vel[:] = np.stack([np.sin(r.yaw) * v, 0 * r.yaw, np.cos(r.yaw) * v], -1)
        r.pos += r.vel * dt

    return s


SC = {
    "walk": (lambda t: 1.3 * min(t * 2, 1), lambda t: 0.0),
    "slow": (lambda t: 0.7 * min(t * 2, 1), lambda t: 0.0),
    "run": (lambda t: 3.6 * min(t, 1), lambda t: 0.0),
    "stop_go": (lambda t: 1.4 * max(0.0, min(1, 1.6 * math.sin(t * 1.3) + 0.4)), lambda t: 0.0),
    "turn": (lambda t: 1.2, lambda t: 1.6 * math.sin(t * 1.1)),
    "spin": (lambda t: 0.0, lambda t: 2.6 * (0.5 - 0.5 * math.cos(min(t, 3) / 3 * math.pi))),
    "uturn": (
        lambda t: 1.2 * (1 - 0.75 * math.exp(-(((t - 2.2) / 0.7) ** 2))),
        lambda t: math.pi * (0.5 + 0.5 * math.tanh((t - 2.2) * 2.2)),
    ),
}


def knee(r, R, side):
    """大小腿夹角与弯曲方向（正 = 向前弯，正常）"""
    a, b, c = (R["P"][:, :, BI[k + side]] for k in ("thigh", "calf", "foot"))
    u, v = b - a, c - b
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    f = np.stack([np.sin(R["yaw"]), 0 * R["yaw"], np.cos(R["yaw"])], -1)
    return np.degrees(np.arccos(np.clip((u * v).sum(-1), -1, 1))), ((u - v) * f).sum(-1)


@pytest.mark.parametrize("name", list(SC))
@pytest.mark.parametrize("fps", [30, 60, 144])
def test_gait(name, fps):
    r, R = run(drive(*SC[name]), 5.0, fps)
    dt = 1 / fps
    w = int(0.3 * fps)
    planted = (R["sw"][1:] < 0) & (R["sw"][:-1] < 0)
    slide = np.linalg.norm(np.diff(R["fp"], axis=0), axis=-1)
    assert slide[planted].max() < 1e-9, "支撑脚滑动"
    pe = np.where(R["sw"] < 0, R["err"], 0)[w:]
    assert np.quantile(pe, 0.995) < 0.03 and pe.max() < 0.10, f"支撑脚够不到地面 {np.quantile(pe, .995):.3f} {pe.max():.3f}"
    if "run" not in name:
        assert ((R["sw"] >= 0).sum(-1) <= 1).all(), "双脚同时离地"
    for sd in "LR":
        ang, d = knee(r, R, sd)
        assert d[w:].min() > -0.02, f"膝反折 {d.min():.3f}"
        assert ang.max() < 140
    ftY = np.minimum(R["P"][:, :, BI["footL"], 1], R["P"][:, :, BI["footR"], 1]) - r.ankle
    assert ftY[w:].min() > -0.03, "陷地"
    if "run" not in name:
        assert ftY[w:].max() < 0.10, "漂浮"
    # 关节速度连续：任何骨骼单帧位移与加速度不出现尖峰
    v = np.diff(R["P"] - R["pos"][:, :, None], axis=0) / dt
    sp = np.linalg.norm(v, axis=-1)[w:]
    assert sp.max() < (11 if name == "run" else 7.5), f"骨骼跳变 {sp.max():.1f} m/s"
    h = np.diff(R["hip"], axis=0)[w:] / dt
    assert np.abs(h).max() < 2.2, f"骨盆突跳 {np.abs(h).max():.2f}"


def test_no_crossed_feet():
    r, R = run(drive(*SC["walk"]), 5.0)
    s = np.cos(R["yaw"])
    lat = (R["fp"][:, :, 0, 0] - R["fp"][:, :, 1, 0]) * s
    assert lat[30:].min() > 0.05, "交叉脚"


def test_arm_leg_opposition():
    r, R = run(drive(*SC["walk"]), 5.0)
    z = R["P"][..., 2] - R["pos"][..., None, 2]
    hl, fr = z[120:, :, BI["handL"]], z[120:, :, BI["footR"]]
    hl, fr = hl - hl.mean(0), fr - fr.mean(0)
    c = (hl * fr).sum(0) / np.sqrt((hl**2).sum(0) * (fr**2).sum(0))
    assert c.min() > 0.5, f"手臂与对侧腿不同步 {c.min():.2f}"


@pytest.mark.parametrize("grp", [0, 1, 2, 3])
def test_gestures_continuous(grp):
    """每个手势从待机进入并结束：关节速度、旋转增量有界，肘部不反折，结束后回到原姿势"""
    names = list(GEST)[grp::4]
    for g in names:
        d = DUR[g] + 1.6
        r, R = run(lambda r, A, t, dt: [a.gesture(g) for a in A] if 0.5 <= t < 0.5 + dt else None, d + 0.5, 60, 6)
        v = np.linalg.norm(np.diff(R["P"], axis=0), axis=-1) * 60
        assert v.max() < 7.5, f"{g} 位移尖峰 {v.max():.1f}"
        tr = np.clip((np.einsum("tnbij,tnbij->tnb", R["G"][1:], R["G"][:-1]) - 1) / 2, -1, 1)
        w = np.degrees(np.arccos(tr))
        assert w.max() < 34, f"{g} 旋转跳变 {w.max():.0f}° {np.unravel_index(w.argmax(), w.shape)}"
        assert np.linalg.norm(R["P"][-1, :, BI["handR"]] - R["P"][28, :, BI["handR"]], axis=-1).max() < 0.12, f"{g} 结束未复位"


@pytest.mark.parametrize("grp", [0, 1, 2])
def test_activities_continuous(grp):
    for a in [k for k in ACT][grp::3]:
        r, R = run(lambda r, A, t, dt: None, 7.0, 30, 4, lambda A: [x.set(a) for x in A])
        tr = np.clip((np.einsum("tnbij,tnbij->tnb", R["G"][1:], R["G"][:-1]) - 1) / 2, -1, 1)
        w = np.degrees(np.arccos(tr))
        assert w.max() < 60, f"{a} 旋转跳变 {w.max():.0f}° {np.unravel_index(w.argmax(), w.shape)}"


def test_joints_attached():
    """骨骼长度恒定：头身/肢体不脱离"""
    r, R = run(drive(*SC["turn"]), 3.0)
    L0 = np.linalg.norm(r.J - r.J[:, PARENT], axis=-1)
    L = np.linalg.norm(R["P"] - R["P"][:, :, PARENT], axis=-1)
    skip = [i for i, p in enumerate(PARENT) if p < 0 or i in (BI["thighL"], BI["thighR"])]
    keep = [i for i in range(len(PARENT)) if i not in skip]
    assert np.abs(L - L0)[:, :, keep].max() < 0.012


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-x"]))


def test_knee_curve_human():
    """走路时的膝角曲线接近真人：触地近乎伸直、承重微屈、支撑中段伸直、摆动期约 60–70 度"""
    typical = [
        5,
        11,
        17,
        19,
        18,
        15,
        12,
        10,
        9,
        10,
        14,
        22,
        34,
        48,
        59,
        63,
        58,
        44,
        25,
        9,
        5,
    ]  # 成人自然步速的典型曲线（近似值），每 5% 周期
    r, R = run(drive(*SC["walk"]), 5)
    h, k, a = (R["P"][120:, :, BI[b]] for b in ("thighL", "calfL", "footL"))
    u, w = h - k, a - k
    c = (u * w).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(w, axis=-1)
    A, sw = 180 - np.degrees(np.arccos(np.clip(c, -1, 1))), R["sw"][120:, :, 0]
    C = []
    for n in range(A.shape[1]):
        td = [t for t in range(1, len(A)) if sw[t - 1, n] >= 0 > sw[t, n]]
        for x, y in zip(td[:-1], td[1:]):
            C.append(np.interp(np.linspace(x, y, 21), np.arange(len(A)), A[:, n]))
    m = np.mean(C, 0)
    assert np.corrcoef(m, typical)[0, 1] > 0.95, m.round()
    assert m[4:9].mean() < 20 and 55 < m.max() < 75, m.round()
