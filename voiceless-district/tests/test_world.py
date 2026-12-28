"""世界模拟测试（不需要显卡）：人群、交通、碰撞、玩家手感、站位可达性"""

import math
import numpy as np
import pytest
from tests.simkit import make, CAST
from game.player import Player
from game.app import START
from engine.game_const import CROSS


@pytest.mark.parametrize("seed", [7, 23, 41])
def test_crowd_90s(seed):
    """90 秒街景：行人不互穿、不撞车、不瞬移、不长时间卡死、只在绿灯时间下车行道"""
    info, w, tr, cr = make(seed)
    dt = 1 / 30
    last = cr.rig.pos.copy()
    jaywalk = overlap = hit = 0
    vmax = stuck = turn = 0.0
    ly = cr.rig.yaw.copy()
    on = np.zeros(36, bool)
    moved = np.zeros(36)
    cw = CROSS
    for k in range(int(90 / dt)):
        P = cr.rig.pos
        tr.update(dt, P[P[:, 1] > -1][:, [0, 2]])
        cr.update(dt)
        P = cr.rig.pos
        d = np.linalg.norm((P - last)[:, [0, 2]], axis=1)
        vmax = max(vmax, d.max() / dt)
        moved += d
        last = P.copy()
        y = cr.rig.yaw
        turn = max(turn, np.abs((y - ly + math.pi) % (2 * math.pi) - math.pi).max() / dt)
        ly = y.copy()
        stuck = max(stuck, max(n.block for n in cr.n))
        road = (P[:, 1] < 0.06) & (P[:, 1] > -1)
        for i in np.nonzero(road & ~on)[0]:
            jaywalk += max(tr.walk_left(c) for c in range(len(cw))) <= 0
        on = road
        if k % 6:
            continue
        A = P[:, None, [0, 2]] - P[None, :, [0, 2]]
        D = np.hypot(A[..., 0], A[..., 1]) + np.eye(36) * 9 + (np.abs(P[:, None, 1] - P[None, :, 1]) > 1) * 9
        mv = np.array([n.state in ("walk", "wait") for n in cr.n])
        overlap += np.where(mv[:, None] | mv[None], D, 9).min() < 0.4
        for c, cs, sn in (b[:3] for b in tr.box):
            dx, dz = P[:, 0] - c[0], P[:, 2] - c[1]
            hit += ((np.abs(dx * cs - dz * sn) < c[2]) & (np.abs(dx * sn + dz * cs) < c[3]) & (P[:, 1] > -1)).sum()
    assert overlap == 0 and hit == 0 and jaywalk == 0
    assert vmax < 3.2 and stuck < 8 and turn < 7.5, (vmax, stuck, turn)
    assert (moved > 5).sum() >= 14  # 街上始终有人在走


def test_every_npc_reachable():
    """每名 NPC 的每个活动点旁，都存在玩家能走到、且视线不被挡住的站位"""
    info, w, tr, cr = make(7)
    bad = []
    tot = 0
    for n in cr.n:
        keys = {p[0].split(":")[0] for p in n.d["plan"]}
        S = [q for q in info["spots"] if q["name"] in keys] or [n.spot]
        for q in S:
            p = np.array(q["p"], float)
            tot += 1
            head = p + (0, 1.25 if q["kind"] == "sit" else 1.55, 0)
            ok = False
            for d in np.arange(0.9, 3.3, 0.3):
                for a in np.arange(0, 2 * math.pi, math.pi / 8):
                    x, z = p[0] + math.sin(a) * d, p[2] + math.cos(a) * d
                    gy = w.ground1(x, p[1], z)
                    if (
                        abs(gy - p[1]) < 1.05
                        and cr.nav.walk(x, z, 1 if p[1] < -1 else 0)
                        and not w.push(x, z, gy, 0.3)[2]
                        and w.los(np.array([x, gy + 1.66, z]), head, 0.5)
                    ):
                        ok = True
                        break
                if ok:
                    break
            ok or bad.append((n.id, q["name"], [round(float(v), 1) for v in p]))
    assert not bad, f"{len(bad)}/{tot}: {bad[:8]}"


def test_diagonal_and_accel():
    info, w, *_ = make(7)
    f = lambda fx, fz: (lambda p: ([p.update(1 / 60, fx, fz, False) for _ in range(45)], p)[1])(Player(w, *START))
    a, b = f(0, 1), f(0.7071, 0.7071)
    c = f(1, 1)
    assert abs(np.hypot(*a.v) - np.hypot(*c.v)) < 0.02 and abs(np.hypot(*b.v) - np.hypot(*c.v)) < 0.02  # 斜向不加速
    p = Player(w, *START)
    p.update(1 / 60, 0, 1, False)
    assert 0 < np.hypot(*p.v) < 0.6 * np.hypot(*a.v)  # 有加速过程
    [p.update(1 / 60, 0, 0, False) for _ in range(60)]
    assert np.hypot(*p.v) < 0.02


def test_frame_rate_independent():
    """20/30/60/144/240 帧下走同一段路线，终点差 < 6 cm"""
    info, w, *_ = make(7)
    E = []
    for fps in (20, 30, 60, 144, 240):
        p = Player(w, *START)
        for k in range(int(4 * fps)):
            p.yaw = 0.3 * math.sin(k / fps * 1.5)
            p.update(1 / fps, 0 if k < 2 * fps else 0.5, 1, k >= 3 * fps)
        E.append(p.p.copy())
    assert max(np.linalg.norm(e - E[2]) for e in E) < 0.06, E


def test_player_collision_fuzz():
    """随机乱走 200 秒 × 4 个起点：不穿墙、不离地、不越界，镜头高度连续"""
    info, w, *_ = make(7)
    r = np.random.default_rng(5)
    for s in (START[0], (-46.0, 0.15, -30.0), (34.0, 0.15, 40.0), (-19.0, 0.15, -66.0)):
        p = Player(w, s, 0.0)
        ly = p.eye_y
        fx = fz = 0.0
        run = False
        for k in range(200 * 20):
            if k % 24 == 0:
                fx, fz, run = r.uniform(-1, 1), r.uniform(-0.2, 1), r.random() < 0.5
                tw = r.uniform(-2, 2)
            p.yaw += tw / 20
            q = p.p.copy()
            p.update(1 / 20, fx, fz, run)
            assert np.linalg.norm((p.p - q)[[0, 2]]) < 0.32
            assert abs(p.eye_y - ly) < 0.16, (p.p, p.eye_y, ly)
            ly = p.eye_y
            x, z, h = w.push(p.p[0], p.p[2], p.p[1], 0.28)
            assert math.hypot(x - p.p[0], z - p.p[2]) < 0.03, p.p
            assert abs(w.ground1(p.p[0], p.p[1], p.p[2]) - p.p[1]) < 0.05


def test_curb_and_stairs():
    """下人行道与走下地下通道时，脚底落差被镜头平滑吸收"""
    info, w, *_ = make(7)
    p = Player(w, (-9.0, 0.15, 0.0), math.pi / 2)
    hs = []
    for _ in range(150):
        p.update(1 / 60, 0, 1, False)
        hs.append(p.eye_y)
    assert min(hs) < 1.66 + 0.02 and np.abs(np.diff(hs)).max() < 0.026
