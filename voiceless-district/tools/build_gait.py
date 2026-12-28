"""从 CMU 动作捕捉库提取步行/跑步周期 → assets/anim/gait.npz（离线构建）。

数据：CMU Graphics Lab Motion Capture Database（http://mocap.cs.cmu.edu，可自由使用与再分发），
采用 DeepMind dm_control 整理的 cmu_2020 关节轨迹。
每个周期以左脚着地为相位 0，等分 K 份；坐标换成引擎约定（X 左、Y 上、Z 前），长度除以腿长/臂长，
速度按 v/√(gL) 归一，所以能套到任何身材上。
用法: python tools/build_gait.py <cmu.h5>
"""

import os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "anim", "gait.npz")
K, KS = 64, 33  # 全身曲线相位数；单脚支撑/摆动曲线采样数
FPS = 1 / 0.03
NAMES = "lhip lfemur ltibia lfoot ltoes rhip rfemur rtibia rfoot rtoes lowerback upperback thorax lowerneck upperneck head face lclav lhum lrad lwrist lhand lfing lthumb rclav rhum rrad rwrist rhand rfing rthumb"
B = {n: i for i, n in enumerate(NAMES.split())}
KNOTS = (0.30, 0.41, 0.53)  # 步行三档归一化速度
# 走法：名称 → 片段（受试者_编号）
WALK = {
    "even": [f"035_{i:02d}" for i in (*range(1, 17), *range(28, 35))],
    "easy": [f"016_{i}" for i in (15, 16, 17, 21, 22, 31, 32, 58)],
    "swing": [f"007_{i:02d}" for i in range(1, 13)],
    "stride": [f"008_{i:02d}" for i in (1, 2, 3, 4, 6, 8, 9, 10)],
    "brisk": ["002_01", "002_02"],
    "still": [f"006_{i:02d}" for i in range(1, 6)],
    "stroll": ["015_03", "015_09", "015_14"],
    "slow": [f"069_{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9)],
    "tight": ["132_40"],
    "heavy": ["082_10", "082_11", "082_15"],
    "tired": ["091_29", "091_31", "091_36"],
    "careful": ["040_02", "040_03", "026_01"],
    "proud": ["038_01", "038_02"],
    "drag": ["049_01", "005_01"],
}
RUN = {"jog": ["016_37", "016_38", "016_39", "016_40", "002_03", "108_04", "108_06"], "run": [f"035_{i}" for i in range(17, 25)]}


def mats(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def tovec(R):
    a = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-7) * a[..., None]


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def load(g):
    p = g["body_positions"][()].reshape(31, 3, -1).transpose(2, 0, 1).astype(float)
    q = g["body_quaternions"][()].reshape(31, 4, -1).transpose(2, 0, 1).astype(float)
    s = np.sign((q[1:] * q[:-1]).sum(-1))
    s[s == 0] = 1
    q[1:] *= np.cumprod(s, 0)[..., None]
    return gaussian_filter1d(p, 0.6, axis=0), gaussian_filter1d(q, 0.6, axis=0)


def at(a, t):
    """按小数帧号线性取样"""
    i = np.clip(np.floor(t).astype(int), 0, len(a) - 2)
    w = (t - i).reshape(-1, *[1] * (a.ndim - 1))
    return a[i] * (1 - w) + a[i + 1] * w


def cross(x, th, up):
    """x 穿过阈值的小数帧号"""
    a, b = x[:-1] - th, x[1:] - th
    i = np.nonzero((a < 0) & (b >= 0) if up else (a >= 0) & (b < 0))[0]
    return i + a[i] / (a[i] - b[i])


def mirror(p, q):
    """左右镜像一段动作（跑步片段短，用镜像补足周期）"""
    s = [B[n if n in ("lowerback", "lowerneck") else {"l": "r", "r": "l"}.get(n[0], n[0]) + n[1:]] for n in NAMES.split()]
    return p[:, s] * [-1, 1, 1], q[:, s] * [1, 1, -1, -1]


def flip(A):
    """曲线左右互换：半个周期后的镜像"""
    A = np.roll(A, -K // 2, 0)
    c = A[:, :18] * np.r_[np.tile([1, -1, -1], 5), -1, 1, 1]
    return np.c_[c, A[:, 28:38], A[:, 18:28]]


def cycles(p, q, wmin=16):
    T = len(p)
    r = p[:, 0, :2]
    hips = (p[:, B["lfemur"], :2] + p[:, B["rfemur"], :2]) / 2
    w = min(30, T - 1)  # 奇对称延拓：短片段两端的速度不被低估
    vel = (
        gaussian_filter1d(np.gradient(np.pad(r, ((w, w), (0, 0)), "reflect", reflect_type="odd"), axis=0), 9, axis=0)[w : w + T]
        * FPS
    )
    yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    sp = np.linalg.norm(vel, axis=1)
    d = np.stack([np.cos(yaw), np.sin(yaw)], -1)
    left = np.stack([-d[:, 1], d[:, 0]], -1)
    ln = lambda a, b: np.median(np.linalg.norm(p[:, B[a]] - p[:, B[b]], axis=1))
    LEG = ln("lfemur", "ltibia") + ln("ltibia", "lfoot")
    ARM = ln("lhum", "lrad") + ln("lrad", "lhand")
    ft = {}
    for sd in "lr":  # 每只脚换算成“平放脚掌”的等效落点，与引擎的脚踝公式互逆
        A, dd = p[:, B[sd + "foot"]], p[:, B[sd + "toes"]] - p[:, B[sd + "foot"]]
        fw, lt = (dd[:, :2] * d).sum(1), (dd[:, :2] * left).sum(1)
        pit = np.arctan2(-dd[:, 2], np.hypot(fw, lt))
        va = np.linalg.norm(np.gradient(A[:, :2], axis=0), axis=1) * FPS
        mid = va < 0.25 * sp
        if mid.sum() < 6:
            return []
        flat, g = np.median(pit[mid]), np.median(A[mid, 2])
        ah, ball = np.clip(g, 0.07, 0.13), np.median(np.hypot(fw, lt)[mid])
        pt = pit - flat
        by, bz = -ah, np.where(pt > 0, ball, -0.055)
        c, s = np.cos(pt), np.sin(pt)
        dy, dz = by - (by * c - bz * s), bz - (by * s + bz * c)
        Q = A[:, :2] - d * dz[:, None]
        y = A[:, 2] - g - dy
        vf = gaussian_filter1d((np.gradient(Q, axis=0) * d).sum(1) * FPS, 0.6)
        ft[sd] = dict(
            Q=Q,
            y=y,
            pt=pt,
            hs=cross(vf / np.maximum(sp, 0.3), 0.55, False),
            to=cross(vf / np.maximum(sp, 0.3), 0.55, True),
            yaw=np.arctan2(lt, fw),
        )
    out = []
    for a, b in zip(ft["l"]["hs"][:-1], ft["l"]["hs"][1:]):
        n = b - a
        if not wmin <= n <= 60 or a < 1 or b > T - 2:
            continue
        rs, to_l = ft["r"]["hs"], ft["l"]["to"]
        h = rs[(rs > a + 0.3 * n) & (rs < a + 0.7 * n)]
        t1 = to_l[(to_l > a + 0.2 * n) & (to_l < a + 0.8 * n)]
        to_r = ft["r"]["to"]
        t2 = to_r[(to_r > a - 0.35 * n) & (to_r < a + 0.45 * n)]
        if not len(h) or not len(t1) or not len(t2):
            continue
        h, t1, t2 = h[0], t1[-1], t2[-1]
        ra, rb = at(r, np.array([a, b]))
        L = np.linalg.norm(rb - ra)
        yr = at(yaw, np.linspace(a, b, 9))
        if L < 0.45 or np.ptp(yr) > 0.16:
            continue
        f = (rb - ra) / L
        M = np.array([[-f[1], f[0], 0], [0, 0, 1], [f[0], f[1], 0]])
        s = np.arange(K) / K
        ti = a + s * n
        P = (at(p, ti) - np.r_[ra, 0]) @ M.T
        Q = M @ mats(at(q, ti))
        e = (at(p, np.array([b])) - at(p, np.array([a])))[0] @ M.T - [0, 0, L]
        P = P - s[:, None, None] * e
        if np.abs(e[B["lhum"]]).max() > 0.09 or np.abs(e[B["lhand"]]).max() > 0.16 or np.abs(e[B["rhand"]]).max() > 0.16:
            continue
        # 首尾姿态差按相位摊平
        rel = lambda x, y: np.swapaxes(Q[:, B[x]], -1, -2) @ Q[:, B[y]]
        close = lambda v, g: v - s[:, None] * g

        def rv(fn):
            v = tovec(fn(Q))
            Qe = M @ mats(at(q, np.array([b])))
            return close(v, tovec(fn(Qe))[0] - v[0])

        Bj = B
        rel = lambda x, y: (lambda Z: np.swapaxes(Z[:, Bj[x]], -1, -2) @ Z[:, Bj[y]])
        c = dict(u=L / n * FPS / np.sqrt(9.81 * LEG), f=FPS / n * np.sqrt(LEG / 9.81))
        pel, wst, che = rv(lambda Z: Z[:, Bj["lhip"]]), rv(rel("lhip", "upperback")), rv(rel("upperback", "thorax"))
        nek, hed = rv(rel("thorax", "upperneck")), rv(rel("upperneck", "head"))
        tho = rv(lambda Z: Z[:, Bj["thorax"]])
        hip = (P[:, B["lfemur"]] + P[:, B["rfemur"]]) / 2
        g0 = 0.0
        off = np.c_[(P[:, 0, 0] - P[:, 0, 0].mean()) / LEG, hip[:, 1] / LEG, (P[:, 0, 2] - s * L) / LEG]
        off[:, 2] -= off[:, 2].mean()
        ank = np.median([np.median(at(p[:, B[x + "foot"], 2], np.linspace(a, b, 40)[8:18])) for x in "l"])
        off[:, 1] -= 1 + ank / LEG
        dv = lambda v: v - v.mean(0)
        td = dv(tho) * [1, 0, 1]
        body = [dv(pel), dv(wst), dv(che), dv(nek) + 0.62 * 0.4 * td, dv(hed) + 0.62 * 0.6 * td, off]
        Rt = Q[:, B["thorax"]] @ rx(-tho[:, 0].mean())
        loc = lambda x: np.einsum("kji,kj->ki", Rt, x)
        for sd, sg in (("l", 1), ("r", -1)):
            m = np.array([sg, 1.0, 1.0])
            sh, el, wr = (P[:, B[sd + x]] for x in ("hum", "rad", "hand"))
            v = loc(wr - sh) * m / ARM
            u = unit(v)
            po = loc(el - sh) * m
            po = unit(po - (po * u).sum(1, keepdims=True) * u)
            fo = unit(unit(loc(wr - el) * m) * 0.8 + np.array([-0.02, -0.2, 0]))
            sy = P[:, B[sd + "hum"], 1] - P[:, B["thorax"], 1]
            body += [v, po, fo, ((sy - sy.mean()) / 0.20)[:, None]]
        c["body"] = np.concatenate(body, 1)
        c["lean"] = pel[:, 0].mean(), tho[:, 0].mean()
        # 脚：支撑段与摆动段
        fr = []
        for sd, hs, to, nx in (("l", a, t1, b), ("r", h, t2 + (n if t2 < h else 0), h + n)):
            F = ft[sd]
            if nx > T - 2:
                hs, to, nx = hs - n, to - n, nx - n
            if hs < 0 or not hs < to < nx:
                break
            st, sw = np.linspace(hs, to, KS), np.linspace(to, nx, KS)
            q0, q1 = at(F["Q"], np.array([to, nx]))
            D = q1 - q0
            w = at(F["Q"], sw) - q0
            pr = (w @ D) / (D @ D)
            pr = (pr - pr[0]) / (pr[-1] - pr[0])
            la = (w @ np.array([-D[1], D[0]])) / np.linalg.norm(D) * (1 if sd == "l" else -1) / LEG
            y = at(F["y"], sw) / LEG
            y = y - np.linspace(y[0], y[-1], KS)
            # 落点相对髋关节中点；动捕的根节点在髋后方约 6% 腿长，用它会让人像往后坐着走
            land = ((at(F["Q"], np.array([nx])) - at(hips, np.array([nx])))[0] @ f) / L
            fr.append(
                dict(
                    duty=(to - hs) / n,
                    land=land,
                    curve=np.c_[at(F["pt"], st), at(F["pt"], sw), pr, np.maximum(y, 0), la],
                    toe=np.median(at(F["yaw"], st[8:18])) * (1 if sd == "l" else -1),
                    wid=np.median((at(F["Q"], st[6:20]) - at(r, st[6:20])) @ np.array([-f[1], f[0]]))
                    * (1 if sd == "l" else -1)
                    / LEG,
                )
            )
        if len(fr) < 2:
            continue
        c["half"] = (h - a) / n
        for x in ("duty", "land", "toe", "wid", "curve"):
            c[x] = (fr[0][x] + fr[1][x]) / 2
        out.append(c)
    return out


def knot(cs, u0, p=0.8, sym=0.25):
    """把一组周期合成指定速度下的平均周期：邻近速度加权，剩余速度差按幅度缩放"""
    u = np.array([c["u"] for c in cs])
    w = np.exp(-(((u - u0) / 0.05) ** 2)) + 1e-5
    w /= w.sum()
    k = np.clip(u0 / (w @ u), 0.5, 1.6) ** p
    A = np.tensordot(w, np.stack([c["body"] for c in cs]), 1)
    A = gaussian_filter1d(A, 1.0, axis=0, mode="wrap")
    A = A * (1 - sym) + flip(A) * sym
    mu = A.mean(0)
    A = mu + (A - mu) * k
    A[:, 16] = A[:, 16] - (1 - 1 / k**0.5) * 0.02
    cv = np.tensordot(w, np.stack([c["curve"] for c in cs]), 1)
    cv[:, :2] *= k**0.7
    cv[:, 3] *= k**0.7
    # 脚趾标记点的误差让支撑中段像微微踮脚：全掌着地阶段把小幅正俯仰归零，过了支撑后段才起脚跟
    s = np.clip((np.linspace(0, 1, KS) - 0.52) / 0.33, 0, 1)
    dz = 0.15 * (1 - s * s * (3 - 2 * s))
    cv[:, 0] = gaussian_filter1d(np.where(cv[:, 0] > 0, np.maximum(cv[:, 0] - dz, 0), cv[:, 0]), 0.8)
    m = {x: float(w @ np.array([c[x] for c in cs])) for x in ("duty", "land", "toe", "wid", "f", "half")}
    m["f"] *= (u0 / (w @ u)) ** 0.5
    m["duty"] = m["duty"] - 0.10 * (u0 - w @ u)
    return A, cv, m


def main():
    import h5py

    H = h5py.File(sys.argv[1], "r")
    get = lambda ids, **k: [c for i in ids for c in cycles(*load(H[f"CMU_{i}/walkers/walker_0"]), **k)]
    names, body, feet, par = [], [], [], []
    for nm, ids in WALK.items():
        cs = get(ids)
        if not cs:
            print(nm, "无可用周期")
            continue
        U = [c["u"] for c in cs]
        R = [knot(cs, u) for u in KNOTS]
        names.append(nm)
        body.append([a for a, _, _ in R])
        feet.append([b for _, b, _ in R])
        par.append([[m[x] for x in ("duty", "land", "toe", "wid", "f")] for _, _, m in R])
        A, cv, m = R[1]
        pp = np.ptp(A, 0)
        print(
            f"{nm:8s} 周期{len(cs):3d} u {min(U):.2f}-{max(U):.2f} duty {m['duty']:.2f} land {m['land']:.2f} toe {m['toe']:.2f} wid {m['wid']:.3f} f {m['f']:.3f} 右脚 {m['half']:.2f}"
            f" | 盆 俯{pp[0]:.2f} 转{pp[1]:.2f} 倾{pp[2]:.2f} 胸转{pp[4]+pp[7]:.2f} 横移{pp[15]:.3f} 起伏{pp[16]:.3f} 高{A[:,16].mean():.3f}"
            f" | 臂均 {A[:,18:21].mean(0).round(2)} 摆 {pp[20]:.2f}/{pp[30]:.2f} 肘 {A[:,21:24].mean(0).round(2)} | 抬脚 {cv[:,3].max():.3f} 离地俯仰 {cv[-1,0]:.2f} 着地 {cv[0,0]:.2f} 躯干 {np.mean([c['lean'] for c in cs],0).round(2)}"
        )
    rb, rf, rp = [], [], []
    for nm, ids in RUN.items():
        cs = get(ids, wmin=14)
        cs += [c for i in ids for c in cycles(*mirror(*load(H[f"CMU_{i}/walkers/walker_0"])), 14)]
        A, cv, m = knot(cs, np.mean([c["u"] for c in cs]), sym=0.5)
        rb.append(A), rf.append(cv), rp.append([m[x] for x in ("duty", "land", "toe", "wid", "f")])
        pp = np.ptp(A, 0)
        print(
            nm,
            len(cs),
            "u",
            np.mean([c["u"] for c in cs]).round(2),
            {k: round(v, 3) for k, v in m.items()},
            "起伏",
            pp[16].round(3),
            "高",
            A[:, 16].mean().round(3),
            "臂",
            A[:, 18:21].mean(0).round(2),
            "摆",
            pp[20].round(2),
            "抬脚",
            cv[:, 3].max().round(3),
            "俯仰",
            cv[-1, 0].round(2),
            cv[0, 0].round(2),
        )
    f = lambda x: np.asarray(x, "f4")
    np.savez_compressed(
        OUT, names=np.array(names), knots=f(KNOTS), body=f(body), feet=f(feet), par=f(par), rbody=f(rb), rfeet=f(rf), rpar=f(rp)
    )
    print(OUT, os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
