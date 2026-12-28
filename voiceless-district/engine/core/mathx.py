"""向量与矩阵工具。矩阵按数学惯例存放（行主序，列向量右乘），上传 GPU 前转置。"""

import numpy as np


def norm(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def perspective(fovy, aspect, n, f):
    a = 1 / np.tan(fovy / 2)
    m = np.zeros((4, 4))
    m[0, 0] = a / aspect
    m[1, 1] = a
    m[2, 2] = (f + n) / (n - f)
    m[2, 3] = 2 * f * n / (n - f)
    m[3, 2] = -1
    return m


def ortho(l, r, b, t, n, f):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = 2 / (r - l), 2 / (t - b), -2 / (f - n)
    m[:3, 3] = [-(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)]
    return m


def view_dir(eye, fwd, up=(0, 1, 0), roll=0.0):
    f = norm(fwd)
    r = np.cross(f, up)
    r = norm(r) if np.linalg.norm(r) > 1e-5 else np.array([1.0, 0, 0])
    u = np.cross(r, f)
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        r, u = r * c + u * s, u * c - r * s
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ np.asarray(eye, float)
    return m


def yaw_pitch_dir(yaw, pitch):
    """yaw=0 朝北(-z)，顺时针为正；pitch 向上为正"""
    return np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])


def planes(vp):
    """视锥六平面（内侧为正）"""
    p = np.array([vp[3] + vp[0], vp[3] - vp[0], vp[3] + vp[1], vp[3] - vp[1], vp[3] + vp[2], vp[3] - vp[2]])
    return p / np.linalg.norm(p[:, :3], axis=1, keepdims=True)


def boxes_visible(pl, lo, hi):
    """N 个 AABB 与视锥求交，返回布尔数组"""
    c, e = (lo + hi) / 2, (hi - lo) / 2
    return np.all(c @ pl[:, :3].T + pl[:, 3] + e @ np.abs(pl[:, :3]).T >= 0, 1)


def spheres_visible(pl, c, r):
    return np.all(c @ pl[:, :3].T + pl[:, 3] >= -np.asarray(r)[:, None], 1)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def trs(pos, yaw=0.0, scale=1.0, R=None):
    m = np.eye(4)
    m[:3, :3] = (rot_y(yaw) if R is None else R) * scale
    m[:3, 3] = pos
    return m


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def damp(cur, tgt, rate, dt):
    return cur + (tgt - cur) * (1 - np.exp(-rate * dt))
