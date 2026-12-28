"""烘焙环境反射探针：在街道各处与室内渲染 6 面 128² HDR 立方体，重采样为八面体贴图并按粗糙度预滤波。
运行: python tools/bake_probes.py"""

import os, sys, time
import numpy as np
import moderngl
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine.gfx.renderer import Renderer, Scene, Camera
from engine.core.mathx import perspective, view_dir, planes

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "world")
N = 128
FACES = [
    ((1, 0, 0), (0, 1, 0)),
    ((-1, 0, 0), (0, 1, 0)),
    ((0, 1, 0), (0, 0, 1)),
    ((0, -1, 0), (0, 0, -1)),
    ((0, 0, 1), (0, 1, 0)),
    ((0, 0, -1), (0, 1, 0)),
]
STREET = (
    [(0, 2.4, z) for z in (-104, -86, -68, -50, -34, -18, 0, 18, 34, 52, 70, 92)]
    + [(x, 2.4, 0) for x in (-60, -42, -24, 24, 44, 66)]
    + [(-46, 2.2, z) for z in (-70, -56, -42, -28, -14, 14, 28, 42, 56, 70)]
    + [(-24, 2.2, -70), (-24, 2.2, 70), (22, 2.4, 26), (44, 2.4, 20), (44, 2.4, 44), (28, 2.4, -78), (-32, 2.4, -79)]
)


def oct_dirs(sz):
    """八面体贴图每个纹素的方向；最外一圈是按环绕规则延展的边界"""
    e = (np.arange(sz) - 0.5) / (sz - 2) * 2 - 1 + 0.0
    x, y = np.meshgrid(e, e)
    ox, oy = np.abs(x) > 1, np.abs(y) > 1
    X, Y = np.where(ox, np.sign(x) * (2 - np.abs(x)), x), np.where(ox, -y, y)
    X, Y = np.where(oy, -X, X), np.where(oy, np.sign(Y) * (2 - np.abs(Y)), Y)
    z = 1 - np.abs(X) - np.abs(Y)
    t = np.maximum(-z, 0)
    X, Y = X - np.where(X >= 0, t, -t), Y - np.where(Y >= 0, t, -t)
    d = np.stack([X, Y, z], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def sample(cube, d, vps):
    out = np.zeros((len(d), 3), "f4")
    best = np.full(len(d), -1.0)
    for f, (fw, up) in enumerate(FACES):
        fw, up = np.array(fw, float), np.array(up, float)
        r = np.cross(fw, up)
        w = d @ fw
        m = w > best
        k = np.nonzero(m)[0]
        best[k] = w[k]
        u, v = (d[k] @ r) / w[k], (d[k] @ up) / w[k]
        ok = np.maximum(np.abs(u), np.abs(v)) < 1.0001
        k, u, v = k[ok], u[ok], v[ok]
        c = [(v + 1) / 2 * N - 0.5, (u + 1) / 2 * N - 0.5]
        for ch in range(3):
            out[k, ch] = map_coordinates(cube[f][..., ch], c, order=1, mode="nearest")
    return out


if __name__ == "__main__":
    t0 = time.time()
    ctx = moderngl.create_context(standalone=True, backend="egl", require=330)
    fb0 = ctx.simple_framebuffer((320, 180), 3)
    R = Renderer(ctx, (320, 180), "低", fb0)
    A = R.assets
    z = A.info
    rooms = [q for q in z["zones"] if q[0] not in ("地下通道", "回声广场")]
    pos = [(*p, 60.0) for p in STREET]
    nst = len(pos)
    for q in rooms:
        pos.append(((q[1] + q[3]) / 2, 1.9, (q[2] + q[4]) / 2, 4.4))
    tun = len(pos)
    pos.append((1.0, -1.9, 40, 0.0))
    air = len(pos)
    pos.append((0, 34, 0, 1e4))
    pos = np.array(pos, "f4")
    print(len(pos), "个探针")
    tex = ctx.texture((N, N), 4, dtype="f4")
    fb = ctx.framebuffer([tex], ctx.depth_renderbuffer((N, N)))
    lv = [np.zeros(((6 * N) >> k, (8 * N) >> k, 4), "f4") for k in range(6)]
    P = perspective(np.pi / 2, 1, 0.1, 900)
    rng = np.random.default_rng(3)
    sc = Scene()
    sc.cut = True
    sc.time = 3.7
    cam = Camera()
    R.render(cam, sc)
    for i, p in enumerate(pos):
        cube = []
        for fw, up in FACES:
            V = view_dir(p[:3], fw, up)
            VP = P @ V
            g = np.frombuffer(R.ubo.read(), "f4").copy()
            g[96:99] = p[:3]
            g[104:106] = (0, 0)
            g[107] = 900
            g[133] = 0
            R.ubo2.write(g.tobytes())
            R.ubo2.bind_to_uniform_block(0)
            fb.use()
            fb.clear(0.018, 0.016, 0.032, 1, depth=1.0)
            ctx.enable_only(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            ctx.cull_face = "back"
            q = R._mat(R.p["sr"])
            R._static(q, VP, None, 9e9)
            cube.append(np.minimum(np.frombuffer(fb.read(components=4, dtype="f4"), "f4").reshape(N, N, 4)[..., :3], 18.0))
        for k in range(6):
            sz = N >> k
            d = oct_dirs(sz).reshape(-1, 3)
            if k == 0:
                c = sample(cube, d, None)
            else:
                n = 48
                a = (k / 5.6) ** 2
                u, v = (np.arange(n) + 0.5) / n, (np.arange(n) * 0.618034) % 1
                ct = np.sqrt((1 - u) / (1 + (a * a - 1) * u))
                st = np.sqrt(1 - ct * ct)
                t1 = np.cross(d, np.where(np.abs(d[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]]))
                t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
                t2 = np.cross(d, t1)
                acc, ws = 0, 0
                rot = rng.random(len(d)) * 6.283
                for j in range(n):
                    ph = v[j] * 6.283 + rot
                    h = d * ct[j] + (t1 * np.cos(ph)[:, None] + t2 * np.sin(ph)[:, None]) * st[j]
                    l = 2 * (h * d).sum(1, keepdims=True) * h - d
                    w = np.maximum((l * d).sum(1, keepdims=True), 0)
                    acc = acc + np.minimum(sample(cube, l, None), 10) * w
                    ws = ws + w
                c = acc / ws
            y, x = i // 8 * sz, i % 8 * sz
            lv[k][y : y + sz, x : x + sz, :3] = c.reshape(sz, sz, 3)
        if i % 10 == 0:
            print(i, f"{time.time()-t0:.0f}s", flush=True)
    # 每 1m 格选两个可见的最近探针
    hm = A.hm
    gx, gz = np.meshgrid(np.arange(180) - 89.5, np.arange(240) - 119.5)
    c = np.stack([gx, gz], -1).reshape(-1, 2)
    D = np.linalg.norm(c[:, None] - pos[None, :nst, [0, 2]], axis=2)
    blk = np.zeros_like(D)
    for s in np.linspace(0.12, 0.95, 14):
        q = c[:, None] * (1 - s) + pos[None, :nst, [0, 2]] * s
        ii = np.clip(((q - [-90, -120]) * 4).astype(int), 0, [719, 959])
        far = np.abs(q - c[:, None]).max(2) > 1.6
        blk += (hm[ii[..., 1], ii[..., 0]] > 14) & far
    o = np.argsort(D + blk * 12, 1)[:, :2]
    idx = np.zeros((240 * 180, 4), "u1")
    idx[:, :2] = o
    idx[:, 2] = tun
    idx[:, 3] = air
    for k, q in enumerate(rooms):
        x0, x1, z0, z1 = min(q[1], q[3]), max(q[1], q[3]), min(q[2], q[4]), max(q[2], q[4])
        m = (c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > z0) & (c[:, 1] < z1)
        idx[m, :2] = nst + k
    np.savez_compressed(
        W + "/probes.npz", pos=pos, idx=idx.reshape(240, 180, 4), **{f"l{k}": lv[k].astype("f2") for k in range(6)}
    )
    print(f"完成 {time.time()-t0:.0f}s", os.path.getsize(W + "/probes.npz") // 1024, "KB")
