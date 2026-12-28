"""脸部与头发的高清烘焙（离线）：
- 头部 UV 重排，把更多像素分给正脸；头部网格细分一级；
- 每名角色一张 1024×1536 的脸部贴图：眉毛、发根、胡茬逐根描画，唇色、眼妆、斑驳、痣；A 通道存粗糙度；
- 每种肤质一张同尺寸法线：毛孔、唇纹、皱纹；
- 头发贴图沿发流方向合成 2048 细丝，并存储发丝走向供各向异性高光使用；
- 发际线与表面碎发的发片。
源贴图坐标约定：x 由头顶指向下巴，s 为离脸部中线的距离（贴图 0..1 坐标，约 0.98 mm / 0.001）。
"""

import os
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix, csr_matrix

HEAD = (0.635, 0.165, 1.0, 0.865)
W, H = 1024, 1536
MID = 0.5166  # 脸部中线
MM = 1 / 976.6  # 1 毫米对应的贴图坐标
_u = PchipInterpolator([0, 0.288, 0.863, 1], [0, 0.14, 0.90, 1])
_v = PchipInterpolator([0, 0.336, 0.664, 1], [0, 0.22, 0.78, 1])
_t = np.linspace(0, 1, 4097)
_iu, _iv = _u(_t), _v(_t)


def warp(x, y):
    """源贴图坐标 → 脸部贴图坐标（0..1，y 向下）"""
    return _u((x - HEAD[0]) / (HEAD[2] - HEAD[0])), _v((y - HEAD[1]) / (HEAD[3] - HEAD[1]))


def px(x, s, side=1, k=1):
    a, b = warp(np.asarray(x, float), MID + np.asarray(s, float) * side)
    return np.stack([a * W * k, b * H * k], -1)


# 每个像素对应的源贴图坐标
_gx = np.interp((np.arange(W) + 0.5) / W, _iu, _t) * (HEAD[2] - HEAD[0]) + HEAD[0]
_gy = np.interp((np.arange(H) + 0.5) / H, _iv, _t) * (HEAD[3] - HEAD[1]) + HEAD[1]
X, Y = np.meshgrid(_gx, _gy)
S = np.abs(Y - MID)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(shape, sig, rng):
    n = gaussian_filter(rng.normal(size=shape), sig, mode="wrap")
    return n / n.std()


# ---------------------------------------------------------------- 细分
def subdivide(v, q, uv, fuv, W0, nb):
    """Catmull-Clark 一级细分；开放边界保持原位，避免与身体之间出现裂缝。
    返回 顶点, 三角面, uv, uv 面, 权重, 顶点线性算子, 法线参考（仅边界有效）"""
    vs, qi = np.unique(q, return_inverse=True)
    qi = qi.reshape(-1, 4)
    n, m = len(vs), len(qi)

    def edges(idx, cnt):
        e = np.stack([idx, np.roll(idx, -1, 1)], -1).reshape(-1, 2)
        k = np.sort(e, 1)
        u, inv = np.unique(k[:, 0] * cnt + k[:, 1], return_inverse=True)
        return np.stack([u // cnt, u % cnt], 1), inv.reshape(-1, 4)

    E, qe = edges(qi, n)
    ne = len(E)
    I = lambda r, c, w, shp: csr_matrix((w, (r, c)), shape=shp)
    F = I(np.repeat(np.arange(m), 4), qi.ravel(), np.full(m * 4, 0.25), (m, n))
    Mid = I(np.repeat(np.arange(ne), 2), E.ravel(), np.full(ne * 2, 0.5), (ne, n))
    cnt = np.bincount(qe.ravel(), minlength=ne)
    A = I(qe.ravel(), np.repeat(np.arange(m), 4), np.ones(m * 4), (ne, m))  # 边-面关联
    inner = cnt == 2
    d = lambda x: csr_matrix((x, (np.arange(len(x)), np.arange(len(x)))), shape=(len(x), len(x)))
    Ep = d(np.where(inner, 0.5, 1.0)) @ Mid + d(np.where(inner, 0.25, 0.0)) @ (A @ F)
    bv = np.zeros(n, bool)
    bv[E[~inner].ravel()] = True
    val = np.bincount(E.ravel(), minlength=n).astype(float)
    VF = I(qi.ravel(), np.repeat(np.arange(m), 4), np.ones(m * 4), (n, m))
    VE = I(E.ravel(), np.repeat(np.arange(ne), 2), np.ones(ne * 2), (n, ne))
    fc = np.maximum(np.asarray(VF.sum(1)).ravel(), 1)
    k = np.where(bv, 0, 1.0)
    Vp = (
        d(k / fc / val) @ (VF @ F) + d(k * 2 / val / val) @ (VE @ Mid) + d(np.where(bv, 1.0, (val - 3) / val))
    )
    from scipy.sparse import vstack

    Sm = vstack([Vp, Ep, F]).tocsr()
    Sl = vstack([csr_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n)), Mid, F]).tocsr()
    nq = np.stack(
        [np.stack([qi[:, i], n + qe[:, i], np.broadcast_to(n + ne + np.arange(m), m), n + qe[:, i - 1]], 1) for i in range(4)], 1
    ).reshape(-1, 4)
    # uv 使用自己的拓扑做线性细分
    us, ui = np.unique(fuv, return_inverse=True)
    ui = ui.reshape(-1, 4)
    UE, ue = edges(ui, len(us))
    U = uv[us]
    U2 = np.concatenate([U, U[UE].mean(1), U[ui].mean(1)])
    a, b = len(us), len(UE)
    nu = np.stack([np.stack([ui[:, i], a + ue[:, i], a + b + np.arange(m), a + ue[:, i - 1]], 1) for i in range(4)], 1).reshape(
        -1, 4
    )
    tri = lambda z: np.concatenate([z[:, [0, 1, 2]], z[:, [0, 2, 3]]])
    border = np.concatenate([bv, ~inner, np.zeros(m, bool)])
    op = lambda arr: Sm @ arr[vs]
    return op(v), tri(nq), U2, tri(nu), Sl @ W0[vs], op, Sl @ nb[vs], border


# ---------------------------------------------------------------- UV 空间栅格化
_ctx = None


def raster(uv, tris_uv, attrs):
    """把逐角属性 attrs(面×3×C) 画到脸部贴图上，返回 H×W×C 与有效遮罩；空白处用最近像素补齐"""
    global _ctx
    import moderngl

    if _ctx is None:
        _ctx = moderngl.create_standalone_context(backend="egl")
        _ctx._pg = _ctx.program(
            vertex_shader="#version 330\nin vec2 u;in vec4 a;out vec4 v;void main(){v=a;gl_Position=vec4(u*2.-1.,0.,1.);}",
            fragment_shader="#version 330\nin vec4 v;out vec4 o;void main(){o=v;}",
        )
    C = attrs.shape[-1]
    p = uv[tris_uv].reshape(-1, 2).astype("f4").copy()
    p[:, 1] = 1 - p[:, 1]  # 图像第 0 行 = uv 顶部
    out = np.zeros((H, W, C), "f4")
    mask = None
    a = attrs.reshape(-1, C).astype("f4")
    for i in range(0, C, 3):
        q = np.zeros((len(a), 4), "f4")
        q[:, : min(3, C - i)] = a[:, i : i + 3]
        q[:, 3] = 1
        fb = _ctx.framebuffer([_ctx.texture((W, H), 4, dtype="f4")])
        fb.use()
        fb.clear()
        va = _ctx.vertex_array(_ctx._pg, [(_ctx.buffer(np.c_[p, q].astype("f4").tobytes()), "2f 4f", "u", "a")])
        va.render()
        r = np.frombuffer(fb.read(components=4, dtype="f4"), "f4").reshape(H, W, 4)
        out[..., i : i + 3] = r[..., : min(3, C - i)]
        mask = r[..., 3] > 0.5
        fb.release()
    idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return out[idx[0], idx[1]], mask


# ---------------------------------------------------------------- 描画
SSAA = 3


class Strokes:
    """带渐细的发丝描画：超采样后得到颜色层与覆盖率"""

    def __init__(self, box=None):
        self.box = box or (0, 0, W, H)
        x0, y0, x1, y1 = self.box
        self.im = Image.new("RGBA", ((x1 - x0) * SSAA, (y1 - y0) * SSAA), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def add(self, pts, w0, w1, col, a=255):
        """pts: K×2（贴图像素）；w0/w1 根部/末端宽度（贴图像素）"""
        q = (pts - self.box[:2]) * SSAA
        n = len(q) - 1
        for i in range(n):
            t = i / n
            w = max(1, int(round((w0 + (w1 - w0) * t) * SSAA)))
            self.d.line((*q[i], *q[i + 1]), fill=(*col, a), width=w)

    def over(self, img):
        x0, y0, x1, y1 = self.box
        a = np.asarray(self.im.resize((x1 - x0, y1 - y0), Image.BOX)).astype(float)
        # PIL 对 RGBA 做的是预乘缩放，颜色可直接使用
        k = a[..., 3:] / 255
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - k) + a[..., :3] * k
        return k[..., 0]


def enc(c):
    """线性反照率 → 贴图值（着色器用平方解码）"""
    return np.sqrt(np.clip(c, 0, 1)) * 255


HL_S = [0, 0.020, 0.045, 0.060, 0.075, 0.090, 0.104, 0.118, 0.135, 0.160, 0.185, 0.220, 0.36]
HL_M = [0.780, 0.779, 0.770, 0.774, 0.793, 0.818, 0.848, 0.838, 0.818, 0.822, 0.862, 0.884, 0.884]
HL_F = [0.782, 0.780, 0.776, 0.780, 0.796, 0.814, 0.828, 0.826, 0.812, 0.820, 0.862, 0.886, 0.886]


def hairline(c):
    """发际线函数 x_h(s)"""
    k = [a * c["g"] + b * (1 - c["g"]) for a, b in zip(HL_M, HL_F)]
    if c["g"] > 0.5 and c["age"] > 0.38:  # 中老年男性额角后退
        r = min(1, (c["age"] - 0.38) * 2)
        for i, z in ((0, 0.004), (1, 0.008), (2, 0.014), (3, 0.010)):
            k[i] -= z * r
    return PchipInterpolator(HL_S, k)


BEARD = dict(laok=0.9, owen=0.75, hanzheng=0.45, victor=0.35, abu=1.0, huige=0.6, baiya=0.25, toby=0.3, wuyue=0.5, lu=0.3)
BEARD.update(cui=0.35, gu=0.5, zhao=0.3, tieshan=0.45, songci=0.15, fangyuan=0.1, zero=0.0, zhouye=0.12, eli=0.0)
# 唇妆颜色与强度、眼影颜色与强度
LIPS = dict(nana=("#c0186a", 0.75), ryo=("#e0407c", 0.6), reina=("#7a1024", 0.6), sua=("#8a2c78", 0.65), mia=("#c8503c", 0.5))
LIPS.update(matilda=("#8c2038", 0.7), surui=("#a83a34", 0.45), helan=("#a04048", 0.4), wendy=("#b04a44", 0.45))
LIPS.update(ting=("#c87a84", 0.35), chengyinuo=("#c85a5c", 0.35), liangjing=("#b85a50", 0.35), xiaoman=("#c86a60", 0.25))
EYES = dict(nana=("#2040a0", 0.75), ryo=("#e050a0", 0.5), reina=("#401018", 0.6), sua=("#5a2a90", 0.7), mia=("#a05a20", 0.45))
EYES.update(matilda=("#4a3a68", 0.5), surui=("#5c2a20", 0.35), helan=("#303848", 0.55), wendy=("#5a4030", 0.3))
EYES.update(ting=("#6a7a90", 0.35), chengyinuo=("#6a4038", 0.25), liangjing=("#503830", 0.3), zero=("#102018", 0.6))
BROW = {1: (5.2, 0.8, 0.0), 3: (6.0, 0.95, 0.0), 4: (5.4, 1.0, 0.0018), 7: (7.6, 1.0, -0.0008), 10: (6.8, 1.0, 0.0012)}


def lin(hexc):
    c = np.array([int(hexc[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def age_of(skin):
    return 0.05 if skin.startswith("young") else 0.45 if skin.startswith("middle") else 1.0


def wrinkles(skin):
    """皱纹深度图（0..1）：按肤质年龄画额纹、眉间纹、鱼尾纹、法令纹、眼袋、口角纹"""
    rng = np.random.default_rng(sum(map(ord, skin)))
    age = age_of(skin)
    im = Image.new("L", (W * 2, H * 2), 0)
    d = ImageDraw.Draw(im)

    def line(xs, ss_, w, a, side=1):
        f = PchipInterpolator(np.linspace(0, 1, len(xs)), np.c_[xs, ss_])(np.linspace(0, 1, 28))
        p = px(f[:, 0], f[:, 1], side, 2)
        for i in range(27):
            t = np.sin(np.pi * (i + 0.5) / 27) ** 0.6
            d.line((*p[i], *p[i + 1]), fill=int(255 * a * t), width=max(1, int(w * 2 * t)))

    j = lambda s: rng.normal(0, s)
    if age > 0.3:
        for k, x in enumerate(np.linspace(0.788, 0.814, 3 if age < 0.7 else 5)):
            for side in (1, -1):
                line([x + j(0.0008), x - 0.0015 + j(0.0006), x + 0.001], [0, 0.022, 0.044 + j(0.004)], 2.2, 0.35 + 0.45 * age, side)
    for side in (1, -1):
        line([0.878, 0.888, 0.900, 0.912], [0.0165, 0.0225, 0.0275, 0.0305], 4, 0.18 + 0.75 * age, side)  # 法令纹
        line([0.846, 0.8495, 0.849, 0.845], [0.017, 0.027, 0.040, 0.050], 3, 0.25 + 0.6 * age, side)  # 眼袋
        if age > 0.3:
            for k in range(3 if age < 0.7 else 6):
                a = -0.5 + k * (1.1 / (2 if age < 0.7 else 5)) + j(0.06)
                L = 0.012 + abs(j(0.004)) + 0.006 * age
                x0, s0 = 0.838 + a * 0.006, 0.0555
                line([x0, x0 + L * np.sin(a) * 0.5, x0 + L * np.sin(a) * 1.1], [s0, s0 + L * 0.5, s0 + L], 1.7, 0.3 + 0.5 * age, side)
            line([0.824, 0.831, 0.837], [0.0045 + j(0.001), 0.005, 0.0042], 2.2, 0.3 + 0.4 * age, side)  # 眉间
            line([0.912, 0.922, 0.931], [0.0255, 0.0275, 0.0265], 3, 0.2 + 0.55 * age, side)  # 口角
        if age > 0.7:
            for k in range(7):
                x = 0.868 + k * 0.009 + j(0.002)
                line([x, x + 0.006, x + 0.014], [0.055 + j(0.004), 0.062 + j(0.003), 0.066 + j(0.004)], 1.6, 0.35, side)
            for k in range(4):
                s = 0.003 + k * 0.0052 + j(0.0006)
                line([0.8905, 0.8965], [s, s * 1.05], 1.3, 0.55, side)  # 上唇竖纹
    a = np.asarray(im.resize((W, H), Image.LANCZOS)).astype(float) / 255
    return gaussian_filter(a, 0.7)


def lip_mask(src):
    """由源贴图的红色分量得到嘴唇遮罩"""
    r = src[..., 0] / np.maximum(src[..., 1], 1)
    box = ss(0.886, 0.893, X) * ss(0.930, 0.924, X) * ss(0.029, 0.025, S)
    ref = np.median(r[(X > 0.86) & (X < 0.95) & (S > 0.035) & (S < 0.055)])
    top = np.percentile(r[box > 0.9], 92)
    return gaussian_filter(ss(0.30, 0.62, (r - ref) / max(top - ref, 0.05)) * box, 1.2)


def sample(im):
    a = np.asarray(im.convert("RGB")).astype("f4")
    n = a.shape[0]
    return np.stack([map_coordinates(a[..., k], [Y * n - 0.5, X * n - 0.5], order=3, mode="nearest") for k in range(3)], -1)


_src = {}


def base_skin(root, skin):
    """源皮肤：头皮用无发根版本（发根由我们按发色重画），去掉嘴缝处的白线并提升中小尺度细节"""
    if skin not in _src:
        a = sample(Image.open(f"{root}/textures/skin_{skin}.jpg"))
        b = sample(Image.open(f"{root}/textures/skin_{skin}_bare.jpg"))
        hl = PchipInterpolator(HL_S, HL_F)(np.minimum(S, 0.36))
        k = ss(-0.020, 0.004, hl - X)[..., None]
        ear = (ss(0.112, 0.122, S) * ss(0.178, 0.168, S) * ss(0.812, 0.822, X) * ss(0.892, 0.882, X))[..., None]
        k = k * (1 - ear)
        # 无发根版本整体色偏，先对齐到脸颊肤色
        ref = (X > 0.79) & (X < 0.82) & (S < 0.05)
        b = b * (np.median(a[ref], 0) / np.maximum(np.median(b[ref], 0), 1)) ** 0.6
        a = a * (1 - k) + b * k
        w = (np.abs(X - 0.9095) < 0.0022) & (S < 0.011)  # 嘴缝白线
        w = gaussian_filter(w.astype(float), 1.5)[..., None]
        near = gaussian_filter(a, (7, 7, 0))
        a = a * (1 - np.clip(w * 1.6, 0, 1)) + near * [0.86, 0.78, 0.8] * np.clip(w * 1.6, 0, 1)
        g1, g2, g3 = (gaussian_filter(a, (z, z, 0)) for z in (1.2, 4, 14))
        a = a + (a - g1) * 0.9 + (g1 - g2) * 0.75 + (g2 - g3) * 0.35
        _src[skin] = np.clip(a, 0, 255), lip_mask(sample(Image.open(f"{root}/textures/skin_{skin}.jpg")))
    return _src[skin]


def pores(rng):
    """毛孔：细胞状小凹点（0..1），两种大小"""
    out = np.zeros((H, W))
    for n, sig, w in ((90000, 0.85, 1.0), (26000, 1.35, 1.0)):
        q = np.zeros((H, W))
        q[rng.integers(0, H, n), rng.integers(0, W, n)] = rng.uniform(0.4, 1, n)
        g = gaussian_filter(q, sig)
        out += w * np.minimum(g / (0.159 / sig**2), 1)
    return np.clip(out, 0, 1)


def skin_normal(root, skin):
    """肤质法线：毛孔 + 细纹 + 皱纹 + 唇纹 + 源贴图里的明暗细节"""
    src, lip = base_skin(root, skin)
    rng = np.random.default_rng(7)
    age = age_of(skin)
    L = src.mean(-1) / np.maximum(gaussian_filter(src.mean(-1), 12), 8)
    face = ss(0.782, 0.800, X) * ss(0.098, 0.080, S) * ss(0.965, 0.94, X)
    h = np.clip(gaussian_filter(L, 0.8) - 1, -0.25, 0.25) * 1.5 * face
    cheek = np.exp(-(((X - 0.868) / 0.03) ** 2 + ((S - 0.03) / 0.03) ** 2)) + np.exp(-(((X - 0.87) / 0.02) ** 2 + (S / 0.014) ** 2))
    h -= pores(rng) * (0.16 + 0.26 * np.clip(cheek, 0, 1)) * (1 - lip)
    f1, f2 = noise((H, W), (1.0, 2.6), rng), noise((H, W), (2.6, 1.0), rng)  # 交叉细纹
    h += (np.minimum(f1, f2) * 0.05 + noise((H, W), 5, rng) * 0.05) * (1 - lip)
    h -= gaussian_filter(wrinkles(skin), 0.8) * (0.55 + 0.75 * age)
    # 唇纹：沿 x 方向的细沟
    v = noise((H, W), (1.1, 9), rng) * 0.10 + noise((H, W), (2.4, 14), rng) * 0.10
    h += lip * (np.minimum(v, 0.05) + 0.30 * np.exp(-(((X - 0.9165) / 0.004) ** 2)) * 0.6)
    e = np.exp(-(((X - 0.9095) / 0.0011) ** 2)) * ss(0.024, 0.021, S)
    h -= e * 0.8
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.62
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.62
    n = np.stack([-dx, dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return Image.fromarray(((n * 0.5 + 0.5) * 255).round().astype("u1"))


def flow_px(P, d3):
    """三维方向场 d3 → 贴图像素方向（单位：像素/毫米）"""
    du = (np.roll(P, -2, 1) - np.roll(P, 2, 1)) / 4
    dv = (np.roll(P, -2, 0) - np.roll(P, 2, 0)) / 4
    a, b, c = (du * du).sum(-1), (du * dv).sum(-1), (dv * dv).sum(-1)
    p, q = (du * d3).sum(-1), (dv * d3).sum(-1)
    det = np.maximum(a * c - b * b, 1e-14)
    return np.stack([(c * p - b * q) / det, (a * q - b * p) / det], -1) * 1e-3


def bake_face(root, c, P, N):
    """P,N: 每像素的静止姿态位置（米）与法线。返回 RGBA 贴图"""
    import zlib

    rng = np.random.default_rng(zlib.crc32(("face" + c["id"]).encode()))
    src, lip = base_skin(root, c["skin"])
    img = src.copy()
    fem, age = c["g"] < 0.5, c["age"]
    android = any(e[0] == "android" for e in c["extras"])
    dark = "african" in c["skin"]
    hl = hairline(c)
    d = (hl(np.minimum(S, 0.36)) + gaussian_filter(rng.normal(size=(H, W)), 26) * 0.10 - X) / MM  # 发际线内为正（毫米）
    skinarea = 1 - ss(-3, 6, d)
    # 肤色起伏：红润、偏黄、斑驳
    m1, m2, m3 = noise((H, W), 22, rng), noise((H, W), 7, rng), noise((H, W), 2.2, rng)
    img *= 1 + (m1[..., None] * [0.010, 0.016, 0.018] + m2[..., None] * [0.009, 0.014, 0.016] + m3[..., None] * 0.010) * (
        0.7 + 0.8 * age
    )
    blush = np.exp(-(((X - 0.868) / 0.020) ** 2 + ((S - 0.052) / 0.024) ** 2))
    nose = np.exp(-(((X - 0.868) / 0.010) ** 2 + (S / 0.010) ** 2))
    under = np.exp(-(((X - 0.8475) / 0.0045) ** 2 + ((S - 0.034) / 0.016) ** 2))
    red = blush * (0.34 if fem else 0.16) + nose * 0.22
    img *= 1 - red[..., None] * ([0.02, 0.16, 0.13] if not dark else [0.0, 0.08, 0.08])
    img *= 1 - under[..., None] * np.array([0.10, 0.13, 0.08]) * (0.5 + 0.9 * age)
    pr = pores(np.random.default_rng(7))
    img *= 1 - pr[..., None] * 0.07 * (1 - lip[..., None])
    wr = wrinkles(c["skin"])
    img *= 1 - wr[..., None] * np.array([0.16, 0.22, 0.22]) * (0.6 + 0.4 * age_of(c["skin"]))
    if android:
        img = img * 0.45 + np.array([228, 232, 238]) * 0.55 * (0.96 + 0.04 * m1[..., None].clip(-1, 1))
    # 痣与雀斑
    if not android:
        n = rng.integers(2, 6) + (14 if age > 0.6 else 0)
        for _ in range(n):
            x, s, r = rng.uniform(0.80, 0.945), rng.uniform(0.012, 0.085), rng.uniform(0.35, 0.8) * (1 + (age > 0.6) * rng.uniform(0, 2.2))
            if 0.826 < x < 0.85 and s < 0.056 or x > 0.89 and s < 0.028:
                continue
            q = px(x, s, rng.choice([-1, 1]))
            g = np.exp(-((((X - x) / MM) ** 2 + ((S - s) / MM) ** 2) / (r * r))) * ((Y - MID > 0) == (q[1] > px(x, 0)[1]))
            img *= 1 - g[..., None] * np.array([0.42, 0.55, 0.62]) * rng.uniform(0.35, 0.9)
        if c["id"] in ("mia", "toby", "huige", "helan", "surui"):  # 雀斑
            q = np.zeros((H, W))
            k = 900
            yy, xx = rng.integers(0, H, k), rng.integers(0, W, k)
            q[yy, xx] = rng.uniform(0.3, 1, k)
            q = np.minimum(gaussian_filter(q, 1.3) * 9, 1) * np.exp(-(((X - 0.863) / 0.018) ** 2 + (S / 0.055) ** 2)) * (1 - lip)
            img *= 1 - q[..., None] * np.array([0.22, 0.34, 0.42])
    # 嘴唇：唇色、唇线、嘴缝
    if c["id"] in LIPS:
        col, k = LIPS[c["id"]]
        L = img.mean(-1, keepdims=True) / np.maximum(gaussian_filter(img.mean(-1), 9)[..., None], 20)
        img = img * (1 - lip[..., None] * k) + enc(lin(col)) * L * lip[..., None] * k
    lv = noise((H, W), (1.1, 9), rng) * 0.05 + noise((H, W), (2.4, 14), rng) * 0.04
    img *= 1 + (lip * lv)[..., None]
    rim = np.clip(lip - gaussian_filter(lip, 3.5), 0, 1)
    img *= 1 - rim[..., None] * [0.10, 0.22, 0.20]
    gap = np.exp(-(((X - 0.9095 - 0.0009 * np.cos(S / 0.022 * 6)) / 0.00085) ** 2)) * ss(0.0245, 0.019, S)
    img *= 1 - gap[..., None] * [0.55, 0.68, 0.64]
    # 眼部：双眼皮褶、睫毛根、眼影
    e = lambda x0, amp, w: np.exp(-(((X - (x0 - amp * np.clip(1 - ((S - 0.036) / 0.021) ** 2, 0, 1))) / w) ** 2)) * ss(
        0.0145, 0.020, S
    ) * ss(0.060, 0.052, S)
    lid = X - (0.8395 - 0.0085 * np.clip(1 - ((S - 0.036) / 0.021) ** 2, 0, 1))
    if c["id"] in EYES:
        col, k = EYES[c["id"]]
        g = np.exp(-((np.minimum(lid, 0) / 0.0065) ** 2)) * ss(0.004, -0.001, lid) * ss(0.013, 0.021, S) * ss(0.066, 0.052, S)
        img = img * (1 - g[..., None] * k) + enc(lin(col)) * g[..., None] * k
    img *= 1 - e(0.8380, 0.0092, 0.0008)[..., None] * [0.30, 0.38, 0.38]  # 褶线
    line = e(0.8405, 0.0068, 0.0011) * (1.0 if fem else 0.6)
    img *= 1 - line[..., None] * [0.72, 0.74, 0.72]
    # 胡茬
    hair = c["hair"]
    hc = lin(hair[1]) if hair else lin("#221e1c")
    natural = hc if not (hair and len(hair) > 2) and hc.max() - hc.min() < 0.2 else lin("#2a2422")
    bd = BEARD.get(c["id"], 0.0) if not android else 0
    if bd:
        jaw = ss(0.892, 0.912, X + (S - 0.03) * 0.42) * ss(0.112, 0.10, S) * ss(0.968, 0.95, X)
        side = ss(0.083, 0.095, S) * ss(0.845, 0.86, X) * ss(0.115, 0.108, S) * ss(0.93, 0.90, X)
        mous = ss(0.8835, 0.8875, X) * ss(0.8975, 0.8955, X + (S - 0.01) * 0.12) * ss(0.029, 0.024, S)
        chin = np.exp(-(((X - 0.936) / 0.014) ** 2 + (S / 0.022) ** 2)) * ss(0.9225, 0.927, X)
        k = np.clip(np.maximum(np.maximum(jaw * 0.85, side * 0.7), np.maximum(mous, chin)), 0, 1) * (1 - np.clip(lip * 2.5, 0, 1))
        k *= np.clip(0.8 + 0.25 * m2, 0.3, 1)
        shade = gaussian_filter(k, 5) * bd
        img *= 1 - shade[..., None] * np.array([0.30, 0.26, 0.20])
        fl = flow_px(P, np.array([0.0, -1.0, 0.15]))
        st = Strokes()
        n = int(17000 * bd)
        ys, xs = np.nonzero(k > 0.12)
        pick = rng.integers(0, len(ys), n * 2)
        pick = pick[k[ys[pick], xs[pick]] > rng.random(len(pick))][:n]
        ln = 0.7 + 3.4 * max(0, bd - 0.5) * 2
        for i in pick:
            y, x = ys[i], xs[i]
            f = fl[y, x]
            a = rng.normal(0, 0.45)
            f = np.array([f[0] * np.cos(a) - f[1] * np.sin(a), f[0] * np.sin(a) + f[1] * np.cos(a)]) * ln * rng.uniform(0.6, 1.2)
            t = np.linspace(0, 1, 3)[:, None]
            st.add(np.array([x, y]) + f * t, 0.65, 0.35, tuple(enc(natural * rng.uniform(0.5, 1.0)).astype(int)), 210)
        st.over(img)
    # 发根
    if (hair or c["id"] in ("tieshan", "victor")) and not android:
        buzz = 0 if hair else (0.55 if c["id"] == "tieshan" else 0.22)
        base = hc * 0.36 if hair else natural
        fill = ss(2, 17, d) * (0.92 if hair else buzz * 0.75)
        if c["id"] == "victor":  # 头顶已秃，仅两侧有短茬
            fill *= ss(0.075, 0.105, S)
        img = img * (1 - fill[..., None]) + enc(base * 0.8) * (0.92 + 0.10 * m3[..., None]) * fill[..., None]
        fl = flow_px(P, np.array([0.0, 0.42, -1.0]))
        st = Strokes()
        zone = ss(-3.0, 9, d + rng.normal(0, 1.2, d.shape)) * (d < 34) * (P[..., 1] > 0)
        if c["id"] == "victor":
            zone *= ss(0.075, 0.105, S)
        ys, xs = np.nonzero(zone > 0.02)
        n = 26000 if hair else 30000
        pick = rng.integers(0, len(ys), n * 2)
        pick = pick[zone[ys[pick], xs[pick]] > rng.random(len(pick))][:n]
        ln = 13.0 if hair else 1.3
        pick = pick[np.argsort(-d[ys[pick], xs[pick]])]  # 靠里的先画，边缘细发压在上面
        for i in pick:
            y, x = float(ys[i]), float(xs[i])
            a = rng.normal(0, 0.20 if hair else 0.5)
            L = ln * rng.uniform(0.45, 1.1) * (0.55 if d[ys[i], xs[i]] < 2 else 1)
            pts = [(x, y)]
            for _ in range(5 if hair else 2):
                f = fl[min(max(int(y), 0), H - 1), min(max(int(x), 0), W - 1)]
                q = np.hypot(*f)
                f = f / max(q, 1e-6) * min(q, 9)
                cs, sn = np.cos(a), np.sin(a)
                x += (f[0] * cs - f[1] * sn) * L / 5
                y += (f[0] * sn + f[1] * cs) * L / 5
                a += rng.normal(0, 0.06)
                pts.append((x, y))
            g = rng.uniform(0.55, 1.25) if hair else rng.uniform(0.6, 1.0)
            st.add(np.array(pts), 0.95 if hair else 0.7, 0.5, tuple(enc(base * g).astype(int)), 235)
        st.over(img)
    # 眉毛
    if c["brow"] and not android:
        w0, den, arch = BROW[c["brow"]]
        w0 *= 0.80 if fem else 1.05
        bc = natural if not (age > 0.7) else hc * 0.75
        ts = np.array([0, 0.25, 0.5, 0.75, 1.0])
        cx = PchipInterpolator(ts, np.array([0.8300, 0.8262, 0.8228, 0.8240, 0.8300]) - np.array([0, 0.3, 1, 1, 0]) * arch)
        cs_ = PchipInterpolator(ts, np.array([0.0115, 0.0255, 0.0395, 0.0530, 0.0660]))
        wd = PchipInterpolator(ts, np.array([0.80, 1.0, 0.92, 0.62, 0.16]))
        for side in (1, -1):
            st = Strokes()
            t = np.linspace(0, 1, 40)
            sh = Image.new("L", (W, H), 0)
            dr = ImageDraw.Draw(sh)
            for a, b in zip(px(cx(t), cs_(t), side), wd(t) * w0 * 1.75):
                dr.ellipse((a[0] - b / 2 * 0.72, a[1] - b / 2, a[0] + b / 2 * 0.72, a[1] + b / 2), fill=255)
            k = gaussian_filter(np.asarray(sh).astype(float) / 255, 2.6)[..., None] * 0.42 * den
            img = img * (1 - k) + enc(bc) * k
            n = int(400 * den)
            for t0 in np.sort(rng.random(n) ** 0.92):
                o = rng.uniform(-0.5, 0.5)
                x, s = float(cx(t0)) + o * float(wd(t0)) * w0 * MM, float(cs_(t0))
                t1 = min(t0 + 0.02, 1)
                tan = np.array([float(cx(t1) - cx(t1 - 0.02)), float(cs_(t1) - cs_(t1 - 0.02))])
                tan /= np.hypot(*tan)
                up = np.interp(t0, [0, 0.12, 0.35, 0.7, 1], [1.35, 1.0, 0.62, 0.30, 0.05]) - o * -0.0 + (-o) * -0.55
                a = up + rng.normal(0, 0.13)
                L = rng.uniform(3.6, 6.4) * np.interp(t0, [0, 0.3, 1], [0.85, 1.1, 0.75]) * (0.85 if fem else 1) * MM
                p = [(x, s)]
                for _ in range(4):
                    v = np.array([tan[0] * np.cos(a) - tan[1] * np.sin(a), tan[0] * np.sin(a) + tan[1] * np.cos(a)])
                    x, s = x + v[0] * L / 4, s + v[1] * L / 4
                    a -= 0.16
                    p.append((x, s))
                p = np.array(p)
                st.add(px(p[:, 0], p[:, 1], side), 1.15, 0.4, tuple(enc(bc * rng.uniform(0.45, 1.15)).astype(int)), 235)
            st.over(img)
    # 粗糙度：T 区与嘴唇偏油亮，脸颊外侧与发根偏糙
    r = 0.50 + 0.045 * m2 + 0.05 * m3 + 0.10 * pr
    oily = np.exp(-(((X - 0.80) / 0.02) ** 2 + (S / 0.03) ** 2)) + np.exp(-(((X - 0.862) / 0.026) ** 2 + (S / 0.012) ** 2))
    r -= 0.10 * np.clip(oily, 0, 1)
    r = r * (1 - lip) + (0.34 if c["id"] in LIPS else 0.42) * lip
    r = np.where(d > 4, 0.62, r)
    if android:
        r = r * 0 + 0.24
    out = np.dstack([np.clip(img, 0, 255), np.clip(r, 0.05, 1) * 255]).round().astype("u1")
    return Image.fromarray(out, "RGBA"), d


# ---------------------------------------------------------------- 发丝贴图
def lic(noise_, ang, steps, h=1.0):
    """沿方向场做线积分卷积，得到细长发丝"""
    n = noise_.shape[0]
    c, s = np.cos(ang).astype("f4"), np.sin(ang).astype("f4")
    out = noise_.astype("f4").copy()
    yy, xx = np.mgrid[0:n, 0:n].astype("f4")
    for sg in (1, -1):
        x, y = xx.copy(), yy.copy()
        px_, py_ = c * sg, s * sg
        for k in range(steps):
            x += px_ * h
            y += py_ * h
            ix, iy = np.clip(x, 0, n - 1).astype("i4"), np.clip(y, 0, n - 1).astype("i4")
            out += noise_[iy, ix]
            cx, cy = c[iy, ix], s[iy, ix]
            f = np.sign(cx * px_ + cy * py_)
            f[f == 0] = 1
            px_, py_ = cx * f, cy * f
    return out


def flow_angle(g, m, sig):
    """结构张量求纹理走向"""
    gx, gy = np.gradient(g, axis=1), np.gradient(g, axis=0)
    w = gaussian_filter(m, sig) + 1e-3
    a, b, c = (gaussian_filter(q * m, sig) / w for q in (gx * gx, gx * gy, gy * gy))
    return 0.5 * np.arctan2(2 * b, a - c) + np.pi / 2


def strands(im, seed=0, n=2048, vertical=False):
    """源发型贴图 → 2048 细丝贴图：R=发丝明暗，G/B=走向，A=覆盖率"""
    a = np.asarray(im.convert("RGBA").resize((1024, 1024), Image.LANCZOS)).astype(float)
    g, al = a[..., :3].mean(-1), a[..., 3] / 255
    m = (al > 0.5).astype(float)
    g = np.where(m > 0, (g - g[m > 0].mean()) / max(g[m > 0].std(), 1), 0)
    ang = np.full(g.shape, np.pi / 2) if vertical else flow_angle(gaussian_filter(g, 0.8), m, 7)
    c2, s2 = gaussian_filter(np.cos(2 * ang), 5), gaussian_filter(np.sin(2 * ang), 5)
    up = lambda q, o=1: np.asarray(Image.fromarray(q.astype("f4")).resize((n, n), Image.BICUBIC if o else Image.BILINEAR))
    A = 0.5 * np.arctan2(up(s2), up(c2))
    rng = np.random.default_rng(seed)
    fine = lic(rng.normal(size=(n, n)), A, 45)
    mid = lic(noise((n, n), 1.8, rng), A, 70)
    big = lic(noise((n, n), 5.0, rng), A, 70)
    fine, mid, big = (q / q.std() for q in (fine, mid, big))
    low, hi = up(gaussian_filter(g, 5)), up(g - gaussian_filter(g, 5))
    v = 0.16 * low + 0.10 * hi + 0.34 * fine + 0.52 * mid + 0.46 * big
    v = v / v.std()
    R = np.clip(150 + 44 * v, 14, 255)
    s = up(gaussian_filter(al, 1.0))
    edge = np.clip((s - 0.5 + 0.20 * np.clip(fine * 0.6 + mid * 0.8, -2, 2)) * 3.2 + 0.5, 0, 1)  # 边缘拆成丝
    solid = up(gaussian_filter(np.minimum(m, 1), 9)) > 0.96
    edge = np.where(solid, 1, edge) * ss(0.01, 0.12, s)
    G, B = np.cos(2 * A) * 0.5 + 0.5, np.sin(2 * A) * 0.5 + 0.5
    return Image.fromarray(np.dstack([R, G * 255, B * 255, edge * 255]).round().astype("u1"), "RGBA")


def strip_sheet(seed=3, n=2048, cols=8):
    """发片贴图：v 从 0(根) 到 1(梢)，横向 8 种疏密"""
    rng = np.random.default_rng(seed)
    k = 2
    val = Image.new("L", (n, n), 0)
    cov = Image.new("L", (n, n), 0)
    dv, dc = ImageDraw.Draw(val), ImageDraw.Draw(cov)
    w = n / cols
    for c in range(cols):
        cnt = [150, 120, 95, 75, 58, 42, 28, 16][c]
        for _ in range(cnt):
            u0 = rng.normal(0.5, 0.17)
            if not 0.06 < u0 < 0.94:
                continue
            a, b = rng.uniform(0, 0.16), rng.uniform(0.62, 1.0)
            t = np.linspace(a, b, 26)
            bend = rng.normal(0, 0.10) * (t - a) ** 2 + rng.normal(0, 0.012) * np.sin(t * rng.uniform(5, 11) + rng.uniform(0, 6))
            conv = (0.5 - u0) * 0.35 * (t - a) ** 1.5
            x = (np.clip(u0 + bend + conv, 0.02, 0.98) + c) * w
            y = (1 - t) * n
            g = int(np.clip(rng.normal(158, 46), 40, 255))
            for i in range(25):
                q = 1 - (t[i] - a) / (b - a)
                wd = max(1, int(round((1.0 + 3.6 * q**0.7) * (1 if c < 5 else 0.8))))
                seg = (x[i], y[i], x[i + 1], y[i + 1])
                dv.line(seg, fill=g, width=wd)
                dc.line(seg, fill=255, width=wd)
    V, C = np.asarray(val).astype(float), np.asarray(cov).astype(float) / 255
    k = gaussian_filter(C, 5)
    V = np.where(C > 0, V, np.clip(gaussian_filter(V * C, 5) / np.maximum(k, 0.02), 60, 255))
    A = gaussian_filter(C, 0.7)
    z = np.zeros_like(V)  # 走向竖直：cos2θ=-1, sin2θ=0
    return Image.fromarray(np.dstack([V, z, z + 127.5, A * 255]).round().astype("u1"), "RGBA")


# ---------------------------------------------------------------- 发际线碎发与表面飞发
def sphere_map(hc, pts, n=360):
    """以头心为原点的方向图：每个方向上的最大半径"""
    d = pts - hc
    r = np.linalg.norm(d, axis=1)
    az = ((np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi) + 0.5) * n).astype(int) % n
    el = np.clip((np.arcsin(np.clip(d[:, 1] / r, -1, 1)) / np.pi + 0.5) * (n // 2), 0, n // 2 - 1).astype(int)
    m = np.zeros((n // 2, n))
    np.maximum.at(m, (el, az), r)
    from scipy.ndimage import maximum_filter

    k = maximum_filter(m, 3, mode="wrap")
    return np.where(m > 0, m, k)


def look(m, hc, p):
    d = p - hc
    r = np.linalg.norm(d, axis=-1)
    n = m.shape[1]
    az = ((np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5) * n).astype(int) % n
    el = np.clip((np.arcsin(np.clip(d[..., 1] / r, -1, 1)) / np.pi + 0.5) * (n // 2), 0, n // 2 - 1).astype(int)
    return m[el, az], d / r[..., None]


def samples(v, f, n, rng, uv=None, fuv=None, alpha=None):
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    i = rng.choice(len(f), n, p=a / a.sum())
    b = rng.dirichlet((1, 1, 1), n)[..., None]
    p = (v[f[i]] * b).sum(1)
    if alpha is None:
        return p
    t = (uv[fuv[i]] * b).sum(1) % 1.0
    k = alpha.shape[0]
    ok = alpha[np.minimum(((1 - t[:, 1]) * k).astype(int), k - 1), np.minimum((t[:, 0] * k).astype(int), k - 1)] > 110
    return p[ok]


def hair_cards(c, P, N, d, hc, scalp_pts, hair_pts, rng, top=9.0):
    """返回发片 dict(v,f,uv,n)。沿发际线生根，向后贴着头皮再并入主发型；另加少量表面飞发"""
    Rs, Rh = sphere_map(hc, scalp_pts), sphere_map(hc, hair_pts)
    ok = np.zeros(d.shape, bool)
    ok[4:-4, 4:-4] = True
    V, F, U, NN = [], [], [], []
    n0 = 0

    def card(p0, dr, L, w, rise, col, seg=6, over=0.0006):
        nonlocal n0
        p, out, d0 = p0.copy(), [], dr
        for k in range(seg + 1):
            t = k / seg
            rs, u = look(Rs, hc, p)
            rh, _ = look(Rh, hc, p)
            r = rs + 0.0007 + max(rh - rs, 0) * ss(0.12, 0.62, t) * rise + over * t
            q = hc + u * min(max(r, rs + 0.0005), rs + 0.075)
            out.append((q, u))
            d0 = d0 - u * (d0 @ u)
            d0 /= np.linalg.norm(d0) + 1e-9
            p = q + d0 * L / seg
        pts = np.array([a for a, _ in out])
        for _ in range(2):
            pts[1:-1] = pts[1:-1] * 0.5 + (pts[:-2] + pts[2:]) * 0.25
        tan = np.gradient(pts, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        up = np.array([a for _, a in out])
        sd = np.cross(tan, up)
        sd /= np.linalg.norm(sd, axis=1, keepdims=True) + 1e-9
        ww = w * np.interp(np.linspace(0, 1, seg + 1), [0, 0.35, 1], [0.75, 1.0, 0.7])
        for k in range(seg + 1):
            V.extend([pts[k] - sd[k] * ww[k] / 2, pts[k] + sd[k] * ww[k] / 2])
            U.extend([[(col + 0.04) / 8, 0.02 + 0.96 * k / seg], [(col + 0.96) / 8, 0.02 + 0.96 * k / seg]])
            NN.extend([up[k] - sd[k] * 0.35, up[k] + sd[k] * 0.35])
        for k in range(seg):
            b = n0 + 2 * k
            F.extend([[b, b + 1, b + 3], [b, b + 3, b + 2]])
        n0 += 2 * (seg + 1)

    fem = c["g"] < 0.5
    back = np.array([0.0, 0.42, -1.0])
    for lo, hi, cnt, L, w, cols, rise in (
        (-1.5, 1.5, 120, 0.020, 0.0060, (4, 5, 6), 0.9),
        (2.0, 5.0, 130, 0.027, 0.0072, (2, 3, 4), 1.0),
        (5.5, 9.5, 120, 0.032, 0.0085, (0, 1, 2), 1.0),
    ):
        ys, xs = np.nonzero((d > lo) & (d < hi) & (S < 0.20) & ok)
        # 按三维间距均匀取点
        k = rng.permutation(len(ys))[: cnt * 40]
        q, keep = P[ys[k], xs[k]], []
        for i in range(len(k)):
            if not keep or np.min(np.linalg.norm(q[keep] - q[i], axis=1)) > 0.0034:
                keep.append(i)
            if len(keep) >= cnt:
                break
        for i in keep:
            p = q[i]
            if p[1] < hc[1] - 0.085:
                continue
            dr = back + rng.normal(0, 0.24, 3)
            dr[0] += np.sign(p[0]) * 0.10
            card(p, dr, L * rng.uniform(0.75, 1.25) * (0.8 if not fem else 1), w * rng.uniform(0.8, 1.2), rise, rng.choice(cols))
    # 飞发：从主发型表面生出、略微翘起的细丝
    if len(hair_pts):
        q = hair_pts[rng.permutation(len(hair_pts))[:4000]]
        rh, u = look(Rh, hc, q)
        r = np.linalg.norm(q - hc, axis=1)
        q = q[(r > rh - 0.004) & (u[:, 1] > -0.1)]
        for p in q[: 70 if fem else 55]:
            dr = np.array([rng.normal(0, 0.5), rng.normal(0.1, 0.35), -0.9 + rng.normal(0, 0.5)])
            card(p, dr, rng.uniform(0.022, 0.045), rng.uniform(0.004, 0.008), 1.0, rng.choice((6, 7)), 5, rng.uniform(0.002, 0.007))
    nn = np.array(NN)
    return dict(v=np.array(V), f=np.array(F), uv=np.array(U), n=nn / np.linalg.norm(nn, axis=1, keepdims=True))
