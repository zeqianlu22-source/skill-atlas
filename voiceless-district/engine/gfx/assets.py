"""静态城市、模型与人物资源装载"""

import json, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import moderngl
from engine.core.gl import ASSETS
from engine.core.mathx import boxes_visible

W, C = os.path.join(ASSETS, "world"), os.path.join(ASSETS, "char")
VFMT, VATT = "3f 3i1 1u1 2f 4f1", ("in_p", "in_n", "in_m", "in_t", "in_c")


def shrink(im, size):
    """逐通道缩放：Pillow 会按 alpha 预乘整图缩放，而这里的 alpha 存的是遮罩，预乘会把颜色抹黑"""
    return Image.merge(im.mode, [c.resize(size, Image.LANCZOS) for c in im.split()])


def _img(path, size=None, bands="RGBA"):
    im = Image.open(path).convert("RGBA" if "A" in bands else "RGB")
    if bands not in ("RGB", "RGBA"):
        im = Image.merge("RGB"[: len(bands)] if len(bands) > 2 else "LA", [im.getchannel(b) for b in bands])
    if size and im.size != size:
        im = shrink(im, size)
    return im.transpose(Image.FLIP_TOP_BOTTOM).tobytes()


def tex_array(ctx, paths, size, bands="RGBA", aniso=8, clamp=False):
    size = size if isinstance(size, tuple) else (size, size)
    with ThreadPoolExecutor(4) as ex:
        data = b"".join(ex.map(lambda p: _img(p, size, bands), paths))
    t = ctx.texture_array((*size, len(paths)), len(bands), data, alignment=1)
    t.build_mipmaps()
    t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    t.anisotropy = aniso
    if clamp:
        t.repeat_x = t.repeat_y = False
    return t


def noise_tex(ctx, n=256, seed=5):
    r = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * n
    out = []
    for k in range(4):
        s = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) / np.maximum(f, 1.5) ** (1.05 + 0.12 * k)).real
        rk = np.argsort(np.argsort(s.ravel())).reshape(n, n) / (n * n - 1)
        out.append(0.5 * rk + 0.5 * np.clip((s / s.std() + 2.6) / 5.2, 0, 1))
    t = ctx.texture((n, n), 4, (np.stack(out, -1) * 255).astype("u1").tobytes())
    t.build_mipmaps()
    t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    return t


class StaticMesh:
    """分块静态网格：按视锥与距离剔除"""

    def __init__(self, ctx, path):
        z = np.load(path)
        n = len(z["p"])
        v = np.zeros(n, [("p", "<f4", 3), ("n", "i1", 3), ("m", "u1"), ("t", "<f4", 2), ("c", "u1", 4)])
        for k in "pnmtc":
            v[k] = z[k]
        self.vbo = ctx.buffer(v.tobytes())
        self.ibo = ctx.buffer(z["f"].astype("u4").tobytes())
        ch = z["chunks"]
        self.first, self.count = ch[:, 0].astype(int), ch[:, 1].astype(int)
        self.detail, self.far = ch[:, 2] > 0.5, ch[:, 3] > 0.5
        self.lo, self.hi = ch[:, 4:7], ch[:, 7:10]
        self.ctx, self.vao = ctx, {}
        self.tris = 0

    def draw(self, prog, pl, eye=None, detail=45.0, far=True):
        va = self.vao.get(id(prog))
        if va is None:
            va = self.vao[id(prog)] = self.ctx.vertex_array(prog.p, [(self.vbo, *fmt_for(prog, VFMT, VATT))], self.ibo)
        ok = boxes_visible(pl, self.lo, self.hi)
        if eye is not None:
            d = np.linalg.norm(np.maximum(np.maximum(self.lo - eye, eye - self.hi), 0), axis=1)
            ok &= ~self.detail | (d < detail)
        elif detail <= 0:
            ok &= ~self.detail
        if not far:
            ok &= ~self.far
        idx = np.nonzero(ok)[0]
        n = 0
        while n < len(idx):  # 合并相邻块，减少绘制调用
            a = idx[n]
            f, c = self.first[a], self.count[a]
            while n + 1 < len(idx) and self.first[idx[n + 1]] == f + c:
                n += 1
                c += self.count[idx[n]]
            va.render(first=int(f), vertices=int(c))
            self.tris += c // 3
            n += 1


SZ = dict(f=4, f1=1, i1=1, u1=1, u2=2)


def fmt_for(prog, fmt, names):
    """把着色器没有使用的属性替换为填充字节"""
    out, att = [], []
    for f, n in zip(fmt.split(), names):
        if n in prog.u:
            out.append(f)
            att.append(n)
        else:
            k = "".join(ch for ch in f if ch.isdigit())
            m = int(f[0])
            out.append(f"{m * SZ[f[1:]]}x")
    return (" ".join(out), *att)


class Models:
    """车辆与道具（同一套顶点格式与材质）"""

    def __init__(self, ctx):
        z = np.load(W + "/models.npz")
        self.ctx, self.info, self.vao = ctx, {}, {}
        vs, fs, nv, nf = [], [], 0, 0
        for k in sorted({x.rsplit(".", 1)[0] for x in z.files}):
            v = np.zeros(len(z[k + ".p"]), [("p", "<f4", 3), ("n", "i1", 3), ("m", "u1"), ("t", "<f4", 2), ("c", "u1", 4)])
            for q in "pnmtc":
                v[q] = z[f"{k}.{q}"]
            f = z[k + ".f"].astype("u4") + nv
            self.info[k] = (nf, f.size, v["p"].min(0), v["p"].max(0))
            vs.append(v.tobytes())
            fs.append(f.tobytes())
            nv += len(v)
            nf += f.size
        self.vbo, self.ibo = ctx.buffer(b"".join(vs)), ctx.buffer(b"".join(fs))

    def draw(self, prog, name):
        va = self.vao.get(id(prog))
        if va is None:
            va = self.vao[id(prog)] = self.ctx.vertex_array(prog.p, [(self.vbo, *fmt_for(prog, VFMT, VATT))], self.ibo)
        f, n, _, _ = self.info[name]
        va.render(first=f, vertices=n)


CFMT, CATT = "3u2 1u2 4i1 2u2 4u1 4f1", ("in_p", "in_m", "in_n", "in_t", "in_b", "in_w")


def strand_tex(ctx, aniso, n=512):
    """直发丝细节：横向逐丝明暗、纵向缓慢变化，四方连续"""
    r = np.random.default_rng(5)
    F = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(F * n, F * n)
    w = np.exp(-((fy / 5.0) ** 2)) * np.exp(-((np.abs(fx) / 150.0) ** 4)) * (0.25 + np.abs(fx) / 90.0)
    x = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * w).real
    t = ctx.texture((n, n), 1, (np.clip(0.5 + 0.17 * x / x.std(), 0, 1) * 255).astype("u1").tobytes())
    t.build_mipmaps()
    t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    t.anisotropy = aniso
    return t


class CharMesh:
    """一名人物的网格、骨骼绑定与分级细节"""

    def __init__(self, ctx, cid, z=None):
        z = z or np.load(f"{C}/{cid}.npz")
        n = len(z["pos"])
        v = np.zeros(n, [("p", "<u2", 3), ("m", "<u2"), ("n", "i1", 4), ("t", "<u2", 2), ("b", "u1", 4), ("w", "u1", 4)])
        v["p"], v["m"], v["t"], v["b"], v["w"] = z["pos"], z["mat"], z["uv"], z["bone"], z["wt"]
        v["n"][:, :3] = z["nrm"]
        self.ctx, self.id = ctx, cid
        self.vbo = ctx.buffer(v.tobytes())
        self.ibo = [ctx.buffer(z[f"i{k}"].astype("u4").tobytes()) for k in range(3)]
        self.vao = {}
        self.J, self.sole, self.height, self.holo = z["J"].astype(float), float(z["sole"]), float(z["height"]), int(z["holo"])
        m = np.zeros((32, 16), "f4")
        m[: len(z["mats"])] = z["mats"]
        self.u = dict(
            uCMat=m.reshape(-1, 4),
            uPlo=tuple(map(float, z["plo"])),
            uPsz=tuple(map(float, (z["phi"] - z["plo"]) / 65535)),
            uUv=(*map(float, z["ulo"]), *map(float, (z["uhi"] - z["ulo"]) / 65535)),
            uMScale=float(z["mscale"]),
            uNFace=int(z["nface"]),
        )
        nf = int(z["nface"])
        w = 512
        rows = max(1, (nf + w - 1) // w)
        d = np.zeros((10, rows * w, 4), "f2")
        d[:, :nf, :3] = z["morph"] / 32767.0
        self.morph = ctx.texture((w, rows * 10), 4, d.tobytes(), dtype="f2")
        self.morph.filter = (moderngl.NEAREST, moderngl.NEAREST)

    def draw(self, prog, lod):
        k = (id(prog), lod)
        va = self.vao.get(k)
        if va is None:
            va = self.vao[k] = self.ctx.vertex_array(prog.p, [(self.vbo, *fmt_for(prog, CFMT, CATT))], self.ibo[lod])
        prog.set(**self.u).tex(tMorph=self.morph)
        va.render()


class Assets:
    """集中持有贴图与网格。half=True 时贴图减半（低显存）"""

    def __init__(self, ctx, half=False, aniso=8, progress=lambda *_: None):
        self.ctx = ctx
        h = 2 if half else 1
        progress("读取城市网格", 0.05)
        self.city = StaticMesh(ctx, W + "/city.npz")
        self.glass = StaticMesh(ctx, W + "/glass.npz")
        self.models = Models(ctx)
        self.info = json.load(open(W + "/city.json", encoding="utf-8"))
        self.noise = noise_tex(ctx)
        progress("解码材质", 0.15)
        n = len(json.load(open(W + "/tiles.json")))
        self.tileA, self.tileB = [self._strip(f"{W}/{k}.webp", n, 512 // h, aniso, m) for k, m in (("tileA", 1), ("tileB", 1))]
        progress("点亮招牌", 0.25)
        ns = json.load(open(W + "/signs.json"))["n"]
        self.sign = tex_array(ctx, [f"{W}/sign{i}.webp" for i in range(ns)], 2048 // h, aniso=aniso, clamp=True)
        ap = [f"{ASSETS}/tex/ad{i}.webp" for i in range(8)]
        self.ad = (
            tex_array(ctx, ap, 1024 // h, "RGB", aniso, True)
            if all(map(os.path.exists, ap))
            else ctx.texture_array((4, 4, 8), 3, bytes([90, 40, 120]) * 128)
        )
        progress("载入人物贴图", 0.40)
        tx = json.load(open(C + "/textures.json"))
        self.hi, self.lo, self.nr = [
            tex_array(ctx, [f"{C}/{k}/{x}.webp" for x in tx[k]], z // h, aniso=aniso)
            for k, z in (("hi", 1024), ("lo", 512), ("nrm", 512))
        ]
        self.face, self.facen, self.hair, self.flow = [
            tex_array(ctx, [f"{C}/{k}/{x}.webp" for x in tx[k]], (w // h, z // h), b, aniso)
            for k, w, z, b in (
                ("face", 1024, 1536, "RGBA"),
                ("facen", 1024, 1536, "RG"),
                ("hair", 2048, 2048, "RA"),
                ("hair", 512, 512, "GB"),
            )
        ]
        self.strand = strand_tex(ctx, aniso)
        progress("展开光照体积", 0.62)
        b = np.load(W + "/bake.npz")
        self.gi, self.full = [[self._vol(b[k][..., c, :]) for c in range(3)] for k in ("gi", "full")]
        self.gi_lo, self.gi_sz = b["glo"], b["gsz"]
        self.hm = b["hm"].astype("f4")
        self.hm_box = (*map(float, b["hm_lo"]), *map(float, b["hm_sz"]))
        self.height = ctx.texture(self.hm.shape[::-1], 1, self.hm.astype("f2").tobytes(), dtype="f2")
        self.height.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.height.repeat_x = self.height.repeat_y = False
        self.probe = self.probe_idx = None
        self.probe_pos = np.zeros((48, 4), "f4")
        self.probe_grid = (-90.0, -120.0, 180.0, 240.0)
        self._probes()
        self.chars = {}
        self.mats = mat_table(self.info["mats"])

    def _strip(self, path, n, size, aniso, _):
        im = Image.open(path).convert("RGBA")
        d = b"".join(
            shrink(im.crop((0, i * 512, 512, i * 512 + 512)), (size, size)).transpose(Image.FLIP_TOP_BOTTOM).tobytes() for i in range(n)
        )
        t = self.ctx.texture_array((size, size, n), 4, d)
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        t.anisotropy = aniso
        return t

    def _vol(self, v):
        t = self.ctx.texture3d(v.shape[:3][::-1], 4, v.astype("f2").tobytes(), dtype="f2")
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        t.repeat_x = t.repeat_y = t.repeat_z = False
        return t

    def _probes(self):
        p = W + "/probes.npz"
        if not os.path.exists(p):
            self.probe = self.ctx.texture((1024, 768), 4, None, dtype="f2")
            self.probe.build_mipmaps()
            self.probe_idx = self.ctx.texture((180, 240), 4, bytes(180 * 240 * 4), dtype="u1")
            return
        z = np.load(p)
        self.probe = self.ctx.texture((1024, 768), 4, z["l0"].tobytes(), dtype="f2")
        self.probe.build_mipmaps(max_level=5)
        [self.probe.write(z[f"l{k}"].tobytes(), level=k) for k in range(1, 6)]
        self.probe.filter = (moderngl.LINEAR_MIPMAP_NEAREST, moderngl.LINEAR)
        self.probe.repeat_x = self.probe.repeat_y = False
        self.probe_pos[: len(z["pos"])] = z["pos"]
        self.probe_idx = self.ctx.texture((180, 240), 4, z["idx"].tobytes(), dtype="u1")
        self.probe_idx.filter = (moderngl.NEAREST, moderngl.NEAREST)

    def char(self, cid):
        if cid not in self.chars:
            self.chars[cid] = CharMesh(self.ctx, cid)
        return self.chars[cid]


def mat_table(m):
    """材质表 → 每种材质 3 个 vec4"""
    out = np.zeros((40, 12), "f4")
    for i, r in enumerate(m["rows"]):
        out[i, : len(r)] = r
        out[i, 9] = m["names"][i] == "win_far"
        out[i, 10] = m["names"][i] == "win_shop"
    return out.reshape(-1, 4)
