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


def _img(path, size=None, mode="RGBA"):
    im = Image.open(path).convert(mode)
    if size and im.size != (size, size): im = im.resize((size, size), Image.LANCZOS)
    return im.transpose(Image.FLIP_TOP_BOTTOM).tobytes()


def tex_array(ctx, paths, size, comps=4, aniso=8, clamp=False):
    with ThreadPoolExecutor(4) as ex: data = b"".join(ex.map(lambda p: _img(p, size, "RGBA" if comps == 4 else "RGB"), paths))
    t = ctx.texture_array((size, size, len(paths)), comps, data, alignment=1); t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = aniso
    if clamp: t.repeat_x = t.repeat_y = False
    return t


def noise_tex(ctx, n=256, seed=5):
    r = np.random.default_rng(seed); f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * n; out = []
    for k in range(4): s = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) / np.maximum(f, 1.5) ** (1.05 + .12 * k)).real; rk = np.argsort(np.argsort(s.ravel())).reshape(n, n) / (n * n - 1); out.append(.5 * rk + .5 * np.clip((s / s.std() + 2.6) / 5.2, 0, 1))
    t = ctx.texture((n, n), 4, (np.stack(out, -1) * 255).astype("u1").tobytes()); t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); return t


class StaticMesh:
    """分块静态网格：按视锥与距离剔除"""
    def __init__(s, ctx, path):
        z = np.load(path); n = len(z["p"]); v = np.zeros(n, [("p", "<f4", 3), ("n", "i1", 3), ("m", "u1"), ("t", "<f4", 2), ("c", "u1", 4)]); 
        for k in "pnmtc": v[k] = z[k]
        s.vbo = ctx.buffer(v.tobytes()); s.ibo = ctx.buffer(z["f"].astype("u4").tobytes()); ch = z["chunks"]; s.first, s.count = ch[:, 0].astype(int), ch[:, 1].astype(int); s.detail, s.far = ch[:, 2] > .5, ch[:, 3] > .5; s.lo, s.hi = ch[:, 4:7], ch[:, 7:10]; s.ctx, s.vao = ctx, {}; s.tris = 0

    def draw(s, prog, pl, eye=None, detail=45.0, far=True):
        va = s.vao.get(id(prog))
        if va is None: va = s.vao[id(prog)] = s.ctx.vertex_array(prog.p, [(s.vbo, *fmt_for(prog, VFMT, VATT))], s.ibo)
        ok = boxes_visible(pl, s.lo, s.hi)
        if eye is not None: d = np.linalg.norm(np.maximum(np.maximum(s.lo - eye, eye - s.hi), 0), axis=1); ok &= ~s.detail | (d < detail)
        elif detail <= 0: ok &= ~s.detail
        if not far: ok &= ~s.far
        idx = np.nonzero(ok)[0]; n = 0
        while n < len(idx):                                    # 合并相邻块，减少绘制调用
            a = idx[n]; f, c = s.first[a], s.count[a]
            while n + 1 < len(idx) and s.first[idx[n + 1]] == f + c: n += 1; c += s.count[idx[n]]
            va.render(first=int(f), vertices=int(c)); s.tris += c // 3; n += 1


SZ = dict(f=4, f1=1, i1=1, u1=1, nu2=2, u2=2, ni1=1, nu1=1)


def fmt_for(prog, fmt, names):
    """把着色器没有使用的属性替换为填充字节"""
    out, att = [], []
    for f, n in zip(fmt.split(), names):
        if n in prog.u: out.append(f); att.append(n)
        else: k = "".join(ch for ch in f if ch.isdigit()); m = int(f[0]); out.append(f"{m * SZ[f[1:]]}x")
    return (" ".join(out), *att)


class Models:
    """车辆与道具（同一套顶点格式与材质）"""
    def __init__(s, ctx):
        z = np.load(W + "/models.npz"); s.ctx, s.info, s.vao = ctx, {}, {}; vs, fs, nv, nf = [], [], 0, 0
        for k in sorted({x.rsplit(".", 1)[0] for x in z.files}):
            v = np.zeros(len(z[k + ".p"]), [("p", "<f4", 3), ("n", "i1", 3), ("m", "u1"), ("t", "<f4", 2), ("c", "u1", 4)])
            for q in "pnmtc": v[q] = z[f"{k}.{q}"]
            f = z[k + ".f"].astype("u4") + nv; s.info[k] = (nf, f.size, v["p"].min(0), v["p"].max(0)); vs.append(v.tobytes()); fs.append(f.tobytes()); nv += len(v); nf += f.size
        s.vbo, s.ibo = ctx.buffer(b"".join(vs)), ctx.buffer(b"".join(fs))

    def draw(s, prog, name):
        va = s.vao.get(id(prog))
        if va is None: va = s.vao[id(prog)] = s.ctx.vertex_array(prog.p, [(s.vbo, *fmt_for(prog, VFMT, VATT))], s.ibo)
        f, n, _, _ = s.info[name]; va.render(first=f, vertices=n)


CFMT, CATT = "3nu2 1u2 4ni1 2nu2 4u1 4nu1", ("in_p", "in_m", "in_n", "in_t", "in_b", "in_w")


class CharMesh:
    def __init__(s, ctx, cid, z=None):
        z = z or np.load(f"{C}/{cid}.npz"); n = len(z["pos"]); v = np.zeros(n, [("p", "<u2", 3), ("m", "<u2"), ("n", "i1", 4), ("t", "<u2", 2), ("b", "u1", 4), ("w", "u1", 4)]); v["p"], v["m"], v["t"], v["b"], v["w"] = z["pos"], z["mat"], z["uv"], z["bone"], z["wt"]; v["n"][:, :3] = z["nrm"]
        s.ctx, s.id = ctx, cid; s.vbo = ctx.buffer(v.tobytes()); s.ibo = [ctx.buffer(z[f"i{k}"].astype("u4").tobytes()) for k in range(3)]; s.vao = {}; s.J, s.sole, s.height, s.holo = z["J"].astype(float), float(z["sole"]), float(z["height"]), int(z["holo"]); m = np.zeros((32, 16), "f4"); m[:len(z["mats"])] = z["mats"]
        s.u = dict(uCMat=m.reshape(-1, 4), uPlo=tuple(map(float, z["plo"])), uPsz=tuple(map(float, z["phi"] - z["plo"])), uUv=(*map(float, z["ulo"]), *map(float, z["uhi"] - z["ulo"])), uMScale=float(z["mscale"]), uNFace=int(z["nface"]))
        nf = int(z["nface"]); w = 512; rows = max(1, (nf + w - 1) // w); d = np.zeros((10, rows * w, 4), "f2"); d[:, :nf, :3] = z["morph"] / 32767.; s.morph = ctx.texture((w, rows * 10), 4, d.tobytes(), dtype="f2"); s.morph.filter = (moderngl.NEAREST, moderngl.NEAREST)

    def draw(s, prog, lod):
        k = (id(prog), lod); va = s.vao.get(k)
        if va is None: va = s.vao[k] = s.ctx.vertex_array(prog.p, [(s.vbo, *fmt_for(prog, CFMT, CATT))], s.ibo[lod])
        prog.set(**s.u).tex(tMorph=s.morph); va.render()


class Assets:
    """集中持有贴图与网格。half=True 时贴图减半（低显存）"""
    def __init__(s, ctx, half=False, aniso=8, progress=lambda *_: None):
        s.ctx = ctx; h = 2 if half else 1; progress("读取城市网格", .05); s.city = StaticMesh(ctx, W + "/city.npz"); s.glass = StaticMesh(ctx, W + "/glass.npz"); s.models = Models(ctx); s.info = json.load(open(W + "/city.json", encoding="utf-8")); s.noise = noise_tex(ctx)
        progress("解码材质", .15); n = len(json.load(open(W + "/tiles.json"))); s.tileA, s.tileB = [s._strip(f"{W}/{k}.webp", n, 512 // h, aniso, m) for k, m in (("tileA", 1), ("tileB", 1))]
        progress("点亮招牌", .25); ns = json.load(open(W + "/signs.json"))["n"]; s.sign = tex_array(ctx, [f"{W}/sign{i}.webp" for i in range(ns)], 2048 // h, aniso=aniso, clamp=True); ap = [f"{ASSETS}/tex/ad{i}.webp" for i in range(8)]; s.ad = tex_array(ctx, ap, 1024 // h, 3, aniso, True) if all(map(os.path.exists, ap)) else ctx.texture_array((4, 4, 8), 3, bytes([90, 40, 120]) * 128)
        progress("载入人物贴图", .40); tx = json.load(open(C + "/textures.json")); s.hi, s.lo, s.nr = [tex_array(ctx, [f"{C}/{k}/{x}.webp" for x in tx[k]], z // h, aniso=aniso) for k, z in (("hi", 1024), ("lo", 512), ("nrm", 512))]
        progress("展开光照体积", .62); b = np.load(W + "/bake.npz"); s.gi, s.full = [[s._vol(b[k][..., c, :]) for c in range(3)] for k in ("gi", "full")]; s.gi_lo, s.gi_sz = b["glo"], b["gsz"]; s.hm = b["hm"].astype("f4"); s.hm_box = (*map(float, b["hm_lo"]), *map(float, b["hm_sz"])); s.height = ctx.texture(s.hm.shape[::-1], 1, s.hm.astype("f2").tobytes(), dtype="f2"); s.height.filter = (moderngl.NEAREST, moderngl.NEAREST); s.height.repeat_x = s.height.repeat_y = False
        s.probe = s.probe_idx = None; s.probe_pos = np.zeros((48, 4), "f4"); s.probe_grid = (-90., -120., 180., 240.); s._probes(); s.chars = {}; s.mats = mat_table(s.info["mats"])

    def _strip(s, path, n, size, aniso, _):
        im = Image.open(path).convert("RGBA"); d = b"".join(im.crop((0, i * 512, 512, i * 512 + 512)).resize((size, size), Image.BOX).transpose(Image.FLIP_TOP_BOTTOM).tobytes() for i in range(n)); t = s.ctx.texture_array((size, size, n), 4, d); t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = aniso; return t

    def _vol(s, v):
        t = s.ctx.texture3d(v.shape[:3][::-1], 4, v.astype("f2").tobytes(), dtype="f2"); t.filter = (moderngl.LINEAR, moderngl.LINEAR); t.repeat_x = t.repeat_y = t.repeat_z = False; return t

    def _probes(s):
        p = W + "/probes.npz"
        if not os.path.exists(p): s.probe = s.ctx.texture((1024, 768), 4, None, dtype="f2"); s.probe.build_mipmaps(); s.probe_idx = s.ctx.texture((180, 240), 4, bytes(180 * 240 * 4), dtype="u1"); return
        z = np.load(p); s.probe = s.ctx.texture((1024, 768), 4, z["l0"].tobytes(), dtype="f2"); s.probe.build_mipmaps(max_level=5); [s.probe.write(z[f"l{k}"].tobytes(), level=k) for k in range(1, 6)]; s.probe.filter = (moderngl.LINEAR_MIPMAP_NEAREST, moderngl.LINEAR); s.probe.repeat_x = s.probe.repeat_y = False; s.probe_pos[:len(z["pos"])] = z["pos"]; s.probe_idx = s.ctx.texture((180, 240), 4, z["idx"].tobytes(), dtype="u1"); s.probe_idx.filter = (moderngl.NEAREST, moderngl.NEAREST)

    def char(s, cid):
        if cid not in s.chars: s.chars[cid] = CharMesh(s.ctx, cid)
        return s.chars[cid]


def mat_table(m):
    """材质表 → 每种材质 3 个 vec4"""
    out = np.zeros((40, 12), "f4")
    for i, r in enumerate(m["rows"]): out[i, :len(r)] = r; out[i, 9] = m["names"][i] == "win_far"; out[i, 10] = m["names"][i] == "win_shop"
    return out.reshape(-1, 4)
