"""渲染器：延迟 PBR 管线。
顺序：灯光剔除 → 阴影(静态缓存+动态) → 镜面场景 → G-buffer → AO/接触阴影 → 分块光照 → 体积雾 → 透明/粒子 → TAA → 景深 → Bloom → 调色输出"""

import math, time
import numpy as np
import moderngl
from engine.core.gl import Prog
from engine.core.mathx import perspective, ortho, view_dir, planes, spheres_visible, norm
from engine.gfx.assets import Assets

# 画质档位：渲染比例、AO 采样、阴影滤波、雾步数、镜面比例、聚光阴影数/分辨率、灯光上限、雨丝、细节距离、人物 LOD 偏移
QUALITY = {
    "低": dict(
        scale=0.60,
        ao=0,
        pcf=1,
        fog=10,
        fogdiv=6,
        mirror=0.35,
        spots=2,
        sres=512,
        moon=1024,
        lights=48,
        rain=2500,
        detail=24,
        lodbias=1,
        taa=True,
        dof=False,
        aniso=1,
        half=True,
        bloom=4,
        mchars=6,
    ),
    "中": dict(
        scale=0.80,
        ao=6,
        pcf=4,
        fog=16,
        fogdiv=4,
        mirror=0.40,
        spots=4,
        sres=768,
        moon=1536,
        lights=72,
        rain=5000,
        detail=36,
        lodbias=0,
        taa=True,
        dof=True,
        aniso=4,
        half=False,
        bloom=5,
        mchars=12,
    ),
    "高": dict(
        scale=1.0,
        ao=8,
        pcf=4,
        fog=22,
        fogdiv=4,
        mirror=0.50,
        spots=6,
        sres=1024,
        moon=2048,
        lights=96,
        rain=8000,
        detail=48,
        lodbias=0,
        taa=True,
        dof=True,
        aniso=8,
        half=False,
        bloom=6,
        mchars=24,
    ),
    "极致": dict(
        scale=1.0,
        ao=14,
        pcf=6,
        fog=36,
        fogdiv=3,
        mirror=0.75,
        spots=6,
        sres=1024,
        moon=2048,
        lights=128,
        rain=12000,
        detail=70,
        lodbias=-1,
        taa=True,
        dof=True,
        aniso=16,
        half=False,
        bloom=6,
        mchars=48,
    ),
}
TW, TH, TL = 32, 18, 28  # 光照分块


class Camera:
    """一帧使用的相机：视图、投影与视锥"""

    def __init__(self, eye=(0, 1.7, 0), fwd=(0, 0, -1), fov=math.radians(68), near=0.08, far=1400.0, roll=0.0):
        self.eye, self.fwd, self.fov, self.near, self.far, self.roll = np.array(eye, float), norm(fwd), fov, near, far, roll


class CharDraw:
    """一次人物绘制：网格、根位置、骨骼 63×3×4（相对根）、表情权重"""

    __slots__ = ("mesh", "root", "bones", "morph", "lod", "wet", "shadow")

    def __init__(self, mesh, root, bones, morph=None, lod=0, wet=0.6, shadow=True):
        self.mesh, self.root, self.bones, self.morph, self.lod, self.wet, self.shadow = mesh, root, bones, morph, lod, wet, shadow


class Scene:
    """每帧由游戏层填写的动态内容"""

    def __init__(self):
        self.chars, self.models, self.lights, self.sprites, self.holos, self.lines = [], [], [], [], [], []
        self.time = 0.0
        self.dt = 1 / 60
        self.rain = 1.0
        self.wet = 1.0
        self.wind = (0.35, 0.15)
        self.dof = (3.0, 1.0, 0.0, 0.0)
        self.key = None
        self.focus = None
        self.scan = None
        self.pulse = 0.0
        self.fade = (0, 0, 0, 0)
        self.glitch = 0.0
        self.cut = False
        self.expo = 1.0
        self.wb = (1.0, 1.0, 1.0)
        self.fog = 1.0


class Renderer:
    """延迟渲染管线，持有全部中间缓冲与着色器"""

    def __init__(self, ctx, size, quality="高", target=None, progress=lambda *_: None):
        self.ctx = ctx
        self.q = dict(QUALITY[quality])
        self.qname = quality
        self.assets = Assets(ctx, self.q["half"], self.q["aniso"], progress)
        self.target = target
        progress("编译着色器", 0.80)
        P = lambda *a: Prog(ctx, *a)
        self.p = dict(
            sg=P("static.vert", "static_g.frag"),
            sr=P("static.vert", "static_r.frag"),
            ss=P("static.vert", "shadow.frag", ("SHADOW",)),
            cg=P("char.vert", "char_g.frag", ("VEL",)),
            cr=P("char.vert", "char_r.frag"),
            cs=P("char.vert", "shadow.frag", ("SHADOW", "CUT")),
            holo=P("char.vert", "holo.frag"),
            ao=P("fs.vert", "ssao.frag"),
            blur=P("fs.vert", "blur.frag"),
            light=P("fs.vert", "light.frag"),
            vol=P("fs.vert", "volfog.frag"),
            comp=P("fs.vert", "compose.frag"),
            taa=P("fs.vert", "taa.frag"),
            down=P("fs.vert", "down.frag"),
            up=P("fs.vert", "up.frag"),
            dof=P("fs.vert", "dof.frag"),
            final=P("fs.vert", "final.frag"),
            rain=P("rain.vert", "rain.frag"),
            splash=P("splash.vert", "splash.frag"),
            sprite=P("sprite.vert", "sprite.frag"),
            line=P("line.vert", "line.frag"),
        )
        self.empty = {
            k: ctx.vertex_array(p.p, [])
            for k, p in self.p.items()
            if k in ("ao", "blur", "light", "vol", "comp", "taa", "down", "up", "dof", "final", "rain", "splash")
        }
        self.ubo, self.ubo2 = ctx.buffer(reserve=560), ctx.buffer(reserve=560)
        self.sbuf = ctx.buffer(reserve=48 * 1024, dynamic=True)
        self.svao = ctx.vertex_array(self.p["sprite"].p, [(self.sbuf, "4f 4f 4f /i", "a", "b", "c")])
        self.lbuf = ctx.buffer(reserve=28 * 8192, dynamic=True)
        self.lvao = ctx.vertex_array(self.p["line"].p, [(self.lbuf, "3f 4f", "a", "c")])
        self.ltex = ctx.texture((4, 256), 4, dtype="f4")
        self.ltex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.ttex = ctx.texture((TW * TL, TH), 1, dtype="u1")
        self.ttex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.btex = ctx.texture((63 * 3, 64), 4, dtype="f4")
        self.btex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.btex0 = ctx.texture((63 * 3, 64), 4, dtype="f4")  # 上一帧骨骼：算人物的逐像素运动矢量
        self.btex0.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.last = {}
        L = np.array(self.assets.info["lights"], "f4")
        self.slights = L
        self.slot, self.slot_key = [-1] * 6, [None] * 6
        self.moon_key = None
        self._shadow_maps()
        self.frame = 0
        self.prev = None
        self.expo = None
        self.res = None
        self.stats = {}
        self.dyn = 1.0
        self.resize(size)
        progress("就绪", 1.0)

    # ---------------------------------------------------------------- 资源
    def _shadow_maps(self):
        def dt(sz):
            t = self.ctx.depth_texture(sz)
            t.compare_func = "<="
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            return t, self.ctx.framebuffer(depth_attachment=t)

        m, r = self.q["moon"], self.q["sres"]
        self.ms, self.msf = dt((m, m))
        self.md, self.mdf = dt((m, m))
        self.ps, self.psf = dt((r * 3, r * 2))
        self.pd, self.pdf = dt((r * 3, r * 2))
        [f.clear(depth=1.0) for f in (self.msf, self.mdf, self.psf, self.pdf)]
        self.spot_vp = np.tile(np.eye(4), (6, 1, 1))
        self.moon_vp = np.eye(4)

    def resize(self, size):
        self.size = tuple(size)
        self._alloc()

    def _alloc(self):
        k = self.q["scale"] * self.dyn
        r = (max(320, int(self.size[0] * k) // 2 * 2), max(180, int(self.size[1] * k) // 2 * 2))
        if r == self.res:
            return
        for o in getattr(self, "_own", [])[::-1]:
            o.release()
        self.res = r
        self._own = own = []
        ctx = self.ctx

        def tex(sz, c=4, d="f2", f=moderngl.LINEAR):
            t = ctx.texture(sz, c, dtype=d)
            t.filter = (f, f)
            t.repeat_x = t.repeat_y = False
            own.append(t)
            return t

        def fbo(ts, dep=None):
            f = ctx.framebuffer(ts, dep)
            own.append(f)
            return f

        self.g0, self.g1, self.g2 = tex(r, d="f1", f=moderngl.NEAREST), tex(r, f=moderngl.NEAREST), tex(r, f=moderngl.NEAREST)
        self.vel = tex(r, 2, f=moderngl.NEAREST)
        self.depth = ctx.depth_texture(r)
        self.depth.compare_func = ""
        self.depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth.repeat_x = self.depth.repeat_y = False
        own.append(self.depth)
        self.gb = fbo([self.g0, self.g1, self.g2, self.vel], self.depth)
        h = (r[0] // 2, r[1] // 2)
        self.ao, self.ao2 = tex(h, d="f1"), tex(h, d="f1")
        self.aof, self.ao2f = fbo([self.ao]), fbo([self.ao2])
        self.hdr, self.hdr2 = tex(r), tex(r)
        self.hdrf, self.hdr2f = fbo([self.hdr]), fbo([self.hdr2])
        hd = ctx.depth_renderbuffer(r)
        own.append(hd)
        self.holof = fbo([self.hdr], hd)
        self.hist = [tex(r), tex(r)]
        self.histf = [fbo([t]) for t in self.hist]
        v = (r[0] // self.q["fogdiv"], r[1] // self.q["fogdiv"])
        self.vol = tex(v)
        self.volf = fbo([self.vol])
        m = (int(r[0] * self.q["mirror"]), int(r[1] * self.q["mirror"]))
        self.mir = tex(m)
        self.mir.build_mipmaps(max_level=5)
        self.mir.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        d = ctx.depth_renderbuffer(m)
        own.append(d)
        self.mirf = fbo([self.mir], d)
        self.bl = []
        b = r
        for _ in range(self.q["bloom"]):
            b = (max(b[0] // 2, 2), max(b[1] // 2, 2))
            t = tex(b)
            self.bl.append((t, fbo([t])))
        self.prev = None

    def set_quality(self, name):
        """运行中切换画质档：重建阴影贴图与中间目标，贴图各向异性即时生效"""
        self.qname, self.q = name, dict(QUALITY[name], half=self.q["half"])
        [o.release() for o in (self.msf, self.mdf, self.psf, self.pdf, self.ms, self.md, self.ps, self.pd)]
        self._shadow_maps()
        self.slot, self.slot_key, self.slot_dirty, self.moon_key = [-1] * 6, [None] * 6, [True] * 6, None
        self.res = None
        for t in (
            self.assets.tileA,
            self.assets.tileB,
            self.assets.sign,
            self.assets.ad,
            self.assets.hi,
            self.assets.lo,
            self.assets.nr,
            self.assets.face,
            self.assets.facen,
            self.assets.hair,
        ):
            t.anisotropy = self.q["aniso"]
        self._alloc()

    # ---------------------------------------------------------------- 灯光
    def _lights(self, cam, sc, vp, V, P):
        L = self.slights
        if sc.lights:
            L = np.concatenate([L, np.asarray(sc.lights, "f4").reshape(-1, 16)])
        col = L[:, 4:7]
        pw = col.max(1)
        d = np.linalg.norm(L[:, :3] - cam.eye, axis=1)
        vis = spheres_visible(planes(vp), L[:, :3], L[:, 3]) & (pw > 0.003) & (d - L[:, 3] < 130)
        idx = np.nonzero(vis)[0]
        sco = pw[idx] * L[idx, 3] / (d[idx] + 2.0) ** 1.15 * np.where(idx >= len(self.slights), 1.6, 1.0)
        idx = idx[np.argsort(-sco)[: min(self.q["lights"], 250)]]
        # 阴影分配：最近的投影聚光灯，带滞后避免频繁切换
        sh = np.nonzero((L[:, 15] > 0.5) & (L[:, 7] > 0.5))[0]
        ds = np.linalg.norm(L[sh, :3] - cam.eye - cam.fwd * 4.0, axis=1)
        n = self.q["spots"]
        keep = set(sh[np.argsort(ds - np.isin(sh, self.slot) * 2.5)[:n]].tolist())
        keep = {i for i in keep if np.linalg.norm(L[i, :3] - cam.eye) < 60}
        for k in range(6):
            if self.slot[k] not in keep:
                self.slot[k] = -1
        for i in keep - set(self.slot):
            self.slot[self.slot.index(-1)] = i
        for k, i in enumerate(self.slot):
            if i < 0:
                continue
            key = (i, *np.round(L[i, :12], 3).tolist())
            fov = min(2 * math.acos(max(L[i, 11], 0.05)) + 0.06, 2.6)
            self.spot_vp[k] = perspective(fov, 1.0, 0.22, L[i, 3]) @ view_dir(L[i, :3], L[i, 8:11], (0, 0, 1))
            self.slot_dirty = getattr(self, "slot_dirty", [True] * 6)
            if self.slot_key[k] != key:
                self.slot_key[k] = key
                self.slot_dirty[k] = True
        N = len(idx)
        X = L[idx]
        D = np.zeros((256, 4, 4), "f4")
        fl = X[:, 13]
        t = sc.time
        sd = (X[:, 0] * 7.3 + X[:, 2] * 3.1) % 1.0
        h11 = lambda p: (np.sin(p * 127.1) * 43758.5453) % 1.0
        am = np.where(
            fl < 0.5,
            1.0,
            np.where(
                fl < 1.5,
                np.where(h11(np.floor(t * 0.35 + sd * 9)) > 0.72, 0.25 + 0.75 * (h11(np.floor(t * 11) + sd * 57) > 0.12), 1.0),
                0.78 + 0.22 * np.sin(t * 13 + sd * 9),
            ),
        )
        D[:N, 0, :3], D[:N, 0, 3], D[:N, 1, :3], D[:N, 1, 3] = (
            X[:, :3],
            X[:, 3],
            X[:, 4:7] * am[:, None],
            np.where((X[:, 14] > 0.5) & (X[:, 7] < 0.5), 0, X[:, 7]),
        )
        D[:N, 2, :3], D[:N, 2, 3], D[:N, 3, 0] = X[:, 8:11], X[:, 11], 1 / np.maximum(X[:, 12] - X[:, 11], 1e-3)
        slot = {i: k for k, i in enumerate(self.slot) if i >= 0}
        D[:N, 3, 1] = [slot.get(int(i), -1) for i in idx]
        D[:N, 3, 2] = np.where(X[:, 14] > 0.5, 0.45, 0.12)
        self.ltex.write(D.tobytes())
        # 分块：球体在视空间的切线范围
        c = X[:, :3] @ V[:3, :3].T + V[:3, 3]
        r = X[:, 3]
        rng = np.zeros((4, N))
        for a in (0, 1):
            l = np.hypot(c[:, a], c[:, 2])
            th = np.arctan2(c[:, a], -c[:, 2])
            de = np.arcsin(np.clip(r / np.maximum(l, 1e-4), 0, 1))
            f = P[a, a]
            full = l <= r
            lo, hi = th - de, th + de
            rng[a * 2] = np.where(full | (lo < -1.55), -1.0, np.tan(np.clip(lo, -1.55, 1.55)) * f)
            rng[a * 2 + 1] = np.where(full | (hi > 1.55), 1.0, np.tan(np.clip(hi, -1.55, 1.55)) * f)
        x0, x1, y0, y1 = (
            (rng[0] * 0.5 + 0.5) * TW,
            (rng[1] * 0.5 + 0.5) * TW,
            (rng[2] * 0.5 + 0.5) * TH,
            (rng[3] * 0.5 + 0.5) * TH,
        )
        gx, gy = np.arange(TW), np.arange(TH)
        cov = ((gx + 1 > x0[:, None]) & (gx < x1[:, None]))[:, None, :] & ((gy + 1 > y0[:, None]) & (gy < y1[:, None]))[
            :, :, None
        ]
        rk = np.cumsum(cov, 0) - 1
        tl = np.full((TH, TW, TL), 255, "u1")
        i, y, x = np.nonzero(cov & (rk < TL))
        tl[y, x, rk[i, y, x]] = i
        self.ttex.write(tl.tobytes())
        self.stats["lights"] = N
        bm = [
            (k, slot.get(int(i), -1))
            for k, i in enumerate(idx)
            if X[k, 7] > 0.5 and X[k, 4:7].max() > 3 and np.linalg.norm(X[k, :3] - cam.eye) < 55
        ][:10]
        self.beams = np.zeros((10, 4), "f4")
        self.beams[: len(bm), :2] = bm if bm else np.zeros((0, 2))
        self.nbeam = len(bm)

    # ---------------------------------------------------------------- 绘制辅助
    def _bones(self, sc):
        n = min(len(sc.chars) + len(sc.holos), 64)
        self.nb = n
        if n:
            L = (sc.chars + [h[0] for h in sc.holos])[:n]
            z = np.zeros(10, "f4")
            now = [(np.array(c.bones, "f4"), np.array(c.root), z if c.morph is None else np.array(c.morph, "f4")) for c in L]
            old = {} if self.prev is None else self.last
            self.was = [old.get(id(c.mesh), v) for c, v in zip(L, now)]
            self.last = {id(c.mesh): v for c, v in zip(L[: len(sc.chars)], now)}
            for t, S in ((self.btex, now), (self.btex0, self.was)):
                t.write(np.stack([v[0] for v in S]).reshape(n, 189, 4).tobytes(), viewport=(0, 0, 189, n))

    def _draw_chars(self, p, sc, pvp, sel=None, lod=0, shadow=False):
        pl = planes(pvp)
        a = self.assets
        p.set(uProjView=pvp, uDither=float(self.q["taa"])).tex(
            tBones=self.btex, tNr=a.nr, tFaceN=a.facen, tFlow=a.flow, tNoise=a.noise
        )
        p.tex(tHi=a.hi, tLo=a.lo, tFace=a.face, tHair=a.hair, tStrand=a.strand)
        for i, c in enumerate(sc.chars[:64]):
            if (
                (sel is not None and not sel(c))
                or (shadow and not c.shadow)
                or not spheres_visible(pl, np.array([c.root + (0, 0.95, 0)]), [1.35])[0]
            ):
                continue
            p.set(uInst=i, uRoot=(*map(float, c.root), 0.0), uCharWet=float(c.wet) * sc.wet)
            m = np.zeros(10, "f4") if c.morph is None or shadow else np.asarray(c.morph, "f4")
            "uMorph" in p.u and p.u["uMorph"].write(m.tobytes())
            if "uMorph0" in p.u:
                _, r0, m0 = self.was[i]
                p.set(uRoot0=(*map(float, r0), 0.0)).u["uMorph0"].write(m0.tobytes())
            c.mesh.draw(p, max(0, min(2, c.lod + lod)))

    def _draw_models(self, p, sc, pvp, rad=None):
        pl = planes(pvp)
        gt = self.glow_id
        for name, M, tint, glow in sc.models:
            _, _, lo, hi = self.assets.models.info[name]
            c = M[:3, :3] @ ((lo + hi) / 2) + M[:3, 3]
            r = np.linalg.norm(hi - lo) / 2 * np.linalg.norm(M[:3, 0])
            if not spheres_visible(pl, c[None], [r])[0] or (rad and r < rad):
                continue
            p.set(uModel=M, uTint=(*map(float, tint), 1.0), uGlowTint=(*map(float, glow), gt))
            self.assets.models.draw(p, name)

    def _static(self, p, pvp, eye, detail, far=True, glass=False):
        p.set(uModel=np.eye(4), uTint=(1.0, 1.0, 1.0, 1.0), uGlowTint=(0.0, 0.0, 0.0, -1.0), uProjView=pvp)
        self.assets.city.draw(p, planes(pvp), eye, detail, far)

    def _mat(self, p):
        a = self.assets
        return p.set(uMat=a.mats).tex(
            tTileA=a.tileA,
            tTileB=a.tileB,
            tSign=a.sign,
            tAd=a.ad,
            tHeight=a.height,
            tNoise=a.noise,
            tFR=a.full[0],
            tFG=a.full[1],
            tFB=a.full[2],
        )

    def _shadows(self, cam, sc):
        ctx = self.ctx
        ctx.enable_only(moderngl.DEPTH_TEST)
        p, c = self.p["ss"].set(uMat=self.assets.mats), self.p["cs"]
        ctx.polygon_offset = (1.6, 3.0)
        r = self.q["sres"]
        k = np.round(cam.eye[[0, 2]] / 8) * 8
        key = tuple(k)
        if key != self.moon_key:
            self.moon_key = key
            ctr = np.array([k[0], 0, k[1]])
            self.moon_vp = ortho(-42, 42, -42, 42, 1, 260) @ view_dir(ctr + self.moon_dir * 150, -self.moon_dir)
            self.msf.use()
            self.msf.clear(depth=1.0)
            self._static(p, self.moon_vp, None, 0, False)
        self.mdf.use()
        self.mdf.clear(depth=1.0)
        self._draw_models(p, sc, self.moon_vp, 0.6)
        self._draw_chars(c, sc, self.moon_vp, lambda q: np.hypot(*(q.root - cam.eye)[[0, 2]]) < 30, 1, True)
        d = getattr(self, "slot_dirty", [False] * 6)
        self.pdf.use()
        self.pdf.clear(depth=1.0)
        for i in range(6):
            if self.slot[i] < 0:
                continue
            vpt = (i % 3 * r, i // 3 * r, r, r)
            if d[i]:
                self.psf.use()
                self.psf.viewport = vpt
                self.psf.clear(depth=1.0, viewport=vpt)
                self._static(p, self.spot_vp[i], None, 9e9, False)
                d[i] = False
            self.pdf.use()
            self.pdf.viewport = vpt
            o = self.slights[self.slot[i], :3] if self.slot[i] < len(self.slights) else cam.eye
            self._draw_models(p, sc, self.spot_vp[i], 0.25)
            self._draw_chars(c, sc, self.spot_vp[i], lambda q: np.linalg.norm(q.root - o) < 16, 1, True)
        ctx.polygon_offset = (0.0, 0.0)

    def _pass(self, name, fbo, blend=False, **tex):
        fbo.use()
        self.ctx.enable_only(moderngl.BLEND if blend else moderngl.NOTHING)
        p = self.p[name].tex(**tex)
        self.empty[name].render(moderngl.TRIANGLES, vertices=3)
        return p

    # ---------------------------------------------------------------- 主流程
    def render(self, cam, sc, target=None):
        ctx, a, q = self.ctx, self.assets, self.q
        self._alloc()
        W, H = self.res
        self.frame += 1
        self.glow_id = float(a.info["mats"]["names"].index("glowtint"))
        self.moon_dir = norm((-0.38, 0.82, 0.42))
        a.city.tris = 0
        hx = lambda i, b: sum(((i // b**k) % b) / b ** (k + 1) for k in range(6))
        j = self.frame % 16 + 1
        jx, jy = ((hx(j, 2) - 0.5) * 2 / W, (hx(j, 3) - 0.5) * 2 / H) if q["taa"] else (0, 0)
        P0 = perspective(cam.fov, W / H, cam.near, cam.far)
        P = P0.copy()
        P[0, 2] += jx
        P[1, 2] += jy
        V = view_dir(cam.eye, cam.fwd, roll=cam.roll)
        VP, VP0 = P @ V, P0 @ V
        if sc.cut:
            self.prev = None
        self._lights(cam, sc, VP0, V, P0)
        self._bones(sc)
        under = cam.eye[1] < -0.6
        my = -3.6 if under else (0.15 if self._on_pave(cam.eye) else 0.0)
        my = -3.6 if under else 0.0
        # 按所在位置的辐照度平滑曝光
        e = self._irr(cam.eye + cam.fwd * 5) * 0.5 + self._irr(cam.eye + cam.fwd * 1.5) * 0.3 + self._irr(cam.eye) * 0.2
        e = e if sc.focus is None else e * 0.35 + self._irr(sc.focus) * 0.65
        te = np.clip(0.42 / (e + 0.10), 0.42, 3.2)
        self.expo = te if self.expo is None or sc.cut else self.expo + (te - self.expo) * (1 - math.exp(-sc.dt * 1.6))

        def ubo(buf, eye, VPm, mirror, Pm=P):
            buf.write(
                np.concatenate(
                    [
                        V.T.ravel(),
                        Pm.T.ravel(),
                        VPm.T.ravel(),
                        np.linalg.inv(VPm).T.ravel(),
                        (VP0 if self.prev is None else self.prev).T.ravel(),
                        self.moon_vp.T.ravel(),
                        [*eye, sc.time % 3600.0],
                        [W, H, 1 / W, 1 / H],
                        [sc.rain, sc.wet, cam.near, cam.far],
                        [*self.moon_dir, 0],
                        [0.20, 0.27, 0.46, 1],
                        [0.0135 * sc.fog, 0.055, 0.55, 1.0],
                        [*a.gi_lo, 0],
                        [*a.gi_sz, 0],
                        a.hm_box,
                        [my, mirror, self.frame % 1024, sc.expo],
                        [*sc.wind, 0, 0],
                    ]
                )
                .astype("f4")
                .tobytes()
            )

        self._shadows(cam, sc)
        ubo(self.ubo, cam.eye, VP, 0.0)
        M = np.diag([1.0, -1, 1, 1])
        M[1, 3] = 2 * my
        me = cam.eye.copy()
        me[1] = 2 * my - me[1]
        ubo(self.ubo2, me, VP @ M, 1.0)
        # 镜面场景（地面倒影）
        pl0 = VP0 @ M
        self.ubo2.bind_to_uniform_block(0)
        ctx.enable_only(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable_direct(0x3000)
        ctx.cull_face = "front"
        self.mirf.use()
        self.mirf.clear(0.03, 0.03, 0.05, 1.0, depth=1.0)
        if sc.wet > 0.02 or under:
            p = self._mat(self.p["sr"])
            self._static(p, pl0, me, min(q["detail"], 14))
            self._draw_models(p, sc, pl0, 0.5)
            ctx.disable(moderngl.CULL_FACE)
            near = sorted(((np.linalg.norm(c.root - cam.eye), i) for i, c in enumerate(sc.chars)))[: q["mchars"]]
            ids = {id(sc.chars[i]) for d, i in near if d < 28}
            self.p["cr"].tex(tFR=a.full[0], tFG=a.full[1], tFB=a.full[2])
            self._draw_chars(self.p["cr"], sc, pl0, lambda c: id(c) in ids, 1)
        self.mir.build_mipmaps(max_level=5)
        ctx.disable_direct(0x3000)
        # G-buffer
        self.ubo.bind_to_uniform_block(0)
        self.gb.use()
        self.gb.clear(0, 0, 0, 0, depth=1.0)
        ctx.enable_only(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.cull_face = "back"
        ctx.disable_direct(0x3000)
        p = self._mat(self.p["sg"])
        self._draw_models(p, sc, VP)
        self._static(p, VP, cam.eye, q["detail"])
        ctx.disable(moderngl.CULL_FACE)
        self.p["cg"].set(uVP0=VP0).tex(tBones0=self.btex0)
        self._draw_chars(self.p["cg"], sc, VP)
        # AO
        if q["ao"]:
            self.p["ao"].set(uTaps=q["ao"])
            self._pass("ao", self.aof, tDepth=self.depth, tG1=self.g1)
            self._pass("blur", self.ao2f, tSrc=self.ao, tDepth=self.depth)
        else:
            self.ao2f.clear(1.0, 1.0, 1.0, 1.0)
        # 光照
        key, kc = (
            ((*map(float, sc.key[0]), 6.0), (*map(float, sc.key[1]), 1.0))
            if sc.key
            else ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0))
        )
        svp = np.stack([m.T for m in self.spot_vp]).astype("f4").tobytes()
        L = self.p["light"]
        L.u["uSpotVP"].write(svp)
        L.set(
            uExpo=float(self.expo * sc.expo),
            uTile=(W / TW, H / TH, float(TL), 0.0),
            uSkyA=(0.052, 0.030, 0.058, 0.0),
            uSkyB=(0.010, 0.013, 0.026, 0.0),
            uPcf=q["pcf"],
            uKey=key,
            uKeyCol=kc,
            uProbePos=a.probe_pos,
            uProbeGrid=a.probe_grid,
        )
        sh = dict(tSpotS=self.ps, tSpotD=self.pd)
        fu = dict(tFR=a.full[0], tFG=a.full[1], tFB=a.full[2])
        self._pass(
            "light",
            self.hdr2f,
            tG0=self.g0,
            tG1=self.g1,
            tG2=self.g2,
            tDepth=self.depth,
            tAO=self.ao2,
            tMirror=self.mir,
            tLights=self.ltex,
            tNoise=a.noise,
            tTiles=self.ttex,
            tGR=a.gi[0],
            tGG=a.gi[1],
            tGB=a.gi[2],
            tMoonS=self.ms,
            tMoonD=self.md,
            tProbe=a.probe,
            tProbeIdx=a.probe_idx,
            **sh,
            **fu
        )
        p = self.p["vol"]
        p.u["uSpotVP"].write(svp)
        p.set(uSteps=q["fog"], uBeams=self.beams, uNBeam=self.nbeam)
        self._pass("vol", self.volf, tDepth=self.depth, tLights=self.ltex, tNoise=a.noise, **sh, **fu)
        self._pass("comp", self.hdrf, tHdr=self.hdr2, tVol=self.vol, tDepth=self.depth)
        # 全息、粒子、雨（加法/预乘混合，着色器内做深度比较）
        ctx.enable_only(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        post = q["dof"] and sc.dof[3] > 0.01  # 开景深时全息体留到景深之后再画，保持对焦
        if sc.holos and not post:
            self._holos(sc, VP)
        if len(sc.sprites):
            d = np.asarray(sc.sprites, "f4").reshape(-1, 12)
            d = d[np.argsort(-((d[:, :3] - cam.eye) @ cam.fwd))][:1024]
            self.sbuf.write(d.tobytes())
            self.p["sprite"].tex(tDepth=self.depth, tNoise=a.noise)
            self.svao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(d))
        if len(sc.lines):
            d = np.asarray(sc.lines, "f4").reshape(-1, 7)[:8192]
            self.lbuf.write(d.tobytes())
            self.p["line"].tex(tDepth=self.depth)
            self.lvao.render(moderngl.LINES, vertices=len(d))
        n = int(q["rain"] * sc.rain)
        if n and not under:
            self.p["rain"].set(uCount=float(n)).tex(tHeight=a.height, tDepth=self.depth, **fu)
            self.empty["rain"].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
            self.p["splash"].tex(tHeight=a.height, tDepth=self.depth, **fu)
            self.empty["splash"].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n // 5)
        # TAA
        cur = self.hdr
        ctx.blend_func = moderngl.ONE, moderngl.ZERO
        if q["taa"]:
            i = self.frame % 2
            self.p["taa"].set(uTaa=(0.10, 0.0 if self.prev is None else 1.0, jx / 2, jy / 2))
            self._pass("taa", self.histf[i], tCur=self.hdr, tHist=self.hist[1 - i], tDepth=self.depth, tG2=self.g2, tVel=self.vel)
            cur = self.hist[i]
        self.prev = VP0
        if q["dof"] and sc.dof[3] > 0.01:
            self.p["dof"].set(uDof=tuple(map(float, sc.dof)))
            self.p["dof"].set(uPass=0.0)
            self._pass("dof", self.hdr2f, tHdr=cur, tDepth=self.depth)
            self.p["dof"].set(uPass=1.0)
            self._pass("dof", self.hdrf, tHdr=self.hdr2, tDepth=self.depth)
            cur = self.hdr
        if sc.holos and post:
            self._holos(sc, VP0)
        # Bloom
        src, sz = cur, (W, H)
        for k, (t, f) in enumerate(self.bl):
            self.p["down"].set(uThr=(0.9 / self.expo if k == 0 else 0.0, 26.0, 0.0, 0.0), uPx=(1 / sz[0], 1 / sz[1]), uLod=0.0)
            self._pass("down", f, tSrc=src)
            src, sz = t, t.size
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for k in range(len(self.bl) - 2, -1, -1):
            self.p["up"].set(uPx=(1 / self.bl[k + 1][0].size[0], 1 / self.bl[k + 1][0].size[1]), uK=0.86)
            self._pass("up", self.bl[k][1], True, tSrc=self.bl[k + 1][0])
        ctx.blend_func = moderngl.ONE, moderngl.ZERO
        tg = target or self.target
        self.p["final"].set(
            uExp=(self.expo * sc.expo, 0.0, 0.0, 0.0),
            uFx=(0.010, 0.085, 1.0, float(sc.glitch)),
            uFade=tuple(map(float, sc.fade)),
            uGrade=(1.10, 1.0, 0.30, 0.32),
            uWB=tuple(map(float, sc.wb)),
        )
        self._pass("final", tg, tHdr=cur, tBloom=self.bl[0][0], tNoise=a.noise)
        self.stats["tris"] = a.city.tris
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def _holos(self, sc, vp):
        """全息人物：先写独立深度只留最前表面，再加法叠加"""
        ctx, a = self.ctx, self.assets
        self.holof.use()
        ctx.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.holof.color_mask = (False,) * 4
        self.holof.use()
        self.holof.clear(depth=1.0)
        p = (
            self.p["holo"]
            .set(uProjView=vp)
            .tex(tBones=self.btex, tHi=a.hi, tLo=a.lo, tFace=a.face, tHair=a.hair, tDepth=self.depth)
        )
        for on in (False, True):
            self.holof.color_mask = (on,) * 4
            self.holof.use()
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            ctx.depth_func = "<="
            for k, (c, col, hs) in enumerate(sc.holos):
                p.set(uInst=len(sc.chars) + k, uRoot=(*map(float, c.root), 0.0), uHolo=(*map(float, col), 1.0 / hs))
                p.u["uMorph"].write(np.asarray(c.morph if c.morph is not None else np.zeros(10), "f4").tobytes())
                c.mesh.draw(p, c.lod)
        ctx.depth_func = "<"
        self.hdrf.use()
        ctx.enable_only(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA

    def _on_pave(self, e):
        return False

    def _irr(self, p):
        """CPU 端查询完整辐照度（L0 亮度），用于曝光"""
        if not hasattr(self, "_L"):
            b = np.load(__import__("engine.gfx.assets", fromlist=["W"]).W + "/bake.npz")["full"][..., 0].astype("f4")
            self._L = b @ np.array([0.2126, 0.7152, 0.0722], "f4")
        a = self.assets
        g = np.clip((p - a.gi_lo) / a.gi_sz * np.array(self._L.shape[::-1]) - 0.5, 0, np.array(self._L.shape[::-1]) - 1.001)
        i = g.astype(int)
        f = g - i
        v = self._L[i[2] : i[2] + 2, i[1] : i[1] + 2, i[0] : i[0] + 2]
        v = v[0] * (1 - f[2]) + v[1] * f[2]
        v = v[0] * (1 - f[1]) + v[1] * f[1]
        return float(v[0] * (1 - f[0]) + v[1] * f[0])
