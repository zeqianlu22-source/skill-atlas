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
    "低": dict(scale=.60, ao=0, pcf=1, fog=10, fogdiv=6, mirror=.35, spots=2, sres=512, moon=1024, lights=48, rain=2500, detail=24, lodbias=1, taa=True, dof=False, aniso=1, half=True, bloom=4, mchars=6),
    "中": dict(scale=.80, ao=6, pcf=4, fog=16, fogdiv=4, mirror=.40, spots=4, sres=768, moon=1536, lights=72, rain=5000, detail=36, lodbias=0, taa=True, dof=True, aniso=4, half=False, bloom=5, mchars=12),
    "高": dict(scale=1.0, ao=8, pcf=4, fog=22, fogdiv=4, mirror=.50, spots=6, sres=1024, moon=2048, lights=96, rain=8000, detail=48, lodbias=0, taa=True, dof=True, aniso=8, half=False, bloom=6, mchars=24),
    "极致": dict(scale=1.0, ao=14, pcf=6, fog=36, fogdiv=3, mirror=.75, spots=6, sres=1024, moon=2048, lights=128, rain=12000, detail=70, lodbias=-1, taa=True, dof=True, aniso=16, half=False, bloom=6, mchars=48),
}
TW, TH, TL = 32, 18, 28                     # 光照分块


class Camera:
    def __init__(s, eye=(0, 1.7, 0), fwd=(0, 0, -1), fov=math.radians(68), near=.08, far=1400., roll=0.):
        s.eye, s.fwd, s.fov, s.near, s.far, s.roll = np.array(eye, float), norm(fwd), fov, near, far, roll


class CharDraw:
    """一次人物绘制：网格、根位置、骨骼 63×3×4（相对根）、表情权重"""
    __slots__ = ("mesh", "root", "bones", "morph", "lod", "wet", "shadow")
    def __init__(s, mesh, root, bones, morph=None, lod=0, wet=.6, shadow=True): s.mesh, s.root, s.bones, s.morph, s.lod, s.wet, s.shadow = mesh, root, bones, morph, lod, wet, shadow


class Scene:
    """每帧由游戏层填写的动态内容"""
    def __init__(s): s.chars, s.models, s.lights, s.sprites, s.holos, s.lines = [], [], [], [], [], []; s.time = 0.; s.dt = 1 / 60; s.rain = 1.; s.wet = 1.; s.wind = (.35, .15); s.dof = (3., 1., 0., 0.); s.key = None; s.focus = None; s.scan = None; s.pulse = 0.; s.fade = (0, 0, 0, 0); s.glitch = 0.; s.cut = False; s.expo = 1.; s.fog = 1.


class Renderer:
    def __init__(s, ctx, size, quality="高", target=None, progress=lambda *_: None):
        s.ctx = ctx; s.q = dict(QUALITY[quality]); s.qname = quality; s.assets = Assets(ctx, s.q["half"], s.q["aniso"], progress); s.target = target; progress("编译着色器", .80); P = lambda *a: Prog(ctx, *a)
        s.p = dict(sg=P("static.vert", "static_g.frag"), sr=P("static.vert", "static_r.frag"), ss=P("static.vert", "shadow.frag", ("SHADOW",)), cg=P("char.vert", "char_g.frag"), cr=P("char.vert", "char_r.frag"), cs=P("char.vert", "shadow.frag", ("SHADOW", "CUT")), holo=P("char.vert", "holo.frag"), ao=P("fs.vert", "ssao.frag"), blur=P("fs.vert", "blur.frag"), light=P("fs.vert", "light.frag"), vol=P("fs.vert", "volfog.frag"), comp=P("fs.vert", "compose.frag"), taa=P("fs.vert", "taa.frag"), down=P("fs.vert", "down.frag"), up=P("fs.vert", "up.frag"), dof=P("fs.vert", "dof.frag"), final=P("fs.vert", "final.frag"), rain=P("rain.vert", "rain.frag"), splash=P("splash.vert", "splash.frag"), sprite=P("sprite.vert", "sprite.frag"), line=P("line.vert", "line.frag"))
        s.empty = {k: ctx.vertex_array(p.p, []) for k, p in s.p.items() if k in ("ao", "blur", "light", "vol", "comp", "taa", "down", "up", "dof", "final", "rain", "splash")}
        s.ubo, s.ubo2 = ctx.buffer(reserve=560), ctx.buffer(reserve=560); s.sbuf = ctx.buffer(reserve=48 * 1024, dynamic=True); s.svao = ctx.vertex_array(s.p["sprite"].p, [(s.sbuf, "4f 4f 4f /i", "a", "b", "c")]); s.lbuf = ctx.buffer(reserve=28 * 8192, dynamic=True); s.lvao = ctx.vertex_array(s.p["line"].p, [(s.lbuf, "3f 4f", "a", "c")])
        s.ltex = ctx.texture((4, 256), 4, dtype="f4"); s.ltex.filter = (moderngl.NEAREST, moderngl.NEAREST); s.ttex = ctx.texture((TW * TL, TH), 1, dtype="u1"); s.ttex.filter = (moderngl.NEAREST, moderngl.NEAREST); s.btex = ctx.texture((63 * 3, 64), 4, dtype="f4"); s.btex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        L = np.array(s.assets.info["lights"], "f4"); s.slights = L; s.slot, s.slot_key = [-1] * 6, [None] * 6; s.moon_key = None; s._shadow_maps(); s.frame = 0; s.prev = None; s.expo = None; s.res = None; s.stats = {}; s.dyn = 1.0; s.resize(size); progress("就绪", 1.)

    # ---------------------------------------------------------------- 资源
    def _shadow_maps(s):
        def dt(sz):
            t = s.ctx.depth_texture(sz); t.compare_func = "<="; t.filter = (moderngl.LINEAR, moderngl.LINEAR); t.repeat_x = t.repeat_y = False; return t, s.ctx.framebuffer(depth_attachment=t)
        m, r = s.q["moon"], s.q["sres"]; s.ms, s.msf = dt((m, m)); s.md, s.mdf = dt((m, m)); s.ps, s.psf = dt((r * 3, r * 2)); s.pd, s.pdf = dt((r * 3, r * 2)); [f.clear(depth=1.) for f in (s.msf, s.mdf, s.psf, s.pdf)]; s.spot_vp = np.tile(np.eye(4), (6, 1, 1)); s.moon_vp = np.eye(4)

    def resize(s, size): s.size = tuple(size); s._alloc()

    def _alloc(s):
        k = s.q["scale"] * s.dyn; r = (max(320, int(s.size[0] * k) // 2 * 2), max(180, int(s.size[1] * k) // 2 * 2))
        if r == s.res: return
        for o in getattr(s, "_own", [])[::-1]: o.release()
        s.res = r; s._own = own = []; ctx = s.ctx
        def tex(sz, c=4, d="f2", f=moderngl.LINEAR): t = ctx.texture(sz, c, dtype=d); t.filter = (f, f); t.repeat_x = t.repeat_y = False; own.append(t); return t
        def fbo(ts, dep=None): f = ctx.framebuffer(ts, dep); own.append(f); return f
        s.g0, s.g1, s.g2 = tex(r, d="f1", f=moderngl.NEAREST), tex(r, f=moderngl.NEAREST), tex(r, f=moderngl.NEAREST); s.depth = ctx.depth_texture(r); s.depth.compare_func = ""; s.depth.filter = (moderngl.NEAREST, moderngl.NEAREST); s.depth.repeat_x = s.depth.repeat_y = False; own.append(s.depth); s.gb = fbo([s.g0, s.g1, s.g2], s.depth)
        h = (r[0] // 2, r[1] // 2); s.ao, s.ao2 = tex(h, d="f1"), tex(h, d="f1"); s.aof, s.ao2f = fbo([s.ao]), fbo([s.ao2]); s.hdr, s.hdr2 = tex(r), tex(r); s.hdrf, s.hdr2f = fbo([s.hdr]), fbo([s.hdr2]); hd = ctx.depth_renderbuffer(r); own.append(hd); s.holof = fbo([s.hdr], hd); s.hist = [tex(r), tex(r)]; s.histf = [fbo([t]) for t in s.hist]
        v = (r[0] // s.q["fogdiv"], r[1] // s.q["fogdiv"]); s.vol = tex(v); s.volf = fbo([s.vol]); m = (int(r[0] * s.q["mirror"]), int(r[1] * s.q["mirror"])); s.mir = tex(m); s.mir.build_mipmaps(max_level=5); s.mir.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); d = ctx.depth_renderbuffer(m); own.append(d); s.mirf = fbo([s.mir], d)
        s.bl = []; b = r
        for _ in range(s.q["bloom"]): b = (max(b[0] // 2, 2), max(b[1] // 2, 2)); t = tex(b); s.bl.append((t, fbo([t])))
        s.prev = None

    def set_quality(s, name):
        """运行中切换画质档：重建阴影贴图与中间目标，贴图各向异性即时生效"""
        s.qname, s.q = name, dict(QUALITY[name], half=s.q["half"]); [o.release() for o in (s.msf, s.mdf, s.psf, s.pdf, s.ms, s.md, s.ps, s.pd)]; s._shadow_maps(); s.slot, s.slot_key, s.slot_dirty, s.moon_key = [-1] * 6, [None] * 6, [True] * 6, None; s.res = None
        for t in (s.assets.tileA, s.assets.tileB, s.assets.sign, s.assets.ad, s.assets.hi, s.assets.lo, s.assets.nr): t.anisotropy = s.q["aniso"]
        s._alloc()

    # ---------------------------------------------------------------- 灯光
    def _lights(s, cam, sc, vp, V, P):
        L = s.slights
        if sc.lights: L = np.concatenate([L, np.asarray(sc.lights, "f4").reshape(-1, 16)])
        col = L[:, 4:7]; pw = col.max(1); d = np.linalg.norm(L[:, :3] - cam.eye, axis=1); vis = spheres_visible(planes(vp), L[:, :3], L[:, 3]) & (pw > .003) & (d - L[:, 3] < 130); idx = np.nonzero(vis)[0]
        sco = pw[idx] * L[idx, 3] / (d[idx] + 2.) ** 1.15 * np.where(idx >= len(s.slights), 1.6, 1.); idx = idx[np.argsort(-sco)[:min(s.q["lights"], 250)]]
        # 阴影分配：最近的投影聚光灯，带滞后避免频繁切换
        sh = np.nonzero((L[:, 15] > .5) & (L[:, 7] > .5))[0]; ds = np.linalg.norm(L[sh, :3] - cam.eye - cam.fwd * 4., axis=1); n = s.q["spots"]; keep = set(sh[np.argsort(ds - np.isin(sh, s.slot) * 2.5)[:n]].tolist()); keep = {i for i in keep if np.linalg.norm(L[i, :3] - cam.eye) < 60}
        for k in range(6):
            if s.slot[k] not in keep: s.slot[k] = -1
        for i in keep - set(s.slot): s.slot[s.slot.index(-1)] = i
        for k, i in enumerate(s.slot):
            if i < 0: continue
            key = (i, *np.round(L[i, :12], 3).tolist())
            fov = min(2 * math.acos(max(L[i, 11], .05)) + .06, 2.6); s.spot_vp[k] = perspective(fov, 1., .22, L[i, 3]) @ view_dir(L[i, :3], L[i, 8:11], (0, 0, 1)); s.slot_dirty = getattr(s, "slot_dirty", [True] * 6)
            if s.slot_key[k] != key: s.slot_key[k] = key; s.slot_dirty[k] = True
        N = len(idx); X = L[idx]; D = np.zeros((256, 4, 4), "f4"); fl = X[:, 13]; t = sc.time; sd = (X[:, 0] * 7.3 + X[:, 2] * 3.1) % 1.; h11 = lambda p: (np.sin(p * 127.1) * 43758.5453) % 1.; am = np.where(fl < .5, 1., np.where(fl < 1.5, np.where(h11(np.floor(t * .35 + sd * 9)) > .72, .25 + .75 * (h11(np.floor(t * 11) + sd * 57) > .12), 1.), .78 + .22 * np.sin(t * 13 + sd * 9)))
        D[:N, 0, :3], D[:N, 0, 3], D[:N, 1, :3], D[:N, 1, 3] = X[:, :3], X[:, 3], X[:, 4:7] * am[:, None], np.where((X[:, 14] > .5) & (X[:, 7] < .5), 0, X[:, 7]); D[:N, 2, :3], D[:N, 2, 3], D[:N, 3, 0] = X[:, 8:11], X[:, 11], 1 / np.maximum(X[:, 12] - X[:, 11], 1e-3); slot = {i: k for k, i in enumerate(s.slot) if i >= 0}; D[:N, 3, 1] = [slot.get(int(i), -1) for i in idx]; D[:N, 3, 2] = np.where(X[:, 14] > .5, .45, .12); s.ltex.write(D.tobytes())
        # 分块：球体在视空间的切线范围
        c = X[:, :3] @ V[:3, :3].T + V[:3, 3]; r = X[:, 3]; rng = np.zeros((4, N))
        for a in (0, 1):
            l = np.hypot(c[:, a], c[:, 2]); th = np.arctan2(c[:, a], -c[:, 2]); de = np.arcsin(np.clip(r / np.maximum(l, 1e-4), 0, 1)); f = P[a, a]; full = l <= r; lo, hi = th - de, th + de; rng[a * 2] = np.where(full | (lo < -1.55), -1., np.tan(np.clip(lo, -1.55, 1.55)) * f); rng[a * 2 + 1] = np.where(full | (hi > 1.55), 1., np.tan(np.clip(hi, -1.55, 1.55)) * f)
        x0, x1, y0, y1 = (rng[0] * .5 + .5) * TW, (rng[1] * .5 + .5) * TW, (rng[2] * .5 + .5) * TH, (rng[3] * .5 + .5) * TH; gx, gy = np.arange(TW), np.arange(TH); cov = ((gx + 1 > x0[:, None]) & (gx < x1[:, None]))[:, None, :] & ((gy + 1 > y0[:, None]) & (gy < y1[:, None]))[:, :, None]; rk = np.cumsum(cov, 0) - 1; tl = np.full((TH, TW, TL), 255, "u1"); i, y, x = np.nonzero(cov & (rk < TL)); tl[y, x, rk[i, y, x]] = i; s.ttex.write(tl.tobytes()); s.stats["lights"] = N
        bm = [(k, slot.get(int(i), -1)) for k, i in enumerate(idx) if X[k, 7] > .5 and X[k, 4:7].max() > 3 and np.linalg.norm(X[k, :3] - cam.eye) < 55][:10]; s.beams = np.zeros((10, 4), "f4"); s.beams[:len(bm), :2] = bm if bm else np.zeros((0, 2)); s.nbeam = len(bm)

    # ---------------------------------------------------------------- 绘制辅助
    def _bones(s, sc):
        n = min(len(sc.chars) + len(sc.holos), 64); s.nb = n
        if n: s.btex.write(np.stack([np.asarray(c.bones, "f4") for c in (sc.chars + [h[0] for h in sc.holos])[:n]]).reshape(n, 189, 4).tobytes(), viewport=(0, 0, 189, n))

    def _draw_chars(s, p, sc, pvp, sel=None, lod=0, shadow=False):
        pl = planes(pvp); p.set(uProjView=pvp).tex(tBones=s.btex, tHi=s.assets.hi, tLo=s.assets.lo, tNr=s.assets.nr, tNoise=s.assets.noise)
        for i, c in enumerate(sc.chars[:64]):
            if (sel is not None and not sel(c)) or (shadow and not c.shadow) or not spheres_visible(pl, np.array([c.root + (0, .95, 0)]), [1.35])[0]: continue
            p.set(uInst=i, uRoot=(*map(float, c.root), 0.), uCharWet=float(c.wet) * sc.wet)
            m = np.zeros(10, "f4") if c.morph is None or shadow else np.asarray(c.morph, "f4"); "uMorph" in p.u and p.u["uMorph"].write(m.tobytes()); c.mesh.draw(p, max(0, min(2, c.lod + lod)))

    def _draw_models(s, p, sc, pvp, rad=None):
        pl = planes(pvp); gt = s.glow_id
        for name, M, tint, glow in sc.models:
            _, _, lo, hi = s.assets.models.info[name]; c = M[:3, :3] @ ((lo + hi) / 2) + M[:3, 3]; r = np.linalg.norm(hi - lo) / 2 * np.linalg.norm(M[:3, 0])
            if not spheres_visible(pl, c[None], [r])[0] or (rad and r < rad): continue
            p.set(uModel=M, uTint=(*map(float, tint), 1.), uGlowTint=(*map(float, glow), gt)); s.assets.models.draw(p, name)

    def _static(s, p, pvp, eye, detail, far=True, glass=False):
        p.set(uModel=np.eye(4), uTint=(1., 1., 1., 1.), uGlowTint=(0., 0., 0., -1.), uProjView=pvp); s.assets.city.draw(p, planes(pvp), eye, detail, far)

    def _mat(s, p):
        a = s.assets; return p.set(uMat=a.mats).tex(tTileA=a.tileA, tTileB=a.tileB, tSign=a.sign, tAd=a.ad, tHeight=a.height, tNoise=a.noise, tFR=a.full[0], tFG=a.full[1], tFB=a.full[2])

    def _shadows(s, cam, sc):
        ctx = s.ctx; ctx.enable_only(moderngl.DEPTH_TEST); p, c = s.p["ss"].set(uMat=s.assets.mats), s.p["cs"]; ctx.polygon_offset = (1.6, 3.); r = s.q["sres"]
        k = np.round(cam.eye[[0, 2]] / 8) * 8; key = tuple(k)
        if key != s.moon_key: s.moon_key = key; ctr = np.array([k[0], 0, k[1]]); s.moon_vp = ortho(-42, 42, -42, 42, 1, 260) @ view_dir(ctr + s.moon_dir * 150, -s.moon_dir); s.msf.use(); s.msf.clear(depth=1.); s._static(p, s.moon_vp, None, 0, False)
        s.mdf.use(); s.mdf.clear(depth=1.); s._draw_models(p, sc, s.moon_vp, .6); s._draw_chars(c, sc, s.moon_vp, lambda q: np.hypot(*(q.root - cam.eye)[[0, 2]]) < 30, 1, True); d = getattr(s, "slot_dirty", [False] * 6); s.pdf.use(); s.pdf.clear(depth=1.)
        for i in range(6):
            if s.slot[i] < 0: continue
            vpt = (i % 3 * r, i // 3 * r, r, r)
            if d[i]: s.psf.use(); s.psf.viewport = vpt; s.psf.clear(depth=1., viewport=vpt); s._static(p, s.spot_vp[i], None, 9e9, False); d[i] = False
            s.pdf.use(); s.pdf.viewport = vpt; o = s.slights[s.slot[i], :3] if s.slot[i] < len(s.slights) else cam.eye; s._draw_models(p, sc, s.spot_vp[i], .25); s._draw_chars(c, sc, s.spot_vp[i], lambda q: np.linalg.norm(q.root - o) < 16, 1, True)
        ctx.polygon_offset = (0., 0.)

    def _pass(s, name, fbo, blend=False, **tex):
        fbo.use(); s.ctx.enable_only(moderngl.BLEND if blend else moderngl.NOTHING); p = s.p[name].tex(**tex); s.empty[name].render(moderngl.TRIANGLES, vertices=3); return p

    # ---------------------------------------------------------------- 主流程
    def render(s, cam, sc, target=None):
        ctx, a, q = s.ctx, s.assets, s.q; s._alloc(); W, H = s.res; s.frame += 1; s.glow_id = float(a.info["mats"]["names"].index("glowtint")); s.moon_dir = norm((-.38, .82, .42)); a.city.tris = 0
        hx = lambda i, b: sum(((i // b ** k) % b) / b ** (k + 1) for k in range(6)); j = s.frame % 16 + 1; jx, jy = ((hx(j, 2) - .5) * 2 / W, (hx(j, 3) - .5) * 2 / H) if q["taa"] else (0, 0)
        P0 = perspective(cam.fov, W / H, cam.near, cam.far); P = P0.copy(); P[0, 2] += jx; P[1, 2] += jy; V = view_dir(cam.eye, cam.fwd, roll=cam.roll); VP, VP0 = P @ V, P0 @ V
        if sc.cut: s.prev = None
        s._lights(cam, sc, VP0, V, P0); s._bones(sc); under = cam.eye[1] < -.6; my = -3.6 if under else (.15 if s._on_pave(cam.eye) else 0.); my = -3.6 if under else 0.
        # 按所在位置的辐照度平滑曝光
        e = s._irr(cam.eye + cam.fwd * 5) * .5 + s._irr(cam.eye + cam.fwd * 1.5) * .3 + s._irr(cam.eye) * .2; e = e if sc.focus is None else e * .35 + s._irr(sc.focus) * .65; te = np.clip(.42 / (e + .10), .42, 3.2); s.expo = te if s.expo is None or sc.cut else s.expo + (te - s.expo) * (1 - math.exp(-sc.dt * 1.6))
        def ubo(buf, eye, VPm, mirror, Pm=P): buf.write(np.concatenate([V.T.ravel(), Pm.T.ravel(), VPm.T.ravel(), np.linalg.inv(VPm).T.ravel(), (VP0 if s.prev is None else s.prev).T.ravel(), s.moon_vp.T.ravel(), [*eye, sc.time % 3600.], [W, H, 1 / W, 1 / H], [sc.rain, sc.wet, cam.near, cam.far], [*s.moon_dir, 0], [.20, .27, .46, 1], [.0135 * sc.fog, .055, .55, 1.0], [*a.gi_lo, 0], [*a.gi_sz, 0], a.hm_box, [my, mirror, s.frame % 1024, sc.expo], [*sc.wind, 0, 0]]).astype("f4").tobytes())
        s._shadows(cam, sc); ubo(s.ubo, cam.eye, VP, 0.); M = np.diag([1., -1, 1, 1]); M[1, 3] = 2 * my; me = cam.eye.copy(); me[1] = 2 * my - me[1]; ubo(s.ubo2, me, VP @ M, 1.)
        # 镜面场景（地面倒影）
        pl0 = VP0 @ M; s.ubo2.bind_to_uniform_block(0); ctx.enable_only(moderngl.DEPTH_TEST | moderngl.CULL_FACE); ctx.enable_direct(0x3000); ctx.cull_face = "front"; s.mirf.use(); s.mirf.clear(.03, .03, .05, 1., depth=1.)
        if sc.wet > .02 or under:
            p = s._mat(s.p["sr"]); s._static(p, pl0, me, min(q["detail"], 14)); s._draw_models(p, sc, pl0, .5); ctx.disable(moderngl.CULL_FACE); near = sorted(((np.linalg.norm(c.root - cam.eye), i) for i, c in enumerate(sc.chars)))[:q["mchars"]]; ids = {id(sc.chars[i]) for d, i in near if d < 28}; s.p["cr"].tex(tFR=a.full[0], tFG=a.full[1], tFB=a.full[2]); s._draw_chars(s.p["cr"], sc, pl0, lambda c: id(c) in ids, 1)
        s.mir.build_mipmaps(max_level=5); ctx.disable_direct(0x3000)
        # G-buffer
        s.ubo.bind_to_uniform_block(0); s.gb.use(); s.gb.clear(0, 0, 0, 0, depth=1.); ctx.enable_only(moderngl.DEPTH_TEST | moderngl.CULL_FACE); ctx.cull_face = "back"; ctx.disable_direct(0x3000); p = s._mat(s.p["sg"]); s._draw_models(p, sc, VP); s._static(p, VP, cam.eye, q["detail"]); ctx.disable(moderngl.CULL_FACE); s._draw_chars(s.p["cg"], sc, VP)
        # AO
        if q["ao"]: s.p["ao"].set(uTaps=q["ao"]); s._pass("ao", s.aof, tDepth=s.depth, tG1=s.g1); s._pass("blur", s.ao2f, tSrc=s.ao, tDepth=s.depth)
        else: s.ao2f.clear(1., 1., 1., 1.)
        # 光照
        key, kc = ((*map(float, sc.key[0]), 6.), (*map(float, sc.key[1]), 1.)) if sc.key else ((0., 0., 0., 1.), (0., 0., 0., 0.)); svp = np.stack([m.T for m in s.spot_vp]).astype("f4").tobytes(); L = s.p["light"]; L.u["uSpotVP"].write(svp); L.set(uExpo=float(s.expo * sc.expo), uTile=(W / TW, H / TH, float(TL), 0.), uSkyA=(.052, .030, .058, 0.), uSkyB=(.010, .013, .026, 0.), uPcf=q["pcf"], uKey=key, uKeyCol=kc, uProbePos=a.probe_pos, uProbeGrid=a.probe_grid)
        sh = dict(tSpotS=s.ps, tSpotD=s.pd); fu = dict(tFR=a.full[0], tFG=a.full[1], tFB=a.full[2]); s._pass("light", s.hdr2f, tG0=s.g0, tG1=s.g1, tG2=s.g2, tDepth=s.depth, tAO=s.ao2, tMirror=s.mir, tLights=s.ltex, tNoise=a.noise, tTiles=s.ttex, tGR=a.gi[0], tGG=a.gi[1], tGB=a.gi[2], tMoonS=s.ms, tMoonD=s.md, tProbe=a.probe, tProbeIdx=a.probe_idx, **sh, **fu)
        p = s.p["vol"]; p.u["uSpotVP"].write(svp); p.set(uSteps=q["fog"], uBeams=s.beams, uNBeam=s.nbeam); s._pass("vol", s.volf, tDepth=s.depth, tLights=s.ltex, tNoise=a.noise, **sh, **fu); s._pass("comp", s.hdrf, tHdr=s.hdr2, tVol=s.vol, tDepth=s.depth)
        # 全息、粒子、雨（加法/预乘混合，着色器内做深度比较）
        ctx.enable_only(moderngl.BLEND); ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        post = q["dof"] and sc.dof[3] > .01                      # 开景深时全息体留到景深之后再画，保持对焦
        if sc.holos and not post: s._holos(sc, VP)
        if len(sc.sprites):
            d = np.asarray(sc.sprites, "f4").reshape(-1, 12); d = d[np.argsort(-((d[:, :3] - cam.eye) @ cam.fwd))][:1024]; s.sbuf.write(d.tobytes()); s.p["sprite"].tex(tDepth=s.depth, tNoise=a.noise); s.svao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(d))
        if len(sc.lines): d = np.asarray(sc.lines, "f4").reshape(-1, 7)[:8192]; s.lbuf.write(d.tobytes()); s.p["line"].tex(tDepth=s.depth); s.lvao.render(moderngl.LINES, vertices=len(d))
        n = int(q["rain"] * sc.rain)
        if n and not under: s.p["rain"].set(uCount=float(n)).tex(tHeight=a.height, tDepth=s.depth, **fu); s.empty["rain"].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n); s.p["splash"].tex(tHeight=a.height, tDepth=s.depth, **fu); s.empty["splash"].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n // 5)
        # TAA
        cur = s.hdr; ctx.blend_func = moderngl.ONE, moderngl.ZERO
        if q["taa"]: i = s.frame % 2; s.p["taa"].set(uTaa=(.10, 0. if s.prev is None else 1., 0., 0.)); s._pass("taa", s.histf[i], tCur=s.hdr, tHist=s.hist[1 - i], tDepth=s.depth); cur = s.hist[i]
        s.prev = VP0
        if q["dof"] and sc.dof[3] > .01: s.p["dof"].set(uDof=tuple(map(float, sc.dof))); s.p["dof"].set(uPass=0.); s._pass("dof", s.hdr2f, tHdr=cur, tDepth=s.depth); s.p["dof"].set(uPass=1.); s._pass("dof", s.hdrf, tHdr=s.hdr2, tDepth=s.depth); cur = s.hdr
        if sc.holos and post: s._holos(sc, VP0)
        # Bloom
        src, sz = cur, (W, H)
        for k, (t, f) in enumerate(s.bl): s.p["down"].set(uThr=(.9 / s.expo if k == 0 else 0., 26., 0., 0.), uPx=(1 / sz[0], 1 / sz[1]), uLod=0.); s._pass("down", f, tSrc=src); src, sz = t, t.size
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for k in range(len(s.bl) - 2, -1, -1): s.p["up"].set(uPx=(1 / s.bl[k + 1][0].size[0], 1 / s.bl[k + 1][0].size[1]), uK=.86); s._pass("up", s.bl[k][1], True, tSrc=s.bl[k + 1][0])
        ctx.blend_func = moderngl.ONE, moderngl.ZERO; tg = target or s.target; s.p["final"].set(uExp=(s.expo * sc.expo, 0., 0., 0.), uFx=(.010, .085, 1., float(sc.glitch)), uFade=tuple(map(float, sc.fade)), uGrade=(1.10, 1., .30, .32)); s._pass("final", tg, tHdr=cur, tBloom=s.bl[0][0], tNoise=a.noise); s.stats["tris"] = a.city.tris; ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def _holos(s, sc, vp):
        """全息人物：先写独立深度只留最前表面，再加法叠加"""
        ctx, a = s.ctx, s.assets; s.holof.use(); ctx.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND); s.holof.color_mask = (False,) * 4; s.holof.use(); s.holof.clear(depth=1.)
        p = s.p["holo"].set(uProjView=vp).tex(tBones=s.btex, tHi=a.hi, tLo=a.lo, tDepth=s.depth)
        for on in (False, True):
            s.holof.color_mask = (on,) * 4; s.holof.use(); ctx.blend_func = moderngl.ONE, moderngl.ONE; ctx.depth_func = "<="
            for k, (c, col, hs) in enumerate(sc.holos): p.set(uInst=len(sc.chars) + k, uRoot=(*map(float, c.root), 0.), uHolo=(*map(float, col), 1. / hs)); p.u["uMorph"].write(np.asarray(c.morph if c.morph is not None else np.zeros(10), "f4").tobytes()); c.mesh.draw(p, c.lod)
        ctx.depth_func = "<"; s.hdrf.use(); ctx.enable_only(moderngl.BLEND); ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA

    def _on_pave(s, e): return False

    def _irr(s, p):
        """CPU 端查询完整辐照度（L0 亮度），用于曝光"""
        if not hasattr(s, "_L"): b = np.load(__import__("engine.gfx.assets", fromlist=["W"]).W + "/bake.npz")["full"][..., 0].astype("f4"); s._L = b @ np.array([.2126, .7152, .0722], "f4")
        a = s.assets; g = np.clip((p - a.gi_lo) / a.gi_sz * np.array(s._L.shape[::-1]) - .5, 0, np.array(s._L.shape[::-1]) - 1.001); i = g.astype(int); f = g - i; v = s._L[i[2]:i[2] + 2, i[1]:i[1] + 2, i[0]:i[0] + 2]; v = v[0] * (1 - f[2]) + v[1] * f[2]; v = v[0] * (1 - f[1]) + v[1] * f[1]; return float(v[0] * (1 - f[0]) + v[1] * f[0])
