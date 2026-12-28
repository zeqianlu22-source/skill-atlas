"""把模拟状态翻译成渲染场景：人物与道具、全息、车流、蒸汽/烟/水滴、手势特效、环境灯光变化"""
import math
import numpy as np
from engine.core.mathx import trs, norm, rot_y
from engine.gfx.renderer import CharDraw
from game.things import LAMPS

CY, MG, GR, AM = np.array((.10, .85, 1.)), np.array((1., .16, .70)), np.array((.2, 1., .55)), np.array((1., .62, .18))


def basis(fwd): f = norm(fwd); r = norm(np.cross(f, (0, 1, 0))); return r, np.cross(r, f)


class Stage:
    def __init__(s, rend, info, crowd, traffic):
        s.r, s.info, s.cr, s.tr = rend, info, crowd, traffic; s.meshes = [rend.assets.char(c) for c in crowd.ids]; s.em = [dict(e, p=np.array(e["p"], float), lit=None) for e in info["emitters"]]; s.vend = [q for q in info["spots"] if q["name"] == "vending"]; s.vglow = np.zeros(len(s.vend)); s.shard_fx = None; s.power = 1.; s.ting = True; s.duet = 0.; s.smokes = []

    def _light_at(s, p):
        """完整辐照度的彩色采样（粒子着色用）"""
        s.r._irr(p); a = s.r.assets; L = getattr(s, "_full", None)
        if L is None: L = s._full = np.load(__import__("engine.gfx.assets", fromlist=["W"]).W + "/bake.npz")["full"][..., 0]
        g = np.clip((p - a.gi_lo) / a.gi_sz * np.array(L.shape[2::-1]), 0, np.array(L.shape[2::-1]) - 1).astype(int); return np.asarray(L[g[2], g[1], g[0]], float)

    def compose(s, sc, cam, t, dt, player=None, talk=None):
        cr, eye = s.cr, cam.eye; sc.time, sc.dt = t, dt; sc.chars, sc.models, sc.lights, sc.sprites, sc.holos, sc.lines = [], [], [], [], [], []; sc.key = None; r = cr.rig
        P = r.pos; D = np.linalg.norm(P + (0, 1, 0) - eye, axis=1); front = (P + (0, 1, 0) - eye) @ cam.fwd > -2.5; order = np.argsort(D); q = s.r.q; tele = max(1., 1.05 / cam.fov)
        for i in order:
            n = cr.n[i]
            if n.id == "ting": continue
            if D[i] > 90 or (not front[i] and D[i] > 14) or len(sc.chars) >= 40: continue
            d = D[i] / tele; lod = 0 if d < 6.5 else 1 if d < 17 else 2; sc.chars.append(CharDraw(s.meshes[i], P[i].copy(), r.bones[i], r.morph[i], lod, 0. if s._roofed(P[i]) else .6, D[i] < 40))
            if D[i] < 45:
                for name, side, mode, k in cr.act[i].props:
                    M = r.prop(i, side, mode); M[:3, :3] *= k; sc.models.append((name, M, (.10, .12, .16) if name != "umbrella" else [(.05, .06, .10), (.30, .03, .10), (.04, .16, .22), (.24, .20, .05)][i % 4], cr.n[i].glow))
                    if name == "phone": sc.lights.append([*M[:3, 3] + M[:3, 2] * .06, 1.3, .25, .55, .8, 0., 0, -1, 0, -1, 0, 0., 0., 0.])
                    if name == "paperlamp": sc.lights.append([*M[:3, 3] - (0, .22, 0), 3.4, 2.6, 1.3, .45, 0., 0, -1, 0, -1, 0, 1., 0., 0.])
                s._fx(sc, i, cr.act[i], t, dt, D[i])
        s._ting(sc, t, D, talk); s.tr.draw(sc, eye, s.info["rail"]); s.tr.signal_sprites(sc, s.info["signals"]); s._emit(sc, eye, t); s._props(sc, eye, t, dt)
        if s.shard_fx: s._shard(sc, cam, t, dt)
        return sc

    def _roofed(s, p):
        a = s.r.assets; x, z, w, h = a.hm_box; i, j = int((p[2] - z) / h * a.hm.shape[0]), int((p[0] - x) / w * a.hm.shape[1]); return p[1] < -1 or (0 <= i < a.hm.shape[0] and 0 <= j < a.hm.shape[1] and a.hm[i, j] > p[1] + 1.9)

    # ---------------------------------------------------------------- 手势与活动特效
    def _fx(s, sc, i, a, t, dt, d):
        r = s.cr.rig; c = np.array(s.cr.n[i].glow)
        for fx in a.fx:
            k, e = fx[0], fx[1]
            if k == "smoke":
                h = r.head(i); f = np.array([math.sin(r.yaw[i]), 0, math.cos(r.yaw[i])]); tip = r.prop(i, 1, "cig")[:3, 3]; sc.sprites.append([*tip, .05 + .03 * fx[2], 1., .35, .08, 1., 0, 0, fx[2], 1.])
                for j in range(3): u = (t * .45 + j / 3 + i * .17) % 1; sc.sprites.append([*(tip + (.05 * math.sin(t + j) * u, .08 + u * .55, 0)), .05 + u * .14, .22, .23, .27, 0., j * 2 + t * .3, i + j, .30 * (1 - u) * min(1, u * 6), 1.3])
                if e > .02:
                    for j in range(5): u = (t * .55 + j / 5) % 1; sc.sprites.append([*(h + f * (.10 + u * .65) + (0, -.03 + .22 * u * u, 0)), .06 + u * .24, .30, .31, .35, 0., j * 1.7 + u * 2, j * 3.1, .55 * e * (1 - u) * min(1, u * 8), 1.])
            elif k == "wrist" and e > .05: s._holo_panel(sc, r.P[i, r.hand[0]] + (0, .16, 0), r.head(i) - r.P[i, r.hand[0]], .17 * e, c, t, e, 3); sc.lights.append([*r.P[i, r.hand[0]] + (0, .15, 0), 1.6, *(c * 1.4 * e), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
            elif k == "panel" and e > .05: y = r.yaw[i]; f = np.array([math.sin(y), 0, math.cos(y)]); o = r.pos[i] + f * .62 + (0, 1.28, 0); s._holo_panel(sc, o, -f + (0, .15, 0), .30 * e, c, t, e, 6); sc.lights.append([*o, 2.0, *(c * 1.2 * e), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
            elif k == "scan" and e > .05 and s.r is not None:
                p0 = r.P[i, r.hand[1]]; g = np.array(sc.scan if getattr(sc, "scan", None) is not None else p0 + np.array([math.sin(r.yaw[i]), 0, math.cos(r.yaw[i])])); rr, uu = basis(g - p0); w = .34; y = g + uu * (fx[2] * .32 - .1)
                for j in range(15): q = y + rr * (w * (j / 7 - 1)); sc.lines += [[*p0, *c, .05 * e], [*q, *c, .55 * e]]
                sc.lines += [[*(y - rr * w), *c, .9 * e], [*(y + rr * w), *c, .9 * e]]; sc.sprites.append([*p0, .22, *c, 1., 0, 0, .8 * e, 1.])
            elif k == "servo" and e > .05: q = r.P[i, r.hand[1] - 2 if False else r.hand[1]]; sc.sprites.append([*q, .14, *(c * .7), 1., t * 2, 0, .35 * e * (.6 + .4 * math.sin(t * 21)), 1.])
            elif k == "mask" and e > .05: q = r.head(i) + np.array([math.sin(r.yaw[i]), 0, math.cos(r.yaw[i])]) * .05 - (0, .16, 0); sc.sprites.append([*q, .16, *c, 1., 0, 0, .4 * e, 1.])
            elif k == "glow": sc.sprites.append([*r.head(i), .5, *(c * .5), 1., 0, 0, .3 * e, 1.])

    def _holo_panel(s, sc, o, nrm, w, c, t, a, rows):
        """悬浮全息面板：线框 + 跳动数据条"""
        rr, uu = basis(-np.asarray(nrm, float)); h = w * .7; v = [o - rr * w - uu * h, o + rr * w - uu * h, o + rr * w + uu * h, o - rr * w + uu * h]; L = sc.lines
        for j in range(4): L += [[*v[j], *c, .9 * a], [*v[(j + 1) % 4], *c, .9 * a]]
        for j in range(rows * 2): y = -h * .75 + 1.5 * h * j / (rows * 2 - 1); x = w * (.25 + .6 * abs(math.sin(j * 2.3 + math.floor(t * 5 + j) * 1.7))); q = o + uu * y - rr * w * .85; L += [[*q, *c, .6 * a], [*(q + rr * x * 1.4), *c, .15 * a]]
        for j in range(24): a0, a1 = j / 24 * 6.283 + t, (j + .6) / 24 * 6.283 + t; b = o + rr * w * .55 + uu * h * .2; L += [[*(b + (rr * math.cos(a0) + uu * math.sin(a0)) * w * .30), *MG, .7 * a], [*(b + (rr * math.cos(a1) + uu * math.sin(a1)) * w * .30), *MG, .7 * a]]
        sc.sprites.append([*o, w * 1.7, *(c * .25), 1., 0, 0, .35 * a, 1.])

    def _ting(s, sc, t, D, talk):
        """广场全息台：「听」与环形声波"""
        i = s.cr.by["ting"].i; r = s.cr.rig; p = r.pos[i]; near = D[i] < 75
        if not near: return
        dip = s.power; col = (np.array([.10, .62, .85]) * 1.05 if not s.duet else np.array([.35, .60, .95]) * 1.2) * dip
        if s.ting: sc.holos.append((CharDraw(s.meshes[i], p.copy(), r.bones[i], r.morph[i], 0 if D[i] < 14 else 1, 0., False), col, 1.0)); sc.sprites.append([*(p + (0, .95, 0)), 1.7, *(CY * .16 * dip), 1., 0, 0, .7, 1.4])
        sc.lights.append([p[0], p[1] + 1.3, p[2], 9., *(np.array([.35, 2.2, 3.]) * dip * (1 if s.ting else .3)), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
        for k in range(4):
            R = 1.05 + k * .22; y = p[1] + .03 + (.05 * k if s.ting else 0); a = (.6 - k * .12) * dip
            for j in range(48):
                f = lambda j: (lambda b: p + np.array([math.cos(b) * R, y - p[1] + .06 * math.sin(b * (5 + k * 2) + t * (1.5 + k)) * (.3 + (sc.pulse if hasattr(sc, "pulse") else 0) * 1.4), math.sin(b) * R]))(j / 48 * 6.28318)
                sc.lines += [[*f(j), *CY, a], [*f(j + 1), *CY, a]]
        if s.ting:
            for j in range(26): u = (t * .16 + j * .381966) % 1; b = j * 2.39996; R = .5 + .55 * ((j * .618) % 1); sc.sprites.append([p[0] + math.cos(b + t * .1) * R, p[1] + u * 2.6, p[2] + math.sin(b + t * .1) * R, .022, *(CY * .8), 2., 0, 0, .8 * math.sin(u * math.pi) * dip, 1.])

    # ---------------------------------------------------------------- 环境粒子
    def _emit(s, sc, eye, t):
        wx, wz = sc.wind
        for k, e in enumerate(s.em):
            d = math.dist(eye, e["p"])
            if d > 48: continue
            if e["lit"] is None: L = s._light_at(e["p"] + (0, .8, 0)); e["lit"] = np.minimum(L * .55 + .012, .9) * np.array(e["col"])
            if e["kind"] == "steam":
                z = e["size"]; n = 9 if d < 24 else 5
                for j in range(n): v = (t * .16 * e["rate"] + j / n + k * .37) % 1; h = v * 2.5 * z; sc.sprites.append([e["p"][0] + wx * h * .7 + .22 * z * math.sin(v * 5 + j * 2 + k), e["p"][1] + .1 + h, e["p"][2] + wz * h * .7 + .22 * z * math.cos(v * 4 + j), (.22 + v * .75) * z, *e["lit"], 0., j * 2.1 + t * .12, j * 1.7 + k, .62 * math.sin(math.pi * v ** .55) * (1 - v * .45), 1.15])
            elif e["kind"] == "drip":
                for j in range(3): v = (t * .7 + j / 3) % 1; sc.sprites.append([e["p"][0] + .2 * j, e["p"][1] - v * v * 3, e["p"][2], .014, .5, .6, .7, 2., 0, 0, .7, 3.])
            elif e["kind"] == "lamp" and d < 34: sc.sprites.append([*e["p"], .5 * e["size"], *(np.array(e["col"]) * .5), 1., 0, 0, .5, 1.])

    def _props(s, sc, eye, t, dt):
        """高架桥下的纸灯、售货机掉落时的高亮"""
        if math.dist(eye, (-9.6, 1, -79.4)) < 60:
            for k, p in enumerate(LAMPS): sc.models.append(("paperlamp", trs((p[0], p[1] + .62, p[2]), k * .9, .82), (.5, .3, .1), (1., .55, .18))); sc.sprites.append([p[0], p[1] + .28, p[2], .34, 1., .55, .18, 1., 0, 0, .45 + .1 * math.sin(t * 7 + k * 3), 1.])
            for k in (1, 4, 7, 10): sc.lights.append([LAMPS[k][0], .55, LAMPS[k][2] + .1, 3.2, 1.9, .95, .30, 0., 0, -1, 0, -1, 0, 1., 0., 0.])
        for k in np.nonzero(s.vglow > .01)[0]: q = s.vend[k]; f = np.array([math.sin(q["yaw"]), 0, math.cos(q["yaw"])]); p = np.array(q["p"]) + f * .4 + (0, .5, 0); sc.sprites.append([*p, 1.3, 1., .7, .3, 1., 0, 0, s.vglow[k], 1.]); sc.lights.append([*p, 3., *(np.array([3., 2., .9]) * s.vglow[k]), 0., 0, -1, 0, -1, 0, 0., 0., 0.])
        s.vglow *= math.exp(-dt * 1.4)

    def _shard(s, sc, cam, t, dt):
        """获得声片：芯片在镜头前展开成声波环"""
        f = s.shard_fx; f["t"] += dt; u = f["t"] / f["d"]
        if u >= 1: s.shard_fx = None; return
        e = min(1, u * 6) * min(1, (1 - u) * 4); r, up = basis(cam.fwd); o = cam.eye + cam.fwd * 1.15 + up * (-.02 + .02 * math.sin(t * 1.5)) - r * .0; k = .085; a = t * 1.6; M = trs(o, R=np.stack([r * math.cos(a) + cam.fwd * math.sin(a), up, cam.fwd * math.cos(a) - r * math.sin(a)], 1) * (k / .05 * .6 * e)); sc.models.append(("chip", M, (.05, .08, .1), (.2, .9, 1.))); sc.sprites.append([*o, .30 * e, *(CY * .5), 1., 0, 0, .7 * e, 1.]); lv = f.get("lv", .5)
        for j in range(3):
            R = (.13 + .035 * j) * (1 + .10 * math.sin(t * 3 + j)); c = (CY, MG, CY)[j]
            for i in range(60): g = lambda i: (lambda b: o + (r * math.cos(b) + up * math.sin(b)) * (R + .018 * (.2 + lv) * math.sin(b * (7 + 4 * j) + t * (6 - 3 * j))))(i / 60 * 6.28318); sc.lines += [[*g(i), *c, .8 * e], [*g(i + 1), *c, .8 * e]]
