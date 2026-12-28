"""空间音频：环境床、点声源、脚步、车辆、配乐、人物语音。
Audio 只依赖一个很小的混音器接口（load/play/music），实时运行用 PgMix（SDL_mixer），离线录制与测试用 SoftMix（numpy 逐块混音，结果可写进视频）。"""
import json, math, os, random, hashlib
import numpy as np

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "audio"); SR = 44100


class NullAudio:
    """静音实现：无声卡或测试环境使用，接口与 Audio 相同"""
    def __getattr__(s, k): return lambda *a, **k: None


# ---------------------------------------------------------------- 混音后端
class PgHandle:
    __slots__ = ("c", "s")
    def __init__(s, c, snd): s.c, s.s = c, snd
    def busy(s): return s.c.get_busy() and s.c.get_sound() is s.s
    def vol(s, l, r): s.busy() and s.c.set_volume(l, r)
    def stop(s, fade=0.): s.busy() and (s.c.fadeout(int(fade * 1000)) if fade else s.c.stop())


class PgMix:
    """实时后端：SDL_mixer 声道 + 流式配乐"""
    def __init__(s):
        import pygame; s.pg = pygame; m = pygame.mixer
        if not m.get_init(): m.init(SR, -16, 2, 1024)
        m.set_num_channels(48)
    def load(s, path): return s.pg.mixer.Sound(path)
    def dur(s, snd): return snd.get_length()
    def play(s, snd, l, r, loop=False):
        c = s.pg.mixer.find_channel()
        if c is None: return None
        c.set_volume(l, r); c.play(snd, -1 if loop else 0); c.set_volume(l, r); return PgHandle(c, snd)
    def music(s, path, loop):
        m = s.pg.mixer.music; m.stop()
        if path: m.load(path); m.set_volume(0.); m.play(-1 if loop else 0)
    def music_vol(s, v): s.pg.mixer.music.set_volume(v)
    def close(s): s.pg.mixer.quit()


class SoftHandle:
    def __init__(s, x, l, r, loop): s.x, s.l, s.r, s.loop = x, l, r, loop; s.pl, s.pr = l, r; s.i = 0; s.on = True; s.fade = None
    def busy(s): return s.on
    def vol(s, l, r): s.l, s.r = l, r
    def stop(s, fade=0.):
        if fade: s.fade = [fade, fade]
        else: s.on = False


class SoftMix:
    """离线后端：按帧时长混出 float32 立体声块"""
    def __init__(s):
        import pygame; os.environ.setdefault("SDL_AUDIODRIVER", "dummy"); s.pg = pygame
        if not pygame.mixer.get_init(): pygame.mixer.init(SR, -16, 2, 1024)
        s.v = []; s.m = None; s.out = []; s.rem = 0.
    def load(s, path): return s.pg.sndarray.array(s.pg.mixer.Sound(path)).astype("f4") / 32768
    def dur(s, x): return len(x) / SR
    def play(s, x, l, r, loop=False): h = SoftHandle(x, l, r, loop); s.v.append(h); return h
    def music(s, path, loop): s.m and s.m.stop(); s.m = s.play(s.load(path), 0., 0., loop) if path else None
    def music_vol(s, v): s.m and s.m.vol(v, v)
    def tick(s, dt):
        """推进 dt 秒并输出这一段的混音"""
        q = dt * SR + s.rem; n = int(q); s.rem = q - n; o = np.zeros((n, 2), "f4")
        for h in s.v:
            if h.loop: k = (h.i + np.arange(n)) % len(h.x); b = h.x[k]; h.i = (h.i + n) % len(h.x)
            else: b = h.x[h.i:h.i + n]; h.i += n; h.on = h.on and h.i < len(h.x)
            m = len(b); u = (np.arange(m, dtype="f4") + 1) / max(n, 1); g = 1.
            if h.fade: g = np.clip(h.fade[0] / h.fade[1] - u * dt / h.fade[1], 0, 1); h.fade[0] -= dt; h.on = h.on and h.fade[0] > 0
            o[:m, 0] += b[:, 0] * (h.pl + (h.l - h.pl) * u) * g; o[:m, 1] += b[:, 1] * (h.pr + (h.r - h.pr) * u) * g; h.pl, h.pr = h.l, h.r
        s.v = [h for h in s.v if h.on]; s.out.append(np.tanh(o * .95)); return s.out[-1]
    def close(s): s.v = []


# ---------------------------------------------------------------- 语音句柄
class Voice:
    def __init__(s, au, h, dur, env, posfn, vol, near): s.au, s.h, s.dur, s.env, s.posfn, s.v, s.near = au, h, dur, env, posfn, vol, near; s.t = 0.
    def done(s): return s.t >= s.dur or not s.h
    def stop(s, fade=.08): s.h and s.h.stop(fade); s.t = s.dur
    def level(s):
        """当前响度 0..1，驱动口型"""
        k = s.t * 30; i = int(k); e = s.env; return 0. if i + 1 >= len(e) else (int(e[i], 36) + (int(e[i + 1], 36) - int(e[i], 36)) * (k - i)) / 35


# ---------------------------------------------------------------- 主类
GAIN = dict(rain_open=.42, rain_roof=.40, city=.42, tunnel=.55, noodle=.55, crowd=.62, mus_bar=.85, holo=.50, vent=.30, neon=.16, train=.95)
SPOT = dict(noodle=((-52.3, 1.4, -15.3), 2.6, 17.), crowd=((32.5, 1.6, 57.), 5., 26.), mus_bar=((37., 2., 58.9), 6., 36.), holo=((36., 1.8, 26.), 2.6, 21.))
MUS = dict(title=("mus_title", .62, True), street=("mus_street", .34, True), end_return=("end_return", .85, False), end_air=("end_air", .85, False), end_sell=("end_sell", .8, False), end_duet=("end_duet", .85, False))
GSND = dict(scan="scan", holo="holo_on", device="holo_on", terminal="ui_open", arm="servo", arm_l="servo", give="glass")


class Audio:
    def __init__(s, mix, lamps=(), signs=()):
        s.m = mix; s.bank = {}; s.vols = dict(master=.9, music=.7, sfx=.9, voice=1., ambient=.8); s.bed = {}; s.cur = {}; s.cars = {}; s.one = []; s.vs = []; s.mus = None; s.want = None; s.mg = 0.; s.dk = 0.; s.isduck = False; s.t = 0.; s.pl = {}; s.rnd = random.Random(1); s.thun = 24.; s.eye = np.zeros(3); s.right = np.array([1., 0, 0]); s.fwd = np.array([0, 0, -1.]); s.k = {}; s.signs = np.array(signs, float).reshape(-1, 3); s.vents = np.array(lamps, float).reshape(-1, 3); s.st = {}
        p = os.path.join(DIR, "voice", "voice.json"); s.vi = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

    def snd(s, n):
        if n not in s.bank: p = os.path.join(DIR, n + ".ogg"); s.bank[n] = s.m.load(p) if os.path.exists(p) else None
        return s.bank[n]

    def volumes(s, d): s.vols = {k: float(d.get(k, v)) for k, v in s.vols.items()}
    def g(s, bus): return s.vols["master"] ** 1.5 * s.vols[bus] ** 1.5

    # ------------------------------------------------------------ 空间化
    def pan(s, pos, ref=2., far=30.):
        """距离衰减 + 左右声像，身后略暗"""
        d = np.asarray(pos, float) - s.eye; r = float(np.linalg.norm(d)); a = ref / (ref + max(0., r - ref)) * max(0., 1 - (r / far) ** 2) if r < far else 0.
        if r > .05: a *= .9 + .1 * float(d @ s.fwd) / r
        p = float(d @ s.right) / max(r, .6) * min(1., r / 1.2) * .82; return a * math.sqrt(.5 * (1 - p)) * 1.2, a * math.sqrt(.5 * (1 + p)) * 1.2

    # ------------------------------------------------------------ 触发接口
    def ui(s, n): x = s.snd("ui_" + n); v = s.g("sfx") * (.5 if n in ("move", "back") else .62); x is not None and s.m.play(x, v, v)
    def play(s, n, pos=None, vol=1., ref=2.4, far=34.):
        x = s.snd(n); l, r = (vol, vol) if pos is None else [q * vol for q in s.pan(pos, ref, far)]
        if x is not None and max(l, r) > .004: v = s.g("sfx"); h = s.m.play(x, l * v, r * v); h and pos is not None and s.one.append((h, np.array(pos, float), vol, ref, far)); return h
    def step(s, pos, v, surf, npc=False):
        n = dict(tunnel="step_tun", wet="step_wet").get(surf, "step_in"); c = 5 if surf == "wet" else 4; last = s.pl.get(n, -1); i = s.rnd.choice([k for k in range(c) if k != last]); s.pl[n] = i; q = (.15 + min(v, 6.) * .055) * s.rnd.uniform(.82, 1.12) * (1.5 if npc else 1.); s.play(f"{n}{i}", pos if npc else None, q, 1.6, 15.)
    def gesture(s, g, pos): n = GSND.get(g); n and s.play(n, pos, .55, 2.5, 20.)
    def shard(s, i): x = s.snd(f"shard_{i}"); v = s.g("music") * .95; s.solo = 6.; x is not None and s.m.play(x, v, v)
    solo = 0.
    def duck(s, on): s.isduck = bool(on)
    def music(s, n): s.want = n
    def song(s, ending): s.want = "end_" + ending
    def voice(s, cid, text, posfn, vol=1.):
        k = hashlib.md5(f"{cid}|{text}".encode()).hexdigest()[:12]; e = s.vi.get(k)
        if not e: return None
        x = s.m.load(os.path.join(DIR, "voice", k + ".ogg")); near = vol >= 1; v = Voice(s, None, e[0], e[1], posfn, vol, near); l, r = s._vpan(v); v.h = s.m.play(x, l, r); s.vs.append(v); return v
    def _vpan(s, v): p = np.asarray(v.posfn(), float); l, r = s.pan(p, 2.6 if v.near else 1.8, 60. if v.near else 18.); m = (l + r) / 2 if v.near else 0.; k = .55 if v.near else 0.; g = s.g("voice") * v.v * (1.15 if v.near else .8); return (l * (1 - k) + m * k) * g, (r * (1 - k) + m * k) * g

    # ------------------------------------------------------------ 每帧
    def _bed(s, n, l, r, dt, rate=3.):
        c = s.cur.setdefault(n, [0., 0.]); k = 1 - math.exp(-dt * rate); c[0] += (l - c[0]) * k; c[1] += (r - c[1]) * k; h = s.bed.get(n)
        if max(c) > .0015:
            if h is None: x = s.snd(n); h = s.bed[n] = s.m.play(x, c[0], c[1], True) if x is not None else None
            if h: h.vol(*c)
        elif h: h.stop(.05); s.bed[n] = None

    def _k(s, n, v, dt, rate=2.5): q = s.k.get(n, v); q += (v - q) * (1 - math.exp(-dt * rate)); s.k[n] = q; return q

    def update(s, dt, eye, fwd, st):
        s.t += dt; s.eye = np.asarray(eye, float); f = np.asarray(fwd, float); s.fwd = f; h = math.hypot(f[0], f[2]) or 1.; s.right = np.array([-f[2] / h, 0., f[0] / h]); mode, area, paused = st["mode"], st["area"], st["paused"]; amb = s.g("ambient") * (.32 if paused else 1.) * (.55 if mode == "ending" else 1.); s.dk += ((1. if s.isduck else 0.) - s.dk) * (1 - math.exp(-dt * 3)); s.solo = max(0., s.solo - dt); amb *= 1 - .42 * s.dk
        dip = st.get("dip", 99.); dip = 99. if dip is None else dip; cut = 0. if dip < 1.1 else min(1., (dip - 1.1) / 1.6); amb *= cut if dip < 3 else 1.
        rain = float(st["rain"]); under = s._k("under", 1. if st["under"] else 0., dt); inside = s._k("in", 1. if area in ("方圆便利", "老K义体诊所", "莫记当铺", "听雨面馆", "SUA INK", "周野改装", "蓝时酒吧") else 0., dt); roof = s._k("roof", 1. if st["roof"] and not st["under"] else 0., dt)
        a = GAIN["rain_open"] * min(1.3, rain) * (1 - .62 * roof - .20 * inside) * (1 - .93 * under) * amb; s._bed("rain_open", a, a, dt); a = GAIN["rain_roof"] * min(1.3, rain) * roof * (1 - .45 * inside) * amb; s._bed("rain_roof", a, a, dt); a = GAIN["city"] * (1 - .65 * inside) * (1 - .8 * under) * amb; s._bed("city", a, a, dt); a = GAIN["tunnel"] * under * amb; s._bed("tunnel", a, a, dt)
        bar = s._k("bar", 1. if area == "蓝时酒吧" else 0., dt, 1.6); nd = s._k("noodle", 1. if area == "听雨面馆" else 0., dt, 1.6)
        for n, (p, ref, far) in SPOT.items():
            l, r = s.pan(p, ref, far); w = GAIN[n] * amb * ((.16 + .84 * bar) if n in ("crowd", "mus_bar") else (.45 + .55 * nd) if n == "noodle" else 1.) * (1 - under); w *= (s.g("music") / max(s.g("ambient"), .05) if n == "mus_bar" else 1.); s._bed(n, l * w, r * w, dt, 5.)
        for n, P, ref, far in (("vent", s.vents, 1.2, 11.), ("neon", s.signs, 1.4, 9.)):
            if len(P): q = P[np.argmin(((P - s.eye) ** 2).sum(1))]; l, r = s.pan(q, ref, far); s._bed(n, l * GAIN[n] * amb * (1 - under * (n == "vent")), r * GAIN[n] * amb, dt, 4.)
        tu = st.get("train"); l, r = s.pan((-9.9, 19., tu), 16., 150.) if tu is not None else (0., 0.); w = GAIN["train"] * amb * (1 - .7 * under - .4 * inside * (1 - under)); s._bed("train", l * w, r * w, dt, 5.)
        s._cars(st["cars"], dt, amb * (1 - .85 * under) * (1 - .5 * inside))
        for e in st["events"]:
            if e[0] == "horn": s.play("horn", (e[1][0], 1., e[1][1]), .5, 6., 70.)
        s._feet(st["crowd"], st["info"], paused or mode == "title", rain)
        s.thun -= dt * (0 if paused else 1)
        if s.thun < 0: s.thun = s.rnd.uniform(38, 95); rain > .4 and s.play(f"thunder{s.rnd.randrange(2)}", None, s.rnd.uniform(.25, .5) * (1 - .8 * under) * s.vols["ambient"])
        s.one = [q for q in s.one if q[0].busy()]
        for h, p, v, ref, far in s.one: l, r = s.pan(p, ref, far); g = s.g("sfx") * v; h.vol(l * g, r * g)
        for v in s.vs: v.t += dt; v.h and v.h.vol(*s._vpan(v))
        s.vs = [v for v in s.vs if not v.done()]
        s._music(dt, mode, paused, bar, cut if dip < 3 else 1., under)

    def _music(s, dt, mode, paused, bar, cut, under):
        if s.want != s.mus:                                     # 先淡出旧曲，再切换
            s.mg = max(0., s.mg - dt * (1.3 if s.mus else 9.))
            if s.mg <= 0: s.mus = s.want; n = MUS.get(s.mus); s.m.music(os.path.join(DIR, n[0] + ".ogg") if n else None, n[2] if n else False)
        else: s.mg = min(1., s.mg + dt * .7)
        n = MUS.get(s.mus)
        if n: s.m.music_vol(min(1., n[1] * s.mg ** 1.5 * s.g("music") * (1 - .42 * s.dk) * (.55 if paused and mode != "title" else 1.) * (1 - .97 * bar if s.mus == "street" else 1.) * (1 - .35 * under) * (.18 if s.solo > 0 and s.mus == "street" else 1.) * cut))

    def _cars(s, cars, dt, amb):
        """最近三辆车各占一个循环声道；胎噪随车速，刹停时只剩电机声"""
        o = sorted((math.hypot(c.p[0] - s.eye[0], c.p[1] - s.eye[2]), id(c), c) for c in cars)[:3]; live = {c[1] for c in o}
        for k in list(s.cars):
            if k not in live: q = s.cars.pop(k); q[0] and q[0].stop(.25)
        for d, k, c in o:
            l, r = s.pan((c.p[0], .6, c.p[1]), 4., 46.); w = amb * (.10 + .075 * min(c.v, 11.)); q = s.cars.setdefault(k, [None, 0., 0.]); a = 1 - math.exp(-dt * 8); q[1] += (l * w - q[1]) * a; q[2] += (r * w - q[2]) * a
            if q[0] is None and max(q[1:]) > .003: q[0] = s.m.play(s.snd("car"), q[1], q[2], True)
            elif q[0]: q[0].vol(q[1], q[2])

    def _feet(s, crowd, info, off, rain):
        """NPC 落脚瞬间（摆动腿转为支撑）触发脚步声，只处理 11 米内的人"""
        r = crowd.rig; sw = r.sw >= 0; pr = s.st.get("sw"); s.st["sw"] = sw.copy()
        if pr is None or off or pr.shape != sw.shape: return
        hit = pr & ~sw & (r.speed > .3)[:, None]
        if not hit.any(): return
        d = np.linalg.norm(r.pos - s.eye, axis=1)
        for i, k in zip(*np.nonzero(hit)):
            if d[i] < 11 and i != getattr(crowd, "holo_i", -1): p = r.fp[i, k]; s.step(p, float(r.speed[i]), "tunnel" if p[1] < -1 else "wet" if rain > .3 and not any(min(z[1], z[3]) < p[0] < max(z[1], z[3]) and min(z[2], z[4]) < p[2] < max(z[2], z[4]) for z in info["zones"][:7]) else "in", True)

    def close(s): s.m.close()
