"""空间音频：环境床、点声源、脚步、车辆、配乐、人物语音。
Audio 只依赖一个很小的混音器接口（load/play/music），实时运行用 PgMix（SDL_mixer），离线录制与测试用 SoftMix（numpy 逐块混音，结果可写进视频）。"""

import json, math, os, random, hashlib
import numpy as np

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "audio")
SR = 44100


class NullAudio:
    """静音实现：无声卡或测试环境使用，接口与 Audio 相同"""

    def __getattr__(self, k):
        return lambda *a, **k: None


# ---------------------------------------------------------------- 混音后端
class PgHandle:
    """正在播放的一个 SDL 声道"""

    __slots__ = ("c", "s")

    def __init__(self, c, snd):
        self.c, self.s = c, snd

    def busy(self):
        return self.c.get_busy() and self.c.get_sound() is self.s

    def vol(self, l, r):
        self.busy() and self.c.set_volume(l, r)

    def stop(self, fade=0.0):
        self.busy() and (self.c.fadeout(int(fade * 1000)) if fade else self.c.stop())


class PgMix:
    """实时后端：SDL_mixer 声道 + 流式配乐"""

    def __init__(self):
        import pygame

        self.pg = pygame
        m = pygame.mixer
        if not m.get_init():
            m.init(SR, -16, 2, 1024)
        m.set_num_channels(48)

    def load(self, path):
        return self.pg.mixer.Sound(path)

    def dur(self, snd):
        return snd.get_length()

    def play(self, snd, l, r, loop=False):
        c = self.pg.mixer.find_channel()
        if c is None:
            return None
        c.set_volume(l, r)
        c.play(snd, -1 if loop else 0)
        c.set_volume(l, r)
        return PgHandle(c, snd)

    def music(self, path, loop):
        m = self.pg.mixer.music
        m.stop()
        if path:
            m.load(path)
            m.set_volume(0.0)
            m.play(-1 if loop else 0)

    def music_vol(self, v):
        self.pg.mixer.music.set_volume(v)

    def close(self):
        self.pg.mixer.quit()


class SoftHandle:
    """离线混音中的一个声音"""

    def __init__(self, x, l, r, loop):
        self.x, self.l, self.r, self.loop = x, l, r, loop
        self.pl, self.pr = l, r
        self.i = 0
        self.on = True
        self.fade = None

    def busy(self):
        return self.on

    def vol(self, l, r):
        self.l, self.r = l, r

    def stop(self, fade=0.0):
        if fade:
            self.fade = [fade, fade]
        else:
            self.on = False


class SoftMix:
    """离线后端：按帧时长混出 float32 立体声块"""

    def __init__(self):
        import pygame

        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        self.pg = pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init(SR, -16, 2, 1024)
        self.v = []
        self.m = None
        self.out = []
        self.rem = 0.0

    def load(self, path):
        return self.pg.sndarray.array(self.pg.mixer.Sound(path)).astype("f4") / 32768

    def dur(self, x):
        return len(x) / SR

    def play(self, x, l, r, loop=False):
        h = SoftHandle(x, l, r, loop)
        self.v.append(h)
        return h

    def music(self, path, loop):
        self.m and self.m.stop()
        self.m = self.play(self.load(path), 0.0, 0.0, loop) if path else None

    def music_vol(self, v):
        self.m and self.m.vol(v, v)

    def tick(self, dt):
        """推进 dt 秒并输出这一段的混音"""
        q = dt * SR + self.rem
        n = int(q)
        self.rem = q - n
        o = np.zeros((n, 2), "f4")
        for h in self.v:
            if h.loop:
                k = (h.i + np.arange(n)) % len(h.x)
                b = h.x[k]
                h.i = (h.i + n) % len(h.x)
            else:
                b = h.x[h.i : h.i + n]
                h.i += n
                h.on = h.on and h.i < len(h.x)
            m = len(b)
            u = (np.arange(m, dtype="f4") + 1) / max(n, 1)
            g = 1.0
            if h.fade:
                g = np.clip(h.fade[0] / h.fade[1] - u * dt / h.fade[1], 0, 1)
                h.fade[0] -= dt
                h.on = h.on and h.fade[0] > 0
            o[:m, 0] += b[:, 0] * (h.pl + (h.l - h.pl) * u) * g
            o[:m, 1] += b[:, 1] * (h.pr + (h.r - h.pr) * u) * g
            h.pl, h.pr = h.l, h.r
        self.v = [h for h in self.v if h.on]
        self.out.append(np.tanh(o * 0.95))
        return self.out[-1]

    def close(self):
        self.v = []


# ---------------------------------------------------------------- 语音句柄
class Voice:
    """一句正在播放的人物语音及其跟随位置"""

    def __init__(self, au, h, dur, env, posfn, vol, near):
        self.au, self.h, self.dur, self.env, self.posfn, self.v, self.near = au, h, dur, env, posfn, vol, near
        self.t = 0.0

    def done(self):
        return self.t >= self.dur or not self.h

    def stop(self, fade=0.08):
        self.h and self.h.stop(fade)
        self.t = self.dur

    def level(self):
        """当前响度 0..1，驱动口型"""
        k = self.t * 30
        i = int(k)
        e = self.env
        return 0.0 if i + 1 >= len(e) else (int(e[i], 36) + (int(e[i + 1], 36) - int(e[i], 36)) * (k - i)) / 35


# ---------------------------------------------------------------- 主类
GAIN = dict(
    rain_open=0.42,
    rain_roof=0.40,
    city=0.42,
    tunnel=0.55,
    noodle=0.55,
    crowd=0.62,
    mus_bar=0.85,
    holo=0.50,
    vent=0.30,
    neon=0.16,
    train=0.95,
)
SPOT = dict(
    noodle=((-52.3, 1.4, -15.3), 2.6, 17.0),
    crowd=((32.5, 1.6, 57.0), 5.0, 26.0),
    mus_bar=((37.0, 2.0, 58.9), 6.0, 36.0),
    holo=((36.0, 1.8, 26.0), 2.6, 21.0),
)
MUS = dict(
    title=("mus_title", 0.62, True),
    street=("mus_street", 0.34, True),
    end_return=("end_return", 0.85, False),
    end_air=("end_air", 0.85, False),
    end_sell=("end_sell", 0.8, False),
    end_duet=("end_duet", 0.85, False),
)
GSND = dict(scan="scan", holo="holo_on", device="holo_on", terminal="ui_open", arm="servo", arm_l="servo", give="glass")


class Audio:
    """空间音频总管：每帧按玩家与声源位置更新音量、声像与配乐"""

    def __init__(self, mix, lamps=(), signs=()):
        self.m = mix
        self.bank = {}
        self.vols = dict(master=0.9, music=0.7, sfx=0.9, voice=1.0, ambient=0.8)
        self.bed = {}
        self.cur = {}
        self.cars = {}
        self.one = []
        self.vs = []
        self.mus = None
        self.want = None
        self.mg = 0.0
        self.dk = 0.0
        self.isduck = False
        self.t = 0.0
        self.pl = {}
        self.rnd = random.Random(1)
        self.thun = 24.0
        self.eye = np.zeros(3)
        self.right = np.array([1.0, 0, 0])
        self.fwd = np.array([0, 0, -1.0])
        self.k = {}
        self.signs = np.array(signs, float).reshape(-1, 3)
        self.vents = np.array(lamps, float).reshape(-1, 3)
        self.st = {}
        p = os.path.join(DIR, "voice", "voice.json")
        self.vi = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

    def snd(self, n):
        if n not in self.bank:
            p = os.path.join(DIR, n + ".ogg")
            self.bank[n] = self.m.load(p) if os.path.exists(p) else None
        return self.bank[n]

    def volumes(self, d):
        self.vols = {k: float(d.get(k, v)) for k, v in self.vols.items()}

    def g(self, bus):
        return self.vols["master"] ** 1.5 * self.vols[bus] ** 1.5

    # ------------------------------------------------------------ 空间化
    def pan(self, pos, ref=2.0, far=30.0):
        """距离衰减 + 左右声像，身后略暗"""
        d = np.asarray(pos, float) - self.eye
        r = float(np.linalg.norm(d))
        a = ref / (ref + max(0.0, r - ref)) * max(0.0, 1 - (r / far) ** 2) if r < far else 0.0
        if r > 0.05:
            a *= 0.9 + 0.1 * float(d @ self.fwd) / r
        p = float(d @ self.right) / max(r, 0.6) * min(1.0, r / 1.2) * 0.82
        return a * math.sqrt(0.5 * (1 - p)) * 1.2, a * math.sqrt(0.5 * (1 + p)) * 1.2

    # ------------------------------------------------------------ 触发接口
    def ui(self, n):
        x = self.snd("ui_" + n)
        v = self.g("sfx") * (0.5 if n in ("move", "back") else 0.62)
        x is not None and self.m.play(x, v, v)

    def play(self, n, pos=None, vol=1.0, ref=2.4, far=34.0):
        x = self.snd(n)
        l, r = (vol, vol) if pos is None else [q * vol for q in self.pan(pos, ref, far)]
        if x is not None and max(l, r) > 0.004:
            v = self.g("sfx")
            h = self.m.play(x, l * v, r * v)
            h and pos is not None and self.one.append((h, np.array(pos, float), vol, ref, far))
            return h

    def step(self, pos, v, surf, npc=False):
        n = dict(tunnel="step_tun", wet="step_wet").get(surf, "step_in")
        c = 5 if surf == "wet" else 4
        last = self.pl.get(n, -1)
        i = self.rnd.choice([k for k in range(c) if k != last])
        self.pl[n] = i
        q = (0.15 + min(v, 6.0) * 0.055) * self.rnd.uniform(0.82, 1.12) * (1.5 if npc else 1.0)
        self.play(f"{n}{i}", pos if npc else None, q, 1.6, 15.0)

    def gesture(self, g, pos):
        n = GSND.get(g)
        n and self.play(n, pos, 0.55, 2.5, 20.0)

    def shard(self, i):
        x = self.snd(f"shard_{i}")
        v = self.g("music") * 0.95
        self.solo = 6.0
        x is not None and self.m.play(x, v, v)

    solo = 0.0

    def duck(self, on):
        self.isduck = bool(on)

    def music(self, n):
        self.want = n

    def song(self, ending):
        self.want = "end_" + ending

    def voice(self, cid, text, posfn, vol=1.0):
        k = hashlib.md5(f"{cid}|{text}".encode()).hexdigest()[:12]
        e = self.vi.get(k)
        if not e:
            return None
        x = self.m.load(os.path.join(DIR, "voice", k + ".ogg"))
        near = vol >= 1
        v = Voice(self, None, e[0], e[1], posfn, vol, near)
        l, r = self._vpan(v)
        v.h = self.m.play(x, l, r)
        self.vs.append(v)
        return v

    def _vpan(self, v):
        p = np.asarray(v.posfn(), float)
        l, r = self.pan(p, 2.6 if v.near else 1.8, 60.0 if v.near else 18.0)
        m = (l + r) / 2 if v.near else 0.0
        k = 0.55 if v.near else 0.0
        g = self.g("voice") * v.v * (1.15 if v.near else 0.8)
        return (l * (1 - k) + m * k) * g, (r * (1 - k) + m * k) * g

    # ------------------------------------------------------------ 每帧
    def _bed(self, n, l, r, dt, rate=3.0):
        c = self.cur.setdefault(n, [0.0, 0.0])
        k = 1 - math.exp(-dt * rate)
        c[0] += (l - c[0]) * k
        c[1] += (r - c[1]) * k
        h = self.bed.get(n)
        if max(c) > 0.0015:
            if h is None:
                x = self.snd(n)
                h = self.bed[n] = self.m.play(x, c[0], c[1], True) if x is not None else None
            if h:
                h.vol(*c)
        elif h:
            h.stop(0.05)
            self.bed[n] = None

    def _k(self, n, v, dt, rate=2.5):
        q = self.k.get(n, v)
        q += (v - q) * (1 - math.exp(-dt * rate))
        self.k[n] = q
        return q

    def update(self, dt, eye, fwd, st):
        self.t += dt
        self.eye = np.asarray(eye, float)
        f = np.asarray(fwd, float)
        self.fwd = f
        h = math.hypot(f[0], f[2]) or 1.0
        self.right = np.array([-f[2] / h, 0.0, f[0] / h])
        mode, area, paused = st["mode"], st["area"], st["paused"]
        amb = self.g("ambient") * (0.32 if paused else 1.0) * (0.55 if mode == "ending" else 1.0)
        self.dk += ((1.0 if self.isduck else 0.0) - self.dk) * (1 - math.exp(-dt * 3))
        self.solo = max(0.0, self.solo - dt)
        amb *= 1 - 0.42 * self.dk
        dip = st.get("dip", 99.0)
        dip = 99.0 if dip is None else dip
        cut = 0.0 if dip < 1.1 else min(1.0, (dip - 1.1) / 1.6)
        amb *= cut if dip < 3 else 1.0
        rain = float(st["rain"])
        under = self._k("under", 1.0 if st["under"] else 0.0, dt)
        inside = self._k(
            "in",
            1.0 if area in ("方圆便利", "老K义体诊所", "莫记当铺", "听雨面馆", "SUA INK", "周野改装", "蓝时酒吧") else 0.0,
            dt,
        )
        roof = self._k("roof", 1.0 if st["roof"] and not st["under"] else 0.0, dt)
        a = GAIN["rain_open"] * min(1.3, rain) * (1 - 0.62 * roof - 0.20 * inside) * (1 - 0.93 * under) * amb
        self._bed("rain_open", a, a, dt)
        a = GAIN["rain_roof"] * min(1.3, rain) * roof * (1 - 0.45 * inside) * amb
        self._bed("rain_roof", a, a, dt)
        a = GAIN["city"] * (1 - 0.65 * inside) * (1 - 0.8 * under) * amb
        self._bed("city", a, a, dt)
        a = GAIN["tunnel"] * under * amb
        self._bed("tunnel", a, a, dt)
        bar = self._k("bar", 1.0 if area == "蓝时酒吧" else 0.0, dt, 1.6)
        nd = self._k("noodle", 1.0 if area == "听雨面馆" else 0.0, dt, 1.6)
        for n, (p, ref, far) in SPOT.items():
            l, r = self.pan(p, ref, far)
            w = (
                GAIN[n]
                * amb
                * ((0.16 + 0.84 * bar) if n in ("crowd", "mus_bar") else (0.45 + 0.55 * nd) if n == "noodle" else 1.0)
                * (1 - under)
            )
            w *= self.g("music") / max(self.g("ambient"), 0.05) if n == "mus_bar" else 1.0
            self._bed(n, l * w, r * w, dt, 5.0)
        for n, P, ref, far in (("vent", self.vents, 1.2, 11.0), ("neon", self.signs, 1.4, 9.0)):
            if len(P):
                q = P[np.argmin(((P - self.eye) ** 2).sum(1))]
                l, r = self.pan(q, ref, far)
                self._bed(n, l * GAIN[n] * amb * (1 - under * (n == "vent")), r * GAIN[n] * amb, dt, 4.0)
        tu = st.get("train")
        l, r = self.pan((-9.9, 19.0, tu), 16.0, 150.0) if tu is not None else (0.0, 0.0)
        w = GAIN["train"] * amb * (1 - 0.7 * under - 0.4 * inside * (1 - under))
        self._bed("train", l * w, r * w, dt, 5.0)
        self._cars(st["cars"], dt, amb * (1 - 0.85 * under) * (1 - 0.5 * inside))
        for e in st["events"]:
            if e[0] == "horn":
                self.play("horn", (e[1][0], 1.0, e[1][1]), 0.5, 6.0, 70.0)
        self._feet(st["crowd"], st["info"], paused or mode == "title", rain)
        self.thun -= dt * (0 if paused else 1)
        if self.thun < 0:
            self.thun = self.rnd.uniform(38, 95)
            rain > 0.4 and self.play(
                f"thunder{self.rnd.randrange(2)}", None, self.rnd.uniform(0.25, 0.5) * (1 - 0.8 * under) * self.vols["ambient"]
            )
        self.one = [q for q in self.one if q[0].busy()]
        for h, p, v, ref, far in self.one:
            l, r = self.pan(p, ref, far)
            g = self.g("sfx") * v
            h.vol(l * g, r * g)
        for v in self.vs:
            v.t += dt
            v.h and v.h.vol(*self._vpan(v))
        self.vs = [v for v in self.vs if not v.done()]
        self._music(dt, mode, paused, bar, cut if dip < 3 else 1.0, under)

    def _music(self, dt, mode, paused, bar, cut, under):
        if self.want != self.mus:  # 先淡出旧曲，再切换
            self.mg = max(0.0, self.mg - dt * (1.3 if self.mus else 9.0))
            if self.mg <= 0:
                self.mus = self.want
                n = MUS.get(self.mus)
                self.m.music(os.path.join(DIR, n[0] + ".ogg") if n else None, n[2] if n else False)
        else:
            self.mg = min(1.0, self.mg + dt * 0.7)
        n = MUS.get(self.mus)
        if n:
            self.m.music_vol(
                min(
                    1.0,
                    n[1]
                    * self.mg**1.5
                    * self.g("music")
                    * (1 - 0.42 * self.dk)
                    * (0.55 if paused and mode != "title" else 1.0)
                    * (1 - 0.97 * bar if self.mus == "street" else 1.0)
                    * (1 - 0.35 * under)
                    * (0.18 if self.solo > 0 and self.mus == "street" else 1.0)
                    * cut,
                )
            )

    def _cars(self, cars, dt, amb):
        """最近三辆车各占一个循环声道；胎噪随车速，刹停时只剩电机声"""
        o = sorted((math.hypot(c.p[0] - self.eye[0], c.p[1] - self.eye[2]), id(c), c) for c in cars)[:3]
        live = {c[1] for c in o}
        for k in list(self.cars):
            if k not in live:
                q = self.cars.pop(k)
                q[0] and q[0].stop(0.25)
        for d, k, c in o:
            l, r = self.pan((c.p[0], 0.6, c.p[1]), 4.0, 46.0)
            w = amb * (0.10 + 0.075 * min(c.v, 11.0))
            q = self.cars.setdefault(k, [None, 0.0, 0.0])
            a = 1 - math.exp(-dt * 8)
            q[1] += (l * w - q[1]) * a
            q[2] += (r * w - q[2]) * a
            if q[0] is None and max(q[1:]) > 0.003:
                q[0] = self.m.play(self.snd("car"), q[1], q[2], True)
            elif q[0]:
                q[0].vol(q[1], q[2])

    def _feet(self, crowd, info, off, rain):
        """NPC 落脚瞬间（摆动腿转为支撑）触发脚步声，只处理 11 米内的人"""
        r = crowd.rig
        sw = r.sw >= 0
        pr = self.st.get("sw")
        self.st["sw"] = sw.copy()
        if pr is None or off or pr.shape != sw.shape:
            return
        hit = pr & ~sw & (r.speed > 0.3)[:, None]
        if not hit.any():
            return
        d = np.linalg.norm(r.pos - self.eye, axis=1)
        for i, k in zip(*np.nonzero(hit)):
            if d[i] < 11 and i != getattr(crowd, "holo_i", -1):
                p = r.fp[i, k]
                self.step(
                    p,
                    float(r.speed[i]),
                    (
                        "tunnel"
                        if p[1] < -1
                        else (
                            "wet"
                            if rain > 0.3
                            and not any(
                                min(z[1], z[3]) < p[0] < max(z[1], z[3]) and min(z[2], z[4]) < p[2] < max(z[2], z[4])
                                for z in info["zones"][:7]
                            )
                            else "in"
                        )
                    ),
                    True,
                )

    def close(self):
        self.m.close()
