"""环境声、音效与配乐（开发期工具）：全部由 numpy/scipy 程序合成，写入 assets/audio/*.ogg。
用法：python tools/build_audio.py amb | sfx | music [曲名...] | song"""

import os, subprocess, sys
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "assets", "audio")
os.makedirs(OUT, exist_ok=True)
SR = 44100
R = np.random.default_rng(2091)
TAU = 2 * np.pi
hz = lambda m: 440.0 * 2 ** ((m - 69) / 12.0)


# ---------------------------------------------------------------- 工具
def save(name, x, q=2, peak=0.89):
    x = np.asarray(x, float)
    x = x if x.ndim == 2 else x[:, None]
    m = np.abs(x).max()
    x = x * (peak / m if peak else 1) if m > 0 else x
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            str(x.shape[1]),
            "-i",
            "-",
            "-c:a",
            "libvorbis",
            "-q:a",
            str(q),
            os.path.join(OUT, name + ".ogg"),
        ],
        input=x.astype("f4").tobytes(),
    )
    print(name, f"{len(x) / SR:.1f}s", os.path.getsize(os.path.join(OUT, name + ".ogg")) // 1024, "KB", flush=True)
    return p


def noise(n, lo, hi, tilt=0.0):
    """循环无缝噪声：频域整形，首尾自然相接"""
    F = np.fft.rfftfreq(n, 1 / SR)
    S = R.normal(size=len(F)) + 1j * R.normal(size=len(F))
    f = np.maximum(F, 1)
    S *= (1 / (1 + (lo / f) ** 6)) * (1 / (1 + (f / hi) ** 6)) * f**tilt
    x = np.fft.irfft(S, n)
    return x / np.abs(x).std()


def lp(x, f, o=2):
    return sosfilt(butter(o, min(f, SR * 0.45), "low", fs=SR, output="sos"), x, axis=0)


def hp(x, f, o=2):
    return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x, axis=0)


def bp(x, a, b, o=2):
    return sosfilt(butter(o, (a, min(b, SR * 0.45)), "band", fs=SR, output="sos"), x, axis=0)


def T(d):
    return np.arange(int(d * SR)) / SR


def env(n, a, r, s=1.0):
    e = np.ones(n) * s
    k = max(1, int(a * SR))
    j = max(1, int(r * SR))
    e[:k] *= np.linspace(0, 1, k)[:n] if k <= n else np.linspace(0, 1, k)[:n]
    e[-j:] *= np.linspace(1, 0, j)[-n:] if j <= n else np.linspace(1, 0, j)[-n:]
    return e


def add(dst, x, t, g=1.0, pan=0.0):
    """叠加到立体声轨"""
    i = int(t * SR)
    x = x if x.ndim == 2 else np.stack([x * np.sqrt(0.5 * (1 - pan)), x * np.sqrt(0.5 * (1 + pan))], 1) * 1.2
    j = min(len(dst), i + len(x))
    if j > i >= 0:
        dst[i:j] += x[: j - i] * g


def ir(d=2.2, damp=4200.0, pre=0.018, seed=5):
    r = np.random.default_rng(seed)
    n = int(d * SR)
    t = np.arange(n) / SR
    x = r.normal(size=(n, 2)) * np.exp(-t * 6.9 / d)[:, None]
    x = lp(x, damp, 1)
    x[: int(pre * SR)] = 0
    e = r.integers(int(0.01 * SR), int(0.09 * SR), 14)
    for k in e:
        x[k] += r.normal(size=2) * 6 * np.exp(-k / SR * 12)
    return x / np.sqrt((x**2).sum(0))


def rev(x, d=2.2, wet=0.3, damp=4200.0, tail=True):
    x = x if x.ndim == 2 else np.stack([x, x], 1)
    h = ir(d, damp)
    y = np.stack([fftconvolve(x[:, k], h[:, k]) for k in (0, 1)], 1)
    o = np.zeros_like(y)
    o[: len(x)] = x
    o = o + y * wet
    return o if tail else o[: len(x)]


def loopify(x, n):
    """把尾音折回开头，做成无缝循环"""
    o = x[:n].copy()
    k = len(x) - n
    if k > 0:
        o[:k] += x[n : n + k][:n]
    return o


def drops(n, rate, f0, f1, d0, d1, g=1.0, st=True):
    """随机水滴：短促下滑正弦 + 点击"""
    o = np.zeros((n, 2))
    m = R.poisson(rate * n / SR)
    for _ in range(m):
        d = R.uniform(d0, d1)
        t = T(d)
        f = np.exp(R.uniform(np.log(f0), np.log(f1)))
        s = np.sin(TAU * (f * t + f * 0.35 * t * t / d)) * np.exp(-t * 6 / d) * R.uniform(0.1, 1) ** 2
        i = R.integers(0, n)
        p = R.uniform(-0.9, 0.9) if st else 0
        ix = (i + np.arange(len(s))) % n
        o[ix, 0] += s * np.sqrt(0.5 * (1 - p))
        o[ix, 1] += s * np.sqrt(0.5 * (1 + p))
    return o * g


# ---------------------------------------------------------------- 环境循环
def amb():
    n = 9 * SR
    st = lambda *a: np.stack([noise(n, *a), noise(n, *a)], 1)
    sw = 1 + 0.16 * np.sin(TAU * np.arange(n) / n * 2)[:, None]
    save(
        "rain_open",
        (st(500, 9000, -0.42) * 0.8 + st(120, 700, -0.3) * 0.35) * sw
        + drops(n, 260, 1800, 6500, 0.004, 0.016, 3.2)
        + drops(n, 26, 500, 1500, 0.02, 0.05, 1.4),
        2,
    )
    save(
        "rain_roof",
        st(150, 1300, -0.5) * 1.0 + drops(n, 150, 260, 1100, 0.012, 0.05, 3.4) + drops(n, 14, 180, 420, 0.04, 0.09, 2.2),
        1,
    )
    n = 16 * SR
    t = np.arange(n) / SR
    sw = lambda k, p: 0.6 + 0.4 * np.sin(TAU * k * np.arange(n) / n + p)
    x = np.stack([noise(n, 28, 190, -0.5) * sw(1, k) + noise(n, 200, 900, -0.8) * 0.30 * sw(2, k + 1) for k in (0, 1.4)], 1)
    for k, f in enumerate((55, 82.5, 110, 146.8)):
        q = round(f * 16) / 16
        x += (np.sin(TAU * q * t + k) * sw(1 + k % 3, k))[:, None] * 0.16
    for a in (3.1, 9.4):
        d = T(2.2)
        h = np.sin(TAU * 311 * d) * 0.5 + np.sin(TAU * 370 * d) * 0.4
        add(x, lp(rev(lp(h * env(len(d), 0.08, 0.5), 900), 2.6, 0.9, 900), 700), a, 0.16, R.uniform(-0.8, 0.8))
    save("city", x[:n], 1)
    n = 12 * SR
    x = np.stack([noise(n, 60, 320, -0.4), noise(n, 60, 320, -0.4)], 1) * 0.35 + drops(n, 2.2, 700, 2100, 0.03, 0.08, 3.0)
    save("tunnel", loopify(rev(x, 3.2, 0.8, 3200), n), 1)
    n = 4 * SR
    t = np.arange(n) / SR
    x = sum(np.sin(TAU * 100 * k * t + k * k) / k**0.8 for k in range(1, 26)) * (1 + 0.1 * noise(n, 2, 14))
    x = hp(np.tile(x, 2), 160)[n:]
    c = np.zeros(n)
    i = R.integers(0, n - 600, 26)
    [
        c.__setitem__(slice(k, k + 400), c[k : k + 400] + R.normal(size=400) * np.exp(-np.arange(400) / 60) * R.uniform(1, 5))
        for k in i
    ]
    save("neon", x * 0.5 + hp(c, 1500) * 0.8, 0)
    n = 3 * SR
    t = np.arange(n) / SR
    x = sum(
        np.sin(TAU * f * t + 1.5 * np.sin(TAU * 7 * t)) * a
        for f, a in ((92, 0.8), (184, 0.6), (368, 0.35), (1104, 0.10), (1472, 0.07))
    ) * 0.8 + noise(n, 500, 5200, -0.35) * 0.75 * (1 + 0.15 * np.sin(TAU * 9 * t))
    save("car", x, 0)
    n = 4 * SR
    t = np.arange(n) / SR
    x = (
        noise(n, 40, 420, -0.3) * 0.9
        + noise(n, 900, 3800, -0.3) * 0.3 * (1 + 0.5 * np.sin(TAU * 6 * t))
        + sum(np.sin(TAU * f * t) * a for f, a in ((70, 0.8), (435, 0.22), (870, 0.10)))
    )
    save("train", x, 1)
    n = 5 * SR
    t = np.arange(n) / SR
    save(
        "vent",
        noise(n, 90, 2200, -0.55) * (1 + 0.12 * np.sin(TAU * 12 * t))
        + np.sin(TAU * 60 * t) * 0.5
        + noise(n, 2500, 9000, -0.4) * 0.18 * (1 + 0.5 * np.sin(TAU * t / 5 * 2)),
        0,
    )
    n = 8 * SR
    x = np.stack([noise(n, 1400, 9000, -0.3) * 0.22 + noise(n, 100, 500, -0.4) * 0.35] * 2, 1) + drops(
        n, 34, 140, 420, 0.03, 0.09, 1.8
    )
    for _ in range(9):
        t = T(0.5)
        f = R.uniform(1500, 3400)
        add(
            x,
            sum(np.sin(TAU * f * m * t) * np.exp(-t * (14 + 9 * m)) / m for m in (1, 2.76, 5.4)),
            R.uniform(0, 7.2),
            0.8,
            R.uniform(-0.8, 0.8),
        )
    save("noodle", x, 1)
    n = 8 * SR
    t = np.arange(n) / SR
    x = np.zeros((n, 2))
    nt = (50, 57, 62, 65, 69, 76)
    for k, m in enumerate(nt):
        f = round(hz(m) * 8) / 8
        a = 0.5 + 0.5 * np.sin(TAU * (k % 3 + 1) * t / 8 + k)
        x[:, 0] += np.sin(TAU * f * t + 2 * np.sin(TAU * t / 4)) * a
        x[:, 1] += np.sin(TAU * f * t + 2 * np.sin(TAU * t / 4 + 1.6)) * (1.2 - a)
    save(
        "holo",
        x + np.stack([noise(n, 3500, 9000, -0.2), noise(n, 3500, 9000, -0.2)], 1) * 0.16 * (1 + np.sin(TAU * t))[:, None],
        1,
    )


def crowd():
    """酒吧人声：把台词干声变调、低通后随机叠放"""
    import glob

    F = sorted(glob.glob(os.path.join(os.environ["VOICE_CACHE"], "[0-9a-f]*.npy")))[:160]
    n = 14 * SR
    x = np.zeros((n + 9 * SR, 2))
    for k in range(46):
        a = np.load(F[R.integers(len(F))])
        s = R.uniform(0.62, 1.05)
        a = np.interp(np.arange(0, len(a), s), np.arange(len(a)), a)
        a = lp(a, R.uniform(700, 2200))
        a /= np.abs(a).max() + 1e-6
        add(x, a[: 8 * SR], R.uniform(0, 14), R.uniform(0.15, 0.6), R.uniform(-0.9, 0.9))
    for _ in range(12):
        t = T(0.4)
        f = R.uniform(2200, 4200)
        add(
            x,
            sum(np.sin(TAU * f * m * t) * np.exp(-t * 16 * m) / m for m in (1, 2.4)),
            R.uniform(0, 14),
            0.12,
            R.uniform(-0.8, 0.8),
        )
    save("crowd", loopify(rev(x, 1.1, 0.5, 2600), n), 1)


# ---------------------------------------------------------------- 单次音效
def tone(f, d, a=0.004, r=None, k=(1,), dec=6.0):
    t = T(d)
    return sum(np.sin(TAU * f * m * t) / (i + 1) for i, m in enumerate(k)) * np.exp(-t * dec / d) * env(len(t), a, r or d * 0.3)


def sweep(f0, f1, d, dec=3.0):
    t = T(d)
    return np.sin(TAU * (f0 * t + (f1 - f0) * t * t / d / 2)) * np.exp(-t * dec / d) * env(len(t), 0.003, d * 0.2)


def sfx():
    def step(wet, tun, k):
        n = int(0.34 * SR)
        t = np.arange(n) / SR
        x = R.normal(size=n)
        h = bp(x, 90, 420) * np.exp(-t * 48) * 2.2
        s = bp(x, 1200, 5200) * np.exp(-t * 60) * 0.5
        o = h + s
        o[int(0.055 * SR) :] += (bp(R.normal(size=n), 300, 1800) * np.exp(-t * 55))[: n - int(0.055 * SR)] * 0.55
        if wet:
            o += (
                bp(R.normal(size=n), 1500, 8000) * np.exp(-t * 20) * (1 - np.exp(-t * 200)) * 0.9
                + drops(n, 60, 700, 2600, 0.01, 0.03, 0.9, False)[:, 0]
            )
        return rev(o, 1.6, 0.7, 3000) if tun else o

    for k in range(5):
        save(f"step_wet{k}", step(True, False, k), 0, 0.8)
    for k in range(4):
        save(f"step_in{k}", step(False, False, k), 0, 0.8)
        save(f"step_tun{k}", step(True, True, k), 0, 0.8)
    U = dict(
        move=tone(1320, 0.05, k=(1, 2)) * 0.5,
        select=np.concatenate([tone(880, 0.06, k=(1, 2, 3)), tone(1760, 0.14, k=(1, 2, 3))]),
        back=np.concatenate([tone(990, 0.05, k=(1, 2)), tone(660, 0.12, k=(1, 2))]),
        open=sweep(300, 1500, 0.22) + 0.35 * hp(R.normal(size=int(0.22 * SR)), 4000) * np.exp(-T(0.22) * 18),
        clue=np.concatenate([tone(m, 0.11, k=(1, 2)) for m in (1175, 1397, 1760)]),
        talk=sweep(180, 90, 0.5, 4) + 0.25 * sweep(1800, 2600, 0.5, 9),
    )
    for k, v in U.items():
        save("ui_" + k, rev(v, 0.9, 0.22), 1, 0.7)
    x = np.zeros((int(2.6 * SR), 2))
    [add(x, tone(hz(m), 1.2, k=(1, 2, 3.01)), 0.10 * i, 0.5, (-0.4, 0.4)[i % 2]) for i, m in enumerate((62, 69, 74, 77))]
    save("ui_quest", rev(x, 2.0, 0.4), 1, 0.75)
    x = np.zeros((int(3 * SR), 2))
    [add(x, tone(hz(m), 1.8, k=(1, 2, 3.01)), 0.12 * i, 0.5, (-0.5, 0.5)[i % 2]) for i, m in enumerate((62, 65, 69, 74, 81))]
    save("ui_done", rev(x, 2.4, 0.5), 1, 0.75)
    n = int(1.5 * SR)
    x = np.zeros(n)
    t = T(0.25)
    for a, g in ((0.05, 0.6), (0.62, 1.0), (0.72, 0.7), (0.84, 0.45)):
        i = int(a * SR)
        q = (bp(R.normal(size=len(t)), 120, 900) * np.exp(-t * 30) + np.sin(TAU * 140 * t) * np.exp(-t * 26)) * g
        x[i : i + len(q)] += q
    x[: int(0.6 * SR)] += np.sin(TAU * 100 * T(0.6)) * 0.16 * env(int(0.6 * SR), 0.05, 0.1)
    save("vend", rev(x, 0.5, 0.2), 1)
    x = np.concatenate(
        [
            tone(440, 0.5, k=(1, 1.1), dec=0.6) * 0.5,
            np.zeros(int(0.2 * SR)),
            bp(R.normal(size=int(1.6 * SR)), 500, 2600) * 0.12 * env(int(1.6 * SR), 0.1, 0.5),
        ]
    )
    save("phone", bp(x, 350, 3000), 0, 0.7)
    t = T(0.3)
    save("bump", bp(R.normal(size=len(t)), 80, 700) * np.exp(-t * 26) + np.sin(TAU * 85 * t) * np.exp(-t * 20), 0)
    t = T(3.4)
    x = np.sin(TAU * (70 * t - 9 * t * t)) * np.exp(-t * 1.6) * 1.2 + bp(R.normal(size=len(t)), 60, 400) * np.exp(-t * 2.4) * 0.5
    x[: int(0.05 * SR)] += R.normal(size=int(0.05 * SR)) * 1.0
    y = (
        sum(np.sin(TAU * f * t) for f in (100, 200, 300, 400))
        * 0.25
        * np.clip((t - 0.9) * 3, 0, 1)
        * np.exp(-np.clip(t - 1.2, 0, 9) * 2)
    )
    save("dip", rev(x + y, 3.0, 0.5), 2)
    for k in range(2):
        t = T(7.0)
        x = noise(len(t), 22, 260, -0.9) * (
            np.exp(-t * 0.6) * (1 - np.exp(-t * 3)) * (1 + 0.7 * lp(R.normal(size=len(t)), 5) * 40)
        )
        save(f"thunder{k}", rev(lp(x, 300 + 200 * k), 4.0, 0.8, 700), 1)
    t = T(0.62)
    save(
        "horn",
        rev(lp(np.sign(np.sin(TAU * 370 * t)) + np.sign(np.sin(TAU * 466 * t)), 1900) * env(len(t), 0.015, 0.08), 1.6, 0.4),
        0,
    )
    n = int(0.8 * SR)
    t = T(0.8)
    x = np.zeros(n)
    [
        x.__setitem__(slice(i, i + 900), x[i : i + 900] + R.normal(size=900) * np.exp(-np.arange(900) / 130))
        for i in R.integers(0, n - 1000, 22)
    ]
    save("spark", hp(x, 1800), 0)
    t = T(1.1)
    save(
        "scan",
        rev(
            (np.sin(TAU * (900 * t + 300 * np.sin(TAU * 1.8 * t) / TAU / 1.8)) * 0.5 + np.sin(TAU * 2700 * t) * 0.12)
            * env(len(t), 0.08, 0.3),
            0.8,
            0.3,
        ),
        0,
        0.6,
    )
    save("holo_on", rev(sweep(500, 2400, 0.45) + 0.4 * sweep(1000, 4800, 0.45), 1.2, 0.4), 0, 0.6)
    t = T(0.55)
    f = 240 + 160 * np.sin(TAU * 1.6 * t)
    save(
        "servo",
        lp(np.sign(np.sin(TAU * np.cumsum(f) / SR)) * 0.5 + noise(len(t), 800, 4000) * 0.12, 2600) * env(len(t), 0.04, 0.12),
        0,
        0.6,
    )
    t = T(0.9)
    save("glass", rev(sum(np.sin(TAU * 2350 * m * t) * np.exp(-t * 7 * m) / m for m in (1, 2.32, 4.25)), 1.0, 0.25), 0, 0.6)
    x = np.zeros((int(1.6 * SR), 2))
    [add(x, tone(f, 0.9, k=(1, 2, 3)), 0.16 * i, 0.5) for i, f in enumerate((1318, 1047))]
    save("door", rev(x, 1.2, 0.3), 0, 0.6)


# ---------------------------------------------------------------- 乐器
def pad(ns, d, cut=1300, a=1.2, r=1.6, det=0.006):
    n = int((d + r) * SR)
    t = np.arange(n) / SR
    o = np.zeros((n, 2))
    for m in ns:
        for k, (dt, p) in enumerate(((-det, -0.8), (0, 0), (det, 0.8))):
            f = hz(m) * (1 + dt)
            s = 2 * ((f * t + k * 0.37 + m * 0.11) % 1) - 1
            o[:, 0] += s * (1 - p) * 0.5
            o[:, 1] += s * (1 + p) * 0.5
    e = np.clip(t / a, 0, 1) * np.clip((d + r - t) / r, 0, 1)
    lfo = 1 + 0.25 * np.sin(TAU * t * 0.13)
    return lp(o, cut, 2) * (e * lfo)[:, None] / len(ns) * 0.8


def ep(m, d, v=0.7):
    t = T(d + 0.8)
    f = hz(m)
    i = np.exp(-t * 3.2) * 2.2 * v
    x = np.sin(TAU * f * t + i * np.sin(TAU * f * t)) * np.exp(-t * 1.5) + 0.22 * np.sin(TAU * f * 14 * t) * np.exp(-t * 18) * v
    return x * env(len(t), 0.003, 0.7) * v


def bass(m, d, v=0.8):
    t = T(d)
    f = hz(m)
    return np.tanh((np.sin(TAU * f * t) + 0.35 * np.sin(TAU * 2 * f * t) * np.exp(-t * 4)) * 1.5) * env(len(t), 0.008, 0.08) * v


def pluck(m, d=0.5, cut=2200):
    t = T(d)
    f = hz(m)
    return lp(2 * ((f * t) % 1) - 1 + 0.6 * (2 * ((f * 1.004 * t) % 1) - 1), cut, 2) * np.exp(-t * 9) * env(len(t), 0.002, 0.05)


def kick():
    t = T(0.42)
    return np.sin(TAU * (46 * t + 34 * (1 - np.exp(-t * 26)) / 26 * 4)) * np.exp(-t * 9) + np.exp(-t * 300) * 0.4


def snare():
    t = T(0.5)
    return rev(
        bp(R.normal(size=len(t)), 700, 6500) * np.exp(-t * 17) * 0.8 + np.sin(TAU * 188 * t) * np.exp(-t * 22) * 0.6,
        0.9,
        0.8,
        5000,
        True,
    )[: int(0.6 * SR)]


def hat(o=False):
    t = T(0.24 if o else 0.07)
    return hp(R.normal(size=len(t)), 7000) * np.exp(-t * (14 if o else 60)) * 0.5


def sax(m, d, v=0.8, slide=0.0):
    """气声 + 锯齿共振峰 + 迟到颤音"""
    t = T(d + 0.12)
    f = hz(m) * 2 ** ((slide * np.exp(-t * 22) + 0.22 * np.sin(TAU * 5.1 * t) * np.clip((t - 0.28) * 2.6, 0, 1)) / 12)
    ph = np.cumsum(f) / SR
    s = 2 * (ph % 1) - 1 + 0.5 * np.sign(np.sin(TAU * ph)) * 0.4
    x = bp(s, 260, 900) * 1.2 + bp(s, 1100, 1700) * 0.7 + lp(s, 500) * 0.5 + bp(R.normal(size=len(t)), 1500, 5000) * 0.045
    g = (
        np.clip(t / 0.05, 0, 1)
        * np.clip((d + 0.12 - t) / 0.12, 0, 1)
        * (1 + 0.12 * np.sin(TAU * 5.1 * t) * np.clip((t - 0.3) * 2, 0, 1))
    )
    return np.tanh(x * g * 1.1) * v


CH = dict(
    Dm=(50, 57, 62, 65, 69),
    Bb=(46, 53, 58, 62, 69),
    F=(41, 53, 57, 60, 69),
    C=(48, 52, 55, 60, 67),
    Am=(45, 52, 57, 60, 67),
    Gm=(43, 50, 58, 62, 65),
    A=(45, 52, 57, 61, 67),
    D=(38, 57, 62, 64, 69),
)
ROOTS = dict(Dm=38, Bb=34, F=41, C=36, Am=33, Gm=31, A=33, D=38)


def bed(prog, bpm, bars_each=1, drums=True, arp=True, cut=1300, crackle=True, lead=None, dens=1.0):
    """通用伴奏：和弦序列 → 立体声混音（带尾音）"""
    B = 60 / bpm
    bar = 4 * B
    L = len(prog) * bar * bars_each
    o = np.zeros((int((L + 5) * SR), 2))
    dry = np.zeros_like(o)
    K, S, H, HO = kick(), snare(), hat(), hat(True)
    for i, c in enumerate(prog):
        t0 = i * bar * bars_each
        ns = CH[c]
        add(o, pad(ns[1:], bar * bars_each, cut * (1 + 0.3 * np.sin(i * 0.9))), t0, 0.32)
        for b in range(bars_each):
            u = t0 + b * bar
            [
                add(dry, bass(ROOTS[c] + (12 if q[2] else 0), q[1] * B), u + q[0] * B, 0.42)
                for q in ((0, 1.4, 0), (1.5, 0.45, 0), (2.5, 1.2, 1 if (i + b) % 4 == 3 else 0))
            ]
            if drums and (i + b * 0.5) >= min(2, len(prog) / 8):
                [add(dry, K, u + q * B, 0.62) for q in ((0, 2.5) if i % 2 else (0, 1.75, 2.5))]
                [add(dry, S, u + q * B, 0.26) for q in (1, 3)]
                [
                    add(dry, HO if q == 7 else H, u + q * B / 2 + (0.02 if q % 2 else 0), 0.10 * (1 if q % 2 else 0.6), 0.35)
                    for q in range(8)
                ]
            if arp:
                for q in range(16):
                    if R.random() < 0.62 * dens:
                        m = ns[1 + (q * 3 + i) % 4] + (12 if q % 5 == 2 else 0) + 12
                        add(o, pluck(m, 0.4, 1500 + 700 * np.sin(q + i)), u + q * B / 4, 0.10, np.sin(q * 1.7) * 0.8)
            if lead:
                lead(o, dry, u, c, i, b, B)
    o = o + np.roll(o, int(0.75 * B * SR), 0) * np.array([0.30, 0.22])
    m = rev(o, 2.8, 0.34, 3600, False) + rev(dry, 1.0, 0.06, 5000, False)
    if crackle:
        n = len(m)
        c = np.zeros(n)
        ix = R.integers(0, n, int(n / SR * 9))
        c[ix] = R.normal(size=len(ix)) * 1.2
        m += (bp(c, 1200, 7000) * 0.9 + noise(n, 400, 6000, -0.4) * 0.0035)[:, None]
    return m, L


def master(x):
    x = hp(x, 28, 2)
    x = x / (np.sqrt((x**2).mean()) * 5.2)
    return np.tanh(x * 1.15) * 0.86


def music(names):
    if "title" in names:

        def ld(o, d, u, c, i, b, B):
            if i % 2 == 0:
                [
                    add(o, ep(m, 2.2, 0.6), u + q * B, 0.30, p)
                    for m, q, p in ((CH[c][4] + 12, 0.5, -0.3), (CH[c][3] + 12, 1.5, 0.3), (CH[c][2] + 12, 2.75, 0.0))
                ]

        m, L = bed(["Dm", "Dm", "Bb", "Bb", "F", "C", "Dm", "A"] * 2, 60, 1, False, True, 1000, True, ld, 0.7)
        save("mus_title", master(loopify(m, int(L * SR))), 3, None)
    if "street" in names:
        S = (
            [(74, 0.5, 1.0), (72, 1.5, 0.5), (69, 2.0, 1.5)],
            [(65, 1.0, 1.0), (67, 2.0, 0.5), (69, 2.5, 1.3)],
            [],
            [(72, 0.0, 0.8), (74, 1.0, 0.5), (77, 1.5, 2.2)],
            [],
            [(69, 0.5, 0.8), (67, 1.5, 0.5), (65, 2.0, 1.8)],
            [],
            [],
        )

        def ld(o, d, u, c, i, b, B):
            if i >= 8:
                [add(o, ep(m, L_ * B + 0.5, 0.55), u + q * B, 0.26, 0.2 * (-1) ** k) for k, (m, q, L_) in enumerate(S[i % 8])]

        m, L = bed(["Dm", "Bb", "F", "C", "Dm", "Bb", "Gm", "A"] * 4, 78, 1, True, True, 1150, True, ld, 0.55)
        save("mus_street", master(loopify(m, int(L * SR))), 3, None)
    if "bar" in names:
        P = ["Dm", "Gm", "C", "F", "Bb", "Gm", "A", "Dm"] * 2
        N = [
            [(69, 0, 1.5), (72, 1.5, 0.5), (74, 2, 1.8)],
            [(70, 0.5, 0.5), (69, 1, 0.5), (67, 1.5, 2.2)],
            [(64, 0, 0.5), (67, 0.5, 0.5), (72, 1, 2.5)],
            [(69, 0, 3.0)],
            [(74, 0.5, 0.5), (77, 1, 1.5), (74, 2.5, 1.2)],
            [(70, 0, 1.0), (67, 1, 2.4)],
            [(73, 0.5, 1.0), (69, 1.5, 0.5), (67, 2, 1.8)],
            [(65, 0, 3.2)],
        ]

        def ld(o, d, u, c, i, b, B):
            [add(o, ep(m, 1.2, 0.5), u + (q + 0.04 * k) * B, 0.16, 0.3) for q in (0.66, 2.5) for k, m in enumerate(CH[c][2:])]
            [
                add(o, sax(m, L_ * B * 0.95, 0.8, -0.8 if k == 0 else 0), u + q * B + 0.02, 0.34, -0.15)
                for k, (m, q, L_) in enumerate(N[i % 8])
            ]

        m, L = bed(P, 66, 1, True, False, 700, True, ld)
        save("mus_bar", master(loopify(m, int(L * SR))), 2, None)


# ---------------------------------------------------------------- 《雨停之前》
SONG = [
    ("Dm Bb", "69:1 67:.5 65:.5 67:1.5 _:.5 65:.5 67:.5 69:.75 62:2.25"),
    ("F C", "60:.5 65:.5 67:1 69:1.5 _:.5 72:.75 69:.5 67:.75 64:2"),
    ("Dm Bb", "69:1 67:.5 65:.5 69:1.5 _:.5 74:.5 72:.5 69:.5 67:.5 65:2"),
    ("F C", "60:1 65:.5 67:.5 69:1.5 _:.5 67:.75 69:.5 67:.75 64:2"),
    ("Bb C", "70:.5 69:.5 70:.5 74:.75 72:1.25 _:.5 67:.5 69:.5 70:.5 72:.5 74:.5 72:1.5"),
    ("Am Dm", "69:.75 67:.5 69:.5 72:1.75 _:.5 69:.5 67:.5 65:.5 67:.5 69:.5 62:1.5"),
    ("Gm Dm", "70:.75 69:.5 67:.75 70:1.5 _:.5 69:.5 67:.5 65:.5 64:.5 65:.5 62:1.5"),
    ("Bb A", "62:.5 65:.5 70:2 _:.5 69:.5 67:.5 65:.5 67:.5 69:.5 70:.5 69:1.5"),
    ("Dm Bb", "74:1 72:.5 69:.5 72:1.5 _:.5 69:.5 72:.5 74:.75 70:2.25"),
    ("F C", "69:.75 72:.5 74:.75 77:1.75 _:.25 76:.75 74:.5 72:.75 67:2"),
    ("Bb C", "74:1 72:.5 70:.5 74:1.5 _:.5 72:.5 74:.5 76:.5 77:.75 76:1.75"),
    ("Dm D", "74:1 72:.75 69:2.25 _:.5 67:1 65:.75 62:1.75"),
]
BPM = 63.0


def sing(i, shift=0, harm=False, br=1.0):
    """第 i 句（1 起）人声：逐字干声 → WORLD 分析 → 按旋律重设基频与时值 → 连唱合成"""
    import pyworld as pw
    from game.story import SHARDS

    tx = [c for c in SHARDS[i][1] if c != "，"]
    nt = [q.split(":") for q in SONG[i - 1][1].split()]
    assert sum(q[0] != "_" for q in nt) == len(tx), (i, len(tx), nt)
    fs, fp = 24000, 5.0
    B = 60 / BPM
    F0, SP, AP = [], [], []
    k = 0
    last = None
    D = os.environ["VOICE_CACHE"]
    for a, b in nt:
        n = int(round(float(b) * B * 1000 / fp))
        nb = fs and pw.get_cheaptrick_fft_size(fs) // 2 + 1
        if a == "_":
            F0.append(np.zeros(n))
            SP.append(np.full((n, nb), 1e-14))
            AP.append(np.ones((n, nb)))
            last = None
            continue
        x = np.load(os.path.join(D, f"syl_{tx[k]}.npy")).astype(float)
        x = np.interp(np.arange(0, len(x), SR / fs), np.arange(len(x)), lp(x, 10500, 4))
        e = np.convolve(np.abs(x), np.ones(480) / 480, "same")
        ok = np.nonzero(e > e.max() * 0.035)[0]
        x = x[max(0, ok[0] - 240) : ok[-1] + 240]
        k += 1
        f, t = pw.harvest(x.copy(order="C"), fs, 90.0, 600.0, fp)
        sp, ap = pw.cheaptrick(x, f, t, fs), pw.d4c(x, f, t, fs)
        v = np.nonzero(f > 0)[0]
        v0 = v[0] if len(v) else 0
        v1 = v[-1] if len(v) else len(f) - 1
        on = min(v0 + 9, v0 + max(1, (v1 - v0) // 3))
        a1 = min(max(on + 2, v0 + int((v1 - v0) * 0.62)), len(f) - 1)
        lead_ = min(on, n // 2)
        tail = min(max(1, len(f) - a1), max(6, n // 5), 26)
        mid = n - lead_ - tail
        idx = np.concatenate(
            [
                np.linspace(on - lead_, on, lead_, endpoint=False),
                on + (a1 - on) * np.linspace(0, 1, max(mid, 1)) ** 0.8,
                np.linspace(a1, min(len(f) - 1, a1 + tail * 1.4), tail),
            ]
        )[:n]
        idx = np.clip(np.r_[idx, np.full(n - len(idx), idx[-1])], 0, len(f) - 1)
        lo = idx.astype(int)
        w = (idx - lo)[:, None]
        hi = np.minimum(lo + 1, len(f) - 1)
        q = np.exp(np.log(sp[lo] + 1e-16) * (1 - w) + np.log(sp[hi] + 1e-16) * w)
        r = ap[lo] * (1 - w) + ap[hi] * w
        vo = f[lo] > 0
        vo[lead_ : lead_ + mid] = True
        T_ = np.arange(n) * fp / 1000
        m = float(a) + shift
        g = np.full(n, m)
        g += (0 if last is None else (last - m)) * np.exp(-T_ / 0.035) - (0.5 if last is None else 0) * np.exp(-T_ / 0.05)
        g += 0.32 * np.sin(TAU * 5.3 * T_ + i + harm) * np.clip((T_ - 0.32) * 2.4, 0, 1) + 0.05 * np.cumsum(
            R.normal(size=n)
        ) / np.sqrt(np.arange(1, n + 1))
        last = m
        am = np.clip(T_ / 0.03, 0.2, 1) * np.clip((n * fp / 1000 - T_) / 0.09, 0.25, 1)
        en = np.sqrt(q.sum(1))
        q *= ((am / np.maximum(np.median(en[lead_ : lead_ + max(mid, 1)]), 1e-9)) ** 2)[:, None]
        F0.append(np.where(vo, hz(g), 0.0))
        SP.append(q)
        AP.append(np.clip(r ** (1 / br), 1e-6, 1 - 1e-6))
    f, sp, ap = np.concatenate(F0), np.concatenate(SP), np.concatenate(AP)
    L = np.log(sp + 1e-16)
    L = sosfiltfilt(butter(1, 0.22, output="sos"), L, axis=0)
    y = pw.synthesize(f.copy(order="C"), np.exp(L).copy(order="C"), ap.copy(order="C"), fs, fp)
    y = np.interp(np.arange(0, len(y), fs / SR), np.arange(len(y)), y)
    y = hp(y, 120)
    y = y + 0.35 * hp(y, 3500)
    return y / (np.abs(y).max() + 1e-9)


def chime(root=74):
    x = np.zeros((int(2.5 * SR), 2))
    [
        add(x, tone(hz(m), 2.0, k=(1, 2.01, 3.02), dec=5), 0.07 * k, 0.4, (-0.6, 0.6)[k % 2])
        for k, m in enumerate((root, root + 7, root + 12))
    ]
    return x


def song(names):
    V = {i: sing(i) for i in range(1, 13)}
    B = 60 / BPM
    bar = 4 * B
    if "shards" in names:
        for i in range(1, 13):
            x = np.zeros((int((2 * bar + 1.6) * SR), 2))
            add(x, chime(), 0, 0.16)
            v = bp(V[i], 220, 5200)
            wow = np.interp(np.arange(len(v)) + 14 * np.sin(TAU * 0.7 * np.arange(len(v)) / SR), np.arange(len(v)), v)
            add(x, wow, 0.55, 0.8)
            add(x, noise(len(x), 600, 6000, -0.4) * 0.006 * env(len(x), 0.3, 0.8), 0, 1.0)
            [add(x, pad(CH[c][1:], bar, 700, 0.6, 0.8), 0.55 + k * bar, 0.16) for k, c in enumerate(SONG[i - 1][0].split())]
            save(f"shard_{i}", rev(x, 2.4, 0.42), 1, 0.8)
    prog = " ".join(q[0] for q in SONG).split()
    H = {i: sing(i, -5 if i % 3 else -3, True, 1.5) for i in range(1, 13)}

    def mix(lines, voc, har, drums, arp, cut, intro=2, sx=False, lofi=False, outro=("Dm", "Bb", "Gm", "D")):
        seq = [c for i in lines for c in SONG[i - 1][0].split()]
        P = ["Dm", "Bb"][:intro] + seq + list(outro)
        m, L = bed(P, BPM, 1, drums, arp, cut, True, None, 0.6)
        v = np.zeros_like(m)
        for k, i in enumerate(lines):
            t = (intro + 2 * k) * bar
            if voc:
                add(v, V[i], t, voc)
            if har and k >= len(lines) // 3:
                add(v, H[i], t + 0.02, har, 0.35)
        if lofi:
            v = bp(v, 350, 3200)
            v = np.tanh(v * 2.2) * 0.5
        a = master(m) * 0.62
        vv = rev(v, 2.6, 0.30, 5200, False)
        if sx:
            S = np.zeros_like(m)
            [
                add(S, sax(q, d * B, 0.8, -0.7), (x + 2) * B * 1.0, 0.5)
                for q, x, d in (
                    (69, -2, 1.5),
                    (72, -0.5, 0.5),
                    (74, 0, 2.0),
                    (72, 2, 0.5),
                    (69, 2.5, 0.5),
                    (67, 3, 1.0),
                    (65, 4, 1.8),
                )
            ]
            t1 = (intro + 2 * len(lines)) * 4
            [
                add(S, sax(q, d * B, 0.8, -0.5), (t1 + x) * B, 0.5, -0.2)
                for q, x, d in (
                    (74, 0, 1.5),
                    (72, 1.5, 0.5),
                    (69, 2, 2),
                    (70, 4, 1.0),
                    (69, 5, 0.5),
                    (65, 5.5, 2.4),
                    (67, 8, 1.0),
                    (65, 9, 1.0),
                    (64, 10, 1.8),
                    (62, 12, 3.5),
                )
            ]
            a += rev(S, 2.4, 0.35, 3600, False) * 0.5
        o = a + vv * 0.55
        n = int((L + 3) * SR)
        o = o[:n]
        o[-3 * SR :] *= np.linspace(1, 0, 3 * SR)[:, None]
        return np.tanh(o * 1.05) * 0.9

    if "return" in names:
        save("end_return", mix((1, 3, 6, 9, 11, 12), 0.62, 0.0, False, True, 900, 2), 3, None)
    if "air" in names:
        save("end_air", mix((1, 2, 7, 8, 9, 10), 0.62, 0.30, True, True, 1300, 1, False, True), 3, None)
    if "sell" in names:
        m, L = bed(["Dm", "Dm", "Bb", "Gm", "Dm", "A", "Bb", "Gm", "Dm", "Dm"], 52, 1, False, False, 520)
        save("end_sell", master(m) * np.clip((L + 3 - np.arange(len(m)) / SR) / 4, 0, 1)[:, None], 2, None)
    if "duet" in names:
        save("end_duet", mix((1, 3, 5, 8, 9, 10, 11, 12), 0.60, 0.42, True, True, 1300, 2, True), 3, None)


if __name__ == "__main__":
    a = sys.argv[1]
    b = sys.argv[2:]
    dict(
        amb=amb,
        sfx=sfx,
        crowd=crowd,
        music=lambda: music(b or ("title", "street", "bar")),
        song=lambda: song(b or ("shards", "return", "air", "sell", "duet")),
    )[a]()
