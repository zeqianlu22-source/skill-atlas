"""环境声与音效（开发期工具，配乐见 tools/build_score.py）：全部由 numpy/scipy 程序合成，写入 assets/audio/*.ogg。
用法：python tools/build_audio.py amb | sfx | crowd"""

import os, subprocess, sys
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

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
    """酒吧环境：杯碟、冰块、挪椅子、吧台水声与低沉的房间声，没有人声"""
    n = 14 * SR
    x = np.zeros((n + 6 * SR, 2))
    glass = lambda f, d, k: sum(np.sin(TAU * f * m * T(d)) * np.exp(-T(d) * k * m) / m for m in (1, 2.32, 4.1))
    for _ in range(26):  # 杯子轻碰
        at, p = R.uniform(0, 14), R.uniform(-0.9, 0.9)
        for q in range(R.integers(1, 4)):
            add(x, glass(R.uniform(1700, 4300), 0.5, R.uniform(9, 18)), at + q * R.uniform(0.05, 0.16), R.uniform(0.04, 0.16), p)
    for _ in range(9):  # 冰块在杯里转
        at, p = R.uniform(0, 14), R.uniform(-0.7, 0.7)
        for q in range(R.integers(4, 9)):
            add(x, glass(R.uniform(3200, 6200), 0.12, 40), at + q * R.uniform(0.04, 0.09), R.uniform(0.03, 0.08), p)
    for _ in range(5):  # 椅脚摩擦地面
        m = int(R.uniform(0.25, 0.5) * SR)
        add(x, bp(R.normal(size=m), 180, 700) * env(m, 0.05, 0.12), R.uniform(0, 14), 0.22, R.uniform(-0.8, 0.8))
    for _ in range(3):  # 倒酒：气泡音高逐渐上升
        m = int(1.6 * SR)
        u = T(1.6)
        w = (
            np.sin(TAU * np.cumsum(520 + 420 * u + 60 * lp(R.normal(size=len(u)), 30) * 20) / SR)
            * np.abs(lp(R.normal(size=len(u)), 24))
            * 14
        )
        add(x, w * env(len(u), 0.1, 0.2), R.uniform(0, 12), 0.05, R.uniform(-0.5, 0.5))
    room = noise(len(x), 40, 260, -0.7) * 0.05 + noise(len(x), 300, 1400, -0.8) * 0.010
    save("crowd", loopify(rev(x, 1.3, 0.5, 3600)[: len(x)] + room[:, None], n), 1)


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


if __name__ == "__main__":
    dict(amb=amb, sfx=sfx, crowd=crowd)[sys.argv[1]]()
