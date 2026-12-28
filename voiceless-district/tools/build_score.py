"""配乐制作（开发期工具，游戏运行时不需要）：主题曲《雨停之前》的分层循环、声片乐句与四首结局曲。
乐器取自 MuseScore General 音色库（MIT）经 fluidsynth 离线渲染，鼓与环境采样取自 Sonic Pi（CC0），合成器音色由本文件生成。
所有循环同为 D 小调、72 拍/分、32 小节（或能整除 32 小节），运行时可任意叠加。
用法：python tools/build_score.py [bed beat bass ... shard end_duet]，不带参数则全部重做"""

import os, struct, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.audio.theme import SONG, CHORDS, ENDS, BEAT, BARS, notes
from tools.build_audio import SR, TAU, hz, T, add, bp, env, hp, lp, noise, rev, save, tone

SF2 = os.environ.get("SF2", "/usr/share/sounds/sf2/MuseScore_General_Full.sf2")
SMP = os.environ.get("SONIC_PI_SAMPLES", "/usr/share/sonic-pi/samples")
R = np.random.default_rng(72)
TAIL = 8 * SR
CH = dict(  # 和弦的中音区排列
    Dm=(50, 57, 60, 64, 65),
    Bb=(46, 53, 57, 60, 62),
    F=(53, 57, 60, 64, 67),
    C=(48, 55, 60, 62, 64),
    Am=(45, 52, 55, 60, 64),
    Gm=(43, 50, 57, 58, 62),
    A=(45, 52, 55, 61, 64),
    D=(50, 57, 62, 64, 69),
)
TRI = dict(  # 低音的根音、三音、五音
    Dm=(38, 41, 45),
    Bb=(34, 38, 41),
    F=(29, 33, 36),
    C=(36, 40, 43),
    Am=(33, 36, 40),
    Gm=(31, 34, 38),
    A=(33, 37, 40),
    D=(38, 45, 45),
)
SCALE = [m for m in range(24, 108) if m % 12 in (0, 2, 4, 5, 7, 9, 10)]
near = lambda m, c: min((x for o in range(-3, 4) for x in (q % 12 + 60 + 12 * o for q in CH[c])), key=lambda x: (abs(x - m), x))


# ---------------------------------------------------------------- 采样乐器
class Part:
    """一件乐器的音符与表情，bank/prog 为音色库编号"""

    def __init__(s, prog, bank=0, pan=0.0, vol=1.0):
        s.prog, s.bank, s.pan, s.vol, s.ev = prog, bank, pan, vol, []

    def n(s, t, d, m, v=70, hum=0.012):
        t = max(0.0, t + R.normal() * hum)
        v = int(np.clip(v * (1 + R.normal() * 0.05), 1, 127))
        s.ev += [(t, 1, 0x90, int(m), v), (t + max(d, 0.05), 0, 0x80, int(m), 0)]
        return s

    def cc(s, t, a, b, d, k=11):
        """控制器从 a 渐变到 b，用于弦乐与吹管的起伏"""
        for q in np.linspace(0, 1, max(2, int(d * 8))):
            s.ev.append((t + d * q, 0, 0xB0, k, int(a + (b - a) * q)))
        return s

    def sing(s, ns, t0=0.0, v=80, tr=0, leg=1.02):
        """按乐句演奏：每个长音有起伏"""
        for t, d, m in ns:
            s.cc(t0 + t, 78, 116, min(d * 0.5, 0.8))
            d > 1 and s.cc(t0 + t + d * 0.6, 112, 82, d * 0.4)
            s.n(t0 + t, d * leg, m + tr, v, 0.006)
        return s


def midi(parts):
    def vlq(n):
        o = [n & 127]
        while n := n >> 7:
            o.append(n & 127 | 128)
        return bytes(o[::-1])

    tr = [b"\0\xff\x51\x03" + round(60e6 / (SR * 60 / BEAT)).to_bytes(3, "big") + b"\0\xff\x2f\0"]
    ch = [c for c in range(16) if c != 9]
    for p in parts:
        c = 9 if p.bank == 128 else ch.pop(0)
        b = b"" if c == 9 else bytes((0, 0xB0 | c, 0, p.bank))
        b += bytes((0, 0xC0 | c, p.prog, 0, 0xB0 | c, 10, int(64 + 63 * p.pan), 0, 0xB0 | c, 7, int(100 * p.vol)))
        last = 0
        for t, _, st, x, y in sorted(p.ev):
            k = int(round(t * 480))
            b += vlq(max(0, k - last)) + bytes((st | c, x, y))
            last = max(k, last)
        tr.append(b + b"\0\xff\x2f\0")
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(tr), 480) + b"".join(b"MTrk" + struct.pack(">I", len(b)) + b for b in tr)


def decode(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True)
    return np.frombuffer(r.stdout, "f4").reshape(-1, 2).astype(float)


def play(parts, n):
    """离线渲染若干乐器，返回 n 个采样的干声"""
    with tempfile.TemporaryDirectory() as d:
        m, w = os.path.join(d, "a.mid"), os.path.join(d, "a.wav")
        open(m, "wb").write(midi(parts))
        o = "-o synth.dynamic-sample-loading=1 -o synth.midi-bank-select=mma".split()
        subprocess.run(
            [
                "fluidsynth",
                "-niq",
                "-R",
                "0",
                "-C",
                "0",
                "-g",
                "0.6",
                "-r",
                str(SR),
                *o,
                "-T",
                "wav",
                "-O",
                "s24",
                "-F",
                w,
                SF2,
                m,
            ],
            check=True,
            capture_output=True,
        )
        x = decode(w)[:n]
    return np.pad(x, ((0, n - len(x)), (0, 0)))


_S = {}


def smp(k):
    if k not in _S:
        p = subprocess.run(["find", SMP, "-name", k + ".flac"], capture_output=True, text=True).stdout.split()[0]
        x = decode(p)
        _S[k] = x / np.abs(x).max()
    return _S[k]


def hit(dst, k, t, g=1.0, pan=0.0, rate=1.0, cut=None, d=None):
    """把一个采样放到第 t 拍；rate 改变音高，d 截短（秒）"""
    x = smp(k)
    if rate != 1:
        i = np.arange(0, len(x) - 1, rate)
        x = np.stack([np.interp(i, np.arange(len(x)), x[:, c]) for c in (0, 1)], 1)
    if d and len(x) > d * SR:
        x = x[: int(d * SR)] * np.linspace(1, 0, int(d * SR))[:, None] ** 0.6
    x = lp(x, cut) if cut else x
    i = int(t * BEAT)
    m = min(len(x), len(dst) - i)
    if m > 0:
        dst[i : i + m] += x[:m] * g * (min(1, 1 - pan), min(1, 1 + pan))


# ---------------------------------------------------------------- 合成器
def saws(m, n, det=0.007, vib=0.0, bend=0.0):
    """三个失谐锯齿波，左右错开"""
    t = np.arange(n) / SR
    o = np.zeros((n, 2))
    for k, (d, l, r) in enumerate(((-det, 1, 0.35), (0, 0.8, 0.8), (det, 0.35, 1))):
        f = hz(m) * (1 + d) * (1 + vib * np.sin(TAU * 5.1 * t + k) * np.clip(t - 0.5, 0, 1)) * 2 ** (bend * np.exp(-t * 7) / 12)
        q = 2 * ((np.cumsum(f) / SR + R.random()) % 1) - 1
        o[:, 0] += q * l
        o[:, 1] += q * r
    return o / 3


def swell(x, lo, hi, a, r):
    """滤波器随包络开合：在两条不同截止频率的低通之间过渡"""
    n = len(x)
    t = np.arange(n) / SR
    e = np.clip(t / a, 0, 1) ** 1.4 * np.clip((n / SR - t) / r, 0, 1) ** 1.2
    return (lp(x, lo, 4) * (1 - e[:, None]) + lp(x, hi, 4) * e[:, None]) * np.clip(e * 1.6, 0, 1)[:, None]


def pads(prog, lo, hi, g=1.0, a=1.3, r=1.7, over=1.0, tr=0):
    """铺底：每小节一个和弦，前后和弦交叠"""
    o = np.zeros((len(prog) * 4 * BEAT + TAIL, 2))
    n = int((4 + over) * BEAT)
    for k, c in enumerate(prog):
        x = sum(saws(m + tr, n) for m in CH[c]) / len(CH[c])
        add(o, swell(x, lo, hi, a, r), k * 4 * BEAT / SR, g)
    return o


def lead(ns, n, br=0.05, seed=0):
    """滑音独奏音色（类似特雷门琴）：连音滑行、迟到的揉弦、随力度变亮，代替歌声唱主旋律"""
    f, g = np.zeros(n), np.zeros(n)
    prev = None
    for t, d, m in ns:
        i, k = int(t * BEAT), int(d * BEAT)
        u = np.arange(min(k + 2600, n - i)) / SR
        p = m + (0 if prev is None else prev - m) * np.exp(-u / 0.045)
        p += 0.28 * np.sin(TAU * 5.0 * u + seed) * np.clip((u - 0.28) * 2.2, 0, 1)
        D = k / SR
        e = (1 - np.exp(-u / 0.05)) * (0.75 + 0.25 * np.sin(np.clip(u / D, 0, 1) * np.pi)) * np.clip((D + 0.055 - u) / 0.12, 0, 1)
        f[i : i + len(u)] = p
        g[i : i + len(u)] = np.maximum(g[i : i + len(u)] * (np.arange(len(u)) < 2600), e)
        prev = m
    f[f == 0] = ns[0][2]
    ph = np.cumsum(hz(f)) / SR
    x = sum(
        a * np.sin(TAU * k * ph) * g ** (0.8 + 0.35 * k)
        for k, a in ((1, 1), (2, 0.42), (3, 0.20), (4, 0.09), (5, 0.05), (6, 0.03))
    )
    return x + bp(R.normal(size=n), 900, 5200) * g * br


def pluck(m, d=0.4, cut=2600):
    t = T(d)
    x = 2 * ((hz(m) * t) % 1) - 1 + 0.5 * np.sign(np.sin(TAU * hz(m) * 1.004 * t))
    return (lp(x, 500, 2) * 0.5 + lp(x, cut, 2) * np.exp(-t * 16)) * np.exp(-t * 7) * np.clip((d - t) / 0.03, 0, 1)


def pong(x, beats=0.75, fb=0.45, k=6, wet=0.5):
    """乒乓延迟"""
    o = x.copy()
    y = lp(x, 3200) * wet
    for i in range(1, k):
        s = int(beats * i * BEAT)
        if s < len(x):
            z = y[: len(x) - s] * fb ** (i - 1)
            o[s:] += z[:, ::-1] if i % 2 else z
    return o


# ---------------------------------------------------------------- 输出
def loud(x):
    """按 BS.1770 的 K 计权近似求响度（dB），跳过静音段"""
    y = hp(x, 60) + 0.58 * hp(x, 1700)
    b = SR * 2 // 5
    p = (y[: len(y) // b * b] ** 2).sum(1).reshape(-1, b).mean(1)
    p = p[p > p.max() * 1e-3]
    return 10 * np.log10(p.mean() + 1e-12)


def limit(x, c=0.92):
    """前瞻限幅：只压低超过上限的瞬间"""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    p = maximum_filter1d(np.abs(x).max(1), 441)
    return x * uniform_filter1d(np.minimum(1, c / np.maximum(p, 1e-9)), 441)[:, None]


def out(name, x, bars=None, db=-20.0, q=3):
    """循环曲把尾音折回开头；统一响度后写出"""
    if bars:
        n = bars * 4 * BEAT
        t = x[n:]
        x = x[:n].copy()
        for i in range(0, len(t), n):
            x[: len(t[i : i + n])] += t[i : i + n]
    x = hp(np.concatenate([x[-SR:], x]) if bars else x, 28)
    x = x[SR:] if bars else x
    x = limit(x * 10 ** ((db - loud(x)) / 20))
    save(name, x, q, None)


def buf(bars=BARS):
    return np.zeros((bars * 4 * BEAT + TAIL, 2))


def line(i):
    return [((i - 1) * 8 + t, d, m) for t, d, m in notes(i)]


# ---------------------------------------------------------------- 循环分轨
def bed():
    """基底：低音持续音、慢开合的合成铺底、轻弦乐，始终存在"""
    x = pads(CHORDS, 260, 1150)
    s, b = Part(49, 0, -0.1, 0.8), Part(49, 50, 0.1, 0.8)
    for k, c in enumerate(CHORDS):
        s.cc(k * 4, 58, 92, 2).cc(k * 4 + 2, 92, 60, 2)
        [s.n(k * 4, 4.15, m, 52, 0.02) for m in CH[c][1:4]]
        b.n(k * 4, 4.1, TRI[c][0], 50, 0.0)
    y = play([s, b], len(x))
    t = np.arange(len(x)) / SR
    L = BARS * 4 * BEAT / SR
    w = noise(len(x), 300, 2600, -0.5)[:, None] * 0.012 * (1 + 0.6 * np.sin(TAU * 4 * t / L + np.array([[0], [1.3]]))).T
    return rev(x * 0.55 + y * 1.6 + w, 4.2, 0.34, 3400, False)


def groove(n):
    """慢速 trip-hop 鼓组，返回鼓与底鼓时刻"""
    o = np.zeros((n, 2))
    sw = lambda t: t + (0.045 if round(t * 4) % 2 else 0)  # 十六分音符轻微摇摆
    K = []
    for b in range(8):
        for t, g in (
            ((0, 1.0), (1.75, 0.55), (2.5, 0.85))
            + (((3.75, 0.45),) if b % 4 == 1 else ())
            + (((0.75, 0.4),) if b % 4 == 3 else ())
        ):
            hit(o, "bd_fat", b * 4 + sw(t), g * 0.95, 0, 0.94)
            K.append(b * 4 + sw(t))
        for t in (1, 3):
            hit(o, "sn_dolf", b * 4 + t, 0.62, 0.05, 0.92)
            hit(o, "drum_snare_soft", b * 4 + t + 0.01, 0.30, -0.1, 0.9)
        for t, g in ((1.75, 0.10), (2.75, 0.13)):
            hit(o, "drum_snare_soft", b * 4 + sw(t), g, 0.1)
        for k in range(16):
            if k % 2 == 0 or R.random() < 0.42:
                hit(o, "drum_cymbal_closed", b * 4 + sw(k / 4), (0.22, 0.09, 0.15, 0.08)[k % 4] * R.uniform(0.8, 1.15), 0.3, 1.05)
        b % 2 and hit(o, "drum_cymbal_open", b * 4 + 3.5, 0.13, 0.3, d=0.35)
        b % 4 == 2 and hit(o, "perc_snap", b * 4 + 3.54, 0.22, -0.45)
        b % 4 == 0 and hit(o, "elec_ping", b * 4 + 2.25, 0.07, -0.6, 0.794)
    for t, g, r in ((3.0, 0.3, 1.0), (3.25, 0.32, 1.0), (3.5, 0.4, 0.85), (3.75, 0.42, 0.75)):
        hit(o, "drum_tom_lo_soft", 28 + t, g, -0.3, r)
    return o, K


def beat():
    o, _ = groove(8 * 4 * BEAT + TAIL)
    return np.tanh(rev(o, 0.9, 0.13, 5200, False) * 1.5) * 0.75


def bass():
    """合成低音，与底鼓同节奏，句尾用经过音连到下一个和弦"""
    o = buf()
    for k, c in enumerate(CHORDS):
        r, th, fi = TRI[c]
        nx = TRI[CHORDS[(k + 1) % BARS]][0]
        up = r + 12 if r < 34 else r
        ap = nx + (-2 if nx - 2 in SCALE else -1)
        for t, d, m, g in (
            (0, 1.6, r, 1),
            (1.79, 0.5, up if k % 2 else fi, 0.7),
            (2.5, 1.0, r, 0.9),
            (3.5, 0.45, ap if k % 2 else fi, 0.7),
        ):
            m = m + 12 if m < 31 else m
            u = T(d * BEAT / SR)
            s = 2 * ((hz(m) * u) % 1) - 1
            x = lp(s, 190, 2) * 0.9 + lp(s, 900, 2) * np.exp(-u * 7) * 0.6 + np.sin(TAU * hz(m) * u) * 0.8
            add(
                o,
                np.tanh(x * 1.3) * np.clip(u / 0.006, 0, 1) * np.clip((u[-1] - u) / 0.05, 0, 1),
                (k * 4 + t) * BEAT / SR,
                g * 0.6,
            )
    return o


def arp():
    """霓虹琶音：十六分音符，滤波在 32 小节里缓慢开合"""
    o = buf()
    P = (0, 2, 4, 3, 1, 4, 2, 3, 0, 3, 4, 2, 1, 2, 4, 1)
    for k, c in enumerate(CHORDS):
        op = 0.5 - 0.5 * np.cos(TAU * k / BARS)
        for j in range(16):
            if R.random() < 0.20 and j % 4:
                continue
            m = CH[c][P[j]] + 12 + (12 if (k // 4) % 2 and j % 8 == 6 else 0)
            add(
                o,
                pluck(m, 0.34, 1300 + 3200 * op),
                (k * 4 + j / 4) * BEAT / SR,
                (0.42 if j % 4 == 0 else 0.26) * R.uniform(0.85, 1.1),
                0.5 * np.sin(j * 1.1),
            )
    return rev(pong(o), 2.6, 0.22, 5200, False)


def warm():
    """巷子与店铺：筝、电钢、拨奏低音、轻鼓刷"""
    koto, sham, ep, pz, br = (
        Part(107, 0, 0.25, 0.95),
        Part(106, 0, -0.35, 0.6),
        Part(4, 0, -0.15, 0.85),
        Part(45, 50, 0, 0.9),
        Part(40, 128, 0, 0.6),
    )
    M = (  # 四小节一组的问答动机（拍, 时值, 音高），强拍再贴到和弦音
        ((0, 1.5, 74), (1.5, 0.5, 72), (2, 1, 69), (3.25, 0.25, 67), (3.5, 0.5, 69)),
        ((0.5, 0.5, 65), (1, 1.5, 67), (3, 1, 62)),
        ((0, 0.75, 69), (0.75, 0.25, 72), (1, 1, 74), (2.5, 0.5, 77), (3, 1, 74)),
        ((0, 2, 69), (2.75, 0.25, 65), (3, 1, 67)),
        ((0.5, 0.25, 77), (0.75, 0.25, 74), (1, 1.5, 72), (3, 0.5, 69), (3.5, 0.5, 67)),
        ((0, 2.5, 65),),
        ((1, 0.5, 62), (1.5, 0.5, 65), (2, 0.5, 67), (2.5, 1.5, 69)),
        ((0, 1, 67), (1.5, 2, 62)),
    )
    for k, c in enumerate(CHORDS):
        for t, d, m in M[k % 8] if (k // 8) % 4 != 2 else M[(k + 4) % 8][:2]:
            m = near(m, c) if t == int(t) else m
            koto.n(k * 4 + t, d + 1.2, m, 78 if t == 0 else 66)
            d >= 1.5 and [koto.n(k * 4 + t + d * 0.5 + q * 0.11, 0.3, m, 40 + 4 * q) for q in range(4)]  # 摇指
        for t, v in ((0, 54), (1.66, 42), (2.5, 48)):
            [ep.n(k * 4 + t + 0.01 * j, 1.3 if t else 1.5, m, v) for j, m in enumerate(CH[c][1:])]
        k % 4 == 3 and [sham.n(k * 4 + 2 + q * 0.5, 0.4, near(62 + q * 2, c), 58) for q in range(4)]
        r, th, fi = TRI[c]
        pz.n(k * 4, 1, r, 80).n(k * 4 + 2.5, 0.8, fi, 66)
        for t, m, v in ((0, 36, 46), (1, 38, 40), (2.5, 36, 36), (3, 38, 44)):
            br.n(k * 4 + t, 0.3, m, v)
        [br.n(k * 4 + t / 2 + (0.08 if t % 2 else 0), 0.2, 42, 34 if t % 2 else 46) for t in range(8)]
    n = len(buf())
    return rev(pong(play([koto, sham], n) * 1.3, 0.75, 0.3, 4, 0.22) + play([ep, pz, br], n), 2.0, 0.20, 4600, False)


def ave():
    """大道与广场：厚重的合成铜管、高音弦乐、定音鼓与逆向镲"""
    o = buf()
    L = {
        0: 62,
        2: 60,
        4: 65,
        6: 64,
        8: 62,
        10: 64,
        12: 58,
        14: 57,
        16: 65,
        18: 67,
        20: 65,
        22: 62,
        24: 62,
        26: 65,
        28: 62,
        30: 61,
    }
    for k, m in L.items():
        for j, c in enumerate(CHORDS[k : k + 2]):
            n = int((4.6 if j else 4.2) * BEAT)
            v = [near(m, c), near(m, c) - 12] + [q for q in CH[c][:3]]
            x = sum(saws(q, n, 0.006, 0.0035, -0.35) * (1.0 if i < 2 else 0.6) for i, q in enumerate(v)) / 4
            add(o, swell(x, 320, 2300 if not j else 1500, 0.55, 2.4), (k + j) * 4 * BEAT / SR, 1.0)
    vh, ce, ti = Part(49, 20, -0.25, 0.8), Part(49, 40, 0.3, 0.8), Part(47, 0, 0.0, 0.9)
    for k, c in enumerate(CHORDS):
        h = near(81 if (k // 8) % 2 else 77, c)
        vh.cc(k * 4, 60, 100, 2.4).cc(k * 4 + 2.4, 100, 66, 1.6).n(k * 4, 4.1, h, 62).n(k * 4, 4.1, h - 12, 56)
        ce.n(k * 4, 2.1, TRI[c][0] + 12, 66).n(k * 4 + 2, 2.1, TRI[c][2] + 12, 60)
        k % 4 == 0 and ti.n(k * 4, 2, TRI[c][0] + 12 if TRI[c][0] < 40 else 38, 74)
        k % 8 == 7 and [ti.n(k * 4 + 3 + q / 8, 0.2, 45, 40 + 5 * q) for q in range(8)]
    x = o * 0.9 + play([vh, ce, ti], len(o)) * 1.2
    for k in range(0, BARS, 8):
        hit(x, "drum_cymbal_soft", k * 4, 0.16, 0.2, 0.8)
        hit(x, "misc_cineboom", k * 4, 0.20, 0, 1.0, 900)
    return rev(x, 3.6, 0.36, 4200, False)


def under():
    """地下通道：低频嗡鸣、大提琴独白、远处的金属声与心跳"""
    o = buf()
    n = len(o)
    t = np.arange(n) / SR
    L = BARS * 4 * BEAT / SR
    for m, g, k in ((26, 0.5, 3), (38, 0.42, 5), (45, 0.20, 7), (50.06, 0.10, 11)):
        x = lp(saws(m, n, 0.004), 240, 2) * (0.6 + 0.4 * np.sin(TAU * k * t / L))[:, None]
        o += x * g
    o += bp(noise(n, 60, 900, -0.8), 80, 700)[:, None] * 0.05 * (1 + 0.7 * np.sin(TAU * 6 * t / L))[:, None]
    ce, tr = Part(42, 0, -0.15, 1.0), Part(44, 20, 0.3, 0.45)
    for k, m, d in (
        (1, 57, 2.5),
        (1.9, 53, 1.8),
        (3, 50, 3.6),
        (6, 55, 2),
        (6.6, 53, 1.2),
        (7, 52, 3.5),
        (10, 58, 3),
        (11, 57, 3.6),
        (14, 46, 3.4),
        (15, 45, 3.6),
        (17, 62, 2.4),
        (17.7, 60, 1),
        (18, 57, 3.6),
        (21, 58, 2.2),
        (21.7, 57, 1.2),
        (22, 53, 3.6),
        (25, 50, 3),
        (27, 48, 3.4),
        (29, 58, 2.6),
        (30, 57, 3.8),
    ):
        c = CHORDS[int(k)]
        ce.cc(k * 4, 50, 112, d * 0.45).cc(k * 4 + d * 0.5, 112, 58, d * 0.5).n(k * 4, d, near(m, c), 74)
    for k in range(2, BARS, 6):
        tr.cc(k * 4, 30, 84, 4).cc(k * 4 + 4, 84, 30, 4)
        [tr.n(k * 4, 4, near(m, CHORDS[k]), 50).n(k * 4 + 4, 4, near(m, CHORDS[(k + 1) % BARS]), 50) for m in (81, 86)]
    w = play([ce, tr], n) * 2.0
    for k in range(BARS):
        hit(w, "bd_boom", k * 4, 0.30, 0, 0.8, 200)
        hit(w, "bd_boom", k * 4 + 0.6, 0.16, 0, 0.8, 200)
        if k % 5 == 3:
            hit(
                w,
                ("perc_impact1", "perc_bell", "elec_bong")[k // 5 % 3],
                k * 4 + 2.5,
                0.10,
                (-0.7, 0.6)[k % 2],
                (0.5, 0.397, 0.63)[k // 5 % 3],
                1600,
            )
        k % 3 == 1 and add(
            w,
            tone(hz(near(86, CHORDS[k])), 1.0, k=(1, 2.01)),
            (k * 4 + R.uniform(0.5, 3)) * BEAT / SR,
            0.05,
            R.uniform(-0.8, 0.8),
        )
    return rev(o + w, 6.0, 0.50, 2600, False)


def jazz(sax):
    """蓝时酒吧的驻场小编制。萨克斯吹主题的第 1–4、9–12 句，中间八小节空着，等一个人回来唱第二段"""
    ba, pi, br, sx = Part(32, 0, 0.12, 1.0), Part(0, 0, -0.25, 0.75), Part(40, 128, 0.0, 0.75), Part(66, 0, 0.12, 0.95)
    sw = 0.66
    for k, c in enumerate(CHORDS):
        r, th, fi = TRI[c]
        r2 = TRI[CHORDS[(k + 1) % BARS]][0]
        w = (r, th, fi, r2 + (1 if k % 2 else -1)) if k % 3 else (r, fi, th + 12 if th < 36 else th, r2 - 1)
        for t, m in enumerate(w):
            ba.n(k * 4 + t, 0.95, m + (12 if m < 29 else 0), 84 if t in (0, 2) else 74)
        k % 4 == 1 and ba.n(k * 4 + 2 + sw, 0.3, fi, 58)
        V = [m + 12 if m < 55 else m for m in CH[c][1:]]
        for t, d, v in ((0, 0.9, 58), (1 + sw, 1.6, 52)) if k % 2 == 0 else ((sw, 0.6, 50), (2, 1.4, 56), (3 + sw, 0.3, 44)):
            [pi.n(k * 4 + t + 0.012 * j, d, m, v) for j, m in enumerate(V)]
        if 8 <= k < 16 or k >= 24:  # 钢琴填进萨克斯留出的空白
            q = [near(m, c) for m in ((81, 77, 74, 72), (72, 74, 77, 79), (84, 81, 79, 77))[k % 3]]
            for j, m in enumerate(q):
                pi.n(k * 4 + (1, 1 + sw, 2, 2 + sw)[j], 0.6, m, 62 - 3 * j)
        for t, m, v in (
            (0, 51, 52),
            (1, 51, 60),
            (1 + sw, 51, 40),
            (2, 51, 52),
            (3, 51, 60),
            (3 + sw, 51, 42),
            (1, 44, 50),
            (3, 44, 50),
            (0, 40, 46),
            (2, 40, 42),
            (0, 36, 32),
        ):
            br.n(k * 4 + t, 0.4, m, v)
        k % 8 == 7 and [br.n(k * 4 + 2 + j / 3, 0.2, 38, 40 + 5 * j) for j in range(6)]
    for i in (1, 2, 3, 4, 9, 10, 11, 12):
        ns = [(t + (sw - 0.5 if t % 1 == 0.5 else 0) + 0.05, d, m) for t, d, m in line(i)]
        sx.sing(ns, v=84, tr=-12 if i < 9 else 0)
        t, d, m = ns[-1]
        for j, q in enumerate((0, 2, 3)):  # 句尾的小装饰
            i % 2 == 0 and sx.n(t + d - 0.9 + j * 0.3, 0.32, near(m + q, CHORDS[(i * 2 - 1) % BARS]) + (-12 if i < 9 else 0), 66)
    sx.sing(
        [(100 + a, b, m) for a, b, m in ((0, 1.5, 70), (1.66, 0.5, 69), (2, 2, 65), (5, 1, 69), (6, 0.6, 67), (6.66, 1.8, 64))],
        v=74,
        tr=0,
    )
    n = len(buf())
    return rev(play([ba, pi, br], n) + play([sx], n) * sax, 1.3, 0.20, 4200, False)


def run():
    """奔跑：太鼓与沙锤，保持在主拍上"""
    ta = Part(116, 0, 0, 1.0)
    for b in range(8):
        for t, v in ((0, 104), (0.75, 72), (1.5, 88), (2, 70), (2.75, 84), (3.5, 92)) + (((3.75, 96),) if b % 2 else ()):
            ta.n(b * 4 + t, 0.5, 43 if t in (0, 1.5) else 48, v, 0.005)
        b % 4 == 3 and [ta.n(b * 4 + 3 + q / 4, 0.3, 53 - 2 * q, 70 + 8 * q, 0.004) for q in range(4)]
    n = 8 * 4 * BEAT + TAIL
    o = play([ta], n) * 1.4
    for j in range(128):
        hit(o, "drum_cymbal_closed", j / 4, (0.20, 0.08, 0.14, 0.10)[j % 4], -0.35 if j % 2 else 0.35, 1.3)
        j % 4 == 2 and hit(o, "elec_tick", j / 4, 0.18, 0.5)
        u = T(0.16)
        j % 2 == 0 and add(o, lp(2 * ((hz(38) * u) % 1) - 1, 420) * np.exp(-u * 14), j / 4 * BEAT / SR, 0.5 if j % 8 else 0.7)
    hit(o, "ambi_dark_woosh", 28, 0.12)
    return rev(o, 1.4, 0.22, 3600, False)


def sad():
    """伤感：毡音钢琴与大提琴声部"""
    pi, ce, vi = Part(0, 8, 0, 1.0), Part(49, 40, -0.2, 0.8), Part(49, 30, 0.25, 0.6)
    top = (
        77,
        74,
        76,
        72,
        74,
        70,
        72,
        67,
        70,
        74,
        72,
        69,
        70,
        69,
        70,
        69,
        77,
        74,
        72,
        79,
        77,
        76,
        74,
        69,
        74,
        70,
        69,
        67,
        70,
        74,
        73,
        69,
    )
    for k, c in enumerate(CHORDS):
        r = TRI[c][0]
        pi.n(k * 4, 4, r + 12 if r < 34 else r, 50, 0.02)
        for j, m in enumerate((CH[c][1], CH[c][2], CH[c][4], CH[c][3])):
            pi.n(k * 4 + 0.5 + j * 0.75, 2.6, m, 42 - 2 * j, 0.03)
        pi.n(k * 4 + (0 if k % 2 == 0 else 1), 3, near(top[k], c), 62, 0.03)
        k % 4 == 2 and pi.n(k * 4 + 3, 1, near(top[k] - 3, c), 50, 0.03)
        for p, m in ((ce, CH[c][1]), (vi, CH[c][3])):
            p.cc(k * 4, 46, 96, 2.2).cc(k * 4 + 2.2, 96, 50, 1.8).n(k * 4, 4.2, m, 56, 0.03)
    n = len(buf())
    return rev(lp(play([pi], n), 3800, 1) * 1.7 + play([ce, vi], n), 3.8, 0.34, 3600, False)


def tense():
    """紧张：低弦顿弓、高音颤弓、秒针与心跳"""
    ba, ce, tr = Part(48, 50, 0.1, 0.5), Part(48, 40, -0.2, 0.9), Part(44, 20, 0.35, 0.5)
    for k, c in enumerate(CHORDS):
        r = TRI[c][0]
        for j in range(8):
            a = 92 if j in (0, 3, 6) else 62
            ce.n(
                k * 4 + j / 2,
                0.26,
                (r + 12, r + 12, r + 12, near(r + 15, c), r + 12, r + 12, near(r + 19, c), r + 12)[j],
                a,
                0.006,
            )
            j in (0, 3, 6) and ba.n(k * 4 + j / 2, 0.3, r, 84, 0.006)
        if k % 2 == 0:
            tr.cc(k * 4, 34, 88, 7.5)
            tr.n(k * 4, 4.1, near(81, c), 56).n(k * 4 + 4, 4, near(82, CHORDS[(k + 1) % BARS]), 56)
    n = len(buf())
    o = play([ba, ce, tr], n) * 1.5
    for j in range(BARS * 8):
        hit(o, "elec_tick", j / 2, 0.16 if j % 2 else 0.26, 0.3 if j % 2 else -0.3)
    for k in range(BARS):
        hit(o, "bd_boom", k * 4, 0.18, 0, 0.9, 260)
        hit(o, "bd_boom", k * 4 + 0.5, 0.11, 0, 0.9, 260)
    return rev(o, 1.9, 0.24, 3800, False)


def hope():
    """温暖：竖琴、尼龙弦吉他、钟琴点缀与弦乐"""
    ha, gt, cel, st = Part(46, 0, 0.3, 0.8), Part(24, 0, -0.08, 0.95), Part(8, 0, 0.45, 0.55), Part(49, 0, 0, 0.7)
    for k, c in enumerate(CHORDS):
        v = CH[c]
        for j, i in enumerate((0, 2, 3, 4, 3, 2, 4, 3)):
            gt.n(k * 4 + j / 2, 1.4, v[i], 66 if j in (0, 3) else 52, 0.018)
        if k % 2:
            [ha.n(k * 4 + 2 + j * 0.25, 2, near(62 + 5 * j, c), 48 + 3 * j) for j in range(6)]
        cel.n(k * 4 + (1.5 if k % 2 else 0), 2, near(84 if k % 4 < 2 else 81, c), 52)
        k % 4 == 1 and cel.n(k * 4 + 2.5, 1.5, near(89, c), 44)
        st.cc(k * 4, 52, 90, 2).cc(k * 4 + 2, 90, 56, 2)
        [st.n(k * 4, 4.15, m, 52) for m in v[2:]]
    n = len(buf())
    return rev(pong(play([ha, gt, cel], n) * 1.4, 0.75, 0.3, 4, 0.18) + play([st], n) * 0.9, 2.8, 0.28, 4800, False)


def title():
    """标题：钢琴独奏主题，逐段加入大提琴、弦乐与圆号"""
    pi, ce, vh, hn, ti = (
        Part(0, 8, 0, 1.0),
        Part(42, 0, -0.2, 0.95),
        Part(49, 20, 0.2, 0.75),
        Part(60, 0, 0.25, 0.7),
        Part(47, 0, 0, 0.8),
    )
    st = Part(49, 0, 0, 0.8)
    for k, c in enumerate(CHORDS):
        r = TRI[c][0]
        pi.n(k * 4, 4, r + 12 if r < 34 else r, 58, 0.015)
        for j, m in enumerate((CH[c][1], CH[c][2], CH[c][3], CH[c][2])):
            pi.n(k * 4 + 1 + j * 0.75, 1.8, m, 46, 0.02)
        if k >= 8:
            st.cc(k * 4, 50, 80 + min(k, 24), 2).cc(k * 4 + 2, 80 + min(k, 24), 54, 2)
            [st.n(k * 4, 4.15, m, 56) for m in CH[c][1:]]
        if 16 <= k < 24:
            hn.n(k * 4, 3.9, near(62, c), 66)
            k % 2 == 0 and ti.n(k * 4, 2, 38 if c in ("Dm", "D") else TRI[c][0] + 12, 76)
    for i in range(1, 13):
        ns = line(i)
        i <= 8 and [pi.n(t, d * 1.3, m, 78, 0.012) for t, d, m in ns]
        i >= 5 and ce.sing(ns, v=82, tr=-12)
        i >= 9 and vh.sing(ns, v=74)
    for k, m in ((24, 74), (25, 77), (26, 74), (27, 72), (28, 70), (29, 74), (30, 73), (31, 69)):
        pi.n(k * 4, 3, near(m, CHORDS[k]), 66, 0.02).n(k * 4 + 2, 2, near(m - 5, CHORDS[k]), 50, 0.02)
    n = len(buf())
    return rev(play([pi], n) * 1.6 + play([ce, vh, hn, ti, st], n) * 1.1 + pads(CHORDS, 220, 700, 0.22), 3.4, 0.32, 4400, False)


# ---------------------------------------------------------------- 主题乐句
def voices(ns, n, tr=0, second=False):
    """主旋律：滑音独奏音色叠大提琴（第一声部）或小提琴（第二声部）"""
    p = Part(40 if second else 42, 0, 0.25 if second else -0.1, 1.0).sing(ns, v=84, tr=tr)
    x = np.zeros((n, 2))
    add(x, lead([(t, d, m + tr) for t, d, m in ns], n, 0.04, 2.0 if second else 0.0), 0, 0.16, 0.2 if second else -0.05)
    return x + play([p], n) * 1.3


def theme():
    """街上的主题乐句：每收到一片声片，街头配乐里就多出它的那两小节"""
    for i in range(1, 13):
        ns = notes(i)
        n = 12 * BEAT + 2 * SR
        vb = Part(11, 0, 0.3, 0.7)
        [vb.n(t, d + 1, m, 58, 0.004) for t, d, m in ns]
        out(f"mus_theme{i}", rev(voices(ns, n) + play([vb], n), 3.0, 0.42, 4200, False), None, -20, 2)


def shard():
    """声片重放：八音盒与独奏，带磁带抖动，前面留一拍"""
    for i in range(1, 13):
        ns = [(t + 1, d, m) for t, d, m in notes(i)]
        n = 13 * BEAT
        mb = Part(10, 0, 0.1, 0.8)
        [mb.n(t, d + 1, m + 12, 70, 0.004) for t, d, m in ns]
        x = voices(ns, n) + play([mb], n) * 0.9
        j = np.arange(n) + 16 * np.sin(TAU * 0.7 * np.arange(n) / SR)
        x = np.stack([np.interp(j, np.arange(n), x[:, c]) for c in (0, 1)], 1)
        x[: 10 * BEAT] += pads(SONG[i - 1][0].split(), 260, 900, 0.30)[: 10 * BEAT] * env(10 * BEAT, 0.5, 1.0)[:, None]
        hit(x, "vinyl_hiss", 0, 0.05)
        x = rev(x, 2.6, 0.36, 4600, False)
        out(f"shard_{i}", x * env(n, 0.01, 1.2)[:, None], None, -17, 2)


def ending(kind):
    """结局曲：同一首歌的四种结果"""
    intro, L = ENDS[kind]
    outro = ("Gm", "Bb", "Dm", "D")
    prog = [("Dm", "Bb")[k] for k in range(intro)] + [c for i in L for c in SONG[i - 1][0].split()] + list(outro)
    B = len(prog)
    n = B * 4 * BEAT + TAIL
    at = [((intro + 2 * k) * 4, i) for k, i in enumerate(L)]
    full, duo = kind != "return", kind == "duet"
    pi, st, vh, hn, ba, ha = (
        Part(0, 8, 0, 1.0),
        Part(49, 0, 0, 0.85),
        Part(49, 20, 0.2, 0.7),
        Part(60, 0, 0.3, 0.7),
        Part(49, 50, 0, 0.8),
        Part(46, 0, 0.35, 0.6),
    )
    for k, c in enumerate(prog):
        u = k / B
        r = TRI[c][0]
        pi.n(k * 4, 4, r + 12 if r < 34 else r, 58 + 14 * u, 0.015)
        for j, m in enumerate((CH[c][1], CH[c][2], CH[c][3], CH[c][4], CH[c][3], CH[c][2])):
            pi.n(k * 4 + 1 + j * 0.5, 1.6, m, 44 + 12 * u, 0.02)
        if k >= intro + (6 if kind == "return" else 2) and k < B - (2 if kind == "return" else 1):
            e = 70 + 40 * min(1, u * 1.4)
            st.cc(k * 4, 54, e, 2).cc(k * 4 + 2, e, 58, 2)
            [st.n(k * 4, 4.15, m, 58) for m in CH[c][1:]]
            ba.n(k * 4, 4.1, r, 60)
        if full and u > 0.45 and k < B - 2:
            hn.n(k * 4, 2, near(62, c), 68).n(k * 4 + 2, 2, near(65, c), 66)
            vh.cc(k * 4, 60, 104, 2.4).cc(k * 4 + 2.4, 104, 70, 1.6).n(k * 4, 4.1, near(81, c), 62)
        k % 2 == 1 and [ha.n(k * 4 + 2.5 + j * 0.25, 2, near(65 + 4 * j, c), 46 + 3 * j) for j in range(6)]
    x = play([pi], n) * 1.5 + play([st, vh, hn, ba, ha], n) * 1.15 + pads(prog, 240, 900, 0.25)[:n]
    v = np.zeros((n, 2))
    for k, (t0, i) in enumerate(at):
        ns = [(t0 + t, d, m) for t, d, m in notes(i)]
        if duo:  # 两件独奏先轮流，后合奏
            if k % 2 == 0 or k >= 4:
                v += voices(ns, n)
            if k % 2 == 1 or k >= 4:
                lo = [(t, d, SCALE[SCALE.index(m) - 2]) for t, d, m in ns] if k >= 4 else ns
                v += voices(lo, n, 0, True) * (0.8 if k >= 4 else 1)
        else:
            v += voices(ns, n)
            kind == "air" and k >= 3 and v.__iadd__(
                voices([(t, d, SCALE[SCALE.index(m) - 2]) for t, d, m in ns], n, 0, True) * 0.7
            )
    x += v * 1.25
    if full:
        g, _ = groove(8 * 4 * BEAT)
        s, e = (intro + 4) * 4 * BEAT, (B - 3) * 4 * BEAT
        i = np.arange(e - s) % len(g)
        x[s:e] += g[i] * 0.30 * np.clip(np.arange(e - s) / (8 * BEAT), 0, 1)[:, None]
        [hit(x, "drum_cymbal_soft", t0, 0.12, 0.2, 0.85) for t0, _ in at[2::2]]
    if duo:
        sx = Part(66, 0, 0.15, 0.8).sing(
            [(a, b, m) for a, b, m in ((2, 1.5, 69), (3.5, 0.5, 72), (4, 2, 74), (6, 0.5, 72), (6.5, 0.5, 69), (7, 0.9, 67))],
            v=72,
        )
        sx.sing(
            [
                ((B - 4) * 4 + a, b, m)
                for a, b, m in (
                    (0, 1.5, 74),
                    (1.5, 0.5, 72),
                    (2, 2, 70),
                    (4, 1, 74),
                    (5, 0.5, 72),
                    (5.5, 2.4, 70),
                    (8, 1, 69),
                    (9, 1, 67),
                    (10, 1.8, 65),
                    (12, 3.6, 62),
                )
            ],
            v=70,
        )
        x += play([sx], n) * 0.9
    return rev(x, 3.2, 0.30, 4600, False) * env(n, 0.02, 5.0)[:, None]


def sell():
    """卖掉：八音盒一句比一句少几个音，越走越慢，最后停在半句上"""
    n = 20 * 4 * BEAT + TAIL
    mb = Part(10, 0, 0.0, 1.0)
    t0, k = 4.0, 0
    for i, keep, st in ((1, 1.0, 1.0), (2, 0.85, 1.06), (6, 0.7, 1.14), (9, 0.55, 1.25), (12, 0.45, 1.4)):
        for t, d, m in notes(i)[: 5 if i == 12 else None]:
            R.random() < keep and mb.n(t0 + t * st, d * st + 1.5, m + 12, 66, 0.02)
        t0 += 8 * st + 2
    x = play([mb], n) * 1.6
    j = np.arange(n) + 40 * np.sin(TAU * 0.33 * np.arange(n) / SR)
    x = np.stack([np.interp(j, np.arange(n), x[:, c]) for c in (0, 1)], 1)
    b = pads(("Dm", "Dm", "Bb", "Gm", "Dm", "A", "Bb", "Gm", "Dm", "Dm") * 2, 200, 520, 0.5)[:n]
    [hit(b, "bd_boom", k * 4, 0.28, 0, 0.8, 180) for k in range(0, 20, 2)]
    return rev(x + b, 5.0, 0.45, 2800, False) * env(n, 0.5, 9.0)[:, None]


JOBS = dict(
    bed=lambda: out("mus_bed", bed(), 32),
    beat=lambda: out("mus_beat", beat(), 8),
    bass=lambda: out("mus_bass", bass(), 32),
    arp=lambda: out("mus_arp", arp(), 32),
    warm=lambda: out("mus_warm", warm(), 32),
    ave=lambda: out("mus_ave", ave(), 32),
    under=lambda: out("mus_under", under(), 32),
    bar=lambda: (x := jazz(1.5), out("mus_bar", x, 32), out("mus_barlo", lp(x, 420, 4), 32, -20, 1)),
    run=lambda: out("mus_run", run(), 8),
    sad=lambda: out("mus_sad", sad(), 32),
    tense=lambda: out("mus_tense", tense(), 32),
    hope=lambda: out("mus_hope", hope(), 32),
    title=lambda: out("mus_title", title(), 32),
    theme=theme,
    shard=shard,
    **{"end_" + k: lambda k=k: out("end_" + k, sell() if k == "sell" else ending(k), None, -17) for k in ENDS},
)

if __name__ == "__main__":
    for a in sys.argv[1:] or JOBS:
        JOBS[a]()
