"""人物语音生成（开发期工具，运行游戏不需要）。
第一步 raw ：MeloTTS 普通话声库（MIT）合成干声，缓存到 $VOICE_CACHE；可多进程并行，已有的跳过。
第二步 pack：WORLD 声码器按角色改基频/共振峰/气声，再叠加“声纹面具”音色，写入 assets/audio/voice/*.ogg 与口型包络 voice.json。
用法：TTS_DIR=声库目录 VOICE_CACHE=缓存目录 python tools/build_voice.py raw 0 4      # 第 0 片 / 共 4 片
      VOICE_CACHE=缓存目录 python tools/build_voice.py pack 0 4 ; python tools/build_voice.py index"""

import hashlib, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from game.cast import CAST
from game.story import Story, SHARDS
from game.things import AFTER

CACHE = os.environ.get("VOICE_CACHE", "/tmp/voice")
OUT = os.path.join(ROOT, "assets", "audio", "voice")
SR = 24000
key = lambda cid, t: hashlib.md5(f"{cid}|{t}".encode()).hexdigest()[:12]


def clean(t):
    t = (
        re.sub(r"（[^）]*）", "", t)
        .replace("……", "，")
        .replace("…", "，")
        .replace("——", "，")
        .replace("·", "")
        .replace("“", "")
        .replace("”", "")
        .replace("「", "")
        .replace("」", "")
    )
    return re.sub(r"^[，。\s]+|[，\s]+$", "", re.sub(r"，{2,}", "，", t))


def lines():
    """(角色, 原文) 去重后的全部有声台词"""
    o = {}
    for cid, nodes in Story().S.items():
        for nd in nodes.values():
            for l in nd.lines:
                if l.who == cid and not l.text.startswith("（"):
                    o[(cid, l.text)] = 1
    for cid, d in CAST.items():
        for b in d["barks"]:
            o[(cid, b)] = 1
    for e in AFTER.values():
        for cid, bs in e.items():
            for b in bs:
                o[(cid, b)] = 1
    return [k for k in o if clean(k[1]) and k[0] != "shen_mo"]


def voiced(x):
    """浊音帧数（5 ms 一帧）"""
    import pyworld as pw

    x = np.asarray(x, "f8")
    x = np.interp(np.arange(0, len(x), 44100 / 16000), np.arange(len(x)), x)
    return int((pw.harvest(x, 16000, 90.0, 600.0, 5.0)[0] > 0).sum())


def after_gap(x):
    """取停顿之后的那个字"""
    e = np.convolve(np.abs(x), np.ones(882) / 882, "same")
    q = np.nonzero(e > e.max() * 0.05)[0]
    g = np.diff(q)
    j = int(g.argmax())
    return x[max(0, q[j + 1] - 600) :] if g[j] > 2000 else x


def raw(i, n):
    import sherpa_onnx as so

    d = os.environ["TTS_DIR"]
    os.makedirs(CACHE, exist_ok=True)
    p = lambda x: os.path.join(d, x)
    e = so.OfflineTts(
        so.OfflineTtsConfig(
            model=so.OfflineTtsModelConfig(
                vits=so.OfflineTtsVitsModelConfig(model=p("model.onnx"), lexicon=p("lexicon.txt"), tokens=p("tokens.txt")),
                num_threads=1,
            ),
            rule_fsts=",".join(map(p, ("phone.fst", "date.fst", "number.fst"))),
        )
    )
    jobs = [("syl_" + c, c + "。", 0.75) for c in sorted(set("".join(v[1] for v in SHARDS.values())) - set("，"))] + [
        (key(c, t), clean(t), 1.0) for c, t in lines()
    ]
    for k, t, sp in jobs[i::n]:
        f = os.path.join(CACHE, k + ".npy")
        if not os.path.exists(f):
            a = e.generate(t, sid=0, speed=sp)
            x = np.asarray(a.samples, "f4")
            for t2, sp2 in (
                (t, 0.55),
                (t[0] + "，" + t, 0.8),
                ("好，" + t, 0.7),
                (t[0] + "，" + t, 0.6),
                (t, 0.4),
            ):  # 单字偶尔会合成得过短、没有浊音：换说法重试
                if not k.startswith("syl_") or voiced(x) > 30:
                    break
                x = (
                    after_gap(np.asarray(e.generate(t2, sid=0, speed=sp2).samples, "f4"))
                    if "，" in t2
                    else np.asarray(e.generate(t2, sid=0, speed=sp2).samples, "f4")
                )
            np.save(f + ".tmp.npy", x)
            os.replace(f + ".tmp.npy", f)


FX = {"qi": "bot", "ting": "holo", "lu": "radio", "tieshan": "radio", "baiya": "radio", "zero": "radio"}


def morph(cid, x):
    """基频、共振峰、语速、气声按角色变换；返回 24 kHz 单声道"""
    import pyworld as pw
    from scipy.signal import butter, sosfilt, fftconvolve

    var, pit, rate, tim = CAST[cid]["voice"]
    male = var[0] == "m"
    old = CAST[cid].get("stoop", 0) > 0
    x = np.interp(
        np.arange(0, len(x), 44100 / SR), np.arange(len(x)), sosfilt(butter(4, 10500, fs=44100, output="sos"), x.astype(float))
    )
    e = np.abs(x) > np.abs(x).max() * 0.02
    k = np.nonzero(e)[0]
    x = np.ascontiguousarray(x[max(0, k[0] - 700) : k[-1] + 2000])
    f, t = pw.dio(x, SR, f0_floor=95.0, f0_ceil=520.0, frame_period=5.0)
    f = pw.stonemask(x, f, t, SR)
    sp = pw.cheaptrick(x, f, t, SR)
    ap = pw.d4c(x, f, t, SR)
    v = f > 0
    r = np.random.default_rng(int(key(cid, "")[:6], 16))
    med = np.median(f[v]) if v.any() else 220.0
    tgt = 84 + pit * 0.95 if male else 168 + pit * 1.25
    fr = (0.835 + (tim - 1) * 0.30) if male else 1 + (tim - 1) * 0.42
    rng = (0.95 if old else 1.12) * (1.0 + 0.004 * (pit - 45))
    lf = np.where(v, np.log(np.maximum(f, 1) / med), 0) * (0.25 if cid == "qi" else rng)
    n = len(f)
    jit = np.convolve(r.normal(size=n), np.ones(9) / 9, "same") * (0.035 if old else 0.010)
    drift = 0.025 * np.sin(np.arange(n) * 0.005 * 2 * np.pi * 0.45 + r.uniform(0, 6))
    f2 = np.where(v, tgt * np.exp(lf + jit + drift * (cid != "qi")), 0.0)
    b = sp.shape[1]
    w = np.clip(np.arange(b) / fr, 0, b - 1)
    lo = w.astype(int)
    hi = np.minimum(lo + 1, b - 1)
    a = w - lo
    sp = np.exp(np.log(sp[:, lo] + 1e-16) * (1 - a) + np.log(sp[:, hi] + 1e-16) * a)
    ap = ap[:, lo] * (1 - a) + ap[:, hi] * a
    if old:
        ap = np.clip(ap**0.72, 1e-6, 1 - 1e-6)
    m = int(n * 165 / rate / (1.06 if not old else 1.0))
    q = np.linspace(0, n - 1, m)
    i0 = q.astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    a = q - i0
    f2 = np.where((f2[i0] > 0) & (f2[i1] > 0), f2[i0] * (1 - a) + f2[i1] * a, f2[np.round(q).astype(int)])
    sp = sp[i0] * (1 - a)[:, None] + sp[i1] * a[:, None]
    ap = ap[i0] * (1 - a)[:, None] + ap[i1] * a[:, None]
    y = pw.synthesize(
        np.ascontiguousarray(f2), np.ascontiguousarray(sp), np.ascontiguousarray(np.clip(ap, 1e-6, 1 - 1e-6)), SR, 5.0
    )
    y = sosfilt(butter(2, 70 if male else 120, "high", fs=SR, output="sos"), y)
    T = np.arange(len(y)) / SR
    fx = FX.get(cid)
    y /= np.sqrt((y[np.abs(y) > np.abs(y).max() * 0.05] ** 2).mean()) + 1e-9
    if fx == "bot":
        c = np.zeros(400)
        c[0] = 1
        c[120] = 0.55
        c[240] = 0.3
        y = np.convolve(y * (1 + 0.35 * np.sin(2 * np.pi * 95 * T)), c)[: len(y)]
    if fx == "radio":
        z = sosfilt(butter(2, (320, 3600), "band", fs=SR, output="sos"), y)
        y = np.tanh(z * 1.3) * 0.75 + y * 0.28
    if fx == "holo":
        z = np.interp(np.arange(len(y)) + 9 * np.sin(2 * np.pi * 0.9 * T) + 14, np.arange(len(y)), y)
        h = r.normal(size=int(1.1 * SR)) * np.exp(-np.arange(int(1.1 * SR)) / SR * 5.5)
        h = sosfilt(butter(2, (500, 7000), "band", fs=SR, output="sos"), h)
        h /= np.sqrt((h**2).sum())
        d = np.r_[y * 0.7 + z * 0.5, np.zeros(int(0.7 * SR))]
        y = d + fftconvolve(d, h)[: len(d)] * 0.45
        y[-2400:] *= np.linspace(1, 0, 2400)
    y = np.tanh(y * 0.20 * 1.25) / 1.05
    return y


def pack(i, n):
    import subprocess

    os.makedirs(OUT, exist_ok=True)
    for cid, t in lines()[i::n]:
        k = key(cid, t)
        src = os.path.join(CACHE, k + ".npy")
        dst = os.path.join(OUT, k + ".ogg")
        if not os.path.exists(src) or (os.path.exists(dst) and os.path.exists(os.path.join(CACHE, k + ".env"))):
            continue
        y = morph(cid, np.load(src))
        subprocess.run(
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
                "1",
                "-i",
                "-",
                "-c:a",
                "libvorbis",
                "-q:a",
                "2",
                dst,
            ],
            input=y.astype("f4").tobytes(),
            check=True,
        )
        h = SR // 30
        m = len(y) // h
        e = np.sqrt((y[: m * h].reshape(m, h) ** 2).mean(1))
        e = np.clip(e / (np.percentile(e, 92) + 1e-6), 0, 1) ** 0.8
        open(os.path.join(CACHE, k + ".env"), "w").write(
            json.dumps([round(len(y) / SR, 3), "".join("0123456789abcdefghijklmnopqrstuvwxyz"[int(v * 35)] for v in e)])
        )


def index():
    d = {}
    miss = 0
    for cid, t in lines():
        k = key(cid, t)
        p = os.path.join(CACHE, k + ".env")
        if os.path.exists(p):
            d[k] = json.load(open(p))
        else:
            miss += 1
    for f in os.listdir(OUT):
        if f.endswith(".ogg") and f[:-4] not in d:
            os.remove(os.path.join(OUT, f))  # 台词改动后遗留的旧录音
    json.dump(d, open(os.path.join(OUT, "voice.json"), "w"), separators=(",", ":"))
    print("语音", len(d), "缺", miss, "总时长", round(sum(v[0] for v in d.values())), "秒")


if __name__ == "__main__":
    a = sys.argv[1:]
    index() if a[0] == "index" else dict(raw=raw, pack=pack)[a[0]](int(a[1]), int(a[2]))
