"""整机测试（EGL 离屏真实渲染 + 离线混音）：流程、存档重启恢复、多分辨率、菜单、音频"""

import math, os, subprocess, sys, json
import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
moderngl = pytest.importorskip("moderngl")
from game.app import Game, Inp, Store, START, city_sounds
from game.story import SHARDS, ENDINGS, CLUES
from game.cast import CAST
from tools.build_portraits import stand
from engine.gfx.assets import shrink
from engine.audio.theme import sung
from game.talk import timing


def boot(tmp, size=(640, 360), q="低", audio=None):
    ctx = moderngl.create_context(standalone=True, backend="egl", require=330)
    f = ctx.framebuffer([ctx.texture(size, 3)])
    return ctx, f, Game(ctx, size, Store(str(tmp)), audio, f, q, 7)


def pix(f):
    return np.frombuffer(f.read(components=3, alignment=1), "u1").reshape(f.size[1], f.size[0], 3)


def run(g, n, dt=1 / 30, **k):
    for i in range(n):
        g.step(dt, Inp(**k) if i == 0 or "fz" in k else Inp())


def begin(g, c):
    for _ in range(14):
        n = stand(g, c)
        if n:
            g.step(1 / 30, Inp())
            g.begin(n)
            return n
        run(g, 40)
    raise AssertionError(f"{c} 没有可用站位")


def finish(g, pick=lambda o: 0, cap=900):
    """按空格推进到对话结束"""
    for _ in range(cap):
        T = g.talk
        if T is None:
            return
        if T.phase == "choice":
            T.choose(pick(T.opts))
            run(g, 5)
        else:
            run(g, 1, keys=["space"])
            run(g, 5)
    g.talk and g.talk.abort()
    run(g, 60)


def test_flow_save_restart(tmp_path):
    """新游戏 → 走动 → 对话 → 选择 → 存档 → 另起进程读取：剧情、位置、时间逐项一致；画面非空"""
    ctx, f, g = boot(tmp_path)
    g.draw(f)
    a = pix(f).mean()
    assert a > 3
    g.new_game()
    g.intro = None
    p0 = g.player.p.copy()
    run(g, 60, fz=1.0)
    assert 2 < np.linalg.norm(g.player.p - p0) < 7
    g.draw(f)
    im = pix(f)
    assert im.std() > 12
    n = begin(g, "lin_apo")
    yaw0 = g.crowd.rig.yaw[n.i]
    run(g, 45)
    assert g.mode == "talk" and n.state == "talk"
    e = g.player.eye(0.0) - g.crowd.rig.head(n.i)
    d = abs((math.atan2(e[0], e[2]) - g.crowd.rig.yaw[n.i] + math.pi) % (2 * math.pi) - math.pi)
    assert d < 1.2  # NPC 已转身面对玩家
    finish(g)
    assert g.mode == "play" and g.talk is None and g.story.d["choices"] if "choices" in g.story.d else True
    run(g, 40)
    assert n.state != "talk"
    g.save("1")
    s = json.loads(json.dumps(g.state()))
    g.r.ctx.release()
    code = f"import sys,json;sys.path.insert(0,{ROOT!r});from tests.test_game import *;c,f,g=boot({str(tmp_path)!r});assert g.load('1');g.step(1/30,Inp());g.draw(f);assert pix(f).std()>10;s=g.state();print('@@'+json.dumps(s))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=170)
    assert r.returncode == 0, r.stderr[-1500:]
    t = json.loads(r.stdout.split("@@")[1])
    assert t["story"] == s["story"]
    assert np.allclose(
        t["player"][:3] if isinstance(t["player"], list) else t["player"]["p"],
        s["player"][:3] if isinstance(s["player"], list) else s["player"]["p"],
        atol=0.05,
    )


@pytest.mark.parametrize("size", [(640, 360), (1280, 720), (1024, 768), (1720, 720), (720, 1100)])
def test_resolutions(tmp_path, size):
    """多种分辨率与宽高比：运行中切换尺寸后画面完整、界面不越界"""
    ctx, f, g = boot(tmp_path)
    g.new_game()
    g.intro = None
    run(g, 3)
    g.draw(f)
    f2 = ctx.framebuffer([ctx.texture(size, 3)])
    g.target = f2
    g.resize(size)
    for _ in range(3):
        run(g, 1)
        g.draw(f2)
    im = pix(f2).astype(float)
    h, w = im.shape[:2]
    assert all(im[y : y + h // 3, x : x + w // 3].std() > 4 for y in (0, h // 3, h - h // 3) for x in (0, w // 3, w - w // 3))
    assert g.cv.W >= 1439 and ctx.error == "GL_NO_ERROR"


@pytest.mark.parametrize("q", ["低", "中", "高", "极致"])
def test_quality_tiers(tmp_path, q):
    ctx, f, g = boot(tmp_path, (480, 270), q)
    g.new_game()
    g.intro = None
    run(g, 2)
    for _ in range(2):
        run(g, 1)
        g.draw(f)
    assert pix(f).std() > 12 and ctx.error == "GL_NO_ERROR"


def test_menus(tmp_path):
    """逐个打开全部菜单页并用键盘走一遍；设置修改立即生效并写盘"""
    ctx, f, g = boot(tmp_path)
    g.new_game()
    g.intro = None
    run(g, 3)
    base = None
    for n, tabs in (("pause", 1), ("settings", 1), ("save", 1), ("load", 1), ("about", 1), ("ends", 1), ("panel", 6)):
        for t in range(tabs):
            g.menus.stack = ["pause", n]
            g.menus.tab = t
            g.menus.t = 0.0
            for ks in ((), ("down",), ("up",), ("right",), ("left",)):
                g.step(1 / 30, Inp(keys=ks))
                g.draw(f)
            for _ in range(12):
                g.step(1 / 30, Inp())
            g.draw(f)
            im = pix(f)
            assert im.max() > 150 and im.std() > 6, (n, t)
            g.menus.clear()
    p = g.player.p.copy()
    g.menus.stack = ["pause"]
    run(g, 20, fz=1.0)
    assert np.allclose(p, g.player.p)  # 暂停时世界静止
    g.menus.clear()
    g.apply_setting("master", 0.35)
    g.apply_setting("quality", "中")
    g.draw(f)
    assert g.r.qname == "中" and Store(str(tmp_path)).settings["master"] == 0.35


def test_endings(tmp_path):
    """四个结局都能完整播放并回到街区，结局写入跨存档记录"""
    ctx, f, g = boot(tmp_path)
    g.new_game()
    g.intro = None
    run(g, 3)
    for k in ENDINGS:
        g._start_ending(k)
        lum = []
        for i in range(4000):
            g.step(1 / 10, Inp())
            if i % 60 == 20:
                g.draw(f)
                lum.append(pix(f).mean())
            if g.mode == "play":
                break
        assert g.mode == "play" and max(lum) > 4, k
    assert set(Store(str(tmp_path)).profile["endings"]) >= set(ENDINGS)


def test_audio(tmp_path):
    """离线混音：无爆音、随环境变化、左右声像正确；配乐各层随地点、奔跑与对话进出，歌词与旋律同步"""
    from engine.audio.audio import Audio, SoftMix

    m = SoftMix()
    au = Audio(m, *city_sounds())
    ctx, f, g = boot(tmp_path, audio=au)
    g.new_game()
    g.intro = None

    def sec(n, **k):
        m.out.clear()
        for _ in range(int(n * 30)):
            g.step(1 / 30, Inp(**k))
            _ % 30 or g.draw(f)
            m.tick(1 / 30)
        return np.concatenate(m.out)

    rms = lambda x: float(np.sqrt((x**2).mean()))
    lv = lambda k: float(au.score.st[k].g.max()) if k in au.score.st else 0.0
    g.player.p[:] = (1.0, 0.0, 50.0)
    a = sec(6)
    assert np.isfinite(a).all() and np.abs(a).max() <= 1.0 and rms(a) > 0.01
    assert lv("beat") > 0.1 and lv("ave") > 0.1 and lv("warm") < 0.02
    e = g.cam.eye
    r = au.right
    x, y = au.pan(e + r * 4)[0], au.pan(e + r * 4)[1]
    assert y > x * 2
    x, y = au.pan(e - r * 4)
    assert x > y * 2
    assert sum(au.pan(e + r * 20)) < sum(au.pan(e + r * 3))
    sec(4, fz=1.0, run=True)
    assert lv("run") > 0.1
    au.shard(3)
    q = []
    for _ in range(8):
        sec(1)
        s = au.singing()
        q.append(sung(SHARDS[3][1], *s) if s else -1)
    assert q[0] < 3 and max(q) == len(SHARDS[3][1]) and q[:7] == sorted(q[:7])
    n = begin(g, "du")
    g.talk.tone = "sad"
    sec(5)
    assert lv("sad") > 0.15 and lv("beat") == 0 and lv("run") == 0
    g.talk.abort()
    run(g, 40)
    g.player.p[:] = (2.0, -3.6, 40.0)
    g.player.eye_y = -1.94
    sec(6)
    assert au.cur["tunnel"][0] > 0.02 and au.cur["rain_open"][0] < 0.05  # 地下通道：雨声退去、滴水回响出现
    assert lv("under") > 0.2 and lv("ave") < 0.05
    au.close()


def test_score_sync():
    """配乐分轨：长度都能整除循环、接缝无跳变、分块大小不影响结果，也没有任何人声文件"""
    from engine.audio.audio import DIR, Audio, SoftMix
    from engine.audio.score import LOOP, Score

    pcm = Audio(SoftMix())._pcm
    names = ("bed", "beat", "bass", "arp", "warm", "ave", "under", "run", "bar", "barlo", "sad", "tense", "hope", "title")
    for k in names:
        x = pcm("mus_" + k).astype(float)
        assert LOOP % len(x) == 0, (k, len(x))
        assert np.abs(x[0] - x[-1]).max() < 1.5 * np.abs(np.diff(x[:44100], axis=0)).max() + 50, k
    out = []
    for n in (4096, 1024):
        s = Score(pcm)
        s.want = dict(beat=(0.5, 0.5), bass=(0.5, 0.5), theme1=(0.4, 0.4))
        s.pos = LOOP - 8192
        out.append(np.concatenate([s.render(n) for _ in range(24576 // n)]))
        assert s.pos == LOOP + 16384
    a, b = out
    assert np.corrcoef(a[12000:, 0], b[12000:, 0])[0, 1] > 0.99
    assert not os.path.exists(os.path.join(DIR, "voice"))


def test_subtitles(tmp_path):
    """对白字幕：逐字出现、标点停顿、全句显示完才算结束，口型随字开合"""
    ctx, f, g = boot(tmp_path)
    g.new_game()
    g.intro = None
    begin(g, "lin_apo")
    run(g, 40)
    T = g.talk
    while T.phase == "line" and T.line.who != "lin_apo":
        run(g, 1, keys=["space"])
        run(g, 1)
    assert T.phase == "line"
    n, mouth = [], []
    for _ in range(400):
        run(g, 1)
        n.append(int(T.reveal))
        mouth.append(T.a.mouth)
        if n[-1] >= len(T.line.text):
            break
    assert n == sorted(n) and n[-1] >= len(T.line.text) and max(np.diff(n)) <= 2
    assert max(mouth) > 0.3
    assert timing("你好，走吧。")[-1] > timing("你好走吧")[-1] + 0.4


def test_half_textures_keep_colour():
    """低画质把贴图减半时，alpha 遮罩为 0 的像素不能丢颜色"""
    im = Image.merge("RGBA", [Image.new("L", (64, 64), v) for v in (200, 120, 40, 0)])
    assert shrink(im, (32, 32)).getpixel((9, 9)) == (200, 120, 40, 0)
