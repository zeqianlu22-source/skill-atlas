"""录像：用脚本化的键鼠输入驱动真实引擎，固定步长逐帧渲染，声音由离线混音器同步生成。
用法：python tools/record.py 场景 [片号 总片数] [--size 1280x720] [--fps 30] [--quality 高] [--dry]
场景：walk 第一人称移动 / npc 行走与动画 / talk 剧情对话与动作 / ui 界面。
各片独立从头模拟（结果逐帧一致），只渲染自己负责的帧，因此可以并行；最后用 join 拼接：python tools/record.py join 场景"""

import argparse, math, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import moderngl
from game.app import Game, Inp, Store, city_sounds
from engine.audio.audio import Audio, SoftMix
from game.app import norm
from game.app import CYAN, YEL, WHITE
from tools.screenshots import fill

OUT = os.path.join(ROOT, "out", "rec")
CUT = object()  # 产出 CUT：推进一步模拟但不录（剪辑点）


class Pilot:
    """自动驾驶员：只产生玩家也能产生的输入（方向键、鼠标位移、按键）"""

    def __init__(self, g):
        self.g = g
        self.dy = self.dp = 0.0

    def turn(self, yaw, pitch=0.0, dt=1 / 30, rate=2.4):
        p = self.g.player
        e = (yaw - p.yaw + math.pi) % (2 * math.pi) - math.pi
        k = 0.0021 * self.g.set["sens"]
        w = max(-rate, min(rate, e * 3.4))
        self.dy += (w - self.dy) * 0.22
        q = max(-1.2, min(1.2, (pitch - p.pitch) * 3.0))
        self.dp += (q - self.dp) * 0.2
        return dict(dx=self.dy * dt / k, dy=-self.dp * dt / k)

    def to(self, x, z, run=False, pitch=0.0, near=0.6, look=None, cap=600):
        """走到 (x,z)；look 给定时视线看向该点（因此会出现平移、后退）"""
        p = self.g.player
        for _ in range(cap):
            dx, dz = x - p.p[0], z - p.p[2]
            if math.hypot(dx, dz) < near:
                return
            a = math.atan2(dx, -dz)
            v = self.turn(math.atan2(look[0] - p.p[0], -(look[1] - p.p[2])) if look else a, pitch)
            r = a - p.yaw
            f, t = math.cos(r), math.sin(r)
            q = lambda u: 0.0 if abs(u) < 0.38 else math.copysign(1.0, u)
            yield Inp(fx=q(t), fz=q(f), run=run, **v)
        print("未到达", (x, z), p.p.round(2), flush=True)

    def hold(self, n, yaw=None, pitch=0.0, **k):
        for _ in range(n):
            yield Inp(**self.turn(self.g.player.yaw if yaw is None else yaw, pitch), **k)


def put(g, x, y, z, yaw, pitch=0.0):
    p = g.player
    p.p[:] = x, y, z
    p.v[:] = 0
    p.eye_y = y + 1.66
    p.yaw, p.pitch = yaw, pitch
    g.sc.cut = True
    g.r.expo = None
    g.hud.rt = 0.0


def walk(g, P):
    g.new_game()
    g.intro = None
    put(g, -10.9, 0.15, 30.0, 0.1)
    p = g.player
    for _ in range(20):
        yield CUT
    yield from P.hold(24, 0.1, 0.05)
    yield from P.to(-10.6, 22.0)
    yield from P.hold(16, 0.9, 0.22)
    yield from P.hold(18, -0.5, 0.12)
    yield from P.to(-10.3, 12.5)
    for k in ((1, 0), (-1, 0), (0, -1)):
        yield from P.hold(24, 0.15, 0.02, fx=k[0], fz=k[1])
        yield from P.hold(7, 0.15)
    yield from P.hold(26, 0.15, 0.0, fx=1.0, fz=1.0)
    yield from P.hold(10, 0.2)  # 斜向移动
    yield from P.to(-8.2, 7.2)
    yield from P.hold(14, -0.2, -0.5)
    yield from P.to(-8.2, -7.0, pitch=-0.18)
    yield from P.to(-10.6, -9.0)  # 下人行道、过斑马线、上人行道
    yield from P.to(-12.0, -7.6, look=(-40.0, -7.0))
    yield from P.to(-24.0, -7.2, run=True)
    yield from P.to(-38.0, -7.2, run=True)
    yield from P.to(-46.0, -8.5, run=True)
    yield from P.to(-46.2, -14.0)  # 奔跑到哑巷口
    yield from P.hold(20, 0.0, 0.3)
    yield from P.to(-48.6, -16.0, near=0.4)
    yield from P.hold(46, -1.57, -0.12, fz=1.0)
    yield from P.hold(26, -1.57, -0.12, fx=1.0, fz=1.0)  # 顶住柜台：碰撞滑动
    yield from P.hold(10, -1.2, 0.05)
    yield from P.to(-47.0, -15.5, look=(-52.0, -16.0))
    yield from P.to(-46.3, -26.0)
    yield from P.to(-45.6, -38.0, run=True)
    yield from P.hold(40, 2.4, 0.12)
    yield from P.hold(20, 3.0, 0.05)


def pick(g, ok):
    """快进模拟直到出现满足条件的人物"""
    for _ in range(3000):
        c = [n for n in g.crowd.n if ok(n)]
        if c:
            return c[0]
        g.step(1 / 30, Inp())
    raise SystemExit("没有找到合适的镜头")


def npc(g, P):
    g.new_game()
    g.intro = None
    put(g, 0.0, 0.15, 108.0, 0.0)
    g._ui = lambda tg: None
    r = g.crowd.rig
    g.mode = "play"
    cam = {}

    def view():
        return cam["e"], norm(cam["a"] - cam["e"]), math.radians(cam["f"]), 0.0, False

    g._camera = view
    clear = lambda a, b: g.world.los(np.asarray(a, float), np.asarray(b, float), 0.0)

    def left(n):
        q = [np.array([r.pos[n.i][0], r.pos[n.i][2]])] + [np.array(k[:2]) for k in n.path[n.k :]]
        return sum(np.linalg.norm(b - a) for a, b in zip(q, q[1:]))

    def follow(n, sec, off, look, fov, tau=7.0, yaw=None):
        """跟拍：off/look 为相对人物的 (右, 上, 前)；机位平滑跟随；给定 yaw 时方位固定，不随人物转身"""
        y = r.yaw[n.i] if yaw is None else yaw
        c = None
        pos = r.pos[n.i].copy()
        for k in range(int(sec * 30)):
            i = n.i
            if yaw is None:
                y += ((r.yaw[i] - y + math.pi) % (2 * math.pi) - math.pi) * 0.035
            pos += (r.pos[i] - pos) * (1 if c is None else 0.5)
            F = np.array([math.sin(y), 0, math.cos(y)])
            R = np.array([-math.cos(y), 0, math.sin(y)])
            e = pos + R * off[0] + (0, off[1], 0) + F * off[2]
            a = pos + R * look[0] + (0, look[1], 0) + F * look[2]
            for q in np.arange(1.0, 0.35, -0.07):
                w = a + (e - a) * q
                if clear(a, w) and not g.world.push(w[0], w[2], w[1] - 0.3, 0.2, 0.0, 0.5)[2]:
                    break
            e = a + (e - a) * q
            c = e if c is None else c + (e - c) * (1 - math.exp(-tau / 30))
            cam.update(e=c.copy(), a=a, f=fov)
            if k == 0:
                g.sc.cut = True
                g.r.expo = None
            yield Inp()

    def room(n, off, at=None, y=None):
        """这个机位是否完全没有遮挡和碰撞；at 为人物将要到达的位置"""
        y = r.yaw[n.i] if y is None else y
        at = r.pos[n.i] if at is None else at
        e = (
            at
            + np.array([-math.cos(y), 0, math.sin(y)]) * off[0]
            + (0, off[1], 0)
            + np.array([math.sin(y), 0, math.cos(y)]) * off[2]
        )
        return (
            clear(at + (0, 1.0, 0), e)
            and clear(at + (0, 0.3, 0), e)
            and not g.world.push(e[0], e[2], e[1] - 0.3, 0.25, 0.0, 0.5)[2]
        )

    def way(n):
        """人物到目的地途经的各点"""
        q = [r.pos[n.i][[0, 2]]] + [np.array(k[:2], float) for k in n.path[n.k :]]
        return [np.array([p[0], r.pos[n.i][1], p[1]]) for a, b in zip(q, q[1:]) for p in ((a + b) / 2, b)]

    def side(n, d, y=0.9):
        i = n.i
        R = np.array([-math.cos(r.yaw[i]), 0, math.sin(r.yaw[i])])
        return next(
            (
                s
                for s in (1, -1)
                if clear(r.pos[i] + (0, 1.0, 0), r.pos[i] + R * s * d + (0, y, 0))
                and not g.world.push(*(r.pos[i] + R * s * d)[[0, 2]], 0.15, 0.3)[2]
            ),
            0,
        )

    near = lambda n: np.sort(np.hypot(*(r.pos[:, [0, 2]] - r.pos[n.i][[0, 2]]).T))[1] > 3.2  # 附近没人挡镜头
    W = (
        lambda n, L, d=3.0: near(n)
        and n.state == "walk"
        and n.k > 0
        and left(n) > L
        and side(n, d)
        and g.traffic is not None
        and r.pos[n.i][1] > -0.1
        and abs(r.pos[n.i][2]) < 80
    )
    used = []
    new = lambda n: n.id not in used
    n = pick(g, lambda n: new(n) and W(n, 13) and n.d["carry"] == "idle")
    used.append(n.id)
    sd = side(n, 3.0)
    yield from follow(n, 7.5, (3.0 * sd, 1.05, 0.3), (0, 0.92, 0.25), 42)  # 侧面全身
    n = pick(g, lambda n: new(n) and W(n, 9, 1.8))
    used.append(n.id)
    sd = side(n, 1.8)
    yield from follow(n, 5.5, (1.75 * sd, 0.42, 0.1), (0, 0.38, 0.15), 44)  # 腿脚近景
    n = pick(g, lambda n: new(n) and W(n, 10) and "umbrella" in n.d["carry"])
    used.append(n.id)
    yield from follow(n, 6.0, (0.5, 1.45, 3.4), (0, 1.12, 0), 40)  # 正面撑伞
    n = pick(g, lambda n: new(n) and n.state == "wait" and n.timer < 1.0)
    used.append(n.id)
    q = r.pos[n.i]
    ex = -math.copysign(5.4, q[0]) * 0.2
    yield from follow(n, 14.0, (2.6 * (side(n, 2.6) or 1), 1.25, 1.9), (0, 1.0, 0.5), 46, 3.0)  # 等灯、过街
    seat = [(1.5 * k, 1.3, 2.7) for k in (1, -1)]  # 座位的斜前方
    ok = lambda n, o: all(room(n, o, q, n.goal["yaw"]) for q in (None, *way(n)))
    n = pick(
        g,
        lambda n: new(n)
        and n.state == "walk"
        and 2.4 < left(n) < 3.6
        and n.goal["kind"] == "sit"
        and near(n)
        and any(ok(n, o) for o in seat),
    )
    used.append(n.id)
    o = next(o for o in seat if ok(n, o))
    yield from follow(n, 6.0, o, (0, 0.8, 0), 38, 2.5, n.goal["yaw"])  # 走近、转身、坐下
    n = pick(
        g,
        lambda n: new(n)
        and n.state == "act"
        and n.timer < 1.6
        and n.id != "owen"
        and n.spot["kind"] != "sit"
        and room(n, (2.6 * side(n, 2.8), 1.3, 1.6))
        and r.pos[n.i][1] > 0,
    )
    used.append(n.id)
    yield from follow(n, 7.0, (2.6 * side(n, 2.8), 1.3, 1.6), (0, 0.95, 0), 46, 2.5)  # 活动结束、重新起步
    for act in ("smoke", "call", "talk", "drink"):
        c = [
            n
            for n in g.crowd.n
            if new(n)
            and side(n, 1.5)
            and room(n, (0.7 * side(n, 1.5), 1.45, 1.9))
            and n.state == "act"
            and act in g.crowd.act[n.i].act
            and n.timer > 5
        ]
        if c:
            n = c[0]
            used.append(n.id)
            yield from follow(n, 4.0, (0.7 * (side(n, 1.5) or 1), 1.45, 1.9), (0, 1.15, 0), 40, 2.0)
    n = pick(g, lambda n: new(n) and W(n, 14) and n.d["sp"] > 1.2 if "sp" in n.d else new(n) and W(n, 14))
    yield from follow(n, 6.0, (-0.4, 1.7, -3.2), (0, 1.1, 1.0), 48)  # 背后跟随


def meet(g, P, c, dist=2.6):
    """剪到人物面前（等到有合适站位），返回人物"""
    from tools.build_portraits import stand

    n = None
    while n is None:
        n = stand(g, c)
        if n is None:
            for _ in range(20):
                yield CUT
    e = g.player.eye(0.0)
    h = g.crowd.rig.head(n.i)
    d = h - e
    g.player.yaw = math.atan2(d[0], -d[2])
    g.player.pitch = math.atan2(d[1], math.hypot(d[0], d[2]))
    g.sc.cut = True
    g.r.expo = None
    for _ in range(6):
        yield CUT


def chat(g, picks, cap=40.0, lines=99):
    """对话：读完每句停一下再继续；picks 依次给出要按的数字键"""
    picks = list(picks)
    hold = 0
    k = 0
    while g.talk is not None and k < cap * 30:
        T = g.talk
        k += 1
        ks = []
        if T.phase == "line" and T.reveal >= len(T.line.text) and (T.voice is None or T.voice.done()):
            hold += 1
            if hold > 9:
                ks = ["space"]
                hold = 0
                lines -= 1
        elif T.phase == "choice":
            hold += 1
            want = picks[0] if picks else len(T.opts)
            if hold > 34 and T.sel != want - 1 and hold % 9 == 0:
                ks = ["down"]
            elif hold > 46 + 9 * want and T.sel == want - 1:
                ks = [str(want)]
                picks and picks.pop(0)
                hold = 0
        yield Inp(keys=ks)
        if lines <= 0:
            return


def talk(g, P):
    g.new_game()
    g.intro = None
    put(g, -46.3, 0.15, -10.0, -0.1)
    p = g.player
    for _ in range(20):
        yield CUT
    n = g.crowd.by["lin_apo"]
    h = g.crowd.rig.pos[n.i]
    yield from P.to(-46.8, -15.0)
    yield from P.to(h[0] + 2.3, h[2] + 0.5, near=0.35)
    d = g.crowd.rig.head(n.i) - p.eye(0.0)
    yield from P.hold(26, math.atan2(d[0], -d[2]), math.atan2(d[1], math.hypot(d[0], d[2])))
    yield Inp(keys=["f"])
    yield from chat(g, (1,), 90.0, 9)
    yield Inp(keys=["escape"])
    yield from P.hold(60)
    for c, pk, ln in (
        ("lu", (1,), 4),
        ("laok", (1,), 4),
        ("nana", (), 1),
        ("qi", (1,), 3),
        ("chengyinuo", (), 2),
        ("zhao", (), 2),
    ):
        yield from meet(g, P, c)
        m = g.crowd.by[c]
        yield Inp(keys=["f"]) if g.target is m else Inp()
        if g.talk is None:
            g.begin(m)
        yield from chat(g, pk, 34.0, ln)
        if g.talk is not None:
            g.talk.abort()
        for _ in range(34):
            yield Inp()
        print(c, flush=True)


def ui(g, P):
    """标题 → 新游戏 → 行走 HUD → 档案各页 → 设置 → 存档 → 读档"""
    key = lambda *k: Inp(keys=k)

    def wait(n):
        for _ in range(n):
            yield Inp()

    yield from wait(96)
    yield key("down")
    yield from wait(14)
    yield key("up")
    yield from wait(12)
    g.new_game()
    yield from wait(60)
    g.intro = None
    put(g, -46.3, 0.15, -11.0, -0.1)
    yield from wait(20)
    yield from P.to(-46.6, -20.0)
    yield from P.hold(20, -0.9, 0.0)
    fill(g)  # 按剧情规则随机走完一部分选项，档案各页才有内容可看
    g.story.events.clear()
    g.story.apply([f"shard:{next(i for i in range(1, 13) if i not in g.story.d['shards'])}"], "lin_apo")
    g._story_events()
    yield from wait(100)
    yield key("tab")
    yield from wait(56)
    for _ in range(5):
        yield key("e")
        yield from wait(20)
        yield key("down")
        yield from wait(12)
        yield key("down")
        yield from wait(24)
    yield key("escape")
    yield from wait(20)
    yield key("escape")
    yield from wait(34)
    g.menus.open("settings")
    yield from wait(30)
    for k in ("right", "left", "down", "down", "down", "right", "right", "left", "down", "down", "right", "left"):
        yield key(k)
        yield from wait(9)
    yield key("escape")
    yield from wait(16)
    g.menus.open("save")
    yield from wait(26)
    yield key("right")
    yield from wait(10)
    yield key("right")
    yield from wait(12)
    yield key("return")
    yield from wait(40)
    yield key("escape")
    yield from wait(12)
    g.menus.open("load")
    yield from wait(50)
    yield key("escape")
    yield from wait(10)
    yield key("escape")
    yield from wait(40)


def overlay(g, inp, held):
    """录像上的按键显示（仅录制工具绘制，游戏本身没有）"""
    c = g.cv
    c.begin(g.size, g.t)
    x, y, w = 34, c.H - 330, 46
    for k in held:
        held[k] = max(0.0, held[k] - 0.12)
    for k, on in (("W", inp.fz > 0), ("S", inp.fz < 0), ("A", inp.fx < 0), ("D", inp.fx > 0), ("SHIFT", inp.run and inp.fz > 0)):
        held[k] = 1.0 if on else held.get(k, 0.0)
    for k, bx, by, bw in (("W", 1, 0, 1), ("A", 0, 1, 1), ("S", 1, 1, 1), ("D", 2, 1, 1), ("SHIFT", 0, 2, 3)):
        X, Y, Wd, a = x + bx * (w + 6), y + by * (w + 6), bw * w + (bw - 1) * 6, held[k]
        c.panel(
            X, Y, Wd, w, tuple(np.array((0.02, 0.03, 0.05)) * (1 - a) + np.array(YEL) * a), 0.72, CYAN if a < 0.5 else YEL, 0.8
        )
        c.text(X + Wd / 2, Y + w / 2 + 7, k, 20, WHITE if a < 0.5 else (0, 0, 0), 1.0, "b", 0.5)
    c.flush()


def main():
    A = argparse.ArgumentParser()
    A.add_argument("scene")
    A.add_argument("part", nargs="*")
    A.add_argument("--size", default="1280x720")
    A.add_argument("--fps", type=int, default=30)
    A.add_argument("--quality", default="高")
    A.add_argument("--dry", action="store_true")
    A.add_argument("--shots", default="")
    o = A.parse_args()
    if o.scene == "join":
        return join(o.part[0])
    i, n = map(int, o.part) if o.part else (0, 1)
    W, H = map(int, o.size.split("x"))
    ctx = moderngl.create_context(standalone=True, backend="egl", require=330)
    f = ctx.framebuffer([ctx.texture((W, H), 3)])
    mix = SoftMix()
    g = Game(ctx, (W, H), Store(tempfile.mkdtemp()), Audio(mix, *city_sounds()), f, o.quality, 7)
    d = os.path.join(OUT, o.scene)
    os.makedirs(d, exist_ok=True)
    g.set["music"] = 0.55
    g.set["quality"] = o.quality
    dt = 1 / o.fps
    total = os.path.join(d, "frames.txt")
    N = int(open(total).read()) if os.path.exists(total) else 10**9
    a, b = (0, 0) if o.dry else (N * i // n, N * (i + 1) // n)
    shots = {int(k) for k in o.shots.split(",") if k}
    out = (
        None
        if o.dry
        else subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-r",
                str(o.fps),
                "-i",
                "-",
                "-vf",
                "vflip",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                os.path.join(d, f"p{i:02d}.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    )
    k = 0
    held = {}
    snd = []
    P = Pilot(g)
    keys = o.scene in ("walk",)
    for inp in globals()[o.scene](g, P):
        cut = inp is CUT
        g.step(dt, Inp() if cut else inp)
        if cut:
            mix.tick(dt)
            mix.out.clear()
            continue
        snd.append(mix.tick(dt))
        mix.out.clear()
        near = a - 10 <= k < b or (o.dry and any(0 <= q - k < 10 for q in shots))
        if near:
            g.draw(f)
            keys and overlay(g, inp, held)
            if a <= k < b:
                out.stdin.write(f.read(components=3, alignment=1))
            if k in shots:
                from PIL import Image

                Image.frombytes("RGB", (W, H), f.read(components=3, alignment=1)).transpose(Image.FLIP_TOP_BOTTOM).save(
                    os.path.join(d, f"s{k:05d}.png")
                )
        else:
            g._prepare()()  # 不渲染，但镜头与特效计时照常推进
            if g.menus.top:
                f.use()
                g._ui(f)
            keys and overlay_state(inp, held)
        k += 1
        if k >= b and not o.dry:
            break
    if o.dry:
        import wave

        x = (np.clip(np.concatenate(snd), -1, 1) * 32767).astype("<i2")
        w = wave.open(os.path.join(d, "a.wav"), "wb")
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(mix.sr if hasattr(mix, "sr") else 44100)
        w.writeframes(x.tobytes())
        w.close()
        open(total, "w").write(str(k))
        print(
            o.scene,
            "帧数",
            k,
            "时长 %.1f s" % (k * dt),
            "声音 %.1f s" % (len(x) / 44100),
            "峰值 %.2f RMS %.3f" % (abs(x).max() / 32767, np.sqrt((x.astype(float) ** 2).mean()) / 32767),
        )
    else:
        out.stdin.close()
        out.wait()
        print(o.scene, i, "完成", b - a, "帧")


def overlay_state(inp, held):
    for k, on in (("W", inp.fz > 0), ("S", inp.fz < 0), ("A", inp.fx < 0), ("D", inp.fx > 0), ("SHIFT", inp.run and inp.fz > 0)):
        held[k] = 1.0 if on else max(0.0, held.get(k, 0.0) - 0.12)


def join(sc):
    d = os.path.join(OUT, sc)
    L = sorted(p for p in os.listdir(d) if p.startswith("p") and p.endswith(".mp4"))
    open(os.path.join(d, "list.txt"), "w").write("".join(f"file '{p}'\n" for p in L))
    o = os.path.join(ROOT, "out", sc + ".mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-i",
            os.path.join(d, "list.txt"),
            "-i",
            os.path.join(d, "a.wav"),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            o,
        ],
        check=True,
    )
    print(o, os.path.getsize(o) // 1024, "KB")


if __name__ == "__main__":
    main()
