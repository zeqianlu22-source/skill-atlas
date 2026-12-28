"""人物档案头像：在引擎里逐个走近人物、进入对话取景后截取半身像（真实渲染，非绘制）。
用法：python tools/build_portraits.py 0 2    # 第 0 片 / 共 2 片，可并行；第三个参数可指定角色 id 列表"""

import math, os, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import moderngl
from PIL import Image
from game.app import Game, Inp, Store
from game.cast import CAST
from game.talk import Shot


def stand(g, c):
    """玩家可到达、能看见该 NPC 的站位；正面优先"""
    n = g.crowd.by[c]
    r = g.crowd.rig
    p = r.pos[n.i]
    h = r.yaw[n.i]
    best = None
    for d in (1.5, 1.8, 2.1, 2.4, 2.8, 3.2):
        for da in (0, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.5, -1.5, 2.2, -2.2, 3.1):
            x, z = p[0] + math.sin(h + da) * d, p[2] + math.cos(h + da) * d
            gy = g.world.ground1(x, p[1], z)
            if (
                abs(gy - p[1]) > (1.0 if c == "ting" else 0.6)
                or not g.nav.walk(x, z, 1 if p[1] < -1 else 0)
                or g.world.push(x, z, gy, 0.3)[2]
                or not g.world.los(np.array([x, gy + 1.66, z]), r.head(n.i), 0.5)
            ):
                continue
            q = abs(da) + d * 0.25
            if best is None or q < best[0]:
                best = (q, x, gy, z)
    if best is None:
        return None
    _, x, gy, z = best
    q = g.player
    q.p[:] = x, gy, z
    q.v[:] = 0
    q.eye_y = gy + 1.66
    q.yaw = math.atan2(p[0] - x, -(p[2] - z))
    q.pitch = 0
    return n


if __name__ == "__main__":
    i, n = int(sys.argv[1]), int(sys.argv[2])
    ids = sys.argv[3].split(",") if len(sys.argv) > 3 else list(CAST)
    ctx = moderngl.create_context(standalone=True, backend="egl", require=330)
    f = ctx.framebuffer([ctx.texture((720, 960), 3)])
    g = Game(ctx, (720, 960), Store(tempfile.mkdtemp()), None, f, "高", 11)
    g.new_game()
    g.intro = None
    g._ui = lambda tg: None
    out = os.path.join(ROOT, "assets", "tex", "portraits")
    os.makedirs(out, exist_ok=True)
    for _ in range(4):
        g.step(1 / 30, Inp())
    for c in ids[i::n]:
        npc = None
        for _ in range(12):  # 正在走动或被遮挡时稍等再取
            npc = stand(g, c)
            if npc:
                break
            for _ in range(45):
                g.step(1 / 30, Inp())
        if npc is None:
            print("跳过", c)
            continue
        g.step(1 / 30, Inp())
        g.begin(npc)
        T = g.talk
        for k in range(48):
            g.step(1 / 30, Inp())
        h = g.crowd.rig.head(npc.i)
        y = g.crowd.rig.yaw[npc.i]
        ok = None
        for a in (0.42, -0.42, 0.2, -0.2, 0.7, -0.7, 0.0):
            for d in (1.35, 1.15, 0.95):
                e = h + np.array([math.sin(y + a) * d, 0.03, math.cos(y + a) * d])
                if ok is None and T._clear(h, e):
                    ok = Shot(e, h + (0, -0.115, 0), 2 * math.atan(0.30 / d))
        if ok is None:
            print("机位受阻", c)
            ok = T.shot
        T.update = lambda dt, inp: None
        T.a.mouth = 0.0
        T.a.talk = 0.0
        T.a.mood = "calm"
        T.a.g = None
        g.meter = lambda h, G=type(g).meter: (lambda k, e, w: (1.3 * k, e, w))(*G(g, h))
        T.shot = T.goal = ok
        T.sk = 1.0
        T.phase = "line"
        T.mix = 1.0
        g.r.expo = None
        g.sc.cut = True
        for _ in range(14):
            g.step(1 / 30, Inp())
            g.draw(f)
        Image.frombytes("RGB", f.size, f.read(components=3, alignment=1)).transpose(Image.FLIP_TOP_BOTTOM).resize(
            (480, 640), Image.LANCZOS
        ).save(os.path.join(out, c + ".webp"), quality=86)
        del T.update
        T.abort()
        for _ in range(34):
            g.step(1 / 30, Inp())
    print("完成")
