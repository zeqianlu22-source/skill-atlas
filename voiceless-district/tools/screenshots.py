"""高清截图：把真实游戏摆到指定机位、对话或菜单，渲染若干帧后保存。
用法：python tools/screenshots.py [名称,名称...|all] [--size 2560x1440] [--quality 极致] [--out out/shots]"""

import argparse, os, random, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import moderngl
from PIL import Image
from game.app import Game, Inp, Store
from tools.build_portraits import stand

# 街景机位：x, y, z, 朝向, 俯仰, 先等待的秒数
VIEWS = {
    "01_弥音大道": (9.3, 0.15, -17, -0.14, 0.11, 3),
    "02_路口": (3.2, 0, 13.5, -0.18, 0.07, 6),
    "03_哑巷": (-46.2, 0.15, -7.5, -0.12, 0.07, 2),
    "04_回声广场": (20, 0.15, 20, 1.9, 0.12, 4),
    "05_静水横街": (-17, 0.15, 6.6, -1.35, 0.06, 5),
    "06_大道仰望": (0, 0, 32, 0.02, 0.30, 4),
    "07_地下通道": (-3, -3.6, 40, 1.57, 0.0, 2),
    "08_蓝时酒吧": (38.6, 0.15, 54.2, -2.4, 0.0, 2),
    "09_雨中人行道": (9.2, 0.15, -22, 2.98, -0.02, 8),
}
TALKS = {
    "10_对话_苏芮扫描": ("surui", 60),
    "11_对话_娜娜": ("nana", 70),
    "12_对话_维克多选项": ("victor", -1),
    "13_对话_雷娜": ("reina", -1),
    "13b_对话_沈默": ("shen_mo", -1),
}
MENUS = {"14_标题": "title", "15_人物档案": "panel:1", "16_地图": "panel:3", "17_设置": "settings", "18_暂停": "pause"}


def fill(g):
    """随机走一遍部分剧情，让档案页有内容"""
    r = random.Random(5)
    st = g.story
    for c in list(st.S)[:22]:
        st.d["met"].append(c)
        nid = st.entry(c)
        for _ in range(14):
            nd = st.S[c][nid]
            st.apply(nd.eff, c)
            for l in nd.lines:
                st.apply(l.eff, c)
                st.d["log"].append([c, l.who, l.text])
            o = st.options(c, nid)
            if o:
                q = r.choice([x for x in o if x.to != "bye" and not st.is_read(x)] or o)
                st.choose(c, q)
                st.d["log"].append([c, "me", q.text])
                nid = q.to
            elif nd.next:
                nid = nd.next
            else:
                break


def shoot(name, size, q, out):
    ctx = moderngl.create_context(standalone=True, backend="egl", require=330)
    f = ctx.framebuffer([ctx.texture(size, 3)])
    g = Game(ctx, size, Store(tempfile.mkdtemp()), None, f, q, 7)
    g.new_game()
    g.intro = None

    def run(n, **k):
        for i in range(n):
            g.step(1 / 30, Inp(**k) if i == 0 else Inp())

    run(3)
    if name in VIEWS:
        x, y, z, a, b, w = VIEWS[name]
        run(int(w * 30))
        p = g.player
        p.p[:] = x, y, z
        p.eye_y = y + 1.66
        p.yaw, p.pitch = a, b
        p.v[:] = 0
        run(150)
        p.yaw, p.pitch = a, b
    elif name in TALKS:
        c, k = TALKS[name]
        n = None
        while n is None:
            run(30)
            n = stand(g, c)
        run(1)
        g.begin(n)
        run(max(k, 0))
        for _ in range(400 if k < 0 else 0):
            if g.talk.phase == "choice":
                break
            run(1, keys=["space"])
            run(6)
        if k < 0:
            run(24)
    else:
        m, _, t = MENUS[name].partition(":")
        fill(g)
        run(20)
        g.hud.toasts.clear()
        if m == "title":
            g.to_title()
            run(60)
            g.menus.t = 5.0
        else:
            g.menus.stack = ["pause", m] if m != "pause" else ["pause"]
            g.menus.t = 5.0
            g.menus.tab = int(t or 0)
    g.sc.cut = True
    g.r.expo = None
    for _ in range(18):
        g.step(1 / 60, Inp())
        g.draw(f)
    im = Image.frombytes("RGB", size, f.read(components=3, alignment=1)).transpose(Image.FLIP_TOP_BOTTOM)
    os.makedirs(out, exist_ok=True)
    im.save(os.path.join(out, name + ".png"))
    print(name, flush=True)
    ctx.release()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("names", nargs="?", default="all")
    a.add_argument("--size", default="2560x1440")
    a.add_argument("--quality", default="极致")
    a.add_argument("--out", default=os.path.join(ROOT, "out", "shots"))
    a = a.parse_args()
    A = [*VIEWS, *TALKS, *MENUS]
    for n in A if a.names == "all" else [x for x in A if x.split("_")[0] in a.names.split(",")]:
        shoot(n, tuple(map(int, a.size.split("x"))), a.quality, a.out)
