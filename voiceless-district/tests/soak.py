"""长时间稳定性与内存检查（不属于 pytest）：python tests/soak.py [模拟分钟数=30] [种子=1]
自动玩家随机走动、与随机 NPC 对话并随机选择、开关菜单、存读档、切换画质；每分钟记录进程内存、显存对象数与人物状态。"""

import gc, os, random, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_game import boot, Inp, stand, CAST, ENDINGS, SHARDS
from engine.audio.audio import Audio, PgMix
from game.app import city_sounds

rss = lambda: int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e6
mins, seed = float((sys.argv + ["30"])[1]), int((sys.argv + ["", "1"])[2] or 1)
R = random.Random(seed)
GLK = ("Texture", "TextureArray", "TextureCube", "Framebuffer", "Buffer", "VertexArray", "Program", "Texture3D")
ctx, f, g = boot(tempfile.mkdtemp(), (640, 360), "低", Audio(PgMix(), *city_sounds()))
g.new_game()
g.intro = None
DT = 1 / 30
tick = 0
rec = []
talks = set()
done = dict(对话=0, 选择=0, 存读档=0, 菜单=0, 结局=0)
t0 = time.time()


def step(i=None):
    global tick
    g.step(DT, i or Inp())
    tick += 1
    p = g.player.p
    r = g.crowd.rig
    if tick % 15 == 0:
        g.draw(f)  # 模拟逐步进行，画面抽帧渲染
    assert np.isfinite(p).all() and abs(p[0]) < 114 and abs(p[2]) < 114 and -4 < p[1] < 2, p
    assert np.isfinite(r.pos).all() and np.isfinite(r.bones).all()
    if tick % 1800 == 0:
        gc.collect()
        objs = sum(type(o).__name__ in GLK for o in gc.get_objects())
        D = np.hypot(*(r.pos[:, None, [0, 2]] - r.pos[None][:, :, [0, 2]]).transpose(2, 0, 1)) + np.eye(len(r.pos)) * 9
        mus = sum(s.x.nbytes for s in list(g.audio.score.st.values()) if s.x is not None) / 1e6  # 已解码的配乐分轨，随地点装入和卸载
        rec.append((rss(), objs, mus))
        print(
            f"{tick // 1800:3d} 分 内存 {rec[-1][0]:7.1f} MB（含配乐 {mus:.0f}） 显存对象 {objs} 人物最近间距 {D.min():.2f} 分支 {len(g.story.d['read'])} {done} 谈过 {len(talks)} 实耗 {time.time() - t0:.0f}s",
            flush=True,
        )


def walk(n):
    yaw = R.uniform(-3, 3)
    run = R.random() < 0.5
    for _ in range(n):
        if R.random() < 0.02:
            yaw = R.uniform(-3, 3)
        step(Inp(fx=R.choice((0, 0, 0, 0.7, -0.7)), fz=1.0, run=run, dx=float(np.clip(yaw * 6, -30, 30))))


def talk():
    c = R.choice([c for c in CAST if c != "ting" or len(g.story.d["shards"]) > 11])
    n = stand(g, c)
    if not n:
        return
    step()
    g.begin(n)
    talks.add(c)
    done["对话"] += 1
    for _ in range(700):
        T = g.talk
        if T is None:
            break
        if T.phase == "choice":
            T.choose(R.randrange(len(T.opts)))
            done["选择"] += 1
        step(Inp(keys=["space"] if R.random() < 0.5 else []))
    if g.talk:
        g.talk.abort()
    for _ in range(50):
        step()


def menus():
    for m in R.sample(["pause", "panel", "settings", "save", "load"], 2):
        g.menus.open(m)
        done["菜单"] += 1
        for _ in range(20):
            step(Inp(keys=[R.choice(["down", "up", "right", "left", "tab"])] if R.random() < 0.3 else []))
        g.menus.clear()
        step()


while tick < mins * 1800:
    k = R.random()
    if g.mode == "ending":
        step(Inp(keys=["space"] if R.random() < 0.05 else []))
        continue
    if k < 0.45:
        walk(R.randrange(120, 600))
    elif k < 0.80:
        talk()
    elif k < 0.92:
        menus()
    elif g.mode == "play":
        g.save("1")
        step()
        assert g.load("1")
        done["存读档"] += 1
        [step() for _ in range(5)]
a = np.array(rec)
h = len(a) // 2
print(
    f"前半段内存均值 {a[:h, 0].mean():.1f} MB，后半段 {a[h:, 0].mean():.1f} MB；扣除配乐后 {(a[:h, 0] - a[:h, 2]).mean():.1f} → {(a[h:, 0] - a[h:, 2]).mean():.1f} MB；显存对象 {a[:, 1].min():.0f}–{a[:, 1].max():.0f}；GL 错误 {ctx.error}"
)
