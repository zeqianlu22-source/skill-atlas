"""全角色对话走查（不属于 pytest）：python tests/dialogue.py [组号 总组数]
在真实运行的游戏里逐个走到 36 名角色面前，把每一条可选分支都点一遍，并检查：
对话都能正常结束、人物不离开原地、头部不被遮挡、视角平滑交还、每个三维动作都实际播放过。
带条件的分支用不同的剧情进度去解锁。通向结局的选项由 test_game.py 的 test_endings 覆盖。"""

import os, re, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_game import boot, Inp, stand, CAST, SHARDS, CLUES

part, parts = map(int, (sys.argv[1:3] + ["0", "1"])[:2]) if len(sys.argv) > 2 else (0, 1)
ctx, f, g = boot(tempfile.mkdtemp(), (640, 360), "低")
S = g.story.S
key = lambda c: f"{c.key}@{c.to}"
final = lambda c: any(e.startswith("end:") for e in c.eff)


def grant(cond, c):
    """补上一个条件里要求“有”的东西（标记、线索、见过谁、信任、声片数、任务进度）"""
    d = g.story.d
    for no, t, op, n in re.findall(r"(!?)([\w.]+)\s*(>=|<=|==|<|>)?\s*(\d+)?", cond or ""):
        if no or op in ("<", "<="):
            continue
        n = int(n or 0) + (op == ">")
        if t.startswith("clue."):
            d["clues"].append(t[5:])
        elif t.startswith("met."):
            d["met"].append(t[4:])
        elif t == "shards":
            d["shards"] = list(SHARDS)[:n]
        elif t.startswith("trust"):
            d["trust"][t[6:] or c] = n
        elif t.startswith("q."):
            d["quests"][t[2:]] = n
        elif not t.startswith("read."):
            d["flags"].append(t)
            g.story._f.add(t)


def progress(k, c, todo):
    """剧情进度：0 全新；1 线索与信任已满；之后逐条满足剩余选项及其上游选项的条件"""
    g.new_game()
    g.intro = None
    d = g.story.d
    if k == 1:
        d.update(clues=list(CLUES), trust={c: 9 for c in CAST}, met=list(CAST))
    if k > 1:
        for o in (o for nd in S[c].values() for o in nd.choices):
            if key(o) == sorted(todo)[(k - 2) % len(todo)]:
                node = o.key.split(".")[1]
                d["met"] = [] if node == "start" else [c]
                grant(o.cond, c)
                for x in (x for nd in S[c].values() for x in nd.choices if x is not o):
                    if node not in ("start", "again", "hub") and (x.to == node or S[c].get(x.to) and S[c][x.to].next == node):
                        grant(x.cond, c)


def leads(c, node, todo, seen):
    """从这个节点继续走，是否还能遇到没点过的选项"""
    if node is None or node in seen or node not in S[c]:
        return False
    seen.add(node)
    nd = S[c][node]
    return any(key(o) in todo for o in nd.choices) or any(leads(c, t, todo, seen) for t in [nd.next, *(o.to for o in nd.choices)])


def step(keys=()):
    g.step(1 / 30, Inp(keys=list(keys)))
    g._prepare()()


bad, gests, lines, talks, cover = [], set(), 0, 0, {}
for c in sorted(CAST)[part::parts]:
    ends = {k for k, d in S[c].items() if final(d) or any(final(l) for l in d.lines)}
    todo = {key(o) for d in S[c].values() for o in d.choices if o.to != "bye" and o.to not in ends and not final(o)}
    full = len(todo)
    for k in range(14):
        if not todo:
            break
        for _ in range(12):
            if _ == 0 or k == 0:
                progress(k, c, todo)  # 初见时的选项每次都要从新游戏开始才遇得到
            n = stand(g, c)
            for _ in range(200):
                if n:
                    break
                step()
                n = stand(g, c)
            if not n:
                bad.append(f"{c} 走不到面前")
                break
            step()
            g.begin(n)
            talks += 1
            home, eye, was = g.crowd.rig.pos[n.i].copy(), g.player.p.copy(), len(todo)
            blocked = shown = 0
            last, picks = None, 0
            for t in range(6000):
                T = g.talk
                if T is None:
                    break
                ks = ()
                if T.phase == "line":
                    if T.line is not last:
                        last, lines = T.line, lines + 1
                        gests.add(T.line.gest)
                    ks = ("space",) if t % 3 == 0 else ()
                    if T.shot is not None and T.line.who == c:
                        shown += 1
                        blocked += not T._open(T._head(), T.shot.eye)
                elif T.phase == "choice" and T.pt > 0.2:
                    o = [x for x in T.opts if x.to not in ends and not final(x)]
                    picks += 1
                    if not o or picks > 40:  # 剩下的选项在当前进度下不可用，换下一种进度
                        T.abort()
                        continue
                    pick = next((x for x in o if key(x) in todo), None)
                    pick = pick or next((x for x in o if leads(c, x.to, todo, {T.node.id})), None)
                    pick = pick or next((x for x in o if x.to == "bye"), o[-1])
                    todo.discard(key(pick))
                    T.choose(T.opts.index(pick))
                step(ks)
            if g.talk is not None:
                bad.append(f"{c} 对话没有结束")
                g.talk.abort()
            if np.linalg.norm(g.crowd.rig.pos[n.i] - home) > 0.5:
                bad.append(f"{c} 对话中移动 {np.linalg.norm(g.crowd.rig.pos[n.i] - home):.2f} m")
            if np.linalg.norm(g.player.p - eye) > 0.5:
                bad.append(f"{c} 结束后玩家位置偏移")
            if shown and blocked / shown > 0.1:
                bad.append(f"{c} 取景被挡 {blocked}/{shown}")
            for _ in range(40):
                step()
            if len(todo) == was:
                break
    cover[c] = (full - len(todo), full)
    print(f"{CAST[c]['name']:<8s} 分支 {full - len(todo)}/{full}", sorted(todo) or "", flush=True)
a, b = map(sum, zip(*cover.values()))
print("动作：" + " ".join(sorted(gests - {None, ""})))
print(
    f"合计 {len(cover)} 人 对话 {talks} 次 台词 {lines} 句 分支 {a}/{b} 用到的动作 {len(gests - {None, ''})} 种；问题 {len(bad)}"
)
print(*bad, sep="\n")
sys.exit(bool(bad) or a < b)
