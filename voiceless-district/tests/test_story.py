"""剧情静态检查 + 穷举式通关：每个节点、条件、效果都能走到；四个结局都能达成"""

import os, random, re, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from game.story import *
from game.cast import CAST

ST = Story()


def test_cast_matches():
    assert set(ST.S) == set(CAST) and len(CAST) >= 34


def test_links():
    for n, nodes in ST.S.items():
        assert "start" in nodes, n
        for nd in nodes.values():
            for t in [c.to for c in nd.choices] + [nd.next] * bool(nd.next):
                assert t in nodes, f"{n}:{nd.id} → {t} 不存在"
            assert nd.lines or nd.choices, (n, nd.id)


def test_flags_and_ids():
    eff = [
        e
        for n in ST.S.values()
        for nd in n.values()
        for e in nd.eff + [x for l in nd.lines for x in l.eff] + [x for c in nd.choices for x in c.eff]
    ]
    given = {e[1:] for e in eff if e[0] == "+"} | {"ended"}
    for n, nodes in ST.S.items():
        for nd in nodes.values():
            for c in nd.choices:
                for t in OPS.findall(c.cond or ""):
                    if t in "()&|!" or re.search("[<>=]", t):
                        continue
                    if t.startswith("clue."):
                        assert "clue:" + t[5:] in eff, (n, nd.id, t)
                    elif t.startswith("met."):
                        assert t[4:] in CAST, t
                    elif t.startswith("read."):
                        assert t[5:] in nodes, t
                    else:
                        assert t in given, f"{n}:{nd.id} 条件 {t} 永远无法满足"
    for e in eff:
        if e.startswith("clue:"):
            assert e[5:] in CLUES, e
        if e.startswith("q:"):
            k, v = e[2:].split("=")
            assert k in QUESTS and int(v) < len(QUESTS[k][2]) and QUESTS[k][2][int(v)], e
        if e.startswith("shard:"):
            assert int(e[6:]) in SHARDS
        if e.startswith("trust."):
            assert e[6:].split(":")[0] in CAST
    assert {int(e[6:]) for e in eff if e.startswith("shard:")} == set(SHARDS)


def test_branches():
    """每人至少两条不同分支，总数 ≥68，且不同分支的回应与动作不同"""
    total = 0
    for n, nodes in ST.S.items():
        real = {c.to for nd in nodes.values() for c in nd.choices if c.to not in ("bye", "hub")}
        assert len(real) >= 2, n
        total += len(real)
        sig = {tuple((l.text, l.gest) for l in nodes[t].lines) for t in real}
        assert len(sig) >= len(real) - 1, n
        assert len({l.gest for t in real for l in nodes[t].lines if l.gest}) >= 2, n
    print("分支总数", total)
    assert total >= 68


def play(st, rnd, prefer=None, steps=4000, stop=None):
    """自动玩家：随机与所有人反复交谈，记录访问到的节点"""
    seen = set()
    ids = list(st.S)
    for _ in range(steps):
        n = rnd.choice(ids)
        if n == "ting" and len(st.d["shards"]) < 1 and rnd.random() < 0.5:
            continue
        cur = st.entry(n)
        st.d["met"].append(n) if n not in st.d["met"] else None
        k = 0
        while cur and k < 60:
            nd = st.S[n][cur]
            seen.add((n, cur))
            st.apply(nd.eff, n)
            [st.apply(l.eff, n) for l in nd.lines]
            o = st.options(n, cur)
            k += 1
            if o:
                if n == "ting" and cur == "final":
                    o = [c for c in o if c.to == prefer] or [c for c in o if c.to == "bye"]
                un = [c for c in o if not st.is_read(c)]
                c = rnd.choice(un or o)
                st.choose(n, c)
                cur = c.to
            else:
                cur = nd.next
        if stop and stop(st):
            break
    return seen


@pytest.mark.parametrize("end,node", [("return", "e_return"), ("air", "e_air"), ("sell", "e_sell"), ("duet", "e_duet")])
def test_endings(end, node):
    for sd in range(6):
        st = Story()
        play(st, random.Random(sd), node, 6000, lambda s: s.d["ending"])
        if st.d["ending"] == end:
            return
    pytest.fail(f"结局 {end} 未能达成")


def test_all_nodes_reachable():
    seen = set()
    for i, e in enumerate(("e_return", "e_air", "e_sell", "e_duet")):
        seen |= play(Story(), random.Random(20 + i), e, 1500)
    for i in range(24):
        seen |= play(Story(), random.Random(100 + i), "bye", 400)
    miss = {(n, k) for n, v in ST.S.items() for k in v} - seen
    assert not miss, sorted(miss)


def test_save_roundtrip():
    import json

    st = Story()
    play(st, random.Random(3), None, 200)
    d = json.loads(json.dumps(st.d))
    s2 = Story()
    s2.restore(d)
    assert s2.d == st.d and all(s2.hot(n) == st.hot(n) for n in CAST)
