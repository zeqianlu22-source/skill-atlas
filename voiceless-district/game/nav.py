"""运行时导航：路点图 A*、栅格可行走测试、路径拉直"""
import heapq, math, os
import numpy as np
from engine.core.gl import ASSETS
from engine.game_const import CROSS


class Nav:
    def __init__(s):
        z = np.load(os.path.join(ASSETS, "world", "nav.npz")); s.nodes = z["nodes"]; s.x0, s.z0, s.h = map(float, z["org"]); sh = tuple(z["shape"]); s.ok = np.unpackbits(z["ok"])[:np.prod(sh)].reshape(sh).astype(bool); s.hh = z["h"].astype("f4") / 100; s.linked = z["linked"]; s.adj = [[] for _ in s.nodes]; P = s.nodes
        for a, b, c in z["edges"].tolist(): d = math.dist(P[a][1:], P[b][1:]); s.adj[a].append((b, d, c)); s.adj[b].append((a, d, c))
        s.okl = s.ok; s._w = s.ok.shape

    def walk(s, x, z, l=0):
        i, j = int((x - s.x0) / s.h), int((z - s.z0) / s.h); return 0 <= i < s._w[2] and 0 <= j < s._w[1] and bool(s.ok[l, j, i])

    def walkable(s, x, z, l):
        """向量化版本"""
        i, j = ((x - s.x0) / s.h).astype(int), ((z - s.z0) / s.h).astype(int); good = (i >= 0) & (j >= 0) & (i < s._w[2]) & (j < s._w[1]); return good & s.ok[l, np.clip(j, 0, s._w[1] - 1), np.clip(i, 0, s._w[2] - 1)]

    def straight(s, a, b, l):
        n = max(int(math.dist(a, b) / .2), 1); t = np.arange(n + 1) / n; return bool(s.walkable(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, l).all())

    def nearest(s, x, z, l=0):
        d = np.hypot(s.nodes[:, 1] - x, s.nodes[:, 2] - z) + (s.nodes[:, 0] != l) * 50; k = np.argsort(d)[:8]
        for i in k:
            if s.adj[i] and s.straight((x, z), s.nodes[i][1:], l): return int(i)
        return int(next((i for i in k if s.adj[i]), k[0]))

    def path(s, a, b, seed=0, avoid=()):
        """A*：返回 [(x, z, 层, 进入该点所用过街编号)]，seed 让每个人偏好不同路线"""
        P = s.nodes; tx, tz = P[b][1], P[b][2]; g = {a: 0.}; came = {}; q = [(0., a)]; done = set(); r = seed * 97 + 13
        while q:
            _, u = heapq.heappop(q)
            if u == b: break
            if u in done: continue
            done.add(u)
            for v, d, c in s.adj[u]:
                n = g[u] + d * (1 + .5 * ((v * 7919 + r * 31) % 101) / 101) + (6 if c >= 0 else 0) + (25 if v in avoid else 0)
                if n < g.get(v, 1e9): g[v] = n; came[v] = (u, c); heapq.heappush(q, (n + math.hypot(P[v][1] - tx, P[v][2] - tz), v))
        if b != a and b not in came: return []
        o = []; u = b
        while u != a: v, c = came[u]; o.append((P[u][1], P[u][2], int(P[u][0]), c)); u = v
        o.append((P[a][1], P[a][2], int(P[a][0]), -1)); return o[::-1]
