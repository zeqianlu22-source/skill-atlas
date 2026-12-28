"""运行时导航：路点图 A*、栅格可行走测试、路径拉直"""

import heapq, math, os
import numpy as np
from engine.core.gl import ASSETS
from engine.game_const import CROSS


class Nav:
    """寻路数据与查询"""

    def __init__(self):
        z = np.load(os.path.join(ASSETS, "world", "nav.npz"))
        self.nodes = z["nodes"]
        self.x0, self.z0, self.h = map(float, z["org"])
        sh = tuple(z["shape"])
        self.ok = np.unpackbits(z["ok"])[: np.prod(sh)].reshape(sh).astype(bool)
        self.hh = z["h"].astype("f4") / 100
        self.linked = z["linked"]
        self.adj = [[] for _ in self.nodes]
        P = self.nodes
        for a, b, c in z["edges"].tolist():
            d = math.dist(P[a][1:], P[b][1:])
            self.adj[a].append((b, d, c))
            self.adj[b].append((a, d, c))
        self.okl = self.ok
        self._w = self.ok.shape

    def walk(self, x, z, l=0):
        i, j = int((x - self.x0) / self.h), int((z - self.z0) / self.h)
        return 0 <= i < self._w[2] and 0 <= j < self._w[1] and bool(self.ok[l, j, i])

    def walkable(self, x, z, l):
        """向量化版本"""
        i, j = ((x - self.x0) / self.h).astype(int), ((z - self.z0) / self.h).astype(int)
        good = (i >= 0) & (j >= 0) & (i < self._w[2]) & (j < self._w[1])
        return good & self.ok[l, np.clip(j, 0, self._w[1] - 1), np.clip(i, 0, self._w[2] - 1)]

    def straight(self, a, b, l):
        n = max(int(math.dist(a, b) / 0.2), 1)
        t = np.arange(n + 1) / n
        return bool(self.walkable(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, l).all())

    def nearest(self, x, z, l=0):
        d = np.hypot(self.nodes[:, 1] - x, self.nodes[:, 2] - z) + (self.nodes[:, 0] != l) * 50
        k = np.argsort(d)[:8]
        for i in k:
            if self.adj[i] and self.straight((x, z), self.nodes[i][1:], l):
                return int(i)
        return int(next((i for i in k if self.adj[i]), k[0]))

    def path(self, a, b, seed=0, avoid=()):
        """A*：返回 [(x, z, 层, 进入该点所用过街编号)]，seed 让每个人偏好不同路线"""
        P = self.nodes
        tx, tz = P[b][1], P[b][2]
        g = {a: 0.0}
        came = {}
        q = [(0.0, a)]
        done = set()
        r = seed * 97 + 13
        while q:
            _, u = heapq.heappop(q)
            if u == b:
                break
            if u in done:
                continue
            done.add(u)
            for v, d, c in self.adj[u]:
                n = g[u] + d * (1 + 0.5 * ((v * 7919 + r * 31) % 101) / 101) + (6 if c >= 0 else 0) + (25 if v in avoid else 0)
                if n < g.get(v, 1e9):
                    g[v] = n
                    came[v] = (u, c)
                    heapq.heappush(q, (n + math.hypot(P[v][1] - tx, P[v][2] - tz), v))
        if b != a and b not in came:
            return []
        o = []
        u = b
        while u != a:
            v, c = came[u]
            o.append((P[u][1], P[u][2], int(P[u][0]), c))
            u = v
        o.append((P[a][1], P[a][2], int(P[a][0]), -1))
        return o[::-1]
