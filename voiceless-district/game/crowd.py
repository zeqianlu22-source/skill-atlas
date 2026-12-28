"""NPC 群体：日程状态机 + A* 路径 + 预测避让 + 红绿灯过街 + 就座/让路/对话"""

import math, random
import numpy as np
from engine.anim.rig import Rig
from engine.anim.actor import Actor
from engine.game_const import CROSS

AN = np.array([0, 0.32, -0.32, 0.68, -0.68, 1.1, -1.1, 1.7, -1.7])
SPK = np.array([1.0, 0.62, 0.28])
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
SIT = {"sit", "sitfloor"}


class Npc:
    """一名 NPC 的日程与行走状态"""

    def __init__(self, i, cid, d):
        self.i, self.id, self.d = i, cid, d
        self.state = "act"
        self.path = []
        self.k = 0
        self.timer = 0.0
        self.plan = 0
        self.spot = None
        self.goal = None
        self.sp = d["speed"]
        self.layer = 0
        self.v = 0.0
        self.steer = None
        self.block = 0.0
        self.wait_c = -1
        self.talk_prev = None
        self.partner = None
        self.note = 0.0
        self.bump = 0.0
        self.pass_side = 1
        self.barked = -99.0
        self.focus = 0.0
        self.home_yaw = 0.0
        self.ty = 0.0
        h = d["col"]
        self.glow = tuple((int(h[k : k + 2], 16) / 255) ** 2.2 for k in (1, 3, 5))


class Crowd:
    """全体 NPC 的更新、避让与活动点占用"""

    def __init__(self, world, nav, meshes, cast, info, traffic, seed=7):
        self.w, self.nav, self.traffic, self.info = world, nav, traffic, info
        self.rnd = random.Random(seed)
        self.ids = list(cast)
        self.n = [Npc(i, c, cast[c]) for i, c in enumerate(self.ids)]
        self.by = {n.id: n for n in self.n}
        N = len(self.n)
        self.rig = Rig([meshes[c] for c in self.ids], np.random.default_rng(5).random((N, 8)))
        self.rig.ground = lambda p: world.ground(p, 0.1)
        self.act = [Actor(self.rig, i, (i * 0.381966) % 1, cast[c].get("brow", 0.06)) for i, c in enumerate(self.ids)]
        self.t = 0.0
        self.occ = {}
        cnt = {}
        self.spots = {}
        for k, q in enumerate(info["spots"]):
            m = cnt.get(q["name"], 0)
            cnt[q["name"]] = m + 1
            q = dict(q, id=k, key=f"{q['name']}:{m}")
            self.spots[q["key"]] = q
            self.spots.setdefault(q["name"], q)
        self.rig.set_gait([n.d["gait"] for n in self.n], [n.i % 2 == 1 for n in self.n])
        self.rig.width[:] = [n.d.get("width", 1.0) for n in self.n]
        self.rig.tempo[:] = [n.d.get("tempo", 1.0) for n in self.n]
        self.rig.stoop[:] = [n.d.get("stoop", 0.0) for n in self.n]
        self.rig.swing_amp[:] = [n.d.get("swing", 1.0) for n in self.n]
        self.events = []
        self.player = None
        for n in self.n:
            self._teleport(n, next((k for k, e in enumerate(n.d["plan"]) if self.occ.get(self.spots[e[0]]["id"]) is None), 0))
        if "ting" in self.by:
            t = self.by["ting"]
            t.fixed = np.array([36.0, 1.02, 26.0])
            self.rig.pos[t.i] = t.fixed
            self.rig.yaw[t.i] = -0.6
            self.occ.pop(t.spot["id"], None)
        self.pvel = np.zeros(2)
        self.free = np.array([not hasattr(n, "fixed") for n in self.n])
        self.rig.reset()

    # ---------------------------------------------------------------- 活动点
    def stand(self, q):
        """活动点 → 站立/落座时的根位置（就座时脚在椅前 0.42 m）"""
        p = np.array(q["p"], float)
        f = np.array([math.sin(q["yaw"]), 0, math.cos(q["yaw"])])
        return p + f * (0.40 if q["kind"] in SIT else 0.0)

    def _teleport(self, n, k):
        e = n.d["plan"][k % len(n.d["plan"])]
        q = self.spots[e[0]]
        n.plan = k
        n.spot = q
        self.occ[q["id"]] = n.i
        r = self.rig
        r.pos[n.i] = self.stand(q)
        r.pos[n.i, 1] = q["p"][1]
        r.yaw[n.i] = q["yaw"]
        n.layer = 1 if q["p"][1] < -1 else 0
        n.state = "act"
        n.timer = self.rnd.uniform(*e[2]) * self.rnd.uniform(0.25, 1)
        st = q["kind"] in SIT
        r.sit[n.i] = float(st)
        r.seat[n.i] = q["h"] if q["kind"] == "sit" else 0.10
        n.cur = e[1]
        self.act[n.i].set(e[1])

    def _depart(self, n):
        """选择下一个日程点并寻路"""
        P = n.d["plan"]
        if len(P) < 2:
            n.timer = 30
            return
        for t in range(1, len(P) + 1):
            k = (n.plan + t) % len(P)
            q = self.spots[P[k][0]]
            if self.occ.get(q["id"], n.i) == n.i and q["id"] != (n.spot or {}).get("id"):
                break
        else:
            n.timer = 6
            return
        pa = self._route(n, q)
        if not pa:
            n.timer = 8
            return
        if n.spot:
            self.occ.pop(n.spot["id"], None)
        self.occ[q["id"]] = n.i
        n.plan, n.goal, n.path, n.k = k, q, pa, 0
        n.state = "rise" if self.rig.sit[n.i] > 0.01 else "walk"
        n.timer = 0
        self.act[n.i].set(n.d["carry"])
        n.block = 0

    def _route(self, n, q, avoid=()):
        p = self.rig.pos[n.i]
        a = (
            n.spot["id"]
            if n.spot is not None and n.state in ("act", "rise") and self.nav.linked[n.spot["id"]]
            else self.nav.nearest(p[0], p[2], n.layer)
        )
        if not self.nav.linked[q["id"]]:
            return []
        return self.nav.path(a, q["id"], n.i, avoid)

    def set_plan(self, cid, plan, now=False):
        """剧情改变日程：替换计划并尽快动身；now=True 直接到位（读档/结局）"""
        n = self.by[cid]
        n.d = dict(n.d, plan=list(plan))
        if now:
            if n.spot:
                self.occ.pop(n.spot["id"], None)
            if n.goal:
                self.occ.pop(n.goal["id"], None)
            self._teleport(n, 0)
            self.rig.reset(n.i)
        else:
            n.plan = -1
            n.timer = min(n.timer, 2.0) if n.state == "act" else n.timer

    def restore(self, cid, q):
        """读档：回到日程点，或在存档位置继续走向下一个日程点"""
        n = self.by[cid]
        if hasattr(n, "fixed"):
            return
        if n.spot:
            self.occ.pop(n.spot["id"], None)
        P = n.d["plan"]
        k = max(0, q[0]) % len(P)
        free = [j for j in range(len(P)) if self.occ.get(self.spots[P[(k + j) % len(P)][0]]["id"], n.i) == n.i]
        self._teleport(n, (k + (free[0] if free else 0)) % len(P))
        i = n.i
        if q[5] in ("walk", "wait", "settle"):
            self.rig.pos[i] = q[1:4]
            self.rig.yaw[i] = q[4]
            self.rig.sit[i] = 0.0
            n.layer = 1 if q[2] < -1 else 0
            n.goal = n.spot
            n.spot = None
            n.path, n.k = self._route(n, n.goal), 0
            n.state = "walk" if n.path else "act"
            n.spot = n.goal if not n.path else None
            self.act[i].set(n.d["carry"] if n.path else n.cur)
            n.path or self._teleport(n, n.plan)
        self.rig.reset(i)

    # ---------------------------------------------------------------- 主循环
    def update(self, dt, pl=None, pv=None, talking=None):
        """pl: 玩家位置(3) ；pv: 玩家速度(2)"""
        self.t += dt
        r = self.rig
        self.events.clear()
        self.player = pl
        self.pvel = np.zeros(2) if pv is None else np.asarray(pv, float)
        yaw0 = r.yaw.copy()
        W = [n for n in self.n if n.state == "walk"]
        for n in self.n:
            a = self.act[n.i]
            near = 1e9 if pl is None else math.dist(pl, r.pos[n.i])
            n.near = near
            getattr(self, "_" + n.state)(n, a, dt)
            self._gaze(n, a, dt, pl, near)
        self._separate(dt, W, pl)
        g = self.w.ground(r.pos, 0.5)
        r.pos[:, 1] = np.where(self.free, g, r.pos[:, 1])
        m = r.pos[:, 1] < -50
        r.pos[m, 1] = 0.15
        r.omega[:] = np.clip(((r.yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi) / max(dt, 1e-4), -4, 4)
        for n in self.n:
            self.act[n.i].update(dt)
        r.update(dt)

    def _turn(self, n, ty, dt, rate=3.2):
        r = self.rig
        d = wrap(ty - r.yaw[n.i])
        r.yaw[n.i] = wrap(r.yaw[n.i] + math.copysign(min(abs(d), rate * dt * min(1, 0.25 + abs(d) * 1.6)), d))
        return abs(d)

    def _halt(self, n, dt):
        n.v = max(0.0, n.v - 3.2 * dt)
        y = self.rig.yaw[n.i]
        self.rig.vel[n.i] = (math.sin(y) * n.v, 0, math.cos(y) * n.v)
        self.rig.pos[n.i] += self.rig.vel[n.i] * dt

    def _act(self, n, a, dt):
        if hasattr(n, "fixed"):
            self.rig.pos[n.i] = n.fixed
            self.rig.vel[n.i] = 0
            return
        r = self.rig
        n.v = 0.0
        r.vel[n.i] = 0
        q = n.spot
        st = q["kind"] in SIT
        r.sit[n.i] += ((1.0 if st else 0.0) - r.sit[n.i]) * (1 - math.exp(-dt * 4))
        self._turn(n, q["yaw"], dt)
        g = self.stand(q)
        d = g - r.pos[n.i]
        d[1] = 0
        L = math.hypot(d[0], d[2])
        if L > 1e-3:
            r.pos[n.i] += d * min(1, dt * 0.7 / L if L > 0.05 else dt * 6)
        act = n.cur
        if q["name"].startswith("talk_"):  # 搭档在场才聊天
            o = self.occ.get(
                self.spots[
                    {
                        "talk_a": "talk_a2",
                        "talk_a2": "talk_a",
                        "talk_b": "talk_b2",
                        "talk_b2": "talk_b",
                        "talk_c": "talk_c2",
                        "talk_c2": "talk_c",
                    }[q["name"]]
                ]["id"]
            )
            n.partner = o if o is not None and self.n[o].state == "act" else None
            act = "talk" if n.partner is not None else "text"
        a.set(act)
        n.timer -= dt
        if n.timer <= 0:
            self._depart(n)

    def _rise(self, n, a, dt):
        r = self.rig
        r.sit[n.i] = max(0.0, r.sit[n.i] - dt / 1.1)
        n.timer += dt
        if r.sit[n.i] <= 0:
            n.state = "walk"
            n.v = 0.0

    def _settle(self, n, a, dt):
        """到位：先对正朝向，再坐下/开始活动"""
        self._halt(n, dt)
        g = self.stand(n.goal)
        d = g - self.rig.pos[n.i]
        d[1] = 0
        L = math.hypot(d[0], d[2])
        e = self._turn(n, n.goal["yaw"], dt, 2.8)
        if L > 0.01:
            self.rig.pos[n.i] += d * min(1, dt * 0.75 / L)
        n.timer += dt
        if (e < 0.25 and L < 0.05) or n.timer > 4:
            q = n.spot = n.goal
            n.state = "act"
            P = n.d["plan"][n.plan]
            n.timer = self.rnd.uniform(*P[2])
            self.rig.seat[n.i] = q["h"] if q["kind"] == "sit" else 0.10
            n.cur = P[1]
            a.set(P[1])

    def _wait(self, n, a, dt):
        """路口等灯"""
        self._halt(n, dt)
        c = n.wait_c
        ax = CROSS[c]
        p = self.rig.pos[n.i]
        u = p[0] if ax[0] == "x" else p[2]
        ty = (math.pi / 2 if u < 0 else -math.pi / 2) if ax[0] == "x" else (0.0 if u < 0 else math.pi)
        self._turn(n, ty, dt)
        n.timer += dt
        if n.d["carry"] in ("idle", "umbrella") and n.timer > 1.5:
            a.set(
                {"idle": "text" if a.sd > 0.5 else "idle_shift", "umbrella": "umbrella_text" if a.sd > 0.4 else "umbrella"}[
                    n.d["carry"]
                ]
            )
        if self.traffic.walk_left(c) > abs(ax[4] - ax[3]) / n.sp + 0.6 and n.timer > 0.5 + a.sd:
            n.state = "walk"
            n.crossing = c
            a.set(n.d["carry"])

    def _talk(self, n, a, dt):
        self._halt(n, dt)
        pl = self.player
        if pl is None:
            return
        p = self.rig.pos[n.i]
        ty = math.atan2(pl[0] - p[0], pl[2] - p[2])
        if self.rig.sit[n.i] < 0.3:
            self._turn(n, ty, dt, 2.6)
        else:
            self._turn(n, n.home_yaw + max(-0.5, min(0.5, wrap(ty - n.home_yaw))), dt, 1.5)

    def begin_talk(self, n):
        n.talk_prev = (n.state, self.act[n.i].act)
        n.state = "talk"
        n.home_yaw = n.spot["yaw"] if n.spot else 0.0
        a = self.act[n.i]
        a.set(
            {
                "umbrella": "umbrella",
                "umbrella_text": "umbrella",
                "cane": "cane",
                "paperlamp": "paperlamp",
                "parcel": "parcel",
            }.get(a.act, "idle")
        )
        a.g = None
        a.gq.clear()

    def end_talk(self, n):
        st, ac = n.talk_prev
        n.state = "walk" if st in ("walk", "wait") else st
        self.act[n.i].set(ac)
        a = self.act[n.i]
        a.mouth = 0.0
        a.mood = None
        n.timer = max(n.timer, 3.0) if st == "act" else 0.0
        n.block = 0
        if n.state == "walk" and n.goal is not None:
            n.path = self._route(n, n.goal) or n.path
            n.k = 0

    def _walk(self, n, a, dt):
        r = self.rig
        i = n.i
        p = r.pos[i]
        P = n.path
        # 前视点：能直达就跳过中间路点
        while n.k < len(P) - 1 and math.hypot(P[n.k][0] - p[0], P[n.k][1] - p[2]) < 0.42:
            n.k += 1
        if (
            n.k + 1 < len(P)
            and P[n.k][3] < 0
            and P[n.k + 1][3] < 0
            and P[n.k][2] == P[n.k + 1][2] == n.layer
            and (int(self.t * 60) + i) % 9 == 0
            and self.nav.straight((p[0], p[2]), P[n.k + 1][:2], n.layer)
        ):
            n.k += 1
        x, z, l, c = P[n.k]
        n.layer = l if abs(p[1] - (-3.6 if l else 0.1)) < 1.5 else n.layer
        dx, dz = x - p[0], z - p[2]
        D = math.hypot(dx, dz)
        last = n.k == len(P) - 1
        if c < 0 and not last and P[n.k + 1][3] >= 0 and D < 0.5:
            n.k += 1
            x, z, l, c = P[n.k]
        if c >= 0 and getattr(n, "crossing", -1) != c:  # 准备过街
            ax = CROSS[c]
            u = p[0] if ax[0] == "x" else p[2]
            side = ax[4] if u > 0 else ax[3]
            if abs(u) >= abs(side) - 0.1:
                if self.traffic.walk_left(c) > abs(ax[4] - ax[3]) / n.sp + 1.2:
                    n.crossing = c
                elif abs(u) < abs(side) + 1.3:
                    n.state = "wait"
                    n.wait_c = c
                    n.timer = 0.0
                    return
        if c < 0 and D < 3 and getattr(n, "crossing", -1) >= 0:
            n.crossing = -1
        if last:
            g = self.stand(n.goal)
            D2 = math.hypot(g[0] - p[0], g[2] - p[2])
            if D < 0.35 or D2 < 0.5:
                n.state = "settle"
                n.timer = 0.0
                return
        # 期望速度与避让（10 Hz 采样，错峰）
        n.think = getattr(n, "think", a.sd * 0.1) - dt
        if n.think <= 0 or n.steer is None:
            n.think = 0.1
            n.steer = self._steer(n, math.atan2(x - p[0], z - p[2]), D if last else 9.0)
        ty, sp = n.steer
        e = abs(wrap(ty - r.yaw[i]))
        self._turn(n, ty, dt, 3.4)
        sp *= max(0.12, 1 - e / 1.5) if e > 0.35 else 1.0
        n.v += max(-3.4 * dt, min(1.9 * dt, sp - n.v))
        y = r.yaw[i]
        vx, vz = math.sin(y) * n.v, math.cos(y) * n.v
        nx, nz = p[0] + vx * dt, p[2] + vz * dt
        if not self.nav.walk(nx, nz, n.layer) and self.nav.walk(p[0], p[2], n.layer) and c < 0:  # 贴边滑行
            if self.nav.walk(nx, p[2], n.layer):
                nz = p[2]
            elif self.nav.walk(p[0], nz, n.layer):
                nx = p[0]
            else:
                nx, nz = p[0], p[2]
        r.vel[i] = ((nx - p[0]) / dt, 0, (nz - p[2]) / dt)
        p[0], p[2] = nx, nz
        sp_ = math.hypot(r.vel[i, 0], r.vel[i, 2])
        n.block = n.block + dt if sp_ < 0.25 else max(0.0, n.block - dt * 2)
        if n.block > 3.5:  # 久堵：换边或改道
            n.block = 0
            n.pass_side *= -1
            av = {self.nav.nearest(P[min(n.k + j, len(P) - 1)][0], P[min(n.k + j, len(P) - 1)][1], n.layer) for j in range(3)}
            pa = self._route(n, n.goal, av)
            n.path, n.k = (pa, 0) if pa else (n.path, n.k)

    def _steer(self, n, ty, D):
        """在候选方向×速度中挑碰撞时间最长、偏离最小者"""
        i = n.i
        p = self.rig.pos[i, [0, 2]]
        sp = n.sp * min(1.0, 0.35 + D / 1.4)
        O = self.rig.pos[:, [0, 2]]
        V = self.rig.vel[:, [0, 2]]
        same = np.abs(self.rig.pos[:, 1] - self.rig.pos[i, 1]) < 1.5
        rad = np.full(len(O), 0.62)
        if self.player is not None and abs(self.player[1] - self.rig.pos[i, 1]) < 1.5:
            O = np.vstack([O, [self.player[0], self.player[2]]])
            V = np.vstack([V, self.pvel])
            same = np.append(same, True)
            rad = np.append(rad, 0.78)
        d = O - p
        L = np.hypot(d[:, 0], d[:, 1])
        m = same & (L < 5.0) & (L > 1e-6)
        m[i] = False
        an = ty + AN * n.pass_side
        dirs = np.stack([np.sin(an), np.cos(an)], 1)
        C = (dirs[:, None] * (SPK * sp)[None, :, None]).reshape(-1, 2)
        cost = np.repeat(np.abs(AN), 3) * 0.9 + np.tile((1 - SPK) * 1.05, len(AN)) + np.repeat((AN < 0) * 0.06, 3)
        if m.any():
            dd, vv, rr = d[m], V[m], rad[m]
            rel = C[:, None] - vv[None]
            a = (rel**2).sum(-1)
            b = (rel * dd[None]).sum(-1)
            c = (dd**2).sum(-1) - rr**2
            disc = b * b - a * c
            tt = np.where((disc > 0) & (b > 0), (b - np.sqrt(np.maximum(disc, 0))) / np.maximum(a, 1e-6), 9.0)
            tt = np.where(c[None] < 0, np.where(b > 0, 0.05, 9.0), np.maximum(tt, 0.0))
            mt = tt.min(1)
            cost += np.where(mt < 3.2, 1.15 / (mt + 0.22) - 1.15 / 3.42, 0.0)
        for look in (0.45, 0.95):
            q = p + dirs * look
            w = self.nav.walkable(q[:, 0], q[:, 1], n.layer)
            cost += np.repeat(~w, 3) * (3.0 if look < 0.5 else 0.9) * (0 if getattr(n, "crossing", -1) >= 0 else 1)
        k = int(cost.argmin())
        return (ty, 0.0) if cost[k] > 4.2 else (float(an[k // 3]), float(sp * SPK[k % 3]))

    def _separate(self, dt, W, pl):
        """硬约束：人与人、人与玩家的身体圆不重叠"""
        P = self.rig.pos
        act = {n.i for n in W}
        if len(W):
            X = P[:, [0, 2]]
            for n in W:
                d = X[n.i] - X
                L = np.hypot(d[:, 0], d[:, 1])
                c = np.nonzero((L < 0.56) & (L > 1e-5) & (np.abs(P[:, 1] - P[n.i, 1]) < 1.2))[0]
                for j in c:
                    k = (0.56 - L[j]) / L[j] * (0.5 if j in act else 1.0) * min(1, dt * 12)
                    self._nudge(n, d[j] * k)
        if pl is not None:
            for n in self.n:
                if n.state in ("walk", "wait") and n.near < 0.7:
                    d = np.array([P[n.i, 0] - pl[0], P[n.i, 2] - pl[2]])
                    L = max(np.hypot(*d), 1e-4)
                    self._nudge(n, d / L * min((0.64 - L), 0.8 * dt)) if L < 0.64 else None
                    if self.t - n.bump > 5 and np.hypot(*self.pvel) > 1.5 and L < 0.72:
                        n.bump = self.t
                        self.events.append(("bump", n))

    def _nudge(self, n, d):
        p = self.rig.pos[n.i]
        x, z = p[0] + d[0], p[2] + d[1]
        if self.nav.walk(x, z, n.layer) or getattr(n, "crossing", -1) >= 0:
            p[0], p[2] = x, z

    def _gaze(self, n, a, dt, pl, near):
        """视线：玩家靠近会看一眼；与搭档对视；走路偶尔扫视环境"""
        if n.state == "talk":
            return
        a.look = None
        if pl is not None and near < 3.4:
            p = self.rig.pos[n.i]
            y = abs(wrap(math.atan2(pl[0] - p[0], pl[2] - p[2]) - self.rig.yaw[n.i]))
            n.focus = n.focus + dt if y < 1.5 else 0.0
            k = n.focus % 9
            if y < 1.5 and k < 3.2 + a.sd * 2:
                a.look = np.array([pl[0], pl[1] + 1.6, pl[2]])
                return
        else:
            n.focus = 0.0
        if n.partner is not None and n.state == "act" and n.spot["name"].startswith("talk_"):
            a.look = self.rig.P[n.partner, 5] + (0, 0.08, 0)
            return
        if n.state in ("walk", "wait") and a.act in ("idle", "umbrella", "idle_shift"):
            u = (self.t * 0.16 + a.sd * 7) % 1
            p, y = self.rig.pos[n.i], self.rig.yaw[n.i]
            if u < 0.34:
                o = 0.75 * (1 if int(self.t * 0.16 + a.sd * 7) % 2 else -1)
                a.look = p + (math.sin(y + o) * 6, 2.1 + a.sd * 1.5, math.cos(y + o) * 6)
