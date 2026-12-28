"""第一人称玩家：加减速、奔跑、碰撞滑动、台阶平滑、轻微镜头起伏"""

import math
import numpy as np
from engine.core.mathx import yaw_pitch_dir

WALK, RUN, EYE, RAD = 2.15, 4.9, 1.66, 0.30


class Player:
    """第一人称玩家的移动与视角"""

    def __init__(self, world, pos=(-9.5, 0.15, 34.0), yaw=0.0):
        self.w = world
        self.p = np.array(pos, float)
        self.v = np.zeros(2)
        self.yaw, self.pitch = yaw, 0.0
        self.eye_y = pos[1] + EYE
        self.dist = 0.0
        self.bob = 0.0
        self.fov = 0.0
        self.steps = []
        self.surface = "wet"
        self.sway = 0.0
        self.run = False

    def look(self, dx, dy, sens):
        self.yaw = (self.yaw + dx * sens + math.pi) % (2 * math.pi) - math.pi
        self.pitch = max(-1.45, min(1.45, self.pitch - dy * sens))

    def update(self, dt, fx, fz, run, dyn=(), locked=False):
        """fx 右, fz 前（-1..1）；归一化后斜向不加速；大时间步自动细分，手感与帧率无关"""
        self.steps.clear()
        n = max(1, int(math.ceil(dt / 0.012)))
        h = dt / n
        for _ in range(n):
            self._step(h, 0 if locked else fx, 0 if locked else fz, run, dyn)
        g = self.p[1]
        self.eye_y += (g + EYE - self.eye_y) * (1 - math.exp(-dt * 11))
        self.eye_y = min(max(self.eye_y, g + EYE - 0.42), g + EYE + 0.30)

    def _step(self, dt, fx, fz, run, dyn):
        L = math.hypot(fx, fz)
        k = 1 / L if L > 1 else 1.0
        fx, fz = fx * k, fz * k
        self.run = run and fz > 0.1
        sp = RUN if self.run else WALK
        sp *= 1 if fz >= -0.1 else 0.8
        c, sn = math.cos(self.yaw), math.sin(self.yaw)
        tv = np.array([fx * c + fz * sn, fx * sn - fz * c]) * sp
        a = 9.5 if L > 0.05 else 11.5
        self.v += (tv - self.v) * (1 - math.exp(-dt * a))
        self.v = np.zeros(2) if L < 0.05 and np.hypot(*self.v) < 0.02 else self.v
        x0, z0 = self.p[0], self.p[2]
        x, z, hit = self.w.push(x0 + self.v[0] * dt, z0 + self.v[1] * dt, self.p[1], RAD, extra=dyn)
        g = self.w.ground1(x, self.p[1], z)
        if g < -50 or g < self.p[1] - 1.2:
            x, z, g = x0, z0, self.p[1]  # 走出地面或悬空：退回
        elif hit:
            self.v = (
                self.v * 0.0 + np.array([x - x0, z - z0]) / dt * 0.999
                if np.hypot(x - x0, z - z0) < np.hypot(*self.v) * dt * 1.02
                else self.v
            )
        d = math.hypot(x - x0, z - z0)
        self.p[:] = x, g, z
        self.speed = v = d / dt
        self.dist += d
        st = 1.45 if not self.run else 2.25
        b0 = self.bob
        self.bob += d / st
        if int(b0 * 2) != int(self.bob * 2):
            self.steps.append((self.p.copy(), v))
        w = min(v / WALK, 1.6)
        self.sway += (w - self.sway) * (1 - math.exp(-dt * 8))
        self.fov += ((1.0 if self.run and v > 3.4 else 0.0) - self.fov) * (1 - math.exp(-dt * 6))

    def eye(self, bob=1.0):
        a = self.bob * 2 * math.pi
        w = self.sway * bob
        c, sn = math.cos(self.yaw), math.sin(self.yaw)
        y = -abs(math.sin(a)) * 0.022 * w
        x = math.sin(a) * 0.010 * w
        return np.array([self.p[0] + c * x, self.eye_y + y + 0.011 * w, self.p[2] + sn * x])

    def fwd(self):
        return yaw_pitch_dir(self.yaw, self.pitch)

    def roll(self, bob=1.0):
        return math.sin(self.bob * 2 * math.pi) * 0.0018 * self.sway * bob
