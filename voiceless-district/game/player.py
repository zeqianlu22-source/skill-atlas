"""第一人称玩家：加减速、奔跑、碰撞滑动、台阶平滑、轻微镜头起伏"""
import math
import numpy as np
from engine.core.mathx import yaw_pitch_dir

WALK, RUN, EYE, RAD = 2.15, 4.9, 1.66, .30


class Player:
    def __init__(s, world, pos=(-9.5, .15, 34.), yaw=0.): s.w = world; s.p = np.array(pos, float); s.v = np.zeros(2); s.yaw, s.pitch = yaw, 0.; s.eye_y = pos[1] + EYE; s.dist = 0.; s.bob = 0.; s.fov = 0.; s.steps = []; s.surface = "wet"; s.sway = 0.; s.run = False

    def look(s, dx, dy, sens): s.yaw = (s.yaw + dx * sens + math.pi) % (2 * math.pi) - math.pi; s.pitch = max(-1.45, min(1.45, s.pitch - dy * sens))

    def update(s, dt, fx, fz, run, dyn=(), locked=False):
        """fx 右, fz 前（-1..1）；归一化后斜向不加速；大时间步自动细分，手感与帧率无关"""
        s.steps.clear(); n = max(1, int(math.ceil(dt / .012))); h = dt / n
        for _ in range(n): s._step(h, 0 if locked else fx, 0 if locked else fz, run, dyn)
        g = s.p[1]; s.eye_y += (g + EYE - s.eye_y) * (1 - math.exp(-dt * 11)); s.eye_y = min(max(s.eye_y, g + EYE - .42), g + EYE + .30)

    def _step(s, dt, fx, fz, run, dyn):
        L = math.hypot(fx, fz); k = 1 / L if L > 1 else 1.; fx, fz = fx * k, fz * k; s.run = run and fz > .1; sp = RUN if s.run else WALK; sp *= 1 if fz >= -.1 else .8; c, sn = math.cos(s.yaw), math.sin(s.yaw); tv = np.array([fx * c + fz * sn, fx * sn - fz * c]) * sp; a = 9.5 if L > .05 else 11.5; s.v += (tv - s.v) * (1 - math.exp(-dt * a)); s.v = np.zeros(2) if L < .05 and np.hypot(*s.v) < .02 else s.v
        x0, z0 = s.p[0], s.p[2]; x, z, hit = s.w.push(x0 + s.v[0] * dt, z0 + s.v[1] * dt, s.p[1], RAD, extra=dyn); g = s.w.ground1(x, s.p[1], z)
        if g < -50 or g < s.p[1] - 1.2: x, z, g = x0, z0, s.p[1]                      # 走出地面或悬空：退回
        elif hit: s.v = s.v * .0 + np.array([x - x0, z - z0]) / dt * .999 if np.hypot(x - x0, z - z0) < np.hypot(*s.v) * dt * 1.02 else s.v
        d = math.hypot(x - x0, z - z0); s.p[:] = x, g, z; s.speed = v = d / dt; s.dist += d; st = 1.45 if not s.run else 2.25; b0 = s.bob; s.bob += d / st
        if int(b0 * 2) != int(s.bob * 2): s.steps.append((s.p.copy(), v))
        w = min(v / WALK, 1.6); s.sway += (w - s.sway) * (1 - math.exp(-dt * 8)); s.fov += ((1. if s.run and v > 3.4 else 0.) - s.fov) * (1 - math.exp(-dt * 6))

    def eye(s, bob=1.):
        a = s.bob * 2 * math.pi; w = s.sway * bob; c, sn = math.cos(s.yaw), math.sin(s.yaw); y = -abs(math.sin(a)) * .022 * w; x = math.sin(a) * .010 * w; return np.array([s.p[0] + c * x, s.eye_y + y + .011 * w, s.p[2] + sn * x])

    def fwd(s): return yaw_pitch_dir(s.yaw, s.pitch)
    def roll(s, bob=1.): return math.sin(s.bob * 2 * math.pi) * .0018 * s.sway * bob
