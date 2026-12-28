"""分层配乐：所有分轨同调、同速、逐采样对齐，按地点、动作与情绪实时改变各层音量。
Score.render 每次产出一段立体声；实时运行由 PgMix 的后台线程取用，离线录制由 SoftMix 逐帧取用。"""

import math, threading, time
import numpy as np
from .theme import SR, BEAT, BARS

BAR = 4 * BEAT
LOOP = BARS * BAR
SOFT = 1.8  # 各层默认的渐变时间常数（秒）
SNAP = ("beat", "run")  # 鼓组在小节线上进出，不做中途渐入
IDLE = 45 * SR  # 静音这么久的分轨从内存中移除


class Stem:
    """一条分轨：int16 数据、起点、循环周期与当前左右音量"""

    def __init__(self, name):
        self.name = name
        self.x = None
        self.busy = False
        self.start = (int(name[5:]) - 1) * 2 * BAR if name.startswith("theme") else 0
        self.g = np.zeros(2)
        self.idle = 0
        self.on = name not in SNAP

    def take(self, pos, n):
        """从循环时间轴 pos 处取 n 个采样；乐句短于循环周期，其余时间为静音"""
        P = LOOP if self.name.startswith("theme") else len(self.x)
        o = np.zeros((n, 2), "f4")
        i, k = (pos - self.start) % P, 0
        while k < n:
            m = min(n - k, P - i)
            a = self.x[i : i + m]
            o[k : k + len(a)] = a
            k, i = k + m, 0
        return o / 32768


class Score:
    """配乐总谱：want 为各层目标音量，solo 为叠在其上的一次性乐曲（声片、结局曲）"""

    def __init__(self, load, lazy=False):
        self.load, self.lazy = load, lazy  # load(名字) -> int16 立体声数组；lazy 时在后台线程解码
        self.st = {}
        self.want = {}
        self.pos = 0
        self.fade = 1.0  # 换场时整体淡出，淡完从头开始
        self.cut = False
        self.one = None  # [数据, 位置, 音量, 名字]
        self.stamp = (0, 0.0, 0.0)

    def restart(self):
        self.cut = True

    def solo(self, name, vol):
        """播放一次性乐曲，替换正在放的那首；name 为 None 则停止"""
        if name is None:
            self.one = None
            return
        if not self.lazy:
            self.one = [self.load(name), 0, vol, name]
            return
        self.one = q = [None, 0, vol, name]
        threading.Thread(target=lambda: q.__setitem__(0, self.load(name)), daemon=True).start()

    def beat(self):
        """一次性乐曲此刻听到第几拍；没有则为 None"""
        q = self.one
        if q is None or q[0] is None:
            return None
        p, t, lat = self.stamp
        return (p + (time.monotonic() - t - lat) * SR if lat else q[1]) / BEAT

    def _stem(self, k):
        s = self.st.get(k)
        if s is None:
            s = self.st[k] = Stem(k)
        if s.x is None and not s.busy:
            s.busy = True

            def job():
                s.x, s.busy = self.load("mus_" + k), False

            threading.Thread(target=job, daemon=True).start() if self.lazy else job()
        return s

    def render(self, n, lat=0.0):
        """推进 n 个采样并返回混音；lat 为这段声音被听到前的延迟（秒）"""
        o = np.zeros((n, 2), "f4")
        u = (np.arange(n, dtype="f4") + 1)[:, None] / n
        bar = -self.pos % BAR  # 本段内下一条小节线的位置
        for k in set(self.st) | set(self.want):
            t = np.array(self.want.get(k, (0.0, 0.0)), float)
            s = self.st.get(k)
            if t.max() < 1e-4 and (s is None or s.g.max() < 1e-4):
                if s is not None and s.x is not None:
                    s.idle += n
                    if s.idle > IDLE:
                        s.x = None
                continue
            s = self._stem(k)
            if s.x is None:
                continue
            s.idle = 0
            if k in SNAP and bar < n and s.on != (t.max() > 0.02):
                s.on = not s.on
                a = np.clip((np.arange(n, dtype="f4") - bar) / 600, 0, 1)[:, None]
                g = a * t if s.on else (1 - a) * s.g
                s.g = t if s.on else np.zeros(2)
            else:
                if k in SNAP and not (s.on and t.max() > 0.02):
                    t = s.g  # 鼓组维持原状，直到下一条小节线
                e = s.g + (t - s.g) * (1 - math.exp(-n / SR / SOFT))
                g = s.g + (e - s.g) * u
                s.g = e if max(e.max(), t.max()) > 1e-4 else np.zeros(2)
            o += s.take(self.pos, n) * g.astype("f4")
        f = max(0.0, self.fade - n / SR / 0.9) if self.cut else min(1.0, self.fade + n / SR / 0.5)
        o *= self.fade + (f - self.fade) * u
        self.fade = f
        self.pos += n
        if self.cut and f <= 0:
            self.cut, self.pos = False, 0
            for s in self.st.values():
                s.g, s.on = np.zeros(2), s.name not in SNAP
        q = self.one
        if q and q[0] is not None:
            a = q[0][q[1] : q[1] + n]
            o[: len(a)] += a.astype("f4") / 32768 * q[2]
            self.stamp = (q[1], time.monotonic(), lat)
            q[1] += n
            if q[1] >= len(q[0]) and self.one is q:
                self.one = None
        return o
