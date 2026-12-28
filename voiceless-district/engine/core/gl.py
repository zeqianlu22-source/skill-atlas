"""着色器装载（#include / 宏 / 公共头）与 uniform 便捷访问"""
import os, re
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); ASSETS = os.path.join(ROOT, "assets"); SH = os.path.join(ASSETS, "shaders")


def _src(name):
    s = open(os.path.join(SH, name), encoding="utf-8").read(); return re.sub(r'#include "([^"]+)"', lambda m: _src(m.group(1)), s)


class Prog:
    """对 moderngl.Program 的薄封装：忽略被优化掉的 uniform，自动分配贴图单元"""
    def __init__(s, ctx, vs, fs, defs=()):
        head = "#version 330 core\n" + "".join(f"#define {d}\n" for d in defs) + _src("common.glsl")
        try: s.p = ctx.program(vertex_shader=head + _src(vs), fragment_shader=head + _src(fs))
        except Exception as e: raise RuntimeError(f"着色器 {vs}/{fs} 编译失败:\n{e}") from None
        s.ctx = ctx; s.u = {k: s.p[k] for k in s.p}; s.unit = {}; s.cache = {}
        if "Frame" in s.u: s.u["Frame"].binding = 0

    def set(s, **kw):
        for k, v in kw.items():
            m = s.u.get(k)
            if m is None: continue
            if isinstance(v, np.ndarray): v = np.asarray(v.T if v.shape == (4, 4) else v, "f4").tobytes(); s.cache.get(k) != v and (m.write(v), s.cache.__setitem__(k, v))
            elif s.cache.get(k) != v: m.value = v; s.cache[k] = v
        return s

    def tex(s, **kw):
        for k, t in kw.items():
            m = s.u.get(k)
            if m is None or t is None: continue
            if k not in s.unit: s.unit[k] = len(s.unit); m.value = s.unit[k]
            t.use(s.unit[k])
        return s
