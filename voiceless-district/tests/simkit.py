"""无显卡的世界模拟工具：供自动化测试与长时间稳定性检查复用"""

import json, os, sys, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.core.gl import ASSETS
from engine.physics.world import World
from game.nav import Nav
from game.crowd import Crowd
from game.traffic import Traffic
from game.cast import CAST


class M:
    def __init__(self, cid):
        z = np.load(os.path.join(ASSETS, "char", cid + ".npz"))
        self.J, self.sole, self.height = z["J"].astype(float), float(z["sole"]), float(z["height"])


MESH = None


def make(seed=7):
    global MESH
    MESH = MESH or {c: M(c) for c in CAST}
    info = json.load(open(os.path.join(ASSETS, "world", "city.json")))
    w = World(info)
    tr = Traffic(seed)
    return info, w, tr, Crowd(w, Nav(), MESH, CAST, info, tr, seed)
