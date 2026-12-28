"""把“听雨面馆”四个字印到面馆暖帘上（取自招牌图集）；build_city.py 之后运行，可重复执行"""

import json, os
import numpy as np

W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "world")
info = json.load(open(W + "/city.json", encoding="utf-8"))
names = info["mats"]["names"]
sg = json.load(open(W + "/signs.json"))["signs"]["v_noodle"]
z = dict(np.load(W + "/city.npz"))
p, m, t, c = z["p"], z["m"], z["t"], z["c"]
q = np.nonzero(
    np.isin(m, [names.index("fabric"), names.index("poster")])
    & (abs(p[:, 0] + 49.95) < 0.02)
    & (abs(p[:, 1] - 3.0) < 0.32)
    & (p[:, 2] < -10.9)
    & (p[:, 2] > -20)
)[0]
s = -11.0 - p[q, 2]
k = np.floor(s / 0.8 + 0.01).astype(int)
fx, fy = (s - k * 0.8) / 0.72, (p[q, 1] - 2.7) / 0.6
u0, v0, u1, v1 = sg["uv"]
H, CY = 748.0, (107.0, 272.0, 432.0, 592.0)  # 每个字在招牌上的中心行
for i, a in enumerate(q):
    if k[i] % 5 == 0:
        continue
    y = CY[k[i] % 5 - 1] + (0.5 - fy[i]) * 137
    m[a] = names.index("poster")
    t[a] = u0 + (u1 - u0) * (12 + 164 * fx[i]) / 187, v1 - (v1 - v0) * y / H
    c[a] = sg["layer"], 0, 0, 255
np.savez_compressed(W + "/city.npz", **z)
print("暖帘", len(set(k.tolist())), "幅，印字", sum(j % 5 > 0 for j in set(k.tolist())))
