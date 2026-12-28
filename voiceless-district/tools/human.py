"""人体构建库：基于 MakeHuman CC0 基础网格 + 形变目标，生成不同体型/年龄/族裔的身体，
并把服装、头发代理网格拟合到身体上。仅在离线构建资产时使用。

坐标系：输出统一为米、Y 轴向上、人物面朝 +Z。
"""

import os
import numpy as np
from mhpack import load_pack, _DT

# ---------------------------------------------------------------- 引擎骨架定义
# 名称, 父骨, 骨头起点关节(MakeHuman 关节名), 合并到该骨的 MakeHuman 骨骼前缀
_F = [("thumb", "finger1"), ("index", "finger2"), ("middle", "finger3"), ("ring", "finger4"), ("pinky", "finger5")]


def _skeleton_def():
    d = [
        ("hips", None, "root____head", ["root", "pelvis.L", "pelvis.R"]),
        ("spine1", "hips", "spine05____head", ["spine05", "spine04"]),
        ("spine2", "spine1", "spine03____head", ["spine03"]),
        ("chest", "spine2", "spine02____head", ["spine02", "spine01", "breast.L", "breast.R"]),
        ("neck", "chest", "neck01____head", ["neck01", "neck02"]),
        ("head", "neck", "neck03____head", ["neck03", "head"]),
        ("jaw", "head", "jaw____head", ["jaw"]),
        ("eyeL", "head", "eye.L____head", ["eye.L"]),
        ("eyeR", "head", "eye.R____head", ["eye.R"]),
    ]
    for s in "LR":
        d += [
            ("clav" + s, "chest", f"clavicle.{s}____head", [f"clavicle.{s}", f"shoulder01.{s}"]),
            ("uarm" + s, "clav" + s, f"upperarm01.{s}____head", [f"upperarm01.{s}", f"upperarm02.{s}"]),
            ("larm" + s, "uarm" + s, f"lowerarm01.{s}____head", [f"lowerarm01.{s}"]),
            ("ftwist" + s, "larm" + s, f"lowerarm02.{s}____head", [f"lowerarm02.{s}"]),
            ("hand" + s, "larm" + s, f"wrist.{s}____head", [f"wrist.{s}"] + [f"metacarpal{i}.{s}" for i in range(1, 5)]),
        ]
        for n, f in _F:
            for k in (1, 2, 3):
                par = "hand" + s if k == 1 else f"{n}{k-1}{s}"
                d.append((f"{n}{k}{s}", par, f"{f}-{k}.{s}____head", [f"{f}-{k}.{s}"]))
        d += [
            ("thigh" + s, "hips", f"upperleg01.{s}____head", [f"upperleg01.{s}", f"upperleg02.{s}"]),
            ("calf" + s, "thigh" + s, f"lowerleg01.{s}____head", [f"lowerleg01.{s}", f"lowerleg02.{s}"]),
            ("foot" + s, "calf" + s, f"foot.{s}____head", [f"foot.{s}"]),
            ("toe" + s, "foot" + s, f"toe2-1.{s}____head", [f"toe{i}-{k}.{s}" for i in range(1, 6) for k in range(1, 4)]),
        ]
    # 衣摆骨骼：长外套/裙摆使用，起点在髋部高度，由动画系统按腿部角度驱动
    for n in ("skirtFL", "skirtFR", "skirtSL", "skirtSR", "skirtBL", "skirtBR"):
        d.append((n, "hips", None, []))
    return d


SKELETON = _skeleton_def()
BONES = [b[0] for b in SKELETON]
BI = {n: i for i, n in enumerate(BONES)}
PARENT = [-1 if b[1] is None else BI[b[1]] for b in SKELETON]
FACIAL_TO_HEAD = True


class MakeHuman:
    def __init__(self, root):
        self.root = root
        h, r, o = load_pack(os.path.join(root, "base.pack"))
        a = {x["name"]: np.frombuffer(r, _DT[x["type"]], x["length"], o + x["offset"]) for x in h["arrays"]}
        self.meta = h["meta"]
        self.base = a["positions"].reshape(-1, 3).astype(np.float64)
        self.fv = a["faceVerts"].reshape(-1, 4).astype(np.int64)
        self.fuv = a["faceUVs"].reshape(-1, 4).astype(np.int64)
        self.uv = a["uvs"].reshape(-1, 2).astype(np.float64)
        self.regions = a["regions"]
        self.joints = self.meta["joints"]
        self._weights(a["wOff"], a["wBone"], a["wVal"])
        h, r, o = load_pack(os.path.join(root, "targets.pack"))
        self.t = h["meta"]["targets"]
        self.ta = {x["name"]: np.frombuffer(r, _DT[x["type"]], x["length"], o + x["offset"]) for x in h["arrays"]}
        self._cache = {}

    # MakeHuman 163 根骨 → 引擎骨架
    def _weights(self, off, bone, val):
        src = [b["name"] for b in self.meta["bones"]]
        par = {b["name"]: b["parent"] for b in self.meta["bones"]}
        m = {}
        for n, _, _, ls in SKELETON:
            for l in ls:
                m[l] = BI[n]
        lut = np.zeros(len(src), np.int64)
        for i, s in enumerate(src):
            q = s
            while q not in m:
                q = par[q]
            lut[i] = m[q]
        W = np.zeros((len(off) - 1, len(BONES)))
        vi = np.repeat(np.arange(len(off) - 1), np.diff(off))
        np.add.at(W, (vi, lut[bone]), val)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        self.W = W

    def target(self, name):
        if name not in self._cache:
            s, n, k = self.t[name]
            a = self.ta

            def ax(c):
                u = a[c + "lo"][s : s + n].astype(np.int64) | (a[c + "hi"][s : s + n].astype(np.int64) << 8)
                u = np.cumsum(u) & 65535
                return np.where(u > 32767, u - 65536, u) * k

            # 顶点索引为增量编码，坐标为拆字节的 int16 增量
            self._cache[name] = (np.cumsum(a["idx"][s : s + n].astype(np.int64)), np.stack([ax("x"), ax("y"), ax("z")], 1))
        return self._cache[name]

    def apply(self, v, name, w):
        if abs(w) < 1e-5:
            return
        i, d = self.target(name)
        v[i] += d * w

    def shape(self, gender, age, weight, muscle, height, race, proportion=0.5, extra=None):
        """gender 0 女..1 男；age 0 青年..1 老年；weight/muscle/height 0..1；race: {asian,african,caucasian}"""
        v = self.base.copy()
        g = {"male": gender, "female": 1 - gender}
        ag = {"young": 1 - age, "old": age}

        def tri(x, lo, mid, hi):
            return {lo: max(0, 1 - 2 * x), hi: max(0, 2 * x - 1), mid: 1 - abs(2 * x - 1)}

        mu = tri(muscle, "minmuscle", "averagemuscle", "maxmuscle")
        we = tri(weight, "minweight", "averageweight", "maxweight")
        s = sum(race.values())
        for gn, gw in g.items():
            for an, aw in ag.items():
                if gw * aw <= 0:
                    continue
                for rn, rw in race.items():
                    self.apply(v, f"macrodetails/{rn}-{gn}-{an}", gw * aw * rw / s)
                for mn, mw in mu.items():
                    for wn, ww in we.items():
                        k = gw * aw * mw * ww
                        if k <= 0:
                            continue
                        self.apply(v, f"macrodetails/universal-{gn}-{an}-{mn}-{wn}", k)
                        hn = "maxheight" if height > 0.5 else "minheight"
                        self.apply(v, f"macrodetails/height/{gn}-{an}-{mn}-{wn}-{hn}", k * abs(height - 0.5) * 2)
                        pn = "idealproportions" if proportion > 0.5 else "uncommonproportions"
                        self.apply(v, f"macrodetails/proportions/{gn}-{an}-{mn}-{wn}-{pn}", k * abs(proportion - 0.5) * 2)
                        if gn == "female":
                            nm = f"breast/{gn}-{an}-{mn}-{wn}-averagecup-averagefirmness"
                            if nm in self.t:
                                self.apply(v, nm, k)
        for n, w in (extra or {}).items():
            names = [n] if n in self.t else [n.replace("/", "/l-"), n.replace("/", "/r-")]
            for q in names:
                self.apply(v, q, w)
        return v

    def joint(self, v, name):
        return v[self.joints[name]].mean(0)

    def rest_joints(self, v):
        J = np.zeros((len(BONES), 3))
        for i, (n, p, j, _) in enumerate(SKELETON):
            if j is not None:
                J[i] = self.joint(v, j)
        hip = J[BI["hips"]].copy()
        tl, tr = J[BI["thighL"]], J[BI["thighR"]]
        y = (tl[1] + tr[1]) / 2 + 0.3
        for n in ("skirtFL", "skirtFR", "skirtSL", "skirtSR", "skirtBL", "skirtBR"):
            side = tl if n[-1] == "L" else tr
            q = side.copy()
            q[1] = y
            q[2] += {"F": 0.7, "S": 0.0, "B": -0.8}[n[5]]
            if n[5] == "S":
                q[0] *= 1.6
            J[BI[n]] = q
        return J

    def proxy(self, name):
        key = "proxy:" + name
        if key not in self._cache:
            h, r, o = load_pack(os.path.join(self.root, "proxies", name + ".pack"))
            a = {x["name"]: np.frombuffer(r, _DT[x["type"]], x["length"], o + x["offset"]) for x in h["arrays"]}
            self._cache[key] = (h["meta"], a)
        return self._cache[key]

    def fit(self, name, v):
        """把代理网格贴合到身体 v 上，返回 verts, tris, uv(每角), 权重, 需隐藏的身体顶点"""
        meta, a = self.proxy(name)
        refs = a["refs"].reshape(-1, 3).astype(np.int64)
        w = a["weights"].reshape(-1, 3).astype(np.float64)
        off = a["offsets"].reshape(-1, 3).astype(np.float64)
        sc = np.array(
            [
                abs(v[q[0]][k] - v[q[1]][k]) / q[2] if q else (v[:13380, 1].max() - v[:13380, 1].min()) / 16.66
                for k, q in enumerate(meta.get("scale") or [None] * 3)
            ]
        )
        p = (v[refs] * w[..., None]).sum(1) + off * sc
        W = (self.W[refs] * w[..., None]).sum(1)
        W = np.maximum(W, 0)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        fs = a["faceSizes"].astype(np.int64)
        fv = a["faceVerts"].astype(np.int64)
        fu = a["faceUVs"].astype(np.int64)
        uv = a["uvs"].reshape(-1, 2).astype(np.float64)
        T, U = [], []
        st = np.concatenate([[0], np.cumsum(fs)[:-1]])  # 每个面在扁平数组中的起点
        for k in range(1, int(fs.max()) - 1):
            ok = st[fs > k + 1]
            pick = np.stack([ok, ok + k, ok + k + 1], 1)
            T.append(fv[pick])
            U.append(fu[pick])
        return dict(
            v=p,
            f=np.concatenate(T),
            fuv=np.concatenate(U),
            uv=uv,
            W=W,
            hide=a["deleteVerts"].astype(np.int64),
            mat=meta.get("material", {}),
            refs=refs,
            rw=w,
        )


def quads_to_tris(q):
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def vnormals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
