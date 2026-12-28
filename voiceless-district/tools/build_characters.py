"""构建全部人物模型 → assets/char/<id>.npz
每个文件：顶点(位置/法线/UV/骨骼/权重/材质)、LOD0-2 索引、静止骨架、面部形变、材质表。
用法: python tools/build_characters.py <ara3d-data/assets> [id ...]
"""

import ctypes, json, os, sys, zlib, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(__file__))
from human import MakeHuman, SKELETON, BONES, BI, PARENT, quads_to_tris, vnormals
from charparts import Kit, Surface, merge, bone_W, norm, wrap, lathe, tube
from roster import ROSTER
import faces
from PIL import Image
import meshoptimizer as mo
from meshoptimizer import simplifier as _ms

# 该绑定未声明下列函数签名，64 位栈参数会带垃圾高位，这里补全
_f, _u, _z = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint), ctypes.c_size_t
_ms.lib.meshopt_simplifyWithAttributes.argtypes = [
    _u,
    _u,
    _z,
    _f,
    _z,
    _z,
    _f,
    _z,
    _f,
    _z,
    ctypes.POINTER(ctypes.c_ubyte),
    _z,
    ctypes.c_float,
    ctypes.c_uint,
    _f,
]
_ms.lib.meshopt_simplifyWithAttributes.restype = _z
_ms.lib.meshopt_simplifySloppy.argtypes = [_u, _u, _z, _f, _z, _z, _z, ctypes.c_float, _f]
_ms.lib.meshopt_simplifySloppy.restype = _z

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "char")
TEX = json.load(open(os.path.join(OUT, "textures.json")))
HEAD = faces.HEAD

# 单品：代理网格, 连通分量(None=全部), 贴图层, 部位, 细节层
PIECES = {
    "tee": ("male_casualsuit04", [0], "tee", "top", "knit"),
    "jeans": ("male_casualsuit04", [1], "tee", "bottom", None),
    "ftee": ("female_casualsuit01", [0], "ftee", "top", "knit"),
    "jeans_f": ("female_casualsuit01", [1], "ftee", "bottom", None),
    "longsleeve": ("male_casualsuit02", [1], "longsleeve", "top", "knit"),
    "shirt": ("male_casualsuit03", [0], "shirt", "top", "plain"),
    "fieldjacket": ("male_casualsuit05", [0, 1, 2], "fieldjacket", "top", "leather"),
    "teeplain": ("male_casualsuit06", [0], "teeplain", "top", "knit"),
    "suit": ("male_elegantsuit01", [1], "suit", "top", "plain"),
    "suitpants": ("male_elegantsuit01", [0], "suit", "bottom", "plain"),
    "worksuit": ("male_worksuit01", "rest", "worksuit", "bottom", None),
    "worksuittop": ("male_worksuit01", [0], "worksuit", "top", "knit"),
    "worksuitpants": ("male_casualsuit04", [1], "tee", "bottom", "nylon"),
    "blouse": ("female_elegantsuit01", [1], "blouse", "top", "plain"),
    "skirt_f": ("female_elegantsuit01", [0], "blouse", "skirt", "plain"),
    "sport": ("female_sportsuit01", [0], "sport", "top", "nylon"),
    "leggings": ("female_sportsuit01", [1], "sport", "bottom", "nylon"),
    "shorts": ("female_casualsuit02", [0, 1], "shorts", "bottom", None),
    "kimono": ("mindfront_kimono", None, "kimono", "robe", "plain"),
    "ruffle": ("toigo_bodice_dress_with_lace_ruffle_skirt", None, "ruffle", "dress", "plain"),
    "halter": ("toigo_halter_dress_midi", None, "halter", "dress", "plain"),
    "gown": ("toigo_halter_dress_with_fluted_skirt", None, "gown", "robe", "plain"),
    "dbsuit": ("toigo_male_double-breasted_suit", "nop", "dbsuit", "top", "plain"),
    "dbpants": ("toigo_male_double-breasted_suit", [0], "dbsuit", "bottom", "plain"),
    "fdbsuit": ("toigo_female_double-breasted_suit", "nop6", "fdbsuit", "top", "leather"),
    "fdbpants": ("toigo_female_double-breasted_suit", [6], "fdbsuit", "bottom", "plain"),
    "fsuit": ("toigo_female_suit", "nof", "fsuit", "top", "plain"),
    "fsuitskirt": ("toigo_female_suit", [1], "fsuit", "skirt", "plain"),
    "dinner": ("toigo_suit_with_dinner_jacket", "nolast", "dinner", "top", "plain"),
    "dinnerpants": ("toigo_suit_with_dinner_jacket", [13], "dinner", "bottom", "plain"),
    "bowsuit": ("toigo_suit_with_jacket_and_bowtie", "nop", "bowsuit", "top", "plain"),
    "bowpants": ("toigo_suit_with_jacket_and_bowtie", [0], "bowsuit", "bottom", "plain"),
}
MORPHS = {
    "blinkL": [("eye-left-closure", 1.0)],
    "blinkR": [("eye-right-closure", 1.0)],
    "open": [("mouth-open", 1.0)],
    "smile": [("mouth-corner-puller", 1.0), ("mouth-retraction", 0.15)],
    "frown": [("mouth-depression", 1.0)],
    "browUp": [("eyebrows-left-up", 1.0), ("eyebrows-right-up", 1.0)],
    "browDown": [("eyebrows-left-down", 1.0), ("eyebrows-right-down", 1.0)],
    "ooh": [("mouth-pursing", 0.8), ("mouth-protusion", 0.5)],
    "eeh": [("mouth-retraction", 0.8), ("mouth-parling", 0.5)],
    "squint": [("eye-left-slit", 0.8), ("eye-right-slit", 0.8)],
}


def lin(hexc):
    c = np.array([int(hexc[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Mats:
    """材质表：tint, 类型, 粗糙, 金属, 贴图层, 法线层, 细节层, 自发光"""

    KIND = dict(cloth=0, skin=1, hair=2, eye=3, glow=4, hard=5, cybereye=6, teeth=7)

    def __init__(self):
        self.n, self.rows = {}, []

    def add(
        self, name, kind, tint="#ffffff", rough=0.7, metal=0.0, tex=None, nrm=None, det=None, emis=None, es=0.0, dscale=1.0, fn=0
    ):
        if name in self.n:
            return self.n[name]

        def layer(t):
            if t is None:
                return -1.0
            for k, b in (("hi", 0), ("lo", 1000), ("face", 2000), ("hair", 3000)):  # 图层编号按类别分段
                if t in TEX[k]:
                    return float(b + TEX[k].index(t))
            raise KeyError(t)

        e = lin(emis) * es if emis else np.zeros(3)
        self.n[name] = len(self.rows)
        self.rows.append(
            np.r_[
                lin(tint),
                float(self.KIND[kind]),
                rough,
                metal,
                layer(tex),
                float(TEX["nrm"].index(nrm)) if nrm in TEX["nrm"] else -1.0,
                e,
                float(TEX["nrm"].index(det)) if det else -1.0,
                dscale,
                float(fn),
                0,
                0,
            ]
        )
        return self.n[name]


def comps(mh, name, sel):
    """选取服装连通分量"""
    q = mh.fit(name, mh.base)
    f = q["f"]
    N = len(q["v"])
    _, l = connected_components(
        coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (N, N)), False
    )
    fl = l[f[:, 0]]
    if sel is None:
        return np.ones(len(f), bool)
    if sel == "rest":
        return fl != 0
    if sel == "nop":
        return fl != 0
    if sel == "nop6":
        return fl != 6
    if sel == "nof":
        return fl != 1
    if sel == "nolast":
        return fl != 13
    return np.isin(fl, sel)


def build(mh, c):
    rng = np.random.default_rng(zlib.crc32(c["id"].encode()))
    face = dict(c["face"])
    if c["id"] not in ("shen_mo", "ting"):  # 人脸随机差异（沈默与听刻意保持同一张脸）
        pool = [
            "nose/nose-width2",
            "nose/nose-scale-vert",
            "nose/nose-point-width",
            "mouth/mouth-scale-horiz",
            "mouth/mouth-scale-vert",
            "chin/chin-height",
            "chin/chin-width",
            "chin/chin-bones",
            "eyes/eye-scale",
            "eyes/eye-height2",
            "cheek/cheek-bones",
            "cheek/cheek-volume",
            "head/head-scale-horiz",
            "forehead/forehead-scale-vert",
            "ears/ear-scale",
            "nose/nose-flaring",
        ]
        for p in pool:
            x = rng.normal(0, 0.28)
            if c["g"] < 0.5 and "chin" in p:
                x *= 0.5
            for n in (p + ("-incr" if x > 0 else "-decr"),):
                face.setdefault(n, min(abs(x), 0.6))
    face = {k: v for k, v in face.items() if k in mh.t or k.replace("/", "/l-") in mh.t}
    vd = mh.shape(c["g"], c["age"], c["wt"], c["mu"], c["ht"], c["race"], c["prop"], face)
    ground = vd[:13380, 1].min()
    J = mh.rest_joints(vd) * 0.1
    J[:, 1] -= ground * 0.1
    toM = lambda v: np.c_[v[:, 0], v[:, 1] - ground, v[:, 2]] * 0.1
    v = toM(vd)
    H = v[:13380, 1].max()
    M = Mats()
    parts = []
    ex = {e[0]: e for e in c["extras"]}
    hide = np.zeros(len(v), bool)
    domW = mh.W.argmax(1)
    upper = np.isin(
        domW,
        [
            i
            for i, n in enumerate(BONES)
            if n in ("spine1", "spine2", "chest", "neck") or n[:-1] in ("clav", "uarm", "larm", "ftwist")
        ],
    )
    # ---- 服装
    # 机械手臂的一侧需要裁掉袖子
    cutside = {}
    for e in c["extras"]:
        if e[0] == "cyberarm":
            cutside["L" if e[1] > 0 else "R"] = "uarm" if e[4] else "larm"
    legcut = {("L" if e[1] > 0 else "R") for e in c["extras"] if e[0] == "cyberleg"}
    hemy = None

    def cloth(spec, slot):
        nonlocal hemy
        if spec is None:
            return
        name, tint = spec[0], spec[1]
        px, sel, tex, region, det = PIECES[name]
        q = mh.fit("outfit_" + px, vd)
        keep = comps(mh, "outfit_" + px, sel)
        f, fu = q["f"][keep], q["fuv"][keep]
        dw = q["W"].argmax(1)
        cv = toM(q["v"])
        emis = spec[2] if len(spec) > 2 else None
        if region in ("top", "robe", "dress"):
            for s, lv in cutside.items():
                a, b = J[BI["uarm" + s]], J[BI["larm" + s]]
                w = J[BI["hand" + s]]
                if lv == "uarm":
                    t = (cv - a) @ (b - a) / np.dot(b - a, b - a)
                    bad = (t > 0.06) & (np.abs(cv[:, 0]) > abs(a[0]) - 0.02)
                else:
                    t = (cv - b) @ (w - b) / np.dot(w - b, w - b)
                    bad = (t > -0.12) & (np.abs(cv[:, 0]) > abs(b[0]) - 0.06)
                bad &= np.sign(cv[:, 0]) == (1 if s == "L" else -1)
                ok = ~bad[f].all(1)
                f, fu = f[ok], fu[ok]
        if region == "bottom" and legcut:
            y = J[BI["thighL"]][1] * 0.72 + J[BI["calfL"]][1] * 0.28
            ok = ~(cv[f][:, :, 1] < y).all(1)
            f, fu = f[ok], fu[ok]
        W = q["W"].copy()
        if region in ("robe", "dress", "skirt"):
            skirtify(W, cv, J)
        mat = f"{slot}_{name}"
        M.add(
            mat,
            "cloth",
            tint,
            {"leather": 0.42, "nylon": 0.5}.get(det, 0.82),
            0,
            tex,
            tex,
            det,
            emis or "#000000",
            5.0 if emis else 0,
            14 if det in ("nylon", "knit") else 9,
        )
        parts.append(dict(v=cv, f=f, uv=q["uv"], fuv=fu, W=W, mat=mat, refs=q["refs"], rw=q["rw"], group="cloth", slot=slot))
        h = q["hide"]
        h = h[h < 13380]
        if sel is not None:  # 混搭时只隐藏该单品真正覆盖的部位
            h = h[upper[h]] if region == "top" else h[~upper[h]]
        for s, lv in cutside.items():
            k = np.isin(domW[h], [BI[b + s] for b in (("uarm", "larm", "ftwist") if lv == "uarm" else ("larm", "ftwist"))])
            h = h[~k]
        if region == "bottom" and legcut:
            h = h[v[h, 1] > (J[BI["thighL"]][1] * 0.66 + J[BI["calfL"]][1] * 0.34)]
        hide[h] = True
        if region == "bottom" and name != "shorts" and not legcut:
            hem = hemy = np.percentile(cv[f.reshape(-1)][:, 1], 1.5)
            hide[:13380] |= np.isin(domW[:13380], [BI[b + s] for b in ("thigh", "calf", "foot") for s in "LR"]) & (
                v[:13380, 1] > hem + 0.004
            )
        if region == "skirt":  # 窄裙里的大腿看不见，去掉免得迈步时穿出裙面
            hem = np.percentile(cv[f.reshape(-1)][:, 1], 1.5)
            hide[:13380] |= np.isin(domW[:13380], [BI[b + s] for b in ("thigh", "calf") for s in "LR"]) & (
                v[:13380, 1] > hem + 0.05
            )

    cloth(c["bottom"], "bottom")
    cloth(c["top"], "top")
    if c["shoes"]:
        q = mh.fit("shoes_shoes0" + c["shoes"][0], vd)
        cv = toM(q["v"])
        lo = cv[:, 1].min()
        M.add("shoes", "cloth", c["shoes"][1], 0.45, 0, "shoes" + c["shoes"][0])
        f, fu = q["f"], q["fuv"]
        if hemy is not None:
            ok = ~(cv[f][:, :, 1] > hemy + 0.015).any(1)
            f, fu = f[ok], fu[ok]  # 裤脚以内的鞋帮不需要
        if len(c["shoes"]) > 2:  # 发光鞋底
            yc = cv[f][:, :, 1].mean(1) - lo
            sole = (yc < 0.017) & (yc > 0.006)
            M.add("sole", "glow", c["shoes"][2], emis=c["shoes"][2], es=3.0)
            parts.append(dict(v=cv, f=f[sole], uv=q["uv"], fuv=fu[sole], W=q["W"], mat="sole", group="cloth", slot="shoes"))
            f, fu = f[~sole], fu[~sole]
        parts.append(dict(v=cv, f=f, uv=q["uv"], fuv=fu, W=q["W"], mat="shoes", group="cloth", slot="shoes"))
        h = q["hide"]
        hide[h[h < 13380]] = True
        solefix = lo
    else:
        solefix = 0.0
    # ---- 身体
    skin = c["skin"]
    android = "android" in ex
    M.add(
        "head",
        "skin",
        "#ffffff" if not android else "#e6ecf4",
        0.46 if not android else 0.22,
        0,
        c["id"],
        fn=TEX["facen"].index(skin),
    )
    M.add("body", "skin", "#ffffff" if not android else "#e6ecf4", 0.5 if not android else 0.22, 0, "body_" + skin)
    keep = ~hide[mh.fv].all(1)
    fv, fu = quads_to_tris(mh.fv[keep]), quads_to_tris(mh.fuv[keep])
    uvh = np.c_[mh.uv[:, 0], 1 - mh.uv[:, 1]]  # 图像坐标（v 向下）
    fc = uvh[fu].mean(1)
    ishead = (fc[:, 0] > HEAD[0] + 0.002) & (fc[:, 1] > HEAD[1]) & (fc[:, 1] < HEAD[3])
    inh = (uvh[:, 0] >= HEAD[0]) & (uvh[:, 1] >= HEAD[1]) & (uvh[:, 1] <= HEAD[3])
    huv = np.zeros_like(uvh)
    hx, hy = faces.warp(uvh[inh, 0], uvh[inh, 1])
    huv[inh] = np.c_[hx, 1 - hy]
    mech = np.zeros(len(fv), bool)
    md = domW[fv]
    for s, lv in cutside.items():
        bs = [BI[b + s] for b in (("uarm", "larm", "ftwist", "hand") if lv == "uarm" else ("larm", "ftwist", "hand"))] + [
            i for i, n in enumerate(BONES) if n[-1] == s and n[:-2] in ("thumb", "index", "middle", "ring", "pinky")
        ]
        mech |= np.isin(md, bs).sum(1) >= 2
    for s in legcut:
        y = J[BI["thigh" + s]][1] * 0.72 + J[BI["calf" + s]][1] * 0.28
        mech |= np.isin(md, [BI[b + s] for b in ("thigh", "calf", "foot", "toe")]).all(1) & (v[fv][:, :, 1].mean(1) < y)
    if mech.any():
        M.add("mechskin", "hard", "#4a5058" if not android else "#8a94a0", 0.38, 0.8, "mech" if not android else "plain", "mech")
        parts.append(limb_uv(dict(v=v, f=fv[mech], W=mh.W, mat="mechskin", refs=None, body=True, group="body"), J, domW))
    if "gloves" in ex:
        hd = (
            np.isin(
                md,
                [
                    i
                    for i, n in enumerate(BONES)
                    if n[:-1] == "hand" or n[:-2] in ("thumb", "index", "middle", "ring", "pinky") or n[:-1] == "ftwist"
                ],
            ).all(1)
            & ~mech
        )
        M.add("gloves", "cloth", ex["gloves"][1], 0.42, 0, "leather", "leather")
        mech2 = hd
        g = limb_uv(
            dict(v=v + vnormals(v, fv) * 0.0022, f=fv[hd], W=mh.W, mat="gloves", refs=None, body=True, group="body"), J, domW
        )
        parts.append(g)
        mech = mech | hd
    if "legwear" in ex:
        lg = np.isin(md, [BI[b + s] for b in ("thigh", "calf", "foot", "toe") for s in "LR"] + [BI["hips"]]).all(1) & ~mech
        M.add("legwear", "cloth", ex["legwear"][1], 0.55, 0, "nylon", "nylon")
        parts.append(
            limb_uv(
                dict(v=v + vnormals(v, fv) * 0.0015, f=fv[lg], W=mh.W, mat="legwear", refs=None, body=True, group="body"), J, domW
            )
        )
        mech = mech | lg
    b = dict(v=v, W=mh.W, body=True, group="body", refs=None)
    h2 = ishead & ~mech
    bb = ~ishead & ~mech
    if "tattoo" in ex:  # 手臂与颈侧的发光纹身：独立材质 + 电路图案
        tt = np.isin(md, [BI[x + s] for x in ("uarm", "larm", "ftwist") for s in "LR"]).all(1) & bb
        M.add("tattoo", "skin", "#ffffff", 0.5, 0, "body_" + skin, None, None, ex["tattoo"][1], 2.4)
        parts.append(dict(b, f=fv[tt], uv=np.c_[mh.uv], fuv=fu[tt], mat="tattoo"))
        bb &= ~tt
    tq = toM(mh.fit("teeth_teeth_base", vd)["v"])
    tc = tq.mean(0)
    cav = bb & cavity(fv, bb, v, tc)  # 口腔内壁在身体贴图区，但要跟着表情形变
    M.add("mouth", "teeth", "#3a1214", 0.5, 0)
    inner = np.setdiff1d(np.unique(fv[cav]), np.unique(fv[ishead]))
    vm = v.copy()
    vm[inner, 0] = tc[0] + (vm[inner, 0] - tc[0]) * 0.74
    parts.append(dict(b, v=vm, nf=fv[cav], body=False, mor=True, f=fv[cav], uv=mh.uv, fuv=fu[cav], mat="mouth"))
    bb &= ~cav
    nq = len(fv) // 2
    hq = h2[:nq] & h2[nq:]
    headpart = dict(b, f=fv[h2], uv=huv, fuv=fu[h2], mat="head")
    parts.append(headpart)
    parts.append(dict(b, f=fv[bb], uv=mh.uv, fuv=fu[bb], mat="body"))

    # ---- 五官与头发
    def prox(name, mat, wfix=None, grp="face"):
        q = mh.fit(name, vd)
        parts.append(
            dict(
                v=toM(q["v"]),
                f=q["f"],
                uv=q["uv"],
                fuv=q["fuv"],
                W=q["W"] if wfix is None else wfix(q, toM(q["v"])),
                mat=mat,
                refs=q["refs"],
                rw=q["rw"],
                group=grp,
            )
        )

    eye = c["eye"]

    def eyeW(q, cv):
        W = np.zeros((len(cv), len(BONES)))
        W[cv[:, 0] > 0, BI["eyeL"]] = 1
        W[cv[:, 0] <= 0, BI["eyeR"]] = 1
        return W

    if isinstance(eye, tuple):
        M.add("eye", "cybereye", "#ffffff", 0.12, 0, "eye_" + eye[0], emis=eye[1], es=6.0)
    else:
        M.add("eye", "eye", "#ffffff", 0.08, 0, "eye_" + eye)
    prox("eyes_high-poly", "eye", eyeW)
    hair = c["hair"]
    M.add("lash", "hair", "#0c0a0a", 0.8, 0, f"lash{c['lash']}")
    prox(f"eyelashes_eyelashes{c['lash']:02d}", "lash")
    M.add("teeth", "teeth", "#d2cabc", 0.30, 0, "teeth")
    prox("teeth_teeth_base", "teeth")
    seat_teeth(parts[-1], H / 1.75)
    body_only = [p for p in parts if p.get("body")]
    S = Surface([dict(v=p["v"], f=p["f"], W=p["W"]) for p in parts if p["group"] in ("body", "cloth")])
    SB = Surface([dict(v=v, f=quads_to_tris(mh.fv), W=mh.W)])
    K = Kit(J, S, H, v[:13380])
    KB = Kit(J, SB, H, v[:13380])
    if hair:
        es = hair[2] if len(hair) > 2 else 0
        if hair[0] in ("mohawk", "cards"):
            M.add("hair", "hair", hair[1], 0.5, 0, "strip", None, None, hair[1], es * 2.2)
            ps = (
                KB.mohawk("hair", h=hair[3], seed=3) + KB.scalp_cards("hair2", L=0.012, dens=420, up=0.2)
                if hair[0] == "mohawk"
                else KB.scalp_cards("hair", L=hair[3], dens=900, spike=0.35, up=0.3)
            )
            if hair[0] == "mohawk":
                M.add("hair2", "hair", "#1c1a1a", 0.7, 0, "strip")
            for p in ps:
                parts.append(dict(p, group="hair"))
        else:
            M.add("hair", "hair", hair[1], 0.42, 0, hair[0], None, None, hair[1], es * 2.2)

            def hw(q, cv):
                W = q["W"].copy()
                W[cv[:, 1] > J[BI["head"]][1] + 0.02] = 0
                W[cv[:, 1] > J[BI["head"]][1] + 0.02, BI["head"]] = 1
                return W

            prox("hair_" + hair[0], "hair", hw, "hair")
            hat = next((k for k in ("cap", "hardhat", "fedora", "fedora_cocked") if k in ex), None)
            if hat:
                q = parts[-1]
                rim = J[BI["eyeL"]][1] + (0.040 if hat in ("cap", "hardhat") else 0.056)
                ok = (q["v"][q["f"]][:, :, 1] < rim).all(1)
                q["f"], q["fuv"] = q["f"][ok], q["fuv"][ok]
    smooth_head(
        mh,
        c,
        parts,
        headpart,
        M,
        J,
        v,
        mh.fv[keep][hq],
        mh.fuv[keep][hq],
        huv,
        uvh,
        hat=hair and hair[0] not in ("mohawk", "cards") and hat,
    )
    # ---- 附加零件
    G = {}

    def glow(col, es=4.0):
        n = f"glow{col}"
        M.add(n, "glow", col, 0.4, 0, None, emis=col, es=es)
        return n

    def hard(col, rough=0.34, metal=0.75, tex="metal"):
        n = f"hard{col}{tex}"
        pale = tex == "mech" and np.mean(lin(col)) > 0.30  # 浅色甲片：板缝只走法线，避免砖墙感
        M.add(n, "hard", col, rough, metal * (0.45 if pale else 1), "plain" if pale else tex, tex)
        return n

    def fab(col, det="leather", rough=0.5):
        n = f"fab{col}{det}"
        M.add(n, "cloth", col, rough, 0, det, det)
        return n

    M.add("metal_dark", "hard", "#2c3036", 0.36, 0.85, "metal", "metal")
    M.add("metal", "hard", "#a8b0b8", 0.28, 0.9, "metal", "metal")
    M.add("fabric_dark", "cloth", "#1c1e22", 0.6, 0, "nylon", "nylon")
    M.add("rubber", "hard", "#1a1b1e", 0.55, 0, "rubber", "rubber")

    def visorm(col):
        n = "visor" + col
        M.add(n, "glow", col, 0.06, 0, "carbon", emis=col, es=2.6)
        return n

    add = []
    if c["neck"]:
        add += KB.neck_mask(glow(c["neck"]))
    for e in c["extras"]:
        k, a = e[0], e[1:]
        if k == "apron":
            add += K.apron(fab(a[0], "leather", 0.62), fab(a[1], "nylon"))
        elif k == "scarf":
            add += K.scarf(fab(a[0], "knit", 0.9), 0.014 * any(q[0] == "apron" for q in c["extras"]))
        elif k == "scarf_thin":
            q = K.scarf(fab(a[0], "knit", 0.8))[:1]
            add += q
        elif k == "coat":
            add.append(
                K.skirt(
                    fab(a[0], "leather", 0.45),
                    J[BI["hips"]][1] + 0.05,
                    J[BI["calfL"]][1] - 0.08,
                    1.16,
                    0.012,
                    gap=a[2],
                    off=0.030,
                    folds=7,
                )
            )
            parts_recolor(parts, M, "top", a[0])
            if a[1]:
                add.append(hemglow(add[-1], glow(a[1], 2.5)))
        elif k == "coat_tail":
            add.append(
                K.skirt(
                    fab(a[0], "leather", 0.5),
                    J[BI["hips"]][1] + 0.05,
                    J[BI["calfL"]][1] - 0.04,
                    1.18,
                    0.014,
                    gap=a[2],
                    off=0.026,
                    folds=8,
                )
            )
            if a[1]:
                add.append(hemglow(add[-1], glow(a[1], 2.5)))
        elif k == "goggles":
            add += KB.goggles(visorm(a[0]), hard(a[1], 0.4), a[2])
        elif k == "visor":
            add += KB.visor(visorm(a[0]), hard(a[1]), h=0.050 if a[2] == 0 else 0.030, y=0.002)
        elif k == "monocle":
            add += KB.monocle(visorm(a[0]), hard(a[1]), a[2])
        elif k == "cyberarm":
            add += KB.cyberarm(a[0], hard(a[1], 0.30, 0.8, "mech"), glow(a[2]), "metal_dark", a[3])
        elif k == "cyberleg":
            add += KB.cyberleg(a[0], hard(a[1], 0.30, 0.8, "mech"), glow(a[2]))
        elif k == "collar":
            add += K.collar(fab(a[0], "leather", 0.45), glow(a[1], 2.5))
        elif k == "belt":
            add += K.belt(fab(a[0], "leather", 0.5), hard(a[1]), a[2])
        elif k == "implant":
            add += KB.implant(glow(a[0]), "metal", a[1])
        elif k == "stripes":
            add += K.stripes(glow(a[0], 3.0), a[1])
        elif k == "shoulder":
            add += K.shoulder_pad(hard(a[1], 0.4, 0.6, "mech"), glow(a[2]), a[0])
        elif k == "vest":
            add += K.vest(fab(a[0], "nylon"), hard(a[1], 0.45, 0.5, "mech"), glow(a[2]))
        elif k == "bracer":
            add += K.bracer(a[0], hard(a[1], 0.4, 0.6), visorm(a[2]))
        elif k == "kneepads":
            add += K.kneepads(hard(a[0], 0.45, 0.5, "mech"), glow(a[1]) if len(a) > 1 else None)
        elif k == "headphones":
            add += KB.headphones(hard(a[0], 0.35, 0.3), glow(a[1]))
        elif k == "satchel":
            add += K.satchel(fab(a[0], "leather", 0.5), fab(a[1], "leather") if a[1] not in GLOWS else glow(a[1], 1.5))
        elif k == "halfmask":
            add += KB.halfmask(hard(a[0], 0.3, 0.85, "mech"), glow(a[1]))
        elif k == "respirator":
            add += KB.respirator(hard(a[0], 0.5, 0.3, "carbon"), glow(a[1]), a[2])
        elif k == "backpack":
            add += K.backpack(fab(a[0], "nylon", 0.55), glow(a[1], 2.5), a[2])
        elif k == "cap":
            add += KB.cap(fab(a[0], "nylon", 0.7), fab(a[1], "nylon", 0.7))
        elif k == "hardhat":
            add += KB.cap(hard(a[0], 0.35, 0.0, "plain"), hard(a[1], 0.35, 0, "plain"), True) + [
                lathe(
                    [(0.016, -0.01), (0.018, 0.012), (0.014, 0.016), (0, 0.016)],
                    KB.hc + [0, 0.085, 0.118],
                    [0, 0.15, 1],
                    glow(a[2], 8),
                    "head",
                    18,
                )
            ]
        elif k == "hood":
            add += K.hood(fab(a[0], "nylon", 0.75))
        elif k in ("fedora", "fedora_cocked"):
            M.add("hat", "cloth", a[0], 0.85, 0, "fedora", None, "knit", dscale=5.0)
            q = mh.fit("hat_fedora01" if k == "fedora" else "hat_fedora_cocked", vd)
            parts.append(
                dict(
                    v=toM(q["v"]) + [0, 0.006, 0],
                    f=q["f"],
                    uv=q["uv"],
                    fuv=q["fuv"],
                    W=bone_W(len(q["v"]), "head"),
                    mat="hat",
                    group="hair",
                )
            )
        elif k == "halo":
            cc = KB.hc + [0, 0.05, -0.13]
            for r0, r1 in ((0.150, 0.156), (0.172, 0.175)):
                add.append(
                    lathe(
                        [(r0, -0.002), (r1, -0.002), (r1, 0.002), (r0, 0.002), (r0, -0.002)],
                        cc,
                        [0, 0, 1],
                        glow(a[0], 5),
                        "head",
                        48,
                    )
                )
            for q in range(12):
                t = q / 12 * np.pi * 2
                d = np.array([np.cos(t), np.sin(t), 0])
                add.append(tube(np.array([cc + d * 0.156, cc + d * (0.19 if q % 3 else 0.215)]), 0.0016, "metal", W="head", n=6))
            add.append(
                tube(
                    np.array([cc - [0, 0.15, 0], cc - [0, 0.17, -0.05], J[BI["neck"]] + [0, 0.02, -0.07]]),
                    0.004,
                    "metal",
                    W="head",
                    n=8,
                )
            )
        elif k == "stripes_robe":
            add += K.stripes(glow(a[0], 2.0), ["zip"])
        elif k == "thirdeye":
            q = KB.surf(KB.hc + [0, 0.045, 0], [0, 1, 0], 0, 0.25)
            add += [
                lathe([(0, 0.004), (0.006, 0.004), (0.008, 0.001)], q, [0, 0.25, 1], glow(a[0], 7), "head", 18),
                lathe([(0.009, 0.001), (0.011, 0.003), (0.011, 0)], q, [0, 0.25, 1], "metal", "head", 18),
            ]
        elif k == "shell":
            p, ax, L = K.torso_axis()
            for cc in (0, np.pi):
                for t0, t1, w in ((0.03, 0.16, 0.95), (0.18, 0.32, 0.92), (0.34, 0.50, 0.95), (0.53, 0.80, 1.05)):
                    add.append(
                        wrap(
                            S,
                            p,
                            ax,
                            [0, 0, 1],
                            cc + np.linspace(-w, w, 25),
                            np.linspace(L * t0, L * t1, 7),
                            0.004,
                            0.009,
                            hard(a[0], 0.22, 0.15, "plain"),
                            smooth=14,
                            flat=0.06,
                        )
                    )
            add.append(
                lathe(
                    [(0, 0.006), (0.020, 0.006), (0.026, 0.004), (0.026, 0)],
                    K.surf(p + ax * L * 0.66, ax, 0) + [0, 0, 0.010],
                    [0, 0, 1],
                    glow(a[1], 6),
                    "chest",
                    30,
                )
            )
        elif k == "skullcap":
            add += KB.cap(hard(a[0], 0.2, 0.15, "plain"), glow(a[1]), brim=False)
            add += KB.implant(glow(a[1]), "metal", 1) + KB.implant(glow(a[1]), "metal", -1)
            for s in (-1, 1):
                add.append(
                    lathe(
                        [(0.020, -0.006), (0.024, 0.004), (0.020, 0.012), (0.010, 0.014), (0, 0.012)],
                        KB.ear(s) + [0, 0.004, 0],
                        [s, 0, 0],
                        hard(a[0], 0.2, 0.2, "plain"),
                        "head",
                        24,
                    )
                )
                add.append(
                    lathe(
                        [(0.012, 0.0142), (0.012, 0.0152), (0.008, 0.0152), (0.008, 0.0142)],
                        KB.ear(s) + [0, 0.004, 0],
                        [s, 0, 0],
                        glow(a[1]),
                        "head",
                        24,
                    )
                )
    for p in add:
        parts.append(dict(p, group="add"))
    if android:
        M.rows[M.n["eye"]][8:11] *= 1.3
    return finalize(mh, c, parts, M, J, solefix, vd, ground)


GLOWS = {"#18e0ff", "#ff28c8", "#fcec0c", "#ff2438", "#ff7a18", "#8a4bff", "#38ff9a", "#dff4ff", "#ffb030", "#2f6bff"}


def parts_recolor(parts, M, slot, col):
    for p in parts:
        if p.get("slot") == slot:
            M.rows[M.n[p["mat"]]][0:3] = lin(col)
            M.rows[M.n[p["mat"]]][4] = 0.45
            M.rows[M.n[p["mat"]]][11] = TEX["nrm"].index("leather")


def hemglow(sk, mat):
    """衣摆下缘的发光滚边"""
    n, nt = 49, 13
    v = sk["v"][: n * nt].reshape(n, nt, 3)
    c = np.array([0, 0, v[..., 2].mean()])
    e = v[:, -1]
    W = sk["W"][: n * nt].reshape(n, nt, -1)[:, -1]
    d = norm((e - c) * [1, 0, 1])
    a = e + d * 0.003 + [0, 0.010, 0]
    b = e + d * 0.003 + [0, 0.004, 0]
    vv = np.stack([a, b], 1).reshape(-1, 3)
    from charparts import grid_faces, orient

    f = orient(vv, grid_faces(n, 2), c[None] + [0, e[:, 1].mean(), 0])
    return dict(v=vv, f=f, uv=np.zeros((2 * n, 2)), W=np.repeat(W, 2, 0), mat=mat)


def skirtify(W, v, J):
    """裙装/长袍：大腿以下权重改由衣摆骨骼驱动，避免两腿之间撕裂"""
    hip = J[BI["hips"]]
    y0 = J[BI["thighL"]][1] + 0.02
    s = np.clip((y0 - v[:, 1]) / 0.16, 0, 1)
    legs = [BI[b + x] for b in ("thigh", "calf", "foot", "toe") for x in "LR"]
    th = np.arctan2(v[:, 0], v[:, 2] - hip[2]) % (2 * np.pi)
    dirs = [
        ("skirtFL", 0.55),
        ("skirtSL", np.pi / 2),
        ("skirtBL", np.pi - 0.55),
        ("skirtBR", np.pi + 0.55),
        ("skirtSR", 1.5 * np.pi),
        ("skirtFR", 2 * np.pi - 0.55),
    ]
    A = np.stack([np.clip(1 - np.abs((th - a + np.pi) % (2 * np.pi) - np.pi) / 1.12, 0, 1) for _, a in dirs], 1) + 1e-6
    A /= A.sum(1, keepdims=True)
    lw = W[:, legs].sum(1)
    W[:, legs] = 0
    near = np.abs(v[:, 0]) < 0.42  # 袖子等远离躯干的顶点不处理
    move = np.where(near & (v[:, 1] < y0 + 0.1), np.maximum(lw, s), lw)
    W *= (1 - move)[:, None] / np.maximum(W.sum(1), 1e-9)[:, None]
    for k, (b, _) in enumerate(dirs):
        W[:, BI[b]] += move * A[:, k] * s
    W[:, BI["hips"]] += move * (1 - s)


def limb_uv(p, J, dom):
    """为机械肢体/手套/丝袜生成沿肢体展开的 UV（每角）"""
    v, f = p["v"], p["f"]
    uv = np.zeros((len(f) * 3, 2))
    fuv = np.arange(len(f) * 3).reshape(-1, 3)
    cen = v[f].mean(1)
    d0 = dom[f[:, 0]]
    ax = {}
    for i, n in enumerate(BONES):
        ch = [k for k in range(len(BONES)) if PARENT[k] == i and not BONES[k].startswith("skirt") and BONES[k][:-1] != "ftwist"]
        ax[i] = (J[i], norm(J[ch[0]] - J[i]) if ch else np.array([0, -1.0, 0]))
    for i in np.unique(d0):
        m = np.nonzero(d0 == i)[0]
        o, a = ax[i]
        r = norm(np.cross(a, [0.01, 0.02, 1]))
        s = np.cross(a, r)
        q = v[f[m]] - o
        t = q @ a
        th = np.arctan2(q @ s, q @ r)
        c = cen[m] - o
        tc = np.arctan2(c @ s, c @ r)[:, None]
        th = tc + (th - tc + np.pi) % (2 * np.pi) - np.pi
        uv[(m[:, None] * 3 + np.arange(3)).reshape(-1)] = np.stack([th * 0.055, t + 0.3 * i], -1).reshape(-1, 2) * 5
    r = np.round(uv * 4000).astype(np.int64)
    key = (r[:, 0] + 10**7) * 10**8 + r[:, 1] + 10**7
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return dict(p, uv=uv[first], fuv=inv.reshape(-1, 3))


def finalize(mh, c, parts, M, J, solefix, vd, ground):
    P, N, U, W, MT, T, FI, MD = [], [], [], [], [], [], [], []
    race = max(c["race"], key=c["race"].get)
    dM = []
    for m, lst in MORPHS.items():
        d = np.zeros_like(vd)
        for n, w in lst:
            mh.apply(d, f"expression/units/{race}/{n}", w)
        dM.append(d * 0.1)
    dM = np.array(dM)
    o = 0
    order = sorted(
        parts, key=lambda p: 0 if (p["mat"] in ("head", "eye", "lash", "teeth", "mouth")) else 1
    )  # 面部顶点排最前，形变表更小
    nface = 0
    for p in order:
        f = p["f"]
        if len(f) == 0:
            continue
        fuv = p.get("fuv", f)
        uv = p["uv"]
        key = f.reshape(-1).astype(np.int64) * (len(uv) + 1) + fuv.reshape(-1)
        uq, first, inv = np.unique(key, return_index=True, return_inverse=True)
        vi = f.reshape(-1)[first]
        ui = fuv.reshape(-1)[first]
        v = p["v"]
        nn = p["n"] if "n" in p else vnormals(v, p.get("nf", f)) if not p.get("body") else BODYN(mh, v)
        P.append(v[vi])
        N.append(nn[vi])
        U.append(uv[ui])
        W.append(p["W"][vi])
        MT.append(np.full(len(vi), M.n[p["mat"]]))
        FI.append((inv.reshape(-1, 3) + o, p["mat"]))
        if p["mat"] in ("head", "eye", "lash", "teeth", "mouth"):
            if "op" in p:
                MD.append(np.stack([p["op"](d)[vi] for d in dM]))
            elif p.get("body") or p.get("mor"):
                MD.append(dM[:, vi])
            elif p["mat"] == "eye":
                MD.append(np.zeros((len(dM), len(vi), 3)))
            else:
                MD.append((dM[:, p["refs"][vi]] * p["rw"][vi][None, ..., None]).sum(2))
            nface = o + len(vi)
        o += len(vi)
    P = np.concatenate(P)
    N = np.concatenate(N)
    U = np.concatenate(U)
    W = np.concatenate(W)
    MT = np.concatenate(MT)
    if c["shoes"]:
        pass
    # 权重取前 4
    idx = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, idx, 1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    w8 = np.round(w * 255).astype(int)
    w8[:, 0] += 255 - w8.sum(1)
    F0 = np.concatenate([f for f, _ in FI])
    MD = np.concatenate(MD, 1) if MD else np.zeros((len(dM), 0, 3))
    # LOD：保持同一顶点缓冲，仅简化索引
    noshrink = {"lash", "teeth", "hairedge"}

    def lod(ratio, err, drop):
        out = []
        for f, m in FI:
            if m in drop:
                continue
            src = f.astype(np.uint32).reshape(-1)
            n = max(int(len(src) * ratio * (0.4 if m == "head" else 1)) // 3 * 3, 36)
            if m.startswith("glow") or len(src) < 90:
                if ratio < 0.15 and len(src) > 300:
                    pass
                else:
                    out.append(src)
                    continue
            dst = np.empty_like(src)
            att = np.c_[N, U * 0.5].astype(np.float32)
            k = mo.simplify_with_attributes(
                dst,
                src,
                P.astype(np.float32),
                att,
                np.array([0.3, 0.3, 0.3, 0.25, 0.25], np.float32),
                target_index_count=n,
                target_error=err,
            )
            r = dst[:k]
            if k > n * 1.8 and ratio < 0.15:
                k = mo.simplify_sloppy(dst, src, P.astype(np.float32), target_index_count=n, target_error=0.2)
                r = dst[:k]
            out.append(r.copy())
        return np.concatenate(out)

    L1 = lod(0.30, 0.02, noshrink)
    L2 = lod(0.07, 0.06, noshrink | {"eye"})
    lo, hi = P.min(0), P.max(0)
    q = np.round((P - lo) / (hi - lo) * 65535).astype(np.uint16)
    n8 = np.round(N * 127).astype(np.int8)
    mds = max(np.abs(MD).max(), 1e-6)
    md16 = np.round(MD / mds * 32767).astype(np.int16)
    umin, umax = U.min(0), U.max(0)
    u16 = np.round((U - umin) / (umax - umin) * 65535).astype(np.uint16)
    np.savez_compressed(
        os.path.join(OUT, c["id"] + ".npz"),
        pos=q,
        plo=lo.astype("f4"),
        phi=hi.astype("f4"),
        nrm=n8,
        uv=u16,
        ulo=umin.astype("f4"),
        uhi=umax.astype("f4"),
        bone=idx.astype("u1"),
        wt=w8.astype("u1"),
        mat=MT.astype("u1"),
        i0=F0.reshape(-1).astype("u2" if len(P) < 65536 else "u4"),
        i1=L1.astype("u2" if len(P) < 65536 else "u4"),
        i2=L2.astype("u2" if len(P) < 65536 else "u4"),
        J=J.astype("f4"),
        morph=md16,
        mscale=np.float32(mds),
        nface=nface,
        mats=np.array(M.rows, "f4"),
        sole=np.float32(-solefix),
        height=np.float32(P[:, 1].max()),
        holo=np.int32(c["holo"]),
    )
    return len(P), len(F0), len(L1) // 3, len(L2) // 3, len(M.rows)


def seat_teeth(p, k):
    """素材的上排牙只到唇线，张嘴时看不见：上排下移前移、下排收低，露齿关系与真人一致"""
    v, f = p["v"], p["f"]
    r = np.arange(len(v))
    for _ in range(200):  # 连通分量：每颗牙与牙龈各自整体移动
        m = r[f].min(1)
        n = r.copy()
        np.minimum.at(n, f.ravel(), np.repeat(m, f.shape[1]))
        if (n == r).all():
            break
        r = n
    y0 = v[:, 1].mean()
    for q in np.unique(r):
        s = r == q
        up = v[s, 1].mean() > y0
        v[s] += np.array([0, -0.0042, 0.0035] if up else [0, -0.0030, 0.0010]) * k


def smooth_head(mh, c, parts, hp, M, J, v, q, fq, huv, uvh, hat):
    """头部细分、脸部贴图烘焙、发际线碎发"""
    v2, f2, uv2, fu2, W2, op, nb, border = faces.subdivide(v, q, huv, fq, mh.W, BODYN(mh, v))
    n2 = vnormals(v2, f2)
    n2[border] = nb[border]
    n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12
    hp.update(v=v2, f=f2, uv=uv2, fuv=fu2, W=W2, n=n2, op=op)
    hc = v[np.unique(q)]
    hc = hc[hc[:, 1] > J[BI["head"]][1]].mean(0) * [0, 1, 1]
    a, _ = faces.raster(uv2, fu2, np.concatenate([v2[f2], n2[f2]], -1))
    im, d = faces.bake_face(sys.argv[1], c, a[..., :3], a[..., 3:])
    im.save(os.path.join(OUT, "face", c["id"] + ".webp"), quality=92, method=4, alpha_quality=80, exact=True)
    hs = [p for p in parts if p.get("group") == "hair"]
    for p in hs:  # 头皮附近的发片法线向外过渡，消除折面感
        r = p["v"] - hc
        k = np.linalg.norm(r, axis=1, keepdims=True)
        w = 0.55 * (1 - faces.ss(0.13, 0.19, k)) * faces.ss(-0.10, -0.03, r[:, 1:2])
        n = vnormals(p["v"], p["f"]) * (1 - w) + r / k * w
        p["n"] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    if not c["hair"]:
        return
    rng = np.random.default_rng(zlib.crc32(c["id"].encode()) + 1)
    pts = []
    for p in hs:
        t = TEX["hair"][int(M.rows[M.n[p["mat"]]][6]) - 3000]
        al = np.asarray(Image.open(os.path.join(OUT, "hair", t + ".webp")).convert("RGBA").getchannel("A").resize((512, 512)))
        pts.append(faces.samples(p["v"], p["f"], 60000, rng, p["uv"], p.get("fuv", p["f"]), al))
    pts = np.concatenate(pts)
    sc = faces.samples(v2, f2, 120000, rng)
    k = faces.hair_cards(
        c, a[..., :3], a[..., 3:], d, hc, sc[sc[:, 1] > hc[1] - 0.12], pts[np.linalg.norm(pts - hc, axis=1) < 0.2], rng
    )
    if hat:
        rim = J[BI["eyeL"]][1] + (0.040 if hat in ("cap", "hardhat") else 0.056)
        k["f"] = k["f"][(k["v"][k["f"]][:, :, 1] < rim).all(1)]
    M.add("hairedge", "hair", c["hair"][1] if c["hair"][0] != "mohawk" else "#1c1a1a", 0.42, 0, "strip")
    parts.append(dict(k, W=bone_W(len(k["v"]), "head"), mat="hairedge", group="hair"))


def cavity(f, use, v, c):
    """身体贴图区中，只与嘴唇相连、整块都在嘴附近的连通片 = 口腔内壁"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    q = f[use]
    a = q.reshape(-1)
    b = np.roll(q, 1, 1).reshape(-1)
    _, l = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(v), len(v))), False)
    m = np.zeros(len(f), bool)
    fl = l[q[:, 0]]
    for k in np.unique(fl):
        p = v[np.unique(q[fl == k])]
        if (np.abs(p - c) < [0.07, 0.07, 0.09]).all():
            m[np.nonzero(use)[0][fl == k]] = True
    return m


_BN = {}


def BODYN(mh, v):
    k = v.tobytes()[:4096]
    h = hash((k, float(v.sum())))
    if h not in _BN:
        _BN.clear()
        _BN[h] = vnormals(v, quads_to_tris(mh.fv))
    return _BN[h]


if __name__ == "__main__":
    mh = MakeHuman(sys.argv[1])
    only = sys.argv[2:]
    json.dump(dict(bones=BONES, parent=PARENT, morphs=list(MORPHS)), open(os.path.join(OUT, "skeleton.json"), "w"))
    for c in ROSTER:
        if only and c["id"] not in only:
            continue
        t = time.time()
        r = build(mh, c)
        print(f"{c['id']:12s} 顶点{r[0]:6d} 面{r[1]:6d}/{r[2]:5d}/{r[3]:5d} 材质{r[4]} {time.time()-t:.1f}s", flush=True)
