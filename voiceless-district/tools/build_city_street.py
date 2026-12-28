"""街道层：高架桥、空轨、地下通道、招牌与广告屏、摊位、设施、停放车辆、远景天际线；最后按 40m 分块导出。
运行: python tools/build_city_street.py"""

from build_city import *
from build_city import R, b, G, SPOTS, GROUND, ZONES, ROOFS
import time

T0 = time.time()
r = R


def at(x, z, side="S", y=H, m=None):
    return (m or b).push((x, y, z), YAW[side] if isinstance(side, str) else side)


# ================================================================ 高架快速路 z -84..-74
HY = 10.4
b.box((-170, HY, -84), (170, HY + 1.1, -74), "concrete", (0.5, 0.5, 0.52), faces="yzZ")
b.box((-170, HY + 1.1, -83.6), (170, HY + 1.12, -74.4), "asphalt", faces="Y")
for z in (-84, -74):
    b.box((-170, HY - 0.5, z - 0.25), (170, HY + 2.1, z + 0.25), "precast", (0.55, 0.55, 0.57), faces="yYzZ")
    b.box(
        (-170, HY + 0.35, z + (0.26 if z > -80 else -0.29)),
        (170, HY + 0.45, z + (0.29 if z > -80 else -0.26)),
        "glow",
        OR if z > -80 else CY,
        a=0.5,
    )
for x in np.arange(-168, 170, 7.0):
    b.box((x, HY - 0.55, -83.6), (x + 0.5, HY, -74.4), "concrete", (0.42, 0.42, 0.44), faces="yxX")
for x in (-86, -62, -38, -14.2, 14.2, 38, 62, 86):
    b.box((x - 0.9, 0, -80.4), (x + 0.9, HY - 0.5, -77.6), "concrete", (0.5, 0.5, 0.5), faces="xXzZ", col_solid=True)
    b.box((x - 1.2, HY - 1.7, -83), (x + 1.2, HY - 0.5, -75), "concrete", (0.45, 0.45, 0.46))
    b.box((x - 1.0, 0.4, -80.5), (x + 1.0, 1.3, -77.5), "plain", (0.55, 0.40, 0.02), faces="xXzZ")
    for k in range(3):
        at(x, -77.58, "S", 0)
        posterq(b, r.uniform(-0.4, 0.4), 1.7 + k * 0.7, 0, r)
        b.stack.pop()
    [b.cbox((x + s * 0.95, 4.6, -79), (0.05, 0.10, 1.6), "glow", COOL, 1.0) for s in (-1, 1)]
    [b.light((x + s * 1.5, 4.4, -79), COOL, 14, 10) for s in (-1, 1)]
at(0, -73.7, "S", 0)
sign_flat(b, "led_1", 0, HY + 0.55, 0.1, 1.2)
sign_flat(b, "h_noise", -9.6, HY + 0.5, 0.1, 1.0)
sign_flat(b, "led_3", 9.5, HY + 0.55, 0.1, 0.9)
b.stack.pop()
at(0, -84.3, "N", 0)
sign_flat(b, "led_4", 0, HY + 0.55, 0.1, 1.2)
b.stack.pop()

# ================================================================ 悬挂空轨（西侧人行道上方）
RX = -9.9
RY = 19.0
b.bbox((RX - 0.45, RY, -190), (RX + 0.45, RY + 1.0, 190), "metal", (0.22, 0.23, 0.25), 0.06)
b.box((RX - 0.47, RY + 0.1, -190), (RX - 0.455, RY + 0.2, 190), "glow", GR, a=0.35)
b.box((RX + 0.455, RY + 0.1, -190), (RX + 0.47, RY + 0.2, 190), "glow", GR, a=0.35)
for z in (-156, -132, -108, -60, -36, -12.5, 12.5, 48, 74, 108, 132, 156):
    b.box((-7.75, 0, z - 0.28), (-7.2, RY + 0.9, z + 0.28), "panel", (0.42, 0.43, 0.46), faces="xXzZ")
    at(-7.47, z, "S", 0)
    b.collide((-0.3, 0, -0.3), (0.3, 5, 0.3))
    b.stack.pop()
    b.box((RX - 0.2, RY + 0.9, z - 0.25), (-7.2, RY + 1.5, z + 0.25), "panel", (0.42, 0.43, 0.46))
    b.box((-7.76, 3, z - 0.05), (-7.75, 16, z + 0.05), "glow", GR, a=0.3)
    b.box((-7.2, 3, z - 0.05), (-7.19, 16, z + 0.05), "glow", GR, a=0.3)
    b.cbox((-7.47, 0.55, z), (0.62, 0.9, 0.62), "plain", (0.55, 0.40, 0.02))
# 关闭的车站电梯
at(-11.9, 54, "E")
b.bbox((-1.6, 0, 0), (1.6, 15.4, 1.6), "panel", (0.4, 0.42, 0.45), 0.06, solid=True)
b.bbox((-1.1, 0.1, 1.6), (1.1, 2.4, 1.66), "metal", (0.3, 0.32, 0.34), 0.02)
signquad(b, "s_rail", (0, 3.1, 1.63), (1, 0, 0), (0, 1, 0), 1.9, 1.05)
signlight(b, "s_rail", (0, 3.0, 2.3))
sign_flat(b, "h_rail", 0, 4.4, 1.6, 0.62)
b.box((-1.62, 5.2, 1.61), (-1.52, 15, 1.63), "glow", GR, a=0.5)
b.box((1.52, 5.2, 1.61), (1.62, 15, 1.63), "glow", GR, a=0.5)
b.stack.pop()
b.box((-12.4, 14.6, 42), (-8.6, 15.0, 66), "concrete", (0.4, 0.4, 0.42))


# ================================================================ 地下通道
def tunnel():
    y0 = -3.6
    tl = (0.50, 0.56, 0.54)
    wm = "ceramic"
    n = 25
    for i in range(n):
        z = 28 + i * 0.4
        y = H - (i + 1) * 0.15
        b.box((-12, y - 0.3, z), (-9.4, y, z + 0.4), "concrete", (0.5, 0.5, 0.5), faces="Yz")
        b.box((-12, y - 0.002, z), (-9.4, y + 0.004, z + 0.05), "plain", (0.6, 0.45, 0.03), faces="Y")
    m = 21
    for i in range(m):
        x = 21 - i * 8.5 / m
        y = H - (i + 1) * 3.75 / m
        b.box((x - 8.5 / m, y - 0.3, 38), (x, y, 42), "concrete", (0.5, 0.5, 0.5), faces="YX")
        b.box((x - 0.05, y - 0.002, 38), (x, y + 0.004, 42), "plain", (0.6, 0.45, 0.03), faces="Y")
    # 楼梯侧墙
    b.quad([(-12, y0, 28), (-12, y0, 38), (-12, H, 38), (-12, H, 28)][::-1], wm, tl)
    b.quad([(-9.4, y0, 28), (-9.4, y0, 38), (-9.4, H, 38), (-9.4, H, 28)], wm, tl)
    b.quad([(12.5, y0, 38), (21, y0, 38), (21, H, 38), (12.5, H, 38)], wm, tl)
    b.quad([(21, y0, 42), (12.5, y0, 42), (12.5, H, 42), (21, H, 42)], wm, tl)
    # 通道本体
    b.quad([(-12, y0, 42), (12.5, y0, 42), (12.5, y0, 38), (-12, y0, 38)], "checker", (0.6, 0.6, 0.6))
    b.quad([(-12, -0.7, 38), (12.5, -0.7, 38), (12.5, -0.7, 42), (-12, -0.7, 42)], "panel", (0.2, 0.2, 0.22))
    b.quad([(12.5, y0, 42), (-12, y0, 42), (-12, -0.7, 42), (12.5, -0.7, 42)], wm, tl)
    b.quad([(-9.4, y0, 38), (12.5, y0, 38), (12.5, -0.7, 38), (-9.4, -0.7, 38)], wm, tl)
    b.quad([(-12, y0, 42), (-12, y0, 38), (-12, -0.7, 38), (-12, -0.7, 42)], wm, tl)
    b.box((-12, -0.7, 37.7), (-9.4, H, 38), "concrete", (0.4, 0.4, 0.4), faces="zZ")
    b.box((12.5, -0.7, 38), (12.8, H, 42), "concrete", (0.4, 0.4, 0.4), faces="xX")
    for z in (38.05, 41.95):
        b.box((-12, y0, z - 0.05), (12.5, y0 + 0.5, z + 0.05), "ceramic", (0.08, 0.20, 0.18), faces="zZY")
    for x in np.arange(-10, 12, 4.4):
        b.cbox((x, -0.78, 40), (1.5, 0.08, 0.18), "glow", COOL if int(x) % 3 else GR, 0.9)
        b.light((x, -1.1, 40), COOL, 9, 7, flick=1 if abs(x - 3.2) < 1 else 0)
    at(0, 38, "S", y0)
    sign_flat(b, "led_1", -5, 2.3, 0.02, 0.7)
    [
        posterq(b, x, 1.4, 0.012, r, k)
        for x, k in (
            (-7.5, "p_missing"),
            (-6.4, "p_missing"),
            (-1.5, "p_gig"),
            (-0.5, "p_gig"),
            (0.6, "p_law"),
            (5, "p_sign"),
            (8.5, "p_gospel"),
            (9.5, "p_gospel"),
        )
    ]
    b.stack.pop()
    at(0, 42, "N", y0)
    [
        posterq(b, x, 1.4, 0.012, r, k)
        for x, k in (
            (-9, "p_gig"),
            (-4, "p_job"),
            (-3, "p_torn"),
            (2, "p_missing"),
            (3, "p_missing"),
            (4, "p_missing"),
            (8, "p_race"),
        )
    ]
    b.stack.pop()
    at(6.5, 41.4, "N", y0)
    vending(b, "vend_4")
    b.stack.pop()
    at(-6, 41.5, "N", y0)
    boxes(b, 0, 0, r, 4)
    b.stack.pop()
    b.push((-3, y0, 40))
    spot(b, "tunnel_a", (0, 0, 1.4), np.pi, "stand")
    spot(b, "tunnel_b", (3.5, 0, -1.3), 0, "sitfloor")
    b.stack.pop()
    b.emitter("drip", (2, -0.8, 39.4))
    GROUND.extend([[-12, 28, -9.4, 38, H, y0, 2], [-12, 38, 12.5, 42, y0, y0, 0], [12.5, 38, 21, 42, y0, H, 1]])
    ROOFS.append([-12, 38, 12.5, 42, 0])
    ZONES.append(["地下通道", -12, 28, 21, 42])
    # 碰撞（地下与地面护栏）
    C = b.colliders

    def wall(x0, z0, x1, z1, a, c):
        C.append([(x0 + x1) / 2, (z0 + z1) / 2, abs(x1 - x0) / 2 + 1e-3, abs(z1 - z0) / 2 + 1e-3, 0.0, a, c])

    wall(-12.3, 28, -12, 42, -4, H + 1.0)
    wall(-9.4, 28, -9.25, 38, -4, H + 1.0)
    wall(-9.4, 37.7, 21, 38, -4, -0.65)
    wall(-12, 42, 21, 42.3, -4, -0.65)
    wall(12.5, 37.85, 21, 38, -0.7, H + 1.0)
    wall(12.5, 42, 21, 42.15, -0.7, H + 1.0)
    wall(-12.0, 38, -9.4, 38.15, -0.7, H + 1.0)
    wall(12.35, 38, 12.5, 42, -0.7, H + 1.0)

    def rail(p, q):
        p, q = np.array([p[0], H, p[1]]), np.array([q[0], H, q[1]])
        L = np.linalg.norm(q - p)
        n = max(1, int(L / 1.4))
        for i in range(n + 1):
            c = p + (q - p) * i / n
            b.cyl(c, c + [0, 1.0, 0], 0.025, "metal", (0.3, 0.32, 0.34), 6)
        for h in (0.5, 1.0):
            b.tube([p + [0, h, 0], q + [0, h, 0]], 0.022, "metal", (0.4, 0.42, 0.44), 6)
        mid = (p + q) / 2
        d = (q - p) / L
        k = np.cross([0, 1, 0], d)
        b.rect(mid + [0, 0.5, 0], d, (0, 1, 0), L - 0.1, 0.8, "darkglass", (0.03, 0.05, 0.06), two=True)

    for p, q in (
        ((-9.32, 28), (-9.32, 38)),
        ((-12, 38.08), (-9.4, 38.08)),
        ((-12.05, 28), (-12.05, 38)),
        ((12.6, 37.92), (21, 37.92)),
        ((12.6, 42.08), (21, 42.08)),
        ((12.42, 38), (12.42, 42)),
    ):
        rail(p, q)
    for x, z, s in ((-10.7, 27.6, "N"), (21.3, 40, "E")):
        at(x, z, s)
        w = 1.45 if s == "N" else 2.15
        [b.bbox((q - 0.08, 0, -0.1), (q + 0.08, 2.9, 0.1), "metal", (0.15, 0.16, 0.17), 0.02) for q in (-w, w)]
        b.bbox((-w - 0.1, 2.9, -0.25), (w + 0.1, 3.45, 0.25), "metal", (0.08, 0.09, 0.10), 0.04)
        signquad(b, "h_noise", (0, 3.17, 0.255), (1, 0, 0), (0, 1, 0), 2.0, 0.46)
        b.box((-w, 2.86, -0.1), (w, 2.9, 0.1), "glow", CY, a=0.6)
        b.light((0, 2.7, 0.1), CY, 7, 5)
        b.stack.pop()


tunnel()


# ================================================================ 墙面招牌：侧挑 + 广告屏
def blades(side, fx, lst):
    for z_or_x, k, y, sc, fl in lst:
        if side in "EW":
            at(fx, z_or_x, side)
        else:
            at(z_or_x, fx, side)
        sign_blade(b, k, 0, y, 0, sc, fl)
        b.stack.pop()


blades(
    "E",
    -12.5,
    [
        (-49, "v_voice", 8.6, 1, 0),
        (-46.6, "v_game", 8.0, 1, 0),
        (-31, "v_cyber", 8.4, 1, 0),
        (-29.2, "v_ramen", 7.6, 1, 0),
        (-22.6, "v_drug", 6.4, 1, 0),
        (-10.0, "v_night", 8.0, 1, 1),
        (10.2, "v_hotel", 8.8, 1, 0),
        (18.6, "v_kr", 7.4, 1, 0),
        (27.6, "v_foot", 7.0, 1, 0),
        (31.6, "v_net", 8, 1, 0),
        (47.2, "v_love", 8.6, 1, 0),
        (76, "v_mahjong", 6.8, 1, 0),
        (82, "v_ramen", 7.6, 1, 0),
        (90, "v_karaoke", 8.4, 1, 0),
        (102, "v_chip", 7.4, 1, 0),
    ],
)
blades(
    "W",
    12.5,
    [
        (-45, "v_drug", 6.4, 1, 0),
        (-40, "v_karaoke", 8.6, 1, 0),
        (-34, "v_tea", 7.6, 1, 0),
        (-28.8, "v_kr", 8, 1, 0),
        (-20, "v_lawyer", 7.6, 1, 0),
        (-10.2, "v_cyber", 8.8, 1.1, 0),
        (53.6, "v_blue", 8.6, 1.1, 0),
        (59, "v_mahjong", 6.6, 1, 0),
        (64, "v_night", 8, 1, 0),
        (71, "v_net", 7.4, 1, 0),
    ],
)
blades(
    "E",
    -50,
    [
        (-72, "v_love", 7.2, 0.9, 0),
        (-66, "v_mahjong", 5.9, 0.9, 0),
        (-58, "v_game", 7.0, 0.9, 0),
        (-52, "v_chip", 6.8, 0.9, 0),
        (-45, "v_wine", 5.4, 1, 0),
        (-37.4, "v_pawn", 6.3, 1, 0),
        (-32, "v_net", 6.9, 0.9, 0),
        (-24, "v_foot", 6.4, 0.9, 0),
        (-21.6, "v_noodle", 6.9, 1, 0),
        (10.4, "v_tea", 6.8, 0.9, 0),
        (16, "v_lawyer", 6.8, 0.9, 0),
        (24.5, "v_tattoo", 6.4, 1.1, 0),
        (33, "v_dental", 5.9, 1, 0),
        (39, "v_kr", 7.0, 0.9, 0),
        (47, "v_rain", 6.0, 1, 0),
        (54, "v_drug", 5.9, 1, 0),
        (65, "v_night", 6.8, 0.9, 1),
        (71, "v_ramen", 6.8, 0.9, 0),
    ],
)
blades(
    "W",
    -42,
    [
        (-63, "v_foot", 6.2, 0.9, 0),
        (-56, "v_rain", 6.0, 0.9, 0),
        (-50, "v_tea", 6.8, 0.9, 0),
        (-44, "v_ramen", 7.0, 0.9, 0),
        (-35, "v_chip", 6.6, 0.9, 0),
        (-28, "v_karaoke", 7.2, 0.9, 0),
        (-18, "v_drug", 5.8, 0.9, 0),
        (-13, "v_love", 6.8, 0.9, 1),
        (12, "v_hotel", 7.4, 0.9, 0),
        (19, "v_wine", 5.4, 1, 0),
        (30.8, "v_clinic", 6.6, 1, 0),
        (35, "v_game", 7.0, 0.9, 0),
        (42, "v_dental", 6.0, 1, 0),
        (50, "v_mahjong", 6.2, 1, 0),
        (58, "v_net", 6.8, 0.9, 0),
    ],
)
blades(
    "S",
    -9,
    [
        (-26, "v_tea", 7.2, 1, 0),
        (-15.6, "v_mahjong", 6.6, 1, 0),
        (-39, "v_voice", 7.4, 0.9, 0),
        (-53, "v_noodle", 6.9, 1, 0),
        (-60, "v_rain", 6.0, 1, 0),
        (20, "v_net", 8, 1, 0),
        (35, "v_foot", 6.8, 1, 0),
        (44, "v_kr", 7.2, 1, 0),
        (-70, "v_hotel", 8, 1, 0),
    ],
)
blades(
    "N",
    9,
    [
        (-15, "v_karaoke", 8, 1, 0),
        (-25, "v_chip", 7, 1, 0),
        (-36, "v_night", 7, 1, 0),
        (-55, "v_love", 7, 1, 0),
        (-61, "v_cyber", 7.4, 1, 0),
        (-72, "v_game", 7.4, 1, 0),
    ],
)
blades(
    "N",
    52,
    [
        (53, "v_ramen", 6.6, 0.9, 0),
        (48.4, "v_kr", 7, 1, 0),
        (41.4, "v_blue", 8.4, 1.2, 0),
        (24.6, "v_wine", 6, 1.2, 0),
        (18, "v_love", 7.4, 1, 0),
    ],
)
blades("W", 56, [(11, "v_hotel", 9, 1.2, 0), (30, "v_karaoke", 8.4, 1.1, 0), (50, "v_voice", 8, 1, 0)])
blades("S", -66, [(-20, "v_mahjong", 6.4, 1, 0), (-36, "v_wine", 5.6, 1, 0)])
blades("N", 74, [(-16, "v_night", 7, 1, 0), (-26, "v_foot", 6.4, 1, 0)])


def ads(x, z, side, lst):
    at(x, z, side)
    for a in lst:
        screen(b, *a[:8], col=a[8] if len(a) > 8 else (0.3, 0.7, 1.0))
    b.stack.pop()


ads(-12.5, -39, "E", [(0, 0, 15.2, 0.15, 8.4, 12.6, 0.55, 0.5, (1, 0.3, 0.8))])
ads(-12.5, 18.6, "E", [(1, 0, 12.6, 0.1, 11.5, 6.2, 0.5, 0.45, (0.4, 0.7, 1))])
ads(12.5, -36.5, "W", [(4, 0, 16.6, 0.1, 6.8, 10.2, 0.5, 0.5, (1, 0.55, 0.2))])
ads(12.5, -18.6, "W", [(2, 0, 15.5, 0.2, 10, 10, 0.5, 0.5, (0.8, 0.3, 1))])
ads(22, -9, "S", [(5, 0, 14.4, 0.2, 15, 7.5, 0.5, 0.5, (0.4, 0.6, 1))])
ads(56, 22, "W", [(0, 0, 19, 0.3, 13, 19.5, 0.5, 0.5, (1, 0.3, 0.8))])
ads(56, 42, "W", [(6, 0, 12.5, 0.3, 13, 6.5, 0.5, 0.5, (0.2, 0.9, 1))])
ads(21, 52, "N", [(3, 0, 11.6, 0.15, 10.5, 5.2, 0.5, 0.5, (1, 0.8, 0.2))])
ads(-21, 9, "N", [(6, 0, 11.6, 0.15, 10.6, 5.3, 0.5, 0.5, (0.2, 0.9, 1))])
ads(-50, 43, "E", [(4, 0, 9.4, 0.1, 3.6, 5.4, 0.45, 0.5, (1, 0.55, 0.2))])
ads(-42, -48, "W", [(2, 0, 9.4, 0.1, 4.6, 4.6, 0.45, 0.5, (0.8, 0.3, 1))])
ads(-50, -53, "E", [(7, 0, 9.4, 0.1, 3.8, 5.7, 0.45, 0.5, (0.3, 0.8, 1))])
ads(12.5, 92, "W", [(1, 0, 18, 0.2, 16, 8.6, 0.5, 0.5)])
ads(-12.5, 92, "E", [(5, 0, 14, 0.2, 12, 6, 0.5, 0.5)])
at(-12.5, 57, "E")
sign_flat(b, "logo", 0, 15.5, 0.1, 2.0)
b.stack.pop()
at(-12.5, -57, "E")
sign_flat(b, "logo", 0, 14.5, 0.1, 2.6)
b.stack.pop()
# 街面贴墙灯牌与灯条
for z, k, y, s in ((-26, "led_2", 5.35, "E"), (24, "led_4", 5.35, "E")):
    at(-12.5, z, s)
    sign_flat(b, k, 0, y, 0.05, 1.0)
    b.stack.pop()
at(12.5, -56, "W")
sign_flat(b, "led_3", 6, 5.4, 0.05, 1.0)
b.stack.pop()

# ================================================================ 灯杆与信号灯
for x, z, s, c, st in (
    (-7.6, -100, "W", COOL, 0),
    (-7.6, -50, "E", COOL, 1),
    (-7.6, -26, "W", COOL, 0),
    (-7.6, 21, "W", COOL, 2),
    (-7.6, 43, "E", COOL, 0),
    (-7.6, 68, "W", COOL, 1),
    (-7.6, 94, "W", COOL, 0),
    (7.6, -92, "E", COOL, 0),
    (7.6, -53, "E", WARM, 0),
    (7.6, -32, "W", COOL, 2),
    (7.6, -15, "E", COOL, 0),
    (7.6, 18, "E", COOL, 1),
    (7.6, 46, "W", COOL, 0),
    (7.6, 70, "E", COOL, 0),
    (7.6, 98, "E", COOL, 0),
    (-28, -5.6, "N", WARM, 0),
    (-62, 5.6, "S", COOL, 0),
    (28, 5.6, "S", COOL, 0),
    (48, -5.6, "N", WARM, 0),
    (70, 5.6, "S", COOL, 0),
):
    at(x, z, s)
    lamp(b, c, style=st)
    b.stack.pop()
for x, z, s, c in (
    (-50, -63, "E", WARM),
    (-42, -52, "W", COOL),
    (-50, -40.5, "E", WARM),
    (-42, -26, "W", GR),
    (-50, -10.5, "E", WARM),
    (-42, 14, "W", WARM),
    (-50, 20.6, "E", COOL),
    (-42, 38, "W", MG),
    (-50, 52, "E", WARM),
    (-42, 62, "W", COOL),
    (-22, -66, "S", WARM),
    (-34, 66, "S", COOL),
    (-22, 74, "N", WARM),
    (20, -66, "N", WARM),
    (44, -66, "N", COOL),
):
    at(x, z, s)
    alleylamp(b, 3.8, c, 16)
    b.stack.pop()
SIGNALS = []
for x, z, s, g in (
    (7.9, -10.4, "W", 0),
    (-7.9, 10.4, "E", 0),
    (-13.6, -5.7, "S", 1),
    (13.6, 5.7, "N", 1),
    (7.9, -59.0, "W", 2),
    (-7.9, -65.4, "E", 2),
    (7.9, 59.2, "W", 3),
    (-7.9, 65, "E", 3),
):
    at(x, z, s)
    traffic_light(b, g)
    face = {"W": 0, "E": 0, "S": 0, "N": 0}
    hp = b.w((0, 5.25, 3.78))
    pp = b.w((0, 2.7, 0.29))
    SIGNALS.append(dict(group=g, head=hp.tolist(), ped=pp.tolist(), yaw=float(YAW[s])))
    b.stack.pop()

# ================================================================ 街道设施
for x, z, s, k in (
    (-12.2, -34.5, "E", "vend_1"),
    (-12.2, -33.2, "E", "vend_2"),
    (-12.2, 24.4, "E", "vend_3"),
    (12.2, -29.6, "W", "vend_1"),
    (12.2, -31, "W", "vend_4"),
    (-42.4, -31.4, "W", "vend_2"),
    (-42.4, -30.1, "W", "vend_3"),
    (-49.6, 23.3, "E", "vend_4"),
    (-49.6, 48.5, "E", "vend_1"),
    (34.5, -9.4, "S", "vend_2"),
    (30.6, 51.6, "N", "vend_1"),
    (22.4, 51.6, "N", "vend_3"),
    (55.6, 34.6, "W", "vend_2"),
    (-12.2, 78, "E", "vend_1"),
    (12.2, -45.4, "W", "vend_3"),
):
    at(x, z, s)
    vending(b, k)
    b.stack.pop()
    p = {"E": (1.0, 0), "W": (-1.0, 0), "S": (0, 1.0), "N": (0, -1.0)}[s]
    b.push((x + p[0], H, z + p[1]))
    spot(b, "vending", (0, 0, 0), YAW[s] + np.pi, "vend")
    b.stack.pop()
for x, z in (
    (-8, -30),
    (-8, -52),
    (8, -24),
    (8, -48),
    (8, 14),
    (-8, 24),
    (-8, 46),
    (8, 50),
    (-8, 80),
    (8, 82),
    (-43, -40),
    (-49.3, -24),
    (-49.2, 36),
    (-43, 58),
    (30, 12),
    (52, 34),
    (22, 47),
    (-30, -5.7),
    (20, -5.7),
    (42, 5.6),
):
    b.push((x, H, z), r.uniform(0, 6))
    trashcan(b, r)
    b.stack.pop()
for x, z, s in (
    (-12, -44, "E"),
    (-12.2, -28, "E"),
    (12, -26, "W"),
    (12, -41, "W"),
    (-42.5, -57, "W"),
    (-49.5, -48, "E"),
    (-49.4, -31, "E"),
    (-42.6, -22, "W"),
    (-42.6, 10.4, "W"),
    (-49.4, 40, "E"),
    (-42.6, 46, "W"),
    (-49.5, 57, "E"),
    (-49.5, 68, "E"),
    (-38, -66.6, "N"),
    (-18, -73.4, "S"),
    (-28, 73.4, "N"),
    (-16, 66.6, "S"),
    (20, -70, "S"),
    (40, -72, "N"),
    (54, 50, "W"),
    (14, 11, "E"),
    (-20, -80, "S"),
    (-35, -82.6, "S"),
):
    at(x, z, s)
    (bags(b, 0, 0, r, 5) if r.random() < 0.45 else boxes(b, 0, 0.1, r, 5))
    r.random() < 0.4 and crates(b.push((1.0, 0, 0)), r) is None
    (len(b.stack) > 2) and b.stack.pop()
    b.stack.pop()
for x, z, s in (
    (-8.5, -19, "W"),
    (8.4, -37, "E"),
    (-8.5, 34, "W"),
    (8.4, 24, "W"),
    (8.4, 36, "W"),
    (-8.4, 88, "W"),
    (24, 18, "W"),
    (47, 16, "E"),
    (30, 38.6, "N"),
    (44, 40, "N"),
    (-32, 5.9, "S"),
    (24, 5.9, "S"),
    (-43, 26.4, "E"),
):
    if x == -43:
        continue
    at(x, z, s)
    bench(b)
    spot(b, "bench", (-0.45, 0, 0), 0, "sit", 0.46)
    spot(b, "bench", (0.45, 0, 0), 0, "sit", 0.46)
    b.stack.pop()
for x in (-7.35, 7.35):
    for z in [*np.arange(-58, -10, 4), *np.arange(12, 58, 4)]:
        if r.random() < 0.55 and not any(
            abs(z - q) < 1.2 for q in (-36, -12, 12, 48, -60, -50, -26, 21, 43, -53, -32, -15, 18, 46)
        ):
            b.push((x, H, z))
            bollard(b, CY if z < 0 else MG)
            b.stack.pop()
for x, z in ((8, -56), (-8.1, 14.5), (8.2, 55), (-43, -12)):
    b.push((x, H, z))
    hydrant(b)
    b.stack.pop()
for x, z, s in ((11.9, -14, "W"), (-11.9, 11.6, "E"), (14.4, 13, "W"), (-42.4, -10.6, "W"), (-42.4, 68, "W")):
    at(x, z, s)
    terminal(b)
    spot(b, "terminal", (0, 0, 1.0), np.pi, "terminal")
    b.stack.pop()
for x, z, s, w in (
    (8.6, -20, "W", 1.8),
    (8.6, 30, "W", 2.2),
    (-8.6, 62.0 - 7, "E", 1.8),
    (28, 34, "S", 3),
    (44, 34, "S", 3),
    (28, 14, "S", 3),
    (44, 14, "S", 3),
    (52, 47, "S", 2),
    (15, 48.5, "W", 2.0),
    (-20, 5.9, "S", 2.0),
    (36, -5.9, "S", 2.2),
):
    at(x, z, s)
    planter(b, r, w)
    b.stack.pop()
at(10.9, -48.8 + 18, "W")
b.stack.pop()
at(9.0, 84, "W")
busstop(b)
[spot(b, "busstop", (dx, 0, -0.3), 0, "sit", 0.47) for dx in (-0.9, 0, 0.9)]
b.stack.pop()
# 夜市摊位
STALLS = [
    (-47.4, -62, "E", "food", "h_curry", ("#a02818", "#d8c8a0")),
    (-44.4, -50, "W", "chips", None, ("#203848", "#3a6070")),
    (-47.6, -30, "E", "fruit", None, ("#2a6a3a", "#d8d8c0")),
    (-44.3, -36.6, "W", "umbrella", None, ("#28407a", "#c0c8d8")),
    (-44.3, 17, "W", "chips", None, ("#40206a", "#8060b0")),
    (-47.6, 30.6, "E", "food", None, ("#8a5a18", "#e0c890")),
    (-44.4, 41, "W", "grill", "h_bbq", ("#b04010", "#f0c070")),
    (-47.6, 60, "E", "fruit", None, ("#b02020", "#e0d8c8")),
    (-44.6, 53, "W", "food", None, ("#204a6a", "#c8d8e0")),
    (-22, 71.6, "N", "grill", None, ("#702018", "#d8a868")),
    (-32, 68.2, "S", "umbrella", None, ("#6a2060", "#d0a0c8")),
    (-24, -72, "N", "food", None, ("#a02818", "#d8c8a0")),
    (-36, -68, "S", "chips", None, ("#203848", "#3a6070")),
    (20, 14, "S", "food", None, ("#6a2060", "#e0b0d8")),
    (50, 26, "W", "grill", None, ("#b04010", "#f0c070")),
]
for i, (x, z, s, k, sg, c) in enumerate(STALLS):
    at(x, z, s)
    stall(b, r, kind=k, sign=sg, cloth=c)
    spot(b, f"stall{i}_keep", (0, 0, -0.95), 0, "work")
    spot(b, f"stall{i}_buy", (r.uniform(-0.7, 0.7), 0, 1.05), np.pi, "buy")
    b.stack.pop()
# 占卜帐篷
at(-47.6, 6.9 + 9, "E")
b.stack.pop()
at(-19, -68.0, "S")
[b.cyl((x, 0, z), (x, 2.4, z), 0.03, "wood", (0.4, 0.25, 0.2), 6) for x in (-1.3, 1.3) for z in (-1, 1)]
b.loft(
    np.array(
        [
            [(x, 2.4 + 0.75 * (1 - abs(x) / 1.4) - 0.1 * np.sin((x + 1.4) * 2.2) ** 2, z) for z in (-1.15, 0, 1.15)]
            for x in np.linspace(-1.45, 1.45, 11)
        ]
    ),
    "fabric",
    lin("#4a1a6a"),
    flip=True,
)
b.loft(
    np.array([[(x, 2.39 + 0.75 * (1 - abs(x) / 1.4), z) for z in (-1.15, 0, 1.15)] for x in np.linspace(-1.45, 1.45, 11)]),
    "fabric",
    lin("#2a0c40"),
)
[
    b.loft(
        np.array([[(x + 0.05 * np.sin(j * 9 + i), 2.45 - i * 0.8, -1.1 + 2.2 * j / 16) for i in range(4)] for j in range(17)]),
        "fabric",
        lin("#5a2080"),
        flip=f,
    )
    for x in (-1.38, 1.38)
    for f in (False, True)
]
b.loft(
    np.array([[(-1.35 + 2.7 * j / 16, 2.45 - i * 0.8, -1.05 + 0.05 * np.sin(j * 9 + i)) for i in range(4)] for j in range(17)]),
    "fabric",
    lin("#5a2080"),
)
b.loft(
    np.array([[(-1.35 + 2.7 * j / 16, 2.45 - i * 0.8, -1.06 + 0.05 * np.sin(j * 9 + i)) for i in range(4)] for j in range(17)]),
    "fabric",
    lin("#5a2080"),
    flip=True,
)
b.bbox((-0.55, 0, -0.1), (0.55, 0.72, 0.45), "fabric", lin("#3a1050"), 0.04, solid=True)
b.lathe([(0, 0), (0.10, 0.05), (0.13, 0.15), (0.10, 0.25), (0, 0.29)], (0, 0.74, 0.18), "glow", VT, 20, a=0.45, smooth=True)
b.light((0, 1.2, 0.2), VT, 8, 5)
sign_flat(b, "h_fortune", 0, 2.75, 1.18, 0.62, light=0.5)
spot(b, "fortune_seat", (0, 0, -0.55), 0, "sit", 0.46)
b.push((0, 0, -0.55))
stool(b, (0.2, 0.05, 0.25))
b.stack.pop()
b.stack.pop()
# 灯笼串与跨巷电缆
for z, k in (
    (-60, "lan_wine"),
    (-52, "lan_rain"),
    (-43, "lan_noodle"),
    (-33, "lan_voice"),
    (-24, "lan_noodle"),
    (-16, "lan_noodle"),
    (13, "lan_rain"),
    (22, "lan_wine"),
    (31, "lan_voice"),
    (40, "lan_noodle"),
    (49, "lan_wine"),
    (60, "lan_rain"),
):
    lanterns(b, (-49.8, 5.6 + r.uniform(-0.2, 0.4), z), (-42.2, 5.4 + r.uniform(-0.2, 0.4), z + r.uniform(-2, 2)), k, 5, 0.55)
for i in range(4):
    lanterns(
        b, (-36 + i * 7, 5.0, -73.7), (-34 + i * 7, 4.9, -66.3), ["lan_voice", "lan_wine", "lan_rain", "lan_noodle"][i], 4, 0.5
    )
for z in np.arange(-70, 72, 4.3):
    if abs(z) < 10:
        continue
    for _ in range(3):
        b.cable(
            (-49.9, r.uniform(6, 13), z + r.uniform(-1, 1)),
            (-42.1, r.uniform(6, 13), z + r.uniform(-3, 3)),
            r.uniform(0.3, 1.1),
            r.choice([0.010, 0.016, 0.024]),
        )
for z in (-55, -44, -27, 15, 27, 58):
    [
        b.cable(
            (-12.6, r.uniform(9, 14), z + r.uniform(-1, 1)),
            (12.6, r.uniform(9, 16), z + r.uniform(-4, 4)),
            r.uniform(0.8, 1.8),
            0.018,
            n=16,
        )
        for _ in range(3)
    ]
for x in (-55, -36, -20, 22, 44):
    [
        b.cable((x, r.uniform(8, 12), -9.1), (x + r.uniform(-3, 3), r.uniform(8, 12), 9.1), r.uniform(0.6, 1.4), 0.016, n=14)
        for _ in range(3)
    ]

# ================================================================ 回声广场：全息台座
at(36, 26, "S")
ZONES.append(["回声广场", 12.5, 9, 56, 52])
b.lathe(
    [(3.4, 0), (3.4, 0.22), (3.2, 0.30), (2.7, 0.30), (2.65, 0.18), (1.5, 0.18), (1.45, 0.55), (1.2, 0.62), (0, 0.62)],
    (0, 0, 0),
    "concrete",
    (0.35, 0.35, 0.38),
    40,
)
b.lathe([(3.41, 0.10), (3.43, 0.13), (3.41, 0.16)], (0, 0, 0), "glow", CY, 40, a=0.6)
b.lathe([(1.46, 0.50), (1.48, 0.53), (1.46, 0.56)], (0, 0, 0), "glow", CY, 40, a=0.8)
b.lathe([(0, 0.625), (0.9, 0.625)], (0, 0, 0), "glow", CY, 30, a=0.35)
b.light((0, 2.6, 0), CY, 26, 13)
b.collide((-2.4, 0, -2.4), (2.4, 0.9, 2.4))
b.lathe([(1.5, 0.19), (2.66, 0.19)], (0, 0, 0), "darkglass", (0.01, 0.03, 0.04), 40)
for k in range(8):
    a = k / 8 * TAU
    b.push((np.sin(a) * 3.05, 0.3, np.cos(a) * 3.05), a)
    b.bbox((-0.1, 0, -0.1), (0.1, 0.28, 0.1), "metal", (0.2, 0.2, 0.22), 0.02)
    b.box((-0.06, 0.28, -0.06), (0.06, 0.285, 0.06), "glow", CY, a=1.0)
    b.stack.pop()
spot(b, "holo_view", (0, 0, 4.6), np.pi, "look")
spot(b, "holo_view", (3.4, 0, 3.6), np.pi + 0.7, "look")
spot(b, "holo_view", (-4.4, 0, 1.2), np.pi / 2 + 0.2, "look")
spot(b, "plaza_dance", (-9, 0, 10), 0.4, "stand")
b.stack.pop()
# 边界围挡
for z, s in ((-112, "S"), (112, "N")):
    at(0, z, s, 0)
    for i in range(9):
        x = -12 + i * 3
        b.push((x, 0 if abs(x) < 7 else H, 0))
        b.bbox((-1.4, 0, -0.25), (1.4, 0.95, 0.25), "concrete", (0.5, 0.5, 0.5), 0.08)
        b.box((-1.3, 0.55, 0.252), (1.3, 0.70, 0.262), "glow", RD if i % 2 else AM, a=0.25)
        b.stack.pop()
    b.collide((-14, 0, -0.4), (14, 6, 0.3))
    b.bbox((-7.4, 0, -0.5), (-7.1, 5.4, -0.2), "metal", (0.2, 0.2, 0.2), 0.03)
    b.bbox((7.1, 0, -0.5), (7.4, 5.4, -0.2), "metal", (0.2, 0.2, 0.2), 0.03)
    b.bbox((-7.4, 4.4, -0.6), (7.4, 5.7, -0.15), "metal", (0.08, 0.08, 0.09), 0.05)
    sign_flat(b, "led_3", 0, 5.05, -0.15, 1.15)
    b.stack.pop()
for x, s in ((-71, "E"), (84, "W"), (-60, "E"), (60, "W")):
    zc = -79 if abs(x) == 60 else 0
    hw = 5 if x == -60 else 9
    zc = -75 if x == 60 else zc
    at(x, zc, s, 0)
    b.collide((-hw - 0.2, 0, -0.3), (hw + 0.2, 5, 0.3))
    [
        b.bbox((q - 1.4, 0 if abs(q) < 5 and zc == 0 else H, -0.25), (q + 1.4, 1.05, 0.25), "concrete", (0.5, 0.5, 0.5), 0.08)
        for q in np.arange(-hw + 1.5, hw, 3)
    ]
    [b.box((q - 1.3, 0.6, 0.252), (q + 1.3, 0.72, 0.262), "glow", AM, a=0.25) for q in np.arange(-hw + 1.5, hw, 3)]
    for q in np.arange(-hw, hw + 0.1, 2):
        b.cyl((q, 1, -0.1), (q, 3.4, -0.1), 0.03, "metal", (0.2, 0.2, 0.2), 6)
    b.rect((0, 2.2, -0.1), (1, 0, 0), (0, 1, 0), hw * 2, 2.3, "grate", (0.5, 0.5, 0.5), two=True)
    sign_flat(b, "led_3", 0, 4.0, -0.1, 1.0)
    b.stack.pop()

# ================================================================ 停放车辆
PAINT = ["#0c0d10", "#3a0a12", "#0a2030", "#50525a", "#30240a", "#103024", "#d8d8dc", "#1a1030"]


def parked(kind, x, z, yaw, col):
    m = MATS["paint"]
    n0 = len(b.V)
    b.push((x, 0 if abs(x) < 7 and True else H, z), yaw)
    CM.VEH[kind](b)
    c = np.clip(np.sqrt(lin(col)) * 255, 0, 255)
    [v["c"].__setitem__((v["m"] == m, slice(0, 3)), c) for v in b.V[n0:] if (v["m"] == m).any()]
    h = {"truck": (1.2, 3.6), "bike": (0.3, 1.05), "av": (1.3, 3.2)}.get(kind, (1.0, 2.4))
    b.collide((-h[0], 0, -h[1]), (h[0], 1.4 if kind != "truck" else 3, h[1]))
    b.stack.pop()


for k, x, z, a, c in (
    ("sedan", -31, -78, 0.1, "#3a0a12"),
    ("van", -40, -80, 1.5, "#d8d8dc"),
    ("truck", -48, -78, 1.57, "#30240a"),
    ("sport", 24, -78, 1.4, "#1a1030"),
    ("sedan", 24, -72, 1.57, "#0a2030"),
    ("taxi", 46, -78, 1.6, "#c89010"),
    ("av", 40, -71, 0.9, "#50525a"),
    ("av", 20.5, 23, 0.5, "#8a4a18"),
    ("bike", -9.2, -47, 1.3, "#c01020"),
    ("bike", -9.2, -45.9, 1.35, "#10a0c0"),
    ("bike", -9.2, -44.8, 1.25, "#101010"),
    ("bike", 9.3, -51.5, -1.3, "#e0c010"),
    ("bike", -48.8, -9.9, 2.9, "#c06010"),
    ("bike", -43.2, 24.2, 3.0, "#106040"),
    ("bike", 9.2, 40, -1.2, "#d0d0d0"),
    ("bike", -34, -5.9, 0.2, "#602080"),
    ("bike", -30, 69, 1.0, "#e0c010"),
    ("bike", 31.6, 50.4, 2.8, "#c01020"),
    ("bike", 32.6, 50.5, 2.9, "#101010"),
):
    parked(k, x, z, a, c)
b.push((20.5, H, 23), 0.5)
spot(b, "av_side", (2.9, 0, 0.4), -np.pi / 2 - 0.3, "stand")
b.stack.pop()

# ================================================================ 其他落脚点（广告前、路边、角落）
for n, x, z, a, k in (
    ("ad", -9.6, -39, -np.pi / 2 - 0.1, "ad"),
    ("ad", 9.3, -18, np.pi / 2, "ad"),
    ("ad", 47.5, 21, np.pi / 2, "ad"),
    ("ad", 10.4, -35.4, np.pi / 2, "ad"),
    ("ad", -45, 43, -np.pi / 2, "ad"),
    ("smoke", -11.9, -30.6, np.pi / 2, "lean"),
    ("smoke", -42.5, -43, -np.pi / 2, "lean"),
    ("smoke", -49.5, -34.6, np.pi / 2, "lean"),
    ("smoke", 12.0, -10.4, -np.pi / 2, "lean"),
    ("smoke", 24.8, 51.5, np.pi, "lean"),
    ("smoke", -42.5, 33, -np.pi / 2, "lean"),
    ("phone", -10.9, 17, np.pi / 2, "stand"),
    ("phone", 9.6, 62.8, -np.pi / 2, "stand"),
    ("phone", -45.4, -21, 2.4, "stand"),
    ("phone", 26, 9.9, 2.8, "stand"),
    ("talk_a", -46.6, -45.2, 0.8, "talk"),
    ("talk_a2", -45.6, -44.2, 0.8 + np.pi, "talk"),
    ("talk_b", 39.4, 47.2, 1.2, "talk"),
    ("talk_b2", 40.6, 47.7, 1.2 + np.pi, "talk"),
    ("talk_c", -9.4, 50.6, 0.2, "talk"),
    ("talk_c2", -9.2, 51.8, 0.2 + np.pi, "talk"),
    ("beg", -20.6, 73.2, np.pi, "sitfloor"),
    ("guard_bar", 33.8, 51.3, np.pi, "stand"),
    ("window", -11.7, -53, -np.pi / 2, "look"),
    ("window", 11.7, 56, np.pi / 2, "look"),
    ("window", -11.7, 13, -np.pi / 2, "look"),
    ("hw_camp", -26, -81.6, 0.6, "sitfloor"),
    ("clean", -9.8, -16, 0.4, "work"),
    ("clean", 9.6, 28, 2.2, "work"),
    ("clean", 34, 12, 1.2, "work"),
    ("clean", -46, 8, 0.5, "work"),
    ("police", 9.4, -11.6, -2.2, "stand"),
    ("police", -9.6, -88, 0.8, "stand"),
    ("clinic_out", -43.3, 24.9, -np.pi / 2, "stand"),
    ("preach", 15.6, 15.2, 0.9, "stand"),
    ("handsign", -23, 7.6, np.pi, "stand"),
    ("recorder", -26, 70, 0.4, "stand"),
    ("wait_wendy", 20, 9.6, -2.6, "stand"),
    ("lookout", -47.4, 5.7 + 5, np.pi, "stand"),
    ("machine", -11.1, 24.4, -np.pi / 2, "repair"),
):
    b.push((x, H, z))
    spot(b, n, (0, 0, 0), a, k)
    b.stack.pop()

# ================================================================ 弥音塔与天际线
nmain = b.n


def tower(x, z, w, d, h, strip=None, lit=0.4, y0=0, seedcol=None):
    for q, n, ww in (
        ((x - w / 2, z + d / 2), "S", w),
        ((x + w / 2, z - d / 2), "N", w),
        ((x + w / 2, z + d / 2), "E", d),
        ((x - w / 2, z - d / 2), "W", d),
    ):
        b.push((q[0], y0, q[1]), YAW[n])
        win(b, 0, ww, 0, h, 0, "win_far", lit, r)
        strip and [b.box((qx - 0.5, 0, 0), (qx + 0.5, h, 0.4), "glow", strip, a=0.10, faces="xXZ") for qx in (0, ww)]
        b.stack.pop()
    b.box((x - w / 2, y0 + h, z - d / 2), (x + w / 2, y0 + h + 0.1, z + d / 2), "concrete", (0.1, 0.1, 0.1), faces="Y")


MZ = -232
for sx in (-1, 1):
    tower(sx * 26, MZ, 22, 40, 150, CY, 0.35)
    tower(sx * 17, MZ, 16, 34, 210, None, 0.4, 30)
tower(0, MZ, 22, 30, 236, CY, 0.5, 60)
b.box((-15, 30, MZ - 18), (15, 62, MZ + 18), "greeble", (0.2, 0.2, 0.22))
b.push((0, 0, MZ + 18.4))
signquad(b, "logo", (0, 46, 0.4), (1, 0, 0), (0, 1, 0), 26, 26, es=3.5)
signquad(b, "logo", (0, 190, -2.6), (1, 0, 0), (0, 1, 0), 20, 20, es=3.5)
[b.box((-15, y, 0), (15, y + 0.8, 0.5), "glow", CY, a=0.6) for y in (30, 61)]
b.stack.pop()
b.cbox((0, 300, MZ), (3, 3, 3), "glow", RD, 1.0)
b.tube([(0, 296, MZ), (0, 330, MZ)], 0.5, "metal", (0.2, 0.2, 0.2), 6)
rr = np.random.default_rng(77)
occupied = [(-70, 90, -118, 118)]
cnt = 0
for _ in range(900):
    a = rr.uniform(0, TAU)
    d = 95 + 760 * rr.random() ** 1.5
    x, z = np.sin(a) * d, np.cos(a) * d
    w, dd = rr.uniform(18, 46, 2)
    h = rr.uniform(45, 120) + 150 * rr.random() ** 4 + d * 0.10
    if abs(x) < 7 + w / 2 + 3 and abs(z) < 190:
        continue
    if any(x + w / 2 > o[0] and x - w / 2 < o[1] and z + dd / 2 > o[2] and z - dd / 2 < o[3] for o in occupied):
        continue
    if abs(x) < 34 + w / 2 and MZ - 30 < z < -170:
        continue
    if abs(z) < 6 + dd / 2 and abs(x) < 150:
        continue
    st = [None, None, CY, MG, AM, RD, VT, BL][int(rr.integers(8))]
    tower(x, z, w, dd, h, st, rr.uniform(0.2, 0.55))
    occupied.append((x - w / 2 - 4, x + w / 2 + 4, z - dd / 2 - 4, z + dd / 2 + 4))
    cnt += 1
    if rr.random() < 0.5:
        tower(x, z, w * 0.6, dd * 0.6, h * 0.28, st, 0.5, h)
    if rr.random() < 0.6:
        b.tube([(x, h, z), (x, h + rr.uniform(10, 40), z)], 0.35, "metal", (0.2, 0.2, 0.2), 4)
        b.cbox((x + w / 2 - 0.5, h + 1, z), (1.2, 1.2, 1.2), "glow", RD, 1.0)
    if rr.random() < 0.30 and d < 420:  # 远处巨幕
        s = "S" if abs(z) > abs(x) and z < 0 else ("N" if abs(z) > abs(x) else ("E" if x < 0 else "W"))
        q = {"S": (x, z + dd / 2), "N": (x, z - dd / 2), "E": (x + w / 2, z), "W": (x - w / 2, z)}[s]
        b.push((q[0], 0, q[1]), YAW[s])
        sw = (w if s in "SN" else dd) * 0.7
        screen(b, int(rr.integers(8)), 0, h * rr.uniform(0.45, 0.75), 0.5, sw, sw * rr.choice([0.5, 1.4]), 0.45, light=0)
        b.stack.pop()
# 两端封口
for z in (182, 196):
    tower(0, z, 60, 12, 70 + z - 180, AM, 0.5)
for x in (-128, 128):
    tower(x, 0, 14, 40, 80, MG, 0.5)
print("天际线", cnt, f"{time.time()-T0:.1f}s")


# ================================================================ 导出
def export(m, path, chunk=40.0):
    V, F = m.data()
    P = V["p"][F]
    c = P.mean(1)
    e = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = np.linalg.norm(e, axis=1) / 2
    mat = V["m"][F[:, 0]]
    fl = (e * V["n"][F].astype(float).sum(1)).sum(1) < 0
    F[fl] = F[fl][:, ::-1]
    ok = area > 1e-9
    F, c, area, mat = F[ok], c[ok], area[ok], mat[ok]
    far = (np.abs(c[:, 0]) > 112) | (np.abs(c[:, 2]) > 175)
    keepbig = np.isin(mat, [MATS[k] for k in ("sign", "ad", "win_res", "win_off", "win_shop", "win_far")])
    big = keepbig | (area > 0.05) | (np.isin(mat, [MATS["glow"]]) & (area > 0.004))
    cx = np.floor(c[:, 0] / chunk).astype(int)
    cz = np.floor(c[:, 2] / chunk).astype(int)
    key = np.where(far, 999999, (cx + 50) * 1000 + (cz + 50)) * 2 + np.where(far, 0, ~big)
    o = np.argsort(key, kind="stable")
    F, key = F[o], key[o]
    uq, first, inv = np.unique(F.reshape(-1), return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    nv = np.empty_like(uq)
    nv[rank] = uq
    F = rank[inv].reshape(-1, 3)
    V = V[nv]
    ch = []
    for k in np.unique(key):
        i = np.nonzero(key == k)[0]
        p = V["p"][F[i[0] : i[-1] + 1].reshape(-1)]
        ch.append(
            [
                int(i[0] * 3),
                int(len(i) * 3),
                int(k % 2),
                int(k // 2 == 999999),
                *np.round(p.min(0), 2).tolist(),
                *np.round(p.max(0), 2).tolist(),
            ]
        )
    V["p"] = np.round(V["p"] * 512) / 512
    V["t"] = np.round(V["t"] * 4096) / 4096
    np.savez_compressed(path, p=V["p"], n=V["n"], m=V["m"], t=V["t"], c=V["c"], f=F.astype("u4"), chunks=np.array(ch, "f8"))
    return len(V), len(F), len(ch)


if __name__ == "__main__":
    assert len(b.stack) == 1 and len(G.stack) == 1, "坐标栈未配平"
    W = AS
    st = export(b, W + "/city.npz")
    sg = export(G, W + "/glass.npz")
    M = {}
    for nm, fn in {**CM.VEH, **CM.PROPS}.items():
        m = Mesh(MATS)
        fn(m)
        V, F = m.data()
        Q = V["p"][F]
        fl = (np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]) * V["n"][F].astype(float).sum(1)).sum(1) < 0
        F = F.copy()
        F[fl] = F[fl][:, ::-1]
        for k in ("p", "n", "m", "t", "c"):
            M[f"{nm}.{k}"] = V[k]
        M[f"{nm}.f"] = F.astype("u2" if len(V) < 65536 else "u4")
    np.savez_compressed(W + "/models.npz", **M)
    json.dump(
        dict(
            mats=mats_json(),
            lights=[[round(x, 3) for x in l] for l in b.lights],
            colliders=[[round(x, 3) for x in c] for c in b.colliders],
            emitters=b.emit,
            spots=SPOTS,
            ground=GROUND,
            zones=ZONES,
            roofs=ROOFS,
            signals=SIGNALS,
            doors=DOORS,
            crosswalks=CW,
            rail=[RX, RY],
            models=list(CM.VEH) + list(CM.PROPS),
        ),
        open(W + "/city.json", "w"),
        ensure_ascii=False,
    )
    print("顶点/三角/块", st, sg, "灯", len(b.lights), "碰撞", len(b.colliders), "落脚点", len(SPOTS), f"{time.time()-T0:.1f}s")
    [print(f, os.path.getsize(W + "/" + f) // 1024, "KB") for f in ("city.npz", "glass.npz", "models.npz", "city.json")]
