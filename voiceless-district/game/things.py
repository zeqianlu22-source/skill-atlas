"""场景中的可互动物：信息终端、自动售货机、电话亭、海报与线索物件；以及由剧情标记解锁的街区变化"""

import math
import numpy as np

TERMINALS = [
    (
        "第七区新闻 / 07-DISTRICT",
        [
            (
                "静默夜七周年，弥音宣布“声纹免费月”",
                "弥音集团今日宣布，六月十七日起一个月内，新登记的声纹资产免收首年保管费。发言人米娅·陈表示：“每一个声音都值得被好好保管。”评论区已关闭。",
            ),
            (
                "区警署：真声罚单同比下降 31%",
                "督察陆沉舟在例行通报中只念了数字。有记者问及下降原因，他回答：“人们学会了不说。”随后表示这句不必记录。",
            ),
            ("天气", "今夜中到大雨，积水 2 至 4 厘米。降雨概率 100%，已持续 2,561 天。"),
        ],
    ),
    (
        "《公共声纹管理条例》摘要",
        [
            ("第二条 归属", "未登记之声音，归首个登记方所有。口哨、哼唱、梦话、笑声，均属声音。"),
            ("第五条 真声", "在公共区域以未经面具处理的真声说话，每句处四十元罚款。婴儿哭声豁免至满周岁。"),
            ("第九条 非公共区域", "地下通道、诊所及宗教场所不视为公共区域。"),
            ("公告", "自七月起，梦话将纳入声纹监管范围。请于睡前佩戴面具。"),
        ],
    ),
    (
        "招领与寻人",
        [
            ("寻人：霍小雨", "女，二十四岁，左耳有一颗痣。静默夜当晚外出买伞。联系人：温蒂·霍，每晚在回声广场西北角。"),
            ("招领：鞋", "静默夜后共拾得鞋 412 双余单只若干，已按左右脚配对。认领处：夜班清洁工伍岳。"),
            ("招领：一句话", "有人在三号电话亭听筒里落下一句没说完的“喂”。如是您的，请来取。"),
        ],
    ),
    (
        "夜校布告",
        [
            ("手语入门（免费）", "教师：梁静。每晚在斑马线边上上课，教材是红灯。第一课：谢谢你慢慢来。"),
            ("方言抢救小组", "寻找会说河滩话的人。不需要普通话，不需要面具。联系：崔博士。"),
            ("便利店转让启事（已撤回）", "“想了想，还是不转了。总得有个地方半夜亮着。”——方圆"),
        ],
    ),
    (
        "弥音开发者公告 / 内部泄漏",
        [
            (
                "模型漂移报告 #2207",
                "母体模型连续 40 天在 22:07 出现 0.3 秒空白。原因未知。空白段响度为零，但注意力权重不为零。通俗地讲：它在听。",
            ),
            ("处理意见", "建议回滚至七年前版本。批注（手写体）：回滚之后，谁来接那碗面？"),
        ],
    ),
]

DRINKS = [
    ("柠檬「盐雾」", "喝起来像海边的雨。"),
    ("热可可「四点半」", "烫手，正好。"),
    ("合成乌龙「山外」", "标签写着：含 0% 山。"),
    ("姜茶「旧书店」", "姜放得很实在。"),
    ("樱桃「不许笑」", "气泡很多，忍不住会打嗝。"),
    ("黑咖啡「夜班」", "方圆也喝这个。"),
    ("荔枝「谁在唱」", "罐底刻着一个音符。"),
]


class Thing:
    """场景中一个可互动物"""

    __slots__ = ("kind", "p", "r", "name", "hint", "i", "sub")

    def __init__(self, kind, p, name, hint, i=0, r=2.1, sub=""):
        self.kind, self.p, self.name, self.hint, self.i, self.r, self.sub = kind, np.array(p, float), name, hint, i, r, sub


def build(info):
    """由城市活动点生成可互动物列表"""
    out = []
    n = {}
    for q in info["spots"]:
        k = q["name"]
        j = n.get(k, 0)
        n[k] = j + 1
        f = np.array([math.sin(q["yaw"]), 0, math.cos(q["yaw"])])
        p = np.array(q["p"]) + f * 0.75 + (0, 1.25, 0)
        if k == "terminal":
            out.append(Thing("terminal", p, TERMINALS[j][0], "查阅", j, sub="公共信息终端"))
        elif k == "vending":
            out.append(Thing("vending", p, f"{j + 1} 号售货机", "买一罐", j, sub="弥音自动贩售"))
        elif k == "phone":
            out.append(Thing("phone", p, "电话亭", "拿起听筒", j, sub="线路状态：未知"))
    out += [
        Thing("clue", (-0.95, -2.2, 38.3), "演出海报", "细看", sub="已取消", r=2.6),
        Thing("clue2", (-36.2, 0.5, 29.0), "诊所废纸篓", "翻看", sub="碎纸"),
        Thing("lamps", (-9.6, 0.45, -79.4), "一排纸灯", "蹲下看", sub="没有熄灭", r=2.8),
    ]
    return out


CLUE_OF = dict(clue="world_poster", clue2="world_cert", lamps="world_lamps", phone="world_phone")
TEXT_OF = dict(
    clue=(
        "演出海报",
        "沈听《雨停之前》最后一场。2084.06.17，雾港体育馆。上面盖着“已取消”的红章。背面有人用左手写了一行字：她来了，我们听见了。",
    ),
    clue2=("半张证明", "“……经检查，声带永久性损伤，不具备资产登记条件。医师：程……”撕口很整齐，像是撕的人很高兴。"),
    lamps=("一排纸灯", "十二盏，灯芯还热。每一盏写着一个名字，字迹各不相同。最靠边的一盏没有写字，旁边压着一支笔。"),
    phone=("听筒里", "没有拨号音，只有很轻的雨声。过了几秒，有人说：“喂？”声音年轻，像刚从很远的地方跑回来。然后又是雨。"),
)
LAMPS = [(-11.3 + 0.34 * (i % 12), 0.15, -79.6 + 0.1 * math.sin(i * 2.4)) for i in range(12)]

# 剧情标记 → 人物日程变化（特殊事件）：标记: (提示, {人物: 新日程})
EVENTS = dict(
    forty_done=(
        "贺兰和雷娜坐到了同一张吧台前",
        dict(
            helan=[("bar_seat1", "drink", (60, 90)), ("smoke:3", "lean", (18, 30))],
            reina=[("bar_seat2", "drink", (60, 90)), ("ad:4", "arms_crossed", (14, 24))],
        ),
    ),
    sis_done=("杜婆婆去了听雨面馆", dict(du=[("noodle_seat2", "idle", (70, 110)), ("bench:4", "idle", (20, 36))])),
    zhao_visit=(
        "程一诺在站台陪赵师傅等末班车",
        dict(chengyinuo=[("busstop:2", "idle", (70, 110)), ("clinic_wait2", "tablet", (20, 34))]),
    ),
    nana_told=("梁静坐到了娜娜的吧台前", dict(liangjing=[("bar_seat3", "sign", (60, 90)), ("handsign", "sign", (40, 64))])),
    lu_self=("陆沉舟走进了周野的车库", dict(lu=[("garage_bench", "terminal", (50, 80)), ("police:0", "arms_crossed", (22, 40))])),
    toby_abu=("托比去了阿布的烤串摊", dict(toby=[("stall1_buy", "drink", (50, 80)), ("vending:3", "repair", (24, 38))])),
    xun_done=("温蒂收起了寻人启事", dict(wendy=[("bench:12", "idle", (50, 80)), ("window:0", "text", (20, 30))])),
    eli_done=("伊莱不再布道，他在广场的长椅上听雨", dict(eli=[("bench:14", "idle", (70, 110)), ("bench:13", "idle", (30, 50))])),
)

# 结局之后，街坊们说话的内容变了
AFTER = {
    "return": dict(
        lin_apo=("后厨今天有人哼歌，别往外说。",), shen_mo=("（她哼着半句，看见你，没有停。）",), abu=("面馆那边有动静，好听！",)
    ),
    "air": dict(
        lu=("今晚不开单。",),
        surui=("头版卖光了。",),
        xiaoman=("你听见了吗！我自己的声音！",),
        abu=("我女儿学会说再见了，不过她说的是‘明天见’！",),
        wendy=("小雨的声音，全城都听见了。",),
        mia=("四十四只石狮子。……管他呢。",),
        zero=("那一秒，我把它的问题答了。",),
    ),
    "sell": dict(
        zero=("它不跟我说话了。",),
        gu=("今天的雨，少了一个音。",),
        mia=("恭喜您。……这句是稿子。",),
        qi=("今日街区噪声：零分贝。",),
        abu=("怎么这么安静？喂？",),
    ),
    "duet": dict(
        lin_apo=("雨停了，面照卖。",),
        owen=("过门吹完了。",),
        ryo=("我唱了！跑调了！太好了！",),
        zhao=("车来了。你听，铁轨在响。",),
        gu=("没有雨，也挺好听的。",),
        xiaoman=("路面是干的！我能跑一百单！",),
    ),
}


# ================================================================ 存档与设置
import json, os, time
from engine.core.gl import ROOT

SETTINGS = dict(
    quality="自动",
    dynres=True,
    resolution="窗口",
    fullscreen=False,
    vsync=True,
    fov=72,
    sens=1.0,
    invert=False,
    bob=1.0,
    bright=1.0,
    rain=1.0,
    master=0.9,
    music=0.7,
    sfx=0.9,
    ambient=0.85,
    subsize=1.0,
    subspeed=1.0,
    autoplay=False,
    fps=False,
)


class Store:
    """saves/ 目录：settings.json、profile.json（跨存档的结局记录）、slot*.json + 缩略图。写入走临时文件再改名，避免中断损坏"""

    def __init__(self, root=None):
        self.dir = root or os.path.join(ROOT, "saves")
        try:
            os.makedirs(self.dir, exist_ok=True)
            open(os.path.join(self.dir, ".w"), "w").close()
            os.remove(os.path.join(self.dir, ".w"))
        except OSError:
            self.dir = os.path.join(os.path.expanduser("~"), ".voiceless-district")
            os.makedirs(self.dir, exist_ok=True)
        self.settings = {
            **SETTINGS,
            **{
                k: v
                for k, v in (self.read("settings.json") or {}).items()
                if k in SETTINGS and type(v) in (type(SETTINGS[k]), int, float)
            },
        }
        self.profile = self.read("profile.json") or dict(endings=[], plays=0, met=[], clues=[])

    def path(self, n):
        return os.path.join(self.dir, n)

    def read(self, n):
        try:
            with open(self.path(n), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def write(self, n, d):
        t = self.path(n + ".tmp")
        with open(t, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(t, self.path(n))

    def save_settings(self):
        self.write("settings.json", self.settings)

    def save_profile(self):
        self.write("profile.json", self.profile)

    SLOTS = ["auto", "final", "1", "2", "3", "4", "5", "6"]

    def save(self, slot, d, thumb=None):
        d = dict(d, stamp=time.strftime("%Y-%m-%d %H:%M"), ver=1, t=time.time())
        self.write(f"slot_{slot}.json", d)
        if thumb is not None:
            self.save_thumb(slot, thumb)

    def save_thumb(self, slot, im):
        im is not None and im.convert("RGB").save(self.path(f"slot_{slot}.jpg"), quality=88)

    def load(self, slot):
        d = self.read(f"slot_{slot}.json")
        return d if isinstance(d, dict) and d.get("ver") == 1 and "story" in d else None

    def slots(self):
        return {k: self.load(k) for k in self.SLOTS}

    def latest(self):
        L = [(d["t"], k) for k, d in self.slots().items() if d]
        return max(L)[1] if L else None

    def thumb(self, slot):
        p = self.path(f"slot_{slot}.jpg")
        return p if os.path.exists(p) else None
