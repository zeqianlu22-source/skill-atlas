"""剧情系统：剧本解析、条件/效果、分支与线索记录、任务、声片、结局"""

import glob, os, re
from engine.core.gl import ASSETS
from engine.anim.actions import GEST, ACT

ALIAS = dict(paper="-", stop="refuse", sad="lookaway", smile="-", up="-", closed="-", listen="listen")
OPS = re.compile(r"\s*(\(|\)|&|\||!|[A-Za-z_][\w.]*(?:\s*(?:>=|<=|==|<|>)\s*\d+)?)")


class Line:
    """剧本中的一句话及其手势、表情"""

    __slots__ = ("who", "gest", "mood", "text", "eff", "voice")

    def __init__(self, who, gest, mood, text, eff=()):
        self.who, self.gest, self.mood, self.text, self.eff, self.voice = who, gest, mood, text, list(eff), None


class Choice:
    """剧本中的一个选项"""

    __slots__ = ("text", "to", "cond", "eff", "key")

    def __init__(self, text, to, cond, eff, key):
        self.text, self.to, self.cond, self.eff, self.key = text, to, cond, eff, key


class Node:
    """剧本中的一个节点"""

    __slots__ = ("id", "lines", "choices", "next", "eff")

    def __init__(self, id):
        self.id, self.lines, self.choices, self.next, self.eff = id, [], [], None, []


def parse(text):
    S, cur, nd = {}, None, None
    for ln, raw in enumerate(text.splitlines(), 1):
        t = raw.strip()
        if not t or t.startswith("#"):
            continue
        if t.startswith("=="):
            cur = t[2:].strip()
            S[cur] = {}
            continue
        if t.startswith(":"):
            nd = Node(t[1:])
            S[cur][nd.id] = nd
            continue
        if t == "end":
            nd.next = None
            continue
        if t.startswith("->"):
            nd.next = t[2:].strip()
            continue
        if t.startswith("!"):
            (nd.lines[-1].eff if nd.lines else nd.eff).extend(t[1:].split())
            continue
        if t.startswith(">"):
            m = re.match(r">\s*(.+?)\s*->\s*(\w+)\s*(?:\{(.*?)\})?\s*(?:\[(.*?)\])?\s*$", t)
            assert m, f"选项语法错误 {cur}:{ln} {t}"
            nd.choices.append(Choice(m[1], m[2], m[3], (m[4] or "").split(), f"{cur}.{nd.id}.{len(nd.choices)}"))
            continue
        h, _, body = t.partition("|")
        assert _, f"台词语法错误 {cur}:{ln} {t}"
        h = h.strip()
        if h in ("我", "*"):
            nd.lines.append(Line("me" if h == "我" else "*", None, None, body.strip()))
        else:
            g, _, m = h.partition(".")
            g = ALIAS.get(g, g)
            assert g == "-" or g in GEST or g in ACT, f"未知动作 {cur}:{ln} {g}"
            nd.lines.append(Line(cur, None if g == "-" else g, m or "calm", body.strip()))
    return S


def load():
    S = {}
    [S.update(parse(open(f, encoding="utf-8").read())) for f in sorted(glob.glob(os.path.join(ASSETS, "story", "*.txt")))]
    return S


SHARDS = {
    1: ("点单机里的两句", "雨停之前，请先开口", "lin_apo"),
    2: ("红围巾的当票", "别让屋檐，替你说走", "victor"),
    3: ("左手", "我把名字，放在你左手", "owen"),
    4: ("柠檬汽水主板", "等灯一盏，一盏地旧", "zero"),
    5: ("答录机", "你说的晚安，还欠一个尾音", "huige"),
    6: ("肋骨上的光", "我留的门，还缺一次叩问", "sua"),
    7: ("第七刀", "城市学会，替所有人沉默", "gu"),
    8: ("灯芯", "只有雨，还念错每一个人", "du"),
    9: ("下一站", "雨停之前，请先开口", "zhao"),
    10: ("上台之前", "哪怕跑调，哪怕发抖", "ryo"),
    11: ("证物 Q-1107", "雨停之后，若还有以后", "lu"),
    12: ("没有主人的一片", "换你唱，我在听", "shen_mo"),
}

CLUES = dict(
    order_tape="面馆点单机录下了沈听随口哼的两句。她把整首歌拆成十二片，分给会好好保管的人。",
    night_sound="静默夜，2084 年 6 月 17 日晚十点零七分。全城喇叭同时响了一声，之后所有人都不能出声。",
    dishwasher="听雨面馆的洗碗工叫沈默，来了七年，从不戴面具，也从不开口。",
    scar="手腕被线缆勒出的旧疤，喉咙上一道漂亮的手术切口。",
    dialect_two="河滩话只剩两位说话人：煮面的林阿婆，捡灯的杜婆婆。两人三十年没说过话。",
    shen_react="提到沈听时，沈默的手停在水面上，过了很久才摇头。",
    beat="听见那段录音，沈默的手指跟着打拍子，慢半拍，又追上来。",
    identity="沈默就是沈听。静默夜当晚她扯断录音棚的线缆逃出来，被林阿婆藏进后厨。",
    last_line="第十二句是写给别人唱的：换你唱，我在听。",
    surgery="喉部切口出自弥音自己的医生。病人没钱付账，给老K洗了三个月器械。",
    laok_army="老K当过军医，拒绝给第二个俘虏安装审讯用的发声器。",
    gu_mark="声片母带里有水印 GU，指向顾行远。",
    owen_wait="静默夜那晚欧文吹了四十分钟过门，等沈听回来唱第二段。",
    baiya_way="白鸦从不主动提问。他要是问你，说明你值钱。",
    nana_arm="娜娜替一个姑娘顶下面具登记，右臂被当作“等值抵押”收走。那姑娘现在教手语。",
    lu_fines="陆沉舟开出的罚单，付款人常常填他自己。",
    lu_case="警署结论：设备故障，失踪四百一十二人，“无关联”。没人承认那三个字是谁写的。",
    client_ip="匿名委托的地址在回声广场全息台下面，那里只有一台投影机。",
    mother="声纹库里有一条没有价格的记录，名为“母体”。它问阿零：你也睡不着吗。",
    vend_chip="第四片藏在报废售货机的主板里。",
    shard_list="白鸦的名单：面馆、当铺、萨克斯、绿头发、灰鸽子、纹身针、造面具的人、捡灯的人、开末班车的人、跳舞的人、穿制服的人。第十二片没有主人。",
    eli_button="按下静默夜确认键的技术员，如今在回声广场布道：伊莱。",
    asset="沈听没有死亡证明，弥音给她办的是“资产转移”。",
    model_drift="沈听的声音模型是全城语音合成的母体，最近在自己改写参数，像在找缺掉的一块。",
    mia_voice="米娅原来说话有点大舌头，现在用的是标准音色三号。",
    offer="弥音的报价：终身免登记、一套看得见海的房子，和从此没人再问你是谁。",
    memo="静默夜执行单，签发人空白。附米娅用原声录的证词。",
    mask_origin="声纹面具原本是给聋孩子做的助听器，被人把输入输出反接了。",
    cut_twelve="沈听请顾行远把母带剪碎：完整的东西容易被拿走。",
    cable="录音棚的线缆是从里面扯断的，血迹通向哑巷。",
    auto_exec="日志里还有一行：五秒后自动执行。按不按，都会响。",
    ting_origin="没有人造出「听」。模型被喂了四年录音，有一夜自己哼了一句素材里没有的旋律。",
    owen_line="欧文愿意把萨克斯接到广场。",
    last_train="赵广生每晚去停运的站台，怕那四百多人里有谁想起来要回家。",
    train_beat="静默夜停电的车厢里，有个护士用手电打拍子，全车人跟着跺脚。",
    station_tape="沈听给地铁录过报站，录完多唱了一句。",
    ting_wish="「听」想知道，第十二句里的“你”能不能是她。",
    pause="每晚十点零七分，全城的灯会暗零点几秒，像眨眼。",
    ting_found="「听」问的第一个问题是：她会说话吗，还是不想说？",
    scarf="有人用一片声片，换走了一条红围巾。",
    victor_wife="莫记当铺那段从不出售的笑声，属于莫老板过世的太太。",
    rain_pin="开飞车的人替朋友当掉了霍小雨的雨滴发卡，换两张去北岸的假登记。",
    helmet="墙上的头盔属于周野的弟弟周原，十七岁，车上没有灯。",
    brake="陆沉舟在第七个路口停了。周原的刹车偏软，周野本打算第二天给他换。",
    han_crash="韩铮的那次坠机，是有人故意关掉一侧推进器。",
    han_two="韩铮掉下来过两次，第二次是他自己选的。",
    postcard="一张没有字的明信片，画着一只耳朵，耳垂上一颗痣。",
    rain_voice="柒说话的语气，很像温蒂失踪的妹妹。",
    qi_voice="柒的声源编号 HXY-011，授权状态不可查询。",
    qi_echo="柒忽然用另一种语气喊：姐，伞我放门口了。",
    six_calls="程一诺留着六通没猜出位置的求救电话，今年听出其中一通背景里有海。",
    nurse_light="赵广生要找的护士就是程一诺。她要去陪他等一班车。",
    fake_cert="程一诺开过一张假证明：声带永久损伤。拿它的姑娘嗓子好好的。",
    helan_hand="伍岳捡到过一只一直在比“四”的机械手，是贺兰的。",
    shoes="静默夜之后，伍岳扫出四百多只跑丢的鞋，按左右脚摆好，没人来领。",
    umbrella="登记簿第七十三页：新雨伞一把，写着“给姐姐”。",
    lamps="杜婆婆给四百一十二个失踪的人各点了一盏灯。",
    sisters="三十年前杜婆婆卖了林阿婆的船票给孩子看病，从此两人不再说话。",
    left_hand="每年都有人用左手写下沈听的名字，字很丑。",
    hetan="你成了第三个会说河滩话的人。",
    xiaoman_dad="小满攒钱想给父亲买一台不带面具接口的助听器。",
    order_b3="每晚十点零七分，有人点一碗牛肉面送到弥音塔底 B3，备注：谢谢你。",
    ting_noodle="塔底的摄像头会对着那碗面看十分钟。",
    mech="静默夜铁山拆了三台安保机甲，第三台里坐着人。",
    pickle="铁山的妹妹会做咸菜。",
    novel="方圆的小说里，每个夜里进店的人占一行。",
    june17="戴红围巾的女人每年六月十七号来买蜡烛和润喉糖。",
    slogan="面具广告语“雨停之前，请先开口”，抄自沈听的歌词。",
    schedule="静默夜五个月前，弥音就排好了媒体档期。",
    press="苏芮缺一份能证明“有人提前知道”的文件。",
    air_plan="夜报的直播信号加上阿零的钥匙，可以让全城同时听见。",
    ryo_double="广告牌上的樱井凉从来不会慢半拍。",
    vend_twelve="某夜十一号售货机连掉十二罐柠檬汽水，那天是沈听的生日。",
    vend_net="所有售货机都连着塔里的补货系统。它们是同一个人的许多只手。",
    can_echo="售货机滚出一罐停产的汽水，标签印着你的代号：回声。",
    sign_thanks="你学会了一句手语：谢谢你慢慢来。",
    deaf_night="静默夜第二天，三百个人敲开梁静的门，想学怎么不出声地说话。",
    gu_sorry="顾行远第一堂手语课，先向梁静道了歉。",
    skin_print="声纹能登记芯片，登记不了皮肤。",
    flat_line="金秀雅说，你该纹一条平的线，那是你听别人说话的时候。",
    missed_call="沈听那通没说完的电话，是打给灰鸽的。他当时在进货。",
    kitchen_tape="灰鸽最抢手的货，是别人家做饭的声音。",
    orange_tail="霍小雨从通道东口离开，等她的飞车亮着橙色尾灯。",
    retreat="撤退那天贺兰让全队往四点钟方向走，自己走了反方向。",
    lost_kid="静默夜贺兰在广场举着一个走丢的孩子，找了两个钟头，被一个卖串的男人认走。",
    dogtag="贺兰的身份牌背面刻了八个名字，没有她自己。",
    eli_room="伊莱说静默夜他在一间没有窗的房间里，有一杯水。",
    ring="伊莱把银环放进了积水里。",
    card_left="牌面：剪刀。十二个人各拿一角，其中一个忘了自己手里有。",
    card_right="牌面：两个人一张脸。要会一句不出声的话，要一段没吹完的过门，还要有人点头。",
    card_mid="牌面：空白。那张是你。",
    abu_road="阿布带着女儿走了十九天，教会她十四种你好。",
    world_phone="电话亭听筒里留着一段雨声，和一句没挂断的“喂”。",
    world_poster="体育馆海报：沈听最后演出，2084.06.17，已取消。背面有人写：她来了，我们听见了。",
    world_cert="诊所门口的废纸篓里，有半张撕碎的声带证明。",
    world_lamps="高架桥下摆着一排纸灯，最靠边的一盏没有写名字，旁边压着一支笔。",
    world_board="终端公告：7 月起，梦话将纳入声纹监管范围。",
)

QUESTS = dict(
    main=(
        "雨停之前",
        "主线",
        [
            "去哑巷的听雨面馆，找林阿婆",
            "收集散落的声片",
            "弥音开了价。继续收集，并弄清沈听的下落",
            "沈默就是沈听。集齐十一片，回面馆找她",
            "",
            "带着十二片声片，去回声广场见「听」",
            "雨停之前：已完成",
        ],
        [("lin_apo",), None, None, ("shen_mo",), None, ("ting",), None],
    ),
    dialect=(
        "两个人的方言",
        "支线",
        [
            "",
            "找到会说河滩话的两位老人",
            "替两位老人传话：先去问林阿婆",
            "把那句话带给杜婆婆",
            "回去告诉崔博士",
            "两个人的方言：已完成",
        ],
        [None, ("lin_apo", "du"), ("lin_apo", "du"), ("du",), ("cui",), None],
    ),
    helmet=(
        "第七个路口",
        "支线",
        ["", "去问陆沉舟，第七个路口发生了什么", "把答案带给周野", "第七个路口：已完成"],
        [None, ("lu",), ("zhouye",), None],
    ),
    fortieth=(
        "第四十个名字",
        "支线",
        ["", "雷娜在追捕一个双臂义体的女人。问问老K和贺兰", "去见贺兰", "把身份牌还给雷娜", "第四十个名字：已完成"],
        [None, ("laok", "helan"), ("helan",), ("reina",), None],
    ),
    press=(
        "头版",
        "支线",
        ["", "从宋词和米娅那里找到证据", "把执行单交给苏芮", "头版：已完成"],
        [None, ("songci", "mia"), ("surui",), None],
    ),
    xunren=(
        "九万张寻人启事",
        "支线",
        [
            "",
            "打听霍小雨：当铺、急救站、地下通道、清洁工",
            "线索指向一架飞车。去问周野或韩铮",
            "问韩铮，他为什么要掉下来",
            "把明信片交给温蒂",
            "九万张寻人启事：已完成",
        ],
        [None, ("victor", "chengyinuo", "huige", "wuyue"), ("zhouye", "hanzheng"), ("hanzheng",), ("wendy",), None],
    ),
    letter=(
        "三个问题",
        "支线",
        ["", "请便利店的方圆帮铁山写回信", "把信念给铁山听", "三个问题：已完成"],
        [None, ("fangyuan",), ("tieshan",), None],
    ),
    order=("塔底的一碗面", "支线", ["", "再问问小满那张奇怪的订单", "塔底的一碗面：已完成"], [None, ("xiaoman",), None]),
    vend=("十一号的脾气", "支线", ["", "拿到第四片声片后，再去问托比", "十一号的脾气：已完成"], [None, ("toby",), None]),
    eli=("一杯水", "支线", ["", "去问顾行远，那天的日志上写了什么", "", "一杯水：已完成"], [None, ("gu",), ("eli",), None]),
)
LAST = {k: len(v[2]) - 1 for k, v in QUESTS.items()}

ENDINGS = dict(
    **{
        "return": (
            "归还",
            "你把十二片声片放回一双洗得发白的手里。第二天，听雨面馆的点单机坏了，林阿婆没有修。常客们说，后厨有人在哼歌，断断续续，一句也听不全。没有人去打听。每晚十点零七分，全城的灯照旧眨一下眼，像在说：听见了。",
        ),
        "air": (
            "广播",
            "晚上十点零七分，四百万副面具同时静音。第一句响起来的时候，有人以为是故障，第二句的时候，有人摘下了面具。陆沉舟关掉了执法记录仪。清晨七点，《雾港夜报》的头版只有八个字：雨停之前，请先开口。有人感激你，也有人整夜没睡，恨你把他们吵醒。那都是他们自己的声音。",
        ),
        "sell": (
            "归档",
            "看得见海的房子很安静，窗户隔音做得很好。弥音发布了新一代合成音，亲切度百分之百。「听」再没有哼过素材里没有的旋律。米娅给你寄过一张卡片，没有落款，只写了：四十四只石狮子。你站在窗前想回一句什么，发现已经不需要开口了。",
        ),
        "duet": (
            "二重唱",
            "欧文把那段等了七年的过门吹完，她在第二段进来了，低半个调，沙哑，稳得像没离开过。全息台上的人唱高的那一部。唱到第十二句，两个声音一起停下，等着。先是阿布，跑调跑得很远。然后是樱井凉、小满、赵师傅的拍子，然后是整条街。雨在下半夜停了，没有人注意到。",
        ),
    }
)


class Story:
    """剧情状态机：全部可变数据都在 s.d 里，直接序列化为存档"""

    def __init__(self):
        self.S = load()
        self.new()

    def new(self):
        self.d = dict(
            flags=[],
            trust={},
            read=[],
            met=[],
            clues=[],
            shards=[],
            quests={"main": 0},
            ending=None,
            log=[],
            choices=0,
            seen_end=[],
        )
        self._f = set()
        self.events = []

    def restore(self, d):
        self.new()
        self.d.update(d)
        self._f = set(self.d["flags"])

    # ---- 条件
    def val(self, t, npc):
        m = re.match(r"([\w.]+?)\s*(>=|<=|==|<|>)\s*(\d+)$", t)
        if m:
            k, o, n = m[1], m[2], int(m[3])
            v = (
                len(self.d["shards"])
                if k == "shards"
                else (
                    self.d["trust"].get(k[6:] if k.startswith("trust.") else npc, 0)
                    if k.startswith("trust")
                    else self.d["quests"].get(k[2:], 0) if k.startswith("q.") else 0
                )
            )
            return dict([(">=", v >= n), ("<=", v <= n), ("==", v == n), ("<", v < n), (">", v > n)])[o]
        if t.startswith("met."):
            return t[4:] in self.d["met"]
        if t.startswith("clue."):
            return t[5:] in self.d["clues"]
        if t.startswith("read."):
            return any(k.startswith(npc + ".") and k.endswith("@" + t[5:]) for k in self.d["read"])
        return t in self._f

    def ok(self, cond, npc):
        if not cond:
            return True
        tk = OPS.findall(cond)
        i = [0]

        def atom():
            t = tk[i[0]]
            i[0] += 1
            if t == "!":
                return not atom()
            if t == "(":
                v = disj()
                i[0] += 1
                return v
            return self.val(t.replace(" ", ""), npc)

        def conj():
            v = atom()
            while i[0] < len(tk) and tk[i[0]] == "&":
                i[0] += 1
                w = atom()
                v = v and w
            return v

        def disj():
            v = conj()
            while i[0] < len(tk) and tk[i[0]] == "|":
                i[0] += 1
                w = conj()
                v = v or w
            return v

        return bool(disj())

    # ---- 效果
    def apply(self, eff, npc):
        for e in eff:
            if e.startswith("+"):
                if e[1:] not in self._f:
                    self._f.add(e[1:])
                    self.d["flags"].append(e[1:])
            elif e.startswith("trust"):
                k, v = e.split(":")
                k = k[6:] if "." in k else npc
                self.d["trust"][k] = self.d["trust"].get(k, 0) + int(v)
                self.events.append(("trust", k, int(v)))
            elif e.startswith("shard:"):
                n = int(e[6:])
                if n not in self.d["shards"]:
                    self.d["shards"].append(n)
                    self.events.append(("shard", n))
                    q = self.d["quests"]
                    if q["main"] == 0:
                        self.quest("main", 1)
                    if len(self.d["shards"]) == 12:
                        self.quest("main", 5)
            elif e.startswith("clue:"):
                c = e[5:]
                if c not in self.d["clues"]:
                    self.d["clues"].append(c)
                    self.events.append(("clue", c))
            elif e.startswith("q:"):
                k, v = e[2:].split("=")
                self.quest(k, int(v))
            elif e.startswith("end:"):
                self.d["ending"] = e[4:]
                self.apply(["+ended"], npc)
                self.d["seen_end"] = sorted(set(self.d["seen_end"]) | {e[4:]})
                self.quest("main", 6)
                self.events.append(("ending", e[4:]))

    def quest(self, k, v):
        o = self.d["quests"].get(k, 0 if k == "main" else -1)
        if v > o:
            self.d["quests"][k] = v
            self.events.append(("done" if v == LAST[k] else "quest", k, v))

    # ---- 查询
    def entry(self, npc):
        return "again" if npc in self.d["met"] and "again" in self.S[npc] else "start"

    def options(self, npc, node):
        return [c for c in self.S[npc][node].choices if self.ok(c.cond, npc)]

    def is_read(self, c):
        return f"{c.key}@{c.to}" in self.d["read"]

    def choose(self, npc, c):
        k = f"{c.key}@{c.to}"
        if k not in self.d["read"]:
            self.d["read"].append(k)
        self.d["choices"] += 1
        self.apply(c.eff, npc)

    def hot(self, npc):
        """是否还有未读且可用的分支（HUD 标记用）"""
        if npc not in self.d["met"]:
            return 2
        hub = self.S[npc].get("hub")
        return int(any(not self.is_read(c) and c.to != "bye" for c in self.options(npc, "hub"))) if hub else 0

    def targets(self, tracked):
        """当前追踪任务应去找的人"""
        st = self.d["quests"].get(tracked, -1)
        if st < 0:
            return ()
        t = QUESTS[tracked][3][st]
        if t:
            return t
        if tracked == "main" and st in (1, 2):
            return tuple(
                v[2]
                for k, v in SHARDS.items()
                if k not in self.d["shards"] and k != 12 and ("shard_list" in self.d["clues"] or k <= 4 or self.hot(v[2]))
            ) or ("shen_mo",)
        return ()

    def stats(self):
        tot = sum(1 for n in self.S.values() for nd in n.values() for c in nd.choices if c.to != "bye")
        rd = len({r for r in self.d["read"] if not r.endswith("@bye")})
        return dict(branches=rd, total=tot, met=len(self.d["met"]), clues=len(self.d["clues"]), shards=len(self.d["shards"]))
