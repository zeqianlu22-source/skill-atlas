"""界面字体：把 Noto CJK 子集化为“GB2312 一级字 + 全部剧本/代码用字”，拉丁字体直接收录（均为 SIL OFL 许可）"""

import glob, os
from fontTools import subset
from fontTools.ttLib import TTCollection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = ROOT + "/assets/fonts"
NOTO = "/usr/share/fonts/opentype/noto/"
FD = os.environ.get("FONT_DIR", "")
used = set(
    "".join(
        open(f, encoding="utf-8").read()
        for p in ("game/*.py", "engine/**/*.py", "assets/story/*.txt", "main.py")
        for f in glob.glob(f"{ROOT}/{p}", recursive=True)
    )
)
lv1 = set("".join(bytes([a, b]).decode("gb2312", "ignore") for a in range(0xB0, 0xD8) for b in range(0xA1, 0xFF)))
sym = {
    chr(c)
    for r in (
        (0x20, 0x17F),
        (0x2010, 0x2040),
        (0x2190, 0x21AA),
        (0x2460, 0x2474),
        (0x2500, 0x2580),
        (0x25A0, 0x25FF),
        (0x2600, 0x2606),
        (0x3000, 0x3020),
        (0x3040, 0x3100),
        (0xFF00, 0xFF60),
    )
    for c in range(*r)
}
os.makedirs(OUT, exist_ok=True)
for src, dst, chars in (
    ("NotoSansCJK-Regular.ttc", "NotoSansSC-Regular.otf", used | lv1 | sym),
    ("NotoSansCJK-Bold.ttc", "NotoSansSC-Bold.otf", used | lv1 | sym),
    ("NotoSerifCJK-Bold.ttc", "NotoSerifSC-Bold.otf", used | sym),
):
    f = TTCollection(NOTO + src).fonts[2]
    o = subset.Options()
    o.layout_features = ["kern", "palt"]
    o.hinting = False
    o.desubroutinize = False
    o.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
    o.notdef_outline = True
    s = subset.Subsetter(o)
    s.populate(unicodes=[ord(c) for c in chars])
    s.subset(f)
    f.save(f"{OUT}/{dst}")
    print(dst, os.path.getsize(f"{OUT}/{dst}") // 1024, "KB", len(f.getGlyphOrder()))
if FD:
    for fam, w, dst in (
        ("orbitron", "700Bold", "Orbitron-Bold.ttf"),
        ("orbitron", "900Black", "Orbitron-Black.ttf"),
        ("rajdhani", "600SemiBold", "Rajdhani-SemiBold.ttf"),
    ):
        c = glob.glob(f"{FD}/{fam}/package/{w}/*.ttf")
        f = subset.load_font(c[0], subset.Options())
        s = subset.Subsetter()
        s.populate(unicodes=range(0x20, 0x250))
        s.subset(f)
        f.save(f"{OUT}/{dst}")
        print(dst)
