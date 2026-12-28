"""生成窗口图标 assets/icon.png 与 Windows 图标 tools/windows/icon.ico：被切断的声波与一个“声”字"""

import math, os
from PIL import Image, ImageDraw, ImageFilter, ImageFont

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 1024
bg = Image.new("RGB", (N, N))
for y in range(N):
    bg.paste((int(6 + 20 * y / N), int(10 + 4 * y / N), int(24 + 26 * y / N)), (0, y, N, y + 1))
lit = Image.new("RGB", (N, N))
d = ImageDraw.Draw(lit)
f = ImageFont.truetype(f"{R}/assets/fonts/NotoSerifSC-Bold.otf", 640)
d.text((N / 2, N * 0.43), "声", font=f, fill=(255, 226, 64), anchor="mm")
for i in range(33):  # 声波条在中间断开，右半段变成洋红
    x = 112 + i * 25
    k = abs(i - 16)
    h = 0 if k < 2 else (26 + 62 * abs(math.sin(i * 1.7)) * (1 - k / 26))
    d.rounded_rectangle((x - 7, 868 - h, x + 7, 868 + h + 1), 7, fill=(40, 224, 255) if i < 16 else (255, 40, 140))
glow = lit.filter(ImageFilter.GaussianBlur(46))
im = Image.composite(lit, Image.blend(bg, glow, 0.55), lit.convert("L").point(lambda v: 255 if v > 40 else v * 6))
m = Image.new("L", (N, N))
ImageDraw.Draw(m).rounded_rectangle((8, 8, N - 8, N - 8), 190, fill=255)
ImageDraw.Draw(im).rounded_rectangle((20, 20, N - 20, N - 20), 178, outline=(40, 224, 255), width=14)
im.putalpha(m)
im.resize((256, 256), Image.LANCZOS).save(f"{R}/assets/icon.png")
im.resize((256, 256), Image.LANCZOS).save(f"{R}/tools/windows/icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
