"""动态广告屏画面：用本项目的人物模型渲染特写，再排版文字与图形。输出 assets/tex/ad0..7.webp（1024²，按屏幕比例拉伸贴合）
运行: FONT_DIR=<字体目录> python tools/build_ads.py [预览.png]"""

import json, os, sys
import numpy as np, moderngl
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
C = ROOT + "/assets/char/"
FD = os.environ.get("FONT_DIR", ROOT + "/tools/fonts")
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
VS = "#version 330\nuniform mat4 M;in vec3 p;in vec3 n;in vec2 t;in float m;out vec3 N;out vec2 T;out vec3 P;flat out int k;void main(){N=n;T=t;P=p;k=int(m+.5);gl_Position=M*vec4(p,1);}"
FS = """#version 330
uniform sampler2DArray hi,lo;uniform vec4 mt[128];uniform vec3 eye,ca,cb;in vec3 N;in vec2 T;in vec3 P;flat in int k;out vec4 o;
void main(){vec4 a=mt[k*4],b=mt[k*4+1],c=mt[k*4+2];vec4 x=vec4(1);if(b.z>=0)x=b.z>=1000?texture(lo,vec3(T,b.z-1000)):texture(hi,vec3(T,b.z));int q=int(a.w+.5);if(q==2&&x.a<.4)discard;if((q==3||q==6||q==7)&&x.a<.3)discard;
vec3 n=normalize(N),V=normalize(eye-P);if(dot(n,V)<0)n=-n;vec3 al=x.rgb*x.rgb*a.rgb;float r=max(b.x,.25);vec3 l=al*.10;vec3 L[3]=vec3[](normalize(vec3(.35,.45,1.)),normalize(vec3(-1.,.15,-.25)),normalize(vec3(1.,.3,-.35)));vec3 K[3]=vec3[](vec3(.78,.75,.72),ca*2.6,cb*2.6);
for(int i=0;i<3;i++){float nl=q==1?max((dot(n,L[i])+.2)/1.2,0.):max(dot(n,L[i]),0.);vec3 H=normalize(L[i]+V);float nh=max(dot(n,H),0.),a2=r*r*r*r;float D=a2/(3.14*pow(nh*nh*(a2-1.)+1.,2.));l+=K[i]*nl*(al*(1.-b.y)+mix(vec3(.04),al,b.y)*D*.3);}
l+=pow(1.-max(dot(n,V),0.),3.)*(ca+cb)*.25;if(q==4)l=c.rgb*.7;if(q==6)l+=c.rgb*smoothstep(.6,1.,x.r)*.6;if(q==0)l+=c.rgb*x.a*.5;l=l*(2.51*l+.03)/(l*(2.43*l+.59)+.14);o=vec4(pow(l,vec3(1/2.2)),1);}"""


class Shot:
    def __init__(self, w=900, h=900):
        self.c = c = moderngl.create_context(standalone=True, backend="egl", require=330)
        self.w, self.h = w, h
        self.p = c.program(vertex_shader=VS, fragment_shader=FS)
        self.ms = c.framebuffer([c.renderbuffer((w, h), 4, samples=4)], c.depth_renderbuffer((w, h), samples=4))
        self.f = c.simple_framebuffer((w, h), 4)
        tx = json.load(open(C + "textures.json"))
        for u, (k, z) in enumerate((("hi", 1024), ("lo", 512))):
            t = c.texture_array(
                (z, z, len(tx[k])),
                4,
                b"".join(
                    Image.open(C + f"{k}/{n}.webp").convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM).tobytes() for n in tx[k]
                ),
            )
            t.build_mipmaps()
            t.anisotropy = 8
            t.use(u)
            self.p[k].value = u

    def __call__(self, i, ang=0.0, dist=1.25, fov=26, dy=0.0, ca=(1, 0.1, 0.6), cb=(0.1, 0.7, 1), morph=(), tilt=0.0):
        z = np.load(C + i + ".npz")
        p = z["pos"] / 65535 * (z["phi"] - z["plo"]) + z["plo"]
        if len(morph):
            nf = int(z["nface"])
            names = json.load(open(C + "skeleton.json"))["morphs"]
            w = np.zeros(10)
            [w.__setitem__(names.index(k), v) for k, v in dict(morph).items()]
            p[:nf] += (z["morph"] / 32767 * z["mscale"] * w[:, None, None]).sum(0)
        d = np.c_[p, z["nrm"] / 127.0, z["uv"] / 65535 * (z["uhi"] - z["ulo"]) + z["ulo"], z["mat"]].astype("f4")
        hd = z["J"][5]
        at = np.array([0, hd[1] + 0.05 + dy, hd[2]])
        eye = at + dist * np.array([np.sin(ang), tilt, np.cos(ang)])
        f = (at - eye) / np.linalg.norm(at - eye)
        r = np.cross(f, [0, 1, 0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        V = np.eye(4)
        V[0, :3], V[1, :3], V[2, :3] = r, u, -f
        V[:3, 3] = -V[:3, :3] @ eye
        a = 1 / np.tan(np.radians(fov / 2))
        P = np.zeros((4, 4))
        P[0, 0], P[1, 1], P[2, 2], P[2, 3], P[3, 2] = a * self.h / self.w, a, -1.001, -0.05, -1
        self.ms.use()
        self.ms.clear(0, 0, 0, 0)
        self.c.enable(moderngl.DEPTH_TEST)
        self.p["M"].write((P @ V).T.astype("f4").tobytes())
        self.p["eye"].value = tuple(eye)
        self.p["ca"].value, self.p["cb"].value = ca, cb
        m = np.zeros((32, 16), "f4")
        m[: len(z["mats"])] = z["mats"]
        self.p["mt"].write(m.tobytes())
        vb, ib = self.c.buffer(d.tobytes()), self.c.buffer(z["i0"].astype("u4").tobytes())
        self.c.vertex_array(self.p, [(vb, "3f 3f 2f 1f", "p", "n", "t", "m")], ib).render()
        self.c.copy_framebuffer(self.f, self.ms)
        im = Image.frombytes("RGBA", (self.w, self.h), self.f.read(components=4)).transpose(Image.FLIP_TOP_BOTTOM)
        return im


def font(sz, name=None):
    p = os.path.join(FD, name) if name else CJK
    return ImageFont.truetype(p, sz) if name and os.path.exists(p) else ImageFont.truetype(CJK, sz, index=2)


def grad(w, h, a, b, ang=0.6):
    y, x = np.mgrid[0:h, 0:w]
    t = np.clip((x / w * np.cos(ang) + y / h * np.sin(ang)) / (np.cos(ang) + np.sin(ang)), 0, 1)[..., None]
    return Image.fromarray((np.array(a) * (1 - t) + np.array(b) * t).astype("u1"))


def glow(im, xy, s, f, fill=(255, 255, 255), g=(255, 0, 160), r=14, anchor="mm", k=2, sw=0):
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).text(xy, s, font=f, fill=255, anchor=anchor, stroke_width=sw)
    b = m.filter(ImageFilter.GaussianBlur(r))
    for _ in range(k):
        im = ImageChops.add(im, Image.composite(Image.new("RGB", im.size, g), Image.new("RGB", im.size), b))
    im.paste(Image.new("RGB", im.size, fill), (0, 0), m)
    return im


def place(im, ch, box):
    c = ch.resize((box[2], box[3]), Image.LANCZOS)
    im.paste(c.convert("RGB"), (box[0], box[1]), c.split()[3])
    return im


def halftone(im, col, cell=14, a=0.35, seed=0):
    w, h = im.size
    y, x = np.mgrid[0:h, 0:w]
    v = np.asarray(im.convert("L"), float) / 255
    d = np.hypot((x % cell) - cell / 2, (y % cell) - cell / 2) / cell
    m = (d < (1 - v) * 0.42)[..., None] * a
    return Image.fromarray((np.asarray(im) * (1 - m) + np.array(col) * m).astype("u1"))


def rays(w, h, c, a, b, n=22):
    y, x = np.mgrid[0:h, 0:w]
    t = np.floor((np.arctan2(y - c[1], x - c[0]) / np.pi + 1) * n) % 2
    return Image.fromarray(np.where(t[..., None] > 0, a, b).astype("u1"))


def main():
    S = Shot()
    out = []
    D = ImageDraw.Draw
    # 0 竖幅 2:3 樱井凉演唱会
    im = grad(720, 1080, (255, 40, 150), (40, 10, 90))
    im = Image.blend(im, rays(720, 1080, (360, 520), (255, 90, 190), (90, 20, 150)), 0.35)
    d = D(im)
    d.ellipse((90, 150, 630, 690), outline=(120, 255, 255), width=8)
    d.ellipse((130, 190, 590, 650), fill=(20, 6, 50))
    im = halftone(im, (20, 0, 60), 12, 0.4)
    im = place(
        im, S("ryo", 0.35, 1.35, 30, -0.10, (1, 0.1, 0.7), (0.1, 0.9, 1), dict(smile=0.7, browUp=0.4)), (-60, 120, 840, 840)
    )
    im = im.crop((0, 0, 720, 1080))
    b = grad(720, 330, (30, 4, 60), (120, 8, 100))
    im.paste(b, (0, 800))
    im = glow(im, (360, 860), "RYO", font(120, "orbitron/package/900Black/Orbitron_900Black.ttf"), g=(255, 0, 180))
    im = glow(im, (360, 960), "樱井凉 全息巡演", font(64), (255, 255, 255), (0, 200, 255), 10)
    im = glow(im, (360, 1030), "零分贝之夜 · 仅限持证听众", font(34), (150, 255, 255), (0, 120, 200), 6, k=1)
    im = glow(im, (360, 70), "SOLD OUT 完売", font(58), (255, 240, 60), (255, 120, 0), 10)
    out.append(im)
    # 1 横幅 弥音集团
    im = grad(1200, 645, (12, 40, 90), (4, 10, 26))
    d = D(im)
    [d.arc((760 - r, 320 - r, 760 + r, 320 + r), 0, 360, fill=(30, 110 + r // 5, 190), width=2) for r in range(60, 700, 34)]
    im = place(
        im, S("mia", -0.35, 1.3, 27, -0.06, (0.2, 0.6, 1), (0.7, 0.9, 1), dict(smile=0.55, browUp=0.35)), (560, -50, 740, 740)
    )
    im = glow(im, (60, 200), "你的声音，", font(92), g=(0, 110, 255), anchor="lm")
    im = glow(im, (60, 310), "由我们保管。", font(92), g=(0, 110, 255), anchor="lm")
    im = glow(im, (64, 410), "弥音声纹登记 · 首年免费", font(38), (160, 220, 255), (0, 80, 160), 6, "lm", 1)
    im = glow(
        im,
        (64, 580),
        "MIYIN",
        font(70, "orbitron/package/900Black/Orbitron_900Black.ttf"),
        (255, 255, 255),
        (0, 160, 255),
        8,
        "lm",
        1,
    )
    D(im).text((370, 582), "弥音集団", font=font(40), fill=(140, 200, 240), anchor="lm")
    out.append(im)
    # 2 方形 蓝时酒吧
    im = grad(900, 900, (90, 10, 160), (10, 6, 60))
    d = D(im)
    [d.line((0, y, 900, y + 160), fill=(120, 30, 210), width=6) for y in range(-200, 900, 46)]
    im = place(
        im, S("nana", 0.45, 1.25, 28, -0.05, (0.9, 0.1, 1), (0.1, 0.5, 1), dict(smile=0.6, squint=0.3)), (120, 30, 860, 860)
    )
    im = im.crop((0, 0, 900, 900))
    im = glow(im, (250, 170), "蓝时", font(190), (170, 230, 255), (30, 60, 255), 20)
    im = glow(
        im,
        (240, 320),
        "BLUE HOUR",
        font(66, "orbitron/package/900Black/Orbitron_900Black.ttf"),
        (255, 120, 230),
        (255, 0, 160),
        12,
    )
    im = glow(im, (450, 835), "营业至雨停为止", font(74), (255, 255, 255), (190, 0, 255), 14)
    out.append(im)
    # 3 横幅 2:1 赛车
    im = grad(1200, 600, (255, 200, 0), (240, 60, 10))
    d = D(im)
    [d.polygon([(x, 0), (x + 70, 0), (x - 230, 600), (x - 300, 600)], fill=(20, 18, 10)) for x in range(760, 1700, 160)]
    im = halftone(im, (180, 40, 0), 12, 0.35)
    im = place(
        im, S("zhouye", -0.5, 1.3, 27, -0.05, (1, 0.5, 0.05), (1, 0.9, 0.3), dict(smile=0.3, browDown=0.4)), (620, -50, 690, 690)
    )
    d = D(im)
    d.text((40, 190), "第七区", font=font(110), fill=(20, 16, 8), anchor="lm")
    d.text((40, 330), "午夜环线赛", font=font(128), fill=(20, 16, 8), anchor="lm")
    d.rectangle((40, 420, 560, 490), fill=(20, 16, 8))
    d.text((60, 455), "NO LIMIT / 報名 07-2091", font=font(38), fill=(255, 220, 40), anchor="lm")
    d.text(
        (40, 60), "LOOP//7", font=font(66, "orbitron/package/900Black/Orbitron_900Black.ttf"), fill=(255, 250, 235), anchor="lm"
    )
    out.append(im)
    # 4 竖幅 拉面
    im = rays(720, 1080, (360, 640), (240, 110, 20), (200, 40, 16))
    im = halftone(im, (120, 10, 0), 14, 0.3)
    d = D(im)
    cx, cy = 360, 640
    d.ellipse((60, 420, 660, 760), fill=(30, 22, 26))
    d.ellipse((84, 436, 636, 700), fill=(214, 120, 30))
    rr = np.random.default_rng(4)
    for _ in range(90):
        x, y = cx + rr.normal(0, 120), 575 + rr.normal(0, 52)
        d.arc(
            (x - 90, y - 34, x + 90, y + 34),
            rr.uniform(0, 360),
            rr.uniform(120, 360),
            fill=(250, 214 + int(rr.integers(-14, 14)), 130),
            width=7,
        )
    d.ellipse((410, 480, 540, 590), fill=(255, 250, 240))
    d.ellipse((438, 504, 512, 570), fill=(255, 150, 20))
    d.polygon([(170, 440), (300, 420), (310, 610), (190, 620)], fill=(16, 50, 34))
    [
        d.ellipse((230 + i * 40, 600 + (i % 2) * 20, 262 + i * 40, 622 + (i % 2) * 20), outline=(90, 190, 60), width=7)
        for i in range(5)
    ]
    d.polygon([(60, 590), (660, 590), (560, 930), (160, 930)], fill=(30, 22, 26))
    d.arc((60, 420, 660, 760), 0, 180, fill=(70, 50, 56), width=10)
    d.rectangle((160, 700, 560, 730), fill=(200, 40, 30))
    [d.line((520 + i * 34, 90, 420 + i * 20, 560), fill=(90, 40, 20), width=14) for i in (0, 1)]
    im = glow(im, (360, 150), "一碗热的", font(130), (255, 250, 230), (255, 60, 0), 12)
    im = glow(im, (360, 300), "什么都不用说", font(92), (255, 235, 120), (200, 20, 0), 10)
    im = glow(im, (360, 1000), "熱い一杯 ¥120", font(78), (255, 255, 255), (255, 80, 0), 10)
    out.append(im)
    # 5 横幅 警示
    im = grad(1200, 600, (10, 26, 80), (6, 8, 22))
    d = D(im)
    [d.polygon([(x, 0), (x + 40, 0), (x + 10, 44), (x - 30, 44)], fill=(250, 200, 20)) for x in range(-40, 1300, 80)]
    [d.polygon([(x, 556), (x + 40, 556), (x + 10, 600), (x - 30, 600)], fill=(250, 200, 20)) for x in range(-40, 1300, 80)]
    im = place(im, S("lu", 0.4, 1.3, 27, -0.06, (0.2, 0.35, 1), (1, 0.2, 0.2), dict(browDown=0.3)), (-60, 10, 600, 600))
    m = grad(1200, 44, (250, 200, 20), (250, 200, 20))
    im.paste(m, (0, 556))
    im = glow(im, (800, 170), "真声违规", font(130), (255, 70, 70), (255, 0, 0), 14)
    im = glow(im, (800, 310), "公共区域请佩戴声纹面具", font(48), g=(0, 80, 255), k=1)
    im = glow(im, (800, 390), "首次罚款 ¥3,000 · 举报有奖", font(42), (255, 220, 60), (180, 90, 0), 6, k=1)
    D(im).text(
        (800, 480),
        "SECTOR 7 PD × MIYIN",
        font=font(34, "orbitron/package/900Black/Orbitron_900Black.ttf"),
        fill=(130, 170, 255),
        anchor="mm",
    )
    out.append(im)
    # 6 横幅 义肢
    im = grad(1200, 600, (0, 190, 210), (4, 24, 50))
    d = D(im)
    [d.line((x, 0, x, 600), fill=(20, 150, 180), width=1) for x in range(0, 1200, 40)]
    [d.line((0, y, 1200, y), fill=(20, 150, 180), width=1) for y in range(0, 600, 40)]
    im = place(im, S("helan", -0.6, 2.0, 30, -0.28, (0.1, 1, 1), (1, 0.3, 0.8), dict(browUp=0.2)), (560, -10, 640, 640))
    im = glow(im, (50, 150), "换一只手", font(120), g=(0, 200, 255), anchor="lm")
    im = glow(im, (50, 290), "重新开始", font(120), (255, 250, 90), (255, 120, 0), 12, "lm")
    im = glow(im, (54, 400), "义肢以旧换新 最高抵 40%", font(44), (220, 255, 255), (0, 90, 130), 6, "lm", 1)
    D(im).text(
        (54, 530),
        "CYBER ARMS OUTLET",
        font=font(40, "orbitron/package/900Black/Orbitron_900Black.ttf"),
        fill=(255, 255, 255),
        anchor="lm",
    )
    out.append(im)
    # 7 竖幅 失踪歌手纪念（被涂改的旧海报投影）
    im = grad(720, 1080, (30, 120, 190), (8, 16, 44))
    d = D(im)
    [d.line((360 + 300 * np.sin(k / 9), 0, 360 + 300 * np.sin(k / 9 + 2), 1080), fill=(50, 140, 200), width=2) for k in range(56)]
    ch = S("ting", 0.25, 1.3, 28, -0.06, (0.2, 0.8, 1), (0.5, 0.6, 1), dict(open=0.35, browUp=0.5, squint=0.4))
    im = place(im, ch, (-90, 150, 900, 900))
    im = im.crop((0, 0, 720, 1080))
    a = np.asarray(im).copy()
    a[::4] = a[::4] // 2
    rng = np.random.default_rng(2)
    for _ in range(26):
        y = rng.integers(0, 1040)
        hh = rng.integers(4, 30)
        a[y : y + hh] = np.roll(a[y : y + hh], rng.integers(-70, 70), 1)
    im = Image.fromarray(a)
    im = glow(im, (360, 120), "雨停之前", font(140), (220, 245, 255), (40, 120, 255), 16)
    im = glow(im, (360, 930), "沈听", font(150), (255, 255, 255), (0, 140, 255), 16)
    im = glow(im, (360, 1030), "2084.06.17 信号已中断", font(42), (255, 90, 90), (180, 0, 0), 8, k=1)
    out.append(im)
    os.makedirs(ROOT + "/assets/tex", exist_ok=True)
    [
        m.convert("RGB").resize((1024, 1024), Image.LANCZOS).save(f"{ROOT}/assets/tex/ad{i}.webp", quality=88, method=5)
        for i, m in enumerate(out)
    ]
    if len(sys.argv) > 1:
        W = Image.new("RGB", (1800, 1200))
        x = y = 0
        for m in out:
            t = m.copy()
            t.thumbnail((450, 600))
            W.paste(t, (x, y))
            x += 450
            x >= 1800 and (x := 0) == 0 and (y := y + 600)
        W.save(sys.argv[1])


if __name__ == "__main__":
    main()
