"""《失声区 / VOICELESS DISTRICT》启动入口：窗口、输入、主循环。
用法：python main.py [--size 1600x900] [--fullscreen] [--quality 自动|低|中|高|极致] [--no-audio]"""

import argparse, os, sys, time, traceback, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
KEYS = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "return": "return",
    "enter": "return",
    "space": "space",
    "escape": "escape",
    "tab": "tab",
}


def fail(msg):
    """出错时落盘日志并弹窗，避免双击运行时窗口一闪而过"""
    d = os.path.join(ROOT, "saves")
    p = os.path.join(d, "crash.log")
    try:
        os.makedirs(d, exist_ok=True)
        open(p, "a", encoding="utf-8").write(time.strftime("%F %T\n") + msg + "\n")
    except OSError:
        pass
    print(msg, file=sys.stderr)
    try:
        import pygame

        pygame.display.message_box("失声区", msg[-900:] + f"\n\n日志：{p}", message_type="error")
    except Exception:
        pass


def loading(ctx, cv, size, logo=0.0):
    """加载画面回调：把进度实时画到窗口"""
    import pygame
    from engine.ui.canvas import CYAN, YEL, WHITE

    def f(text, k):
        pygame.event.pump()
        fb = ctx.detect_framebuffer()
        fb.use()
        fb.viewport = (0, 0, *size)
        fb.clear(0.008, 0.012, 0.02, 1)
        cv.begin(size, time.time() % 1000, None, 0.0)
        y = cv.H * 0.5
        cv.text(cv.W / 2, y - 60, "失声区", 84, WHITE, 1, "s", 0.5, 26)
        cv.text(cv.W / 2, y - 6, "VOICELESS DISTRICT", 24, CYAN, 0.9, "o", 0.5, 10)
        cv.rect(cv.W / 2 - 300, y + 60, 600, 3, CYAN, 0.18)
        cv.rect(cv.W / 2 - 300, y + 60, 600 * k, 3, YEL, 1)
        cv.text(cv.W / 2, y + 102, text, 20, CYAN, 0.8, "r", 0.5)
        cv.flush()
        pygame.display.flip()

    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--quality", choices=["自动", "低", "中", "高", "极致"])
    ap.add_argument("--no-audio", action="store_true")
    A = ap.parse_args()
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")  # Windows 高分屏按真实像素开窗，避免被系统放大发糊
    import pygame, moderngl
    from game.things import Store

    pygame.mixer.pre_init(44100, -16, 2, 1024)
    pygame.display.init()
    store = Store()
    S = store.settings
    if A.quality:
        S["quality"] = A.quality
    if A.fullscreen:
        S["fullscreen"] = True
    desk = pygame.display.get_desktop_sizes()[0]
    win_size = lambda: (
        tuple(map(int, A.size.split("x")))
        if A.size
        else (
            (min(1600, int(desk[0] * 0.85)), min(900, int(desk[1] * 0.85)))
            if S["resolution"] == "窗口"
            else tuple(map(int, S["resolution"].split("x")))
        )
    )
    for k, v in (
        (pygame.GL_CONTEXT_MAJOR_VERSION, 3),
        (pygame.GL_CONTEXT_MINOR_VERSION, 3),
        (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
        (pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, 1),
        (pygame.GL_DEPTH_SIZE, 0),
    ):
        pygame.display.gl_set_attribute(k, v)
    pygame.display.set_caption("失声区 / VOICELESS DISTRICT")
    ic = os.path.join(ROOT, "assets", "icon.png")
    os.path.exists(ic) and pygame.display.set_icon(pygame.image.load(ic))
    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
    vs = bool(S["vsync"])
    try:
        pygame.display.set_mode(win_size(), flags, vsync=int(vs))
    except pygame.error:  # 部分驱动不提供垂直同步，退回自由刷新
        if not vs:
            raise
        vs = False
        pygame.display.set_mode(win_size(), flags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = pygame.Window.from_display_module()
    W.minimum_size = (960, 540)
    pygame.key.stop_text_input()  # 关掉文字输入，防止中文输入法截走 WASD
    if S["fullscreen"]:
        W.set_fullscreen(True)
    pygame.event.pump()
    ctx = moderngl.create_context(require=330)
    size = pygame.display.get_window_size()
    from engine.ui.canvas import Canvas

    cv = Canvas(ctx)
    prog = loading(ctx, cv, size)
    prog("启动", 0.0)
    audio = None
    if not A.no_audio:
        try:
            pygame.mixer.init()
            from engine.audio.audio import Audio, PgMix
            from game.app import city_sounds

            audio = Audio(PgMix(), *city_sounds())
        except pygame.error as e:
            print("没有可用的声音设备，静音运行：", e)
    from game.app import Game, Inp, TIERS

    g = Game(ctx, size, store, audio, ctx.detect_framebuffer(), None, progress=prog, canvas=cv)
    g.audio.volumes(S)

    def on_window(k):
        if k == "fullscreen":
            W.set_fullscreen(True) if S["fullscreen"] else W.set_windowed()
        if k == "resolution" and not S["fullscreen"]:
            A.size = None
            W.size = win_size()
            W.position = pygame.WINDOWPOS_CENTERED
        if k == "vsync":
            g.hud.toast("垂直同步", "重新启动游戏后生效", "")

    g.on_window = on_window
    held, mouse, down, cap, clk = {}, (0, 0), False, None, pygame.time.Clock()
    timer = ctx.query(time=True)
    bench = []
    tl = time.perf_counter()
    while g.running:
        keys, dx, dy, moved, click, wheel = set(), 0, 0, False, False, 0
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                g.quit()
            elif e.type == pygame.KEYDOWN:
                n = pygame.key.name(e.key)
                held[e.key] = True
                if n == "f11" or (n == "return" and e.mod & pygame.KMOD_ALT):
                    g.apply_setting("fullscreen", not S["fullscreen"])
                else:
                    keys.add(KEYS.get(n, n.strip("[]")))
            elif e.type == pygame.KEYUP:
                held.pop(e.key, None)
            elif e.type == pygame.MOUSEMOTION:
                mouse = e.pos
                dx += e.rel[0]
                dy += e.rel[1]
                moved = True
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                click = down = True
                mouse = e.pos if not cap else mouse
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                down = False
            elif e.type == pygame.MOUSEWHEEL:
                wheel += e.y
            elif e.type == pygame.WINDOWFOCUSLOST:
                held.clear()
                down = False
                if g.mode == "play" and not g.menus.stack and not g.reader:
                    g.menus.open("pause")
        ns = pygame.display.get_window_size()
        if ns != size and min(ns) > 0:
            size = ns
            g.target = ctx.detect_framebuffer()
            g.resize(size)
        want = (
            g.mode == "play" and not g.menus.stack and not g.reader and pygame.key.get_focused()
        )  # 行走时捕获鼠标，菜单与对话时释放
        if want != cap:
            cap = want
            pygame.mouse.set_relative_mode(cap)
            pygame.mouse.get_rel()
            dx = dy = 0
        K = pygame
        h = lambda *k: any(q in held for q in k)
        inp = Inp(
            h(K.K_d, K.K_RIGHT) - h(K.K_a, K.K_LEFT),
            h(K.K_w, K.K_UP) - h(K.K_s, K.K_DOWN),
            h(K.K_LSHIFT, K.K_RSHIFT),
            dx if cap else 0,
            dy if cap else 0,
            keys,
            mouse,
            moved,
            click,
            down,
            wheel,
        )
        now = time.perf_counter()
        real = now - tl
        tl = now
        g.step(min(real, 0.1), inp)
        if g.auto_q and len(bench) < 50:  # 首屏用显卡计时器估算余量，足够时升到最高档
            with timer:
                g.draw(ctx.detect_framebuffer())
            bench.append(timer.elapsed / 1e6)
            if len(bench) == 50 and sorted(bench)[25] < 4.5 and g.r.qname == "高":
                g.r.set_quality("极致")
        else:
            g.draw(ctx.detect_framebuffer())
            g.adapt(real)
        pygame.display.flip()
        clk.tick(0 if vs else 240)
    pygame.mouse.set_relative_mode(False)
    g.audio.close()
    pygame.quit()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        t = traceback.format_exc()
        fail("显卡或驱动不支持 OpenGL 3.3，请更新显卡驱动。\n" + t if "OpenGL" in str(e) or "context" in str(e) else t)
        sys.exit(1)
