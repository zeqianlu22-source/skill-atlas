"""打包发行版。用法：python tools/build_release.py source|windows 输出目录 [--nupkg python.nupkg --wheels 轮子目录 --keep 只组装目录不压缩]
source 只需标准库；windows 需要 NuGet 的 python 3.12 包、cp312-win_amd64 轮子和 mingw-w64（x86_64-w64-mingw32-gcc）。"""

import argparse, glob, os, shutil, subprocess, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = ("main.py", "requirements.txt", "README.md", "engine", "game", "assets", "docs", "tools", "tests")
SKIP_LIB = ("site-packages", "ensurepip", "venv", "pydoc_data", "lib2to3", "msilib", "idlelib", "tkinter", "turtledemo", "test")
SKIP_DLL = (
    "sqlite3",
    "_sqlite3",
    "libssl",
    "_ssl",
    "libcrypto",
    "_hashlib",
    "tcl",
    "tk",
    "_tkinter",
    "python.cat",
    "_test",
    "_msi",
    "winsound",
)


def copy(dst, names):
    for n in names:
        a, b = os.path.join(ROOT, n), os.path.join(dst, n)
        if os.path.isdir(a):
            shutil.copytree(a, b, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif os.path.exists(a):
            shutil.copy2(a, b)


def pack(folder, out):
    """已压缩的格式直接存储，其余 deflate；所有条目放在同一个顶层文件夹里"""
    top = os.path.dirname(folder)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for d, _, fs in sorted(os.walk(folder)):
            for f in sorted(fs):
                p = os.path.join(d, f)
                z.write(
                    p,
                    os.path.relpath(p, top),
                    zipfile.ZIP_STORED if f.endswith((".ogg", ".webp", ".npz", ".png", ".jpg")) else None,
                )
    print(out, round(os.path.getsize(out) / 1e6, 1), "MB")


def windows(dst, nupkg, wheels, tmp):
    rt = os.path.join(dst, "runtime")
    with zipfile.ZipFile(nupkg) as z:
        for i in z.infolist():
            n = i.filename.split("/")
            if (
                n[0] != "tools"
                or i.is_dir()
                or n[1] in ("include", "libs")
                or n[1] == "Lib"
                and n[2] in SKIP_LIB
                or n[1] == "DLLs"
                and n[2].startswith(SKIP_DLL)
            ):
                continue
            p = os.path.join(rt, *n[1:])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(z.read(i))
    sp = os.path.join(rt, "Lib", "site-packages")
    for w in sorted(glob.glob(wheels + "/*.whl")):
        with zipfile.ZipFile(w) as z:
            for i in z.infolist():
                n = i.filename.split("/")
                if (
                    i.is_dir()
                    or i.filename.endswith((".pyi", ".lib", ".a"))
                    or ".data" in n[0]
                    or n[0] == "pygame"
                    and n[1] in ("tests", "docs", "examples")
                    or n[0] == "numpy"
                    and (n[1] in ("f2py", "typing") or "tests" in n)
                ):
                    continue
                p = os.path.join(sp, *n)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, "wb").write(z.read(i))
    W = os.path.join(ROOT, "tools", "windows")
    o = os.path.join(tmp, "launcher.o")
    cc = "x86_64-w64-mingw32-"
    subprocess.run([cc + "windres", "-c", "65001", "launcher.rc", o], cwd=W, check=True)
    subprocess.run(
        [cc + "gcc", "-municode", "-mwindows", "-O2", "-s", "launcher.c", o, "-o", os.path.join(dst, "VoicelessDistrict.exe")],
        cwd=W,
        check=True,
    )
    os.remove(o)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("kind", choices=["source", "windows"])
    a.add_argument("out")
    a.add_argument("--nupkg")
    a.add_argument("--wheels")
    a.add_argument("--keep", action="store_true")
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = "voiceless-district" if a.kind == "source" else "VoicelessDistrict-Windows"
    dst = os.path.join(os.path.abspath(a.out), name)
    if os.path.exists(dst):
        raise SystemExit("目标文件夹已存在：" + dst)
    os.makedirs(dst)
    copy(dst, SRC if a.kind == "source" else SRC[:-2])
    if a.kind == "windows":
        windows(dst, a.nupkg, a.wheels, a.out)
    a.keep or pack(dst, dst + ".zip")
