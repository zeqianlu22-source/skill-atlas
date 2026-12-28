/* Windows 启动器：在本进程内加载 runtime\python312.dll 运行 main.py。
   这样任务管理器里显示的是游戏自身，下面两个导出符号也能让双显卡笔记本选用独立显卡。 */
#include <windows.h>
#include <wchar.h>

__declspec(dllexport) DWORD NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;

typedef int (*py_main_t)(int, wchar_t **);
typedef void (*py_home_t)(const wchar_t *);

static int fail(const wchar_t *m) { MessageBoxW(NULL, m, L"失声区", MB_ICONERROR | MB_OK); return 1; }

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, LPWSTR cmd, int show) {
    static wchar_t root[4096], home[4200], dll[4300], script[4300], *argv[40];
    GetModuleFileNameW(NULL, root, 4096); *wcsrchr(root, L'\\') = 0;
    swprintf(home, 4200, L"%ls\\runtime", root); swprintf(dll, 4300, L"%ls\\python312.dll", home); swprintf(script, 4300, L"%ls\\main.py", root);
    HMODULE py = LoadLibraryExW(dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!py) return fail(L"找不到 runtime 文件夹。请先把压缩包完整解压到一个文件夹，再运行本程序。");
    py_home_t set_home = (py_home_t)(void *)GetProcAddress(py, "Py_SetPythonHome"); py_main_t run = (py_main_t)(void *)GetProcAddress(py, "Py_Main");
    if (!set_home || !run) return fail(L"runtime 文件夹不完整，请重新解压。");
    SetCurrentDirectoryW(root); set_home(home);
    int n = 0; argv[n++] = __wargv[0]; argv[n++] = L"-I"; argv[n++] = L"-X"; argv[n++] = L"utf8"; argv[n++] = script;
    for (int i = 1; i < __argc && n < 39; i++) argv[n++] = __wargv[i];
    return run(n, argv);
}
