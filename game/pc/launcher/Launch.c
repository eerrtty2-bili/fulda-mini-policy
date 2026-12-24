#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

static WCHAR folder[32768];
static WCHAR application[32768];
static WCHAR command[32768];

static int fail(const WCHAR* message)
{
    MessageBoxW(NULL, message, L"静默走廊 · 无法启动", MB_OK | MB_ICONWARNING);
    return 2;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR arguments, int show)
{
    STARTUPINFOW startup = { sizeof(startup) };
    PROCESS_INFORMATION process = { 0 };
    DWORD length = GetModuleFileNameW(NULL, folder, ARRAYSIZE(folder));
    if (length == 0 || length >= ARRAYSIZE(folder))
        return fail(L"无法识别游戏目录。请从发行版文件夹打开「静默走廊.exe」。");

    WCHAR* lastSlash = wcsrchr(folder, L'\\');
    if (lastSlash == NULL)
        return fail(L"无法识别游戏目录。");
    *lastSlash = L'\0';

    if (swprintf_s(application, ARRAYSIZE(application), L"%s\\程序\\SilentCorridor.exe", folder) < 0 ||
        swprintf_s(command, ARRAYSIZE(command), L"\"%s\" %s", application, arguments) < 0)
        return fail(L"游戏目录或启动参数过长。");

    if (!CreateProcessW(application, command, NULL, NULL, FALSE, 0, NULL, folder, &startup, &process))
        return fail(L"无法打开「程序\\SilentCorridor.exe」。请将「程序」和「数据」与启动文件放在同一目录。");

    CloseHandle(process.hThread);
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exitCode = 1;
    GetExitCodeProcess(process.hProcess, &exitCode);
    CloseHandle(process.hProcess);
    return (int)exitCode;
}
