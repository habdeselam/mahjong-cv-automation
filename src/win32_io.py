"""Platform-guarded Win32 window inspection, SendInput dispatch, and DPI helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import sys
import time

from .config import CORNER_FAILSAFE_PX

IS_WINDOWS = sys.platform == "win32"


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int
    pid: int
    dpi: int
    is_iconic: bool
    target_elevated: bool | None


if IS_WINDOWS:
    from ctypes import wintypes

    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    TOKEN_QUERY = 0x0008
    TOKEN_ELEVATION = 20
    ERROR_ACCESS_DENIED = 5
    SW_RESTORE = 9

    SM_XVIRTUALSCREEN = 76
    SM_YVIRTUALSCREEN = 77
    SM_CXVIRTUALSCREEN = 78
    SM_CYVIRTUALSCREEN = 79

    INPUT_MOUSE = 0
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_VIRTUALDESK = 0x4000
    MOUSEEVENTF_ABSOLUTE = 0x8000

    VK_ESCAPE = 0x1B
    VK_MENU = 0x12
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002

    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("_union",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("_union", _INPUT_UNION),
        ]

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
    user32.SetProcessDPIAware.argtypes = []
    user32.SetProcessDPIAware.restype = wintypes.BOOL
    user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.GetDpiForWindow.argtypes = [wintypes.HWND]
    user32.GetDpiForWindow.restype = wintypes.UINT
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = wintypes.SHORT
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ULONG_PTR]
    user32.keybd_event.restype = None

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL

    shell32.ShellExecuteW.argtypes = [
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    ]
    shell32.ShellExecuteW.restype = wintypes.HINSTANCE
else:
    INPUT = None  # type: ignore[assignment]


def enable_dpi_awareness() -> bool:
    """Enable Per-Monitor V2 DPI awareness on Windows for accurate physical coordinates."""
    if not IS_WINDOWS:
        return False
    try:
        if user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return True
    except Exception:
        pass
    try:
        shcore = ctypes.WinDLL("shcore")
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        if shcore.SetProcessDpiAwareness(2) == 0:
            return True
    except Exception:
        pass
    try:
        return bool(user32.SetProcessDPIAware())
    except Exception:
        return False


def _token_elevated(proc_handle) -> tuple[bool | None, str]:
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(proc_handle, TOKEN_QUERY, ctypes.byref(token)):
        err = ctypes.get_last_error()
        if err == ERROR_ACCESS_DENIED:
            return None, "access_denied"
        return None, f"err_{err}"
    try:
        elev = wintypes.DWORD(0)
        ret_len = wintypes.DWORD(0)
        if not advapi32.GetTokenInformation(
            token, TOKEN_ELEVATION, ctypes.byref(elev), ctypes.sizeof(elev), ctypes.byref(ret_len)
        ):
            return None, f"err_{ctypes.get_last_error()}"
        return bool(elev.value), "ok"
    finally:
        kernel32.CloseHandle(token)


def is_current_process_elevated() -> bool:
    """Return True if running with elevated privileges on Windows."""
    if not IS_WINDOWS:
        return False
    elev, _ = _token_elevated(kernel32.GetCurrentProcess())
    return bool(elev)


def check_pid_elevated(pid: int) -> tuple[bool | None, str]:
    """Check whether `pid` is elevated; returns (None, 'access_denied') under UIPI."""
    if not IS_WINDOWS:
        return False, "non_windows"
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        err = ctypes.get_last_error()
        if err == ERROR_ACCESS_DENIED:
            return None, "access_denied"
        return None, f"err_{err}"
    try:
        return _token_elevated(handle)
    finally:
        kernel32.CloseHandle(handle)


def relaunch_as_admin(script_path: str) -> bool:
    """Relaunch `script_path` with a UAC elevation prompt on Windows."""
    if not IS_WINDOWS:
        return False
    abs_path = os.path.abspath(script_path)
    work_dir = os.path.dirname(abs_path)
    ret = shell32.ShellExecuteW(None, "runas", sys.executable, f'"{abs_path}"', work_dir, 1)
    return int(ret) > 32


def _get_window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def find_target_window(keywords: tuple[str, ...] | list[str] = ()) -> WindowInfo | None:
    """Find the largest visible window matching any user-supplied title keyword.

    Returns None immediately when no keywords are configured so no title is hardcoded.
    """
    if not IS_WINDOWS or not keywords:
        return None

    lower_kws = tuple(str(k).strip().lower() for k in keywords if str(k).strip())
    if not lower_kws:
        return None

    candidates: list[WindowInfo] = []

    @WNDENUMPROC
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        title = _get_window_title(hwnd)
        if not title:
            return True
        low = title.lower()
        if not any(k in low for k in lower_kws):
            return True

        iconic = bool(user32.IsIconic(hwnd))
        cli_rect = wintypes.RECT()
        pt = wintypes.POINT(0, 0)
        if (
            not iconic
            and user32.GetClientRect(hwnd, ctypes.byref(cli_rect))
            and user32.ClientToScreen(hwnd, ctypes.byref(pt))
        ):
            left = int(pt.x)
            top = int(pt.y)
            width = int(cli_rect.right - cli_rect.left)
            height = int(cli_rect.bottom - cli_rect.top)
        else:
            w_rect = wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(w_rect)):
                left = int(w_rect.left)
                top = int(w_rect.top)
                width = int(w_rect.right - w_rect.left)
                height = int(w_rect.bottom - w_rect.top)
            else:
                left = top = width = height = 0

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        elev, _ = check_pid_elevated(int(pid.value))
        try:
            dpi = int(user32.GetDpiForWindow(hwnd))
        except Exception:
            dpi = 96

        candidates.append(
            WindowInfo(
                hwnd=int(hwnd),
                title=title,
                left=left,
                top=top,
                width=max(0, width),
                height=max(0, height),
                pid=int(pid.value),
                dpi=dpi,
                is_iconic=iconic,
                target_elevated=elev,
            )
        )
        return True

    user32.EnumWindows(_enum_cb, 0)
    if not candidates:
        return None
    return max(candidates, key=lambda c: c.width * c.height)


def bring_to_front(hwnd: int) -> bool:
    """Restore (if minimized) and focus the target window without throwing."""
    if not IS_WINDOWS:
        return False
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
            time.sleep(0.12)
        if user32.GetForegroundWindow() == hwnd:
            return True
        if user32.SetForegroundWindow(hwnd):
            return True

        fg_hwnd = user32.GetForegroundWindow()
        cur_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        attached = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY, 0)
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return user32.GetForegroundWindow() == hwnd
    except Exception:
        return False


def _screen_to_abs(x: int, y: int) -> tuple[int, int]:
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    nx = int(((float(x) - vx + 0.5) * 65536.0) / vw)
    ny = int(((float(y) - vy + 0.5) * 65536.0) / vh)
    return max(0, min(65535, nx)), max(0, min(65535, ny))


def get_cursor_pos() -> tuple[int, int] | None:
    """Return current physical cursor position (x, y), or None if unavailable."""
    if not IS_WINDOWS:
        return None
    pt = wintypes.POINT()
    if user32.GetCursorPos(ctypes.byref(pt)):
        return int(pt.x), int(pt.y)
    return None


def safe_mouse_up() -> None:
    """Best-effort release of the left mouse button so it is never stuck down."""
    if not IS_WINDOWS:
        return
    try:
        up = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTUP,
                time=0,
                dwExtraInfo=0,
            ),
        )
        user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))
    except Exception:
        pass


def send_mouse_move(x: int, y: int) -> bool:
    """Move cursor to virtual-screen coordinates (x, y) via Win32 SendInput."""
    if not IS_WINDOWS:
        return False
    dx, dy = _screen_to_abs(x, y)
    inp = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            time=0,
            dwExtraInfo=0,
        ),
    )
    return user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)) == 1


def send_mouse_click(x: int, y: int, hold_ms: int = 18) -> bool:
    """Move to (x, y), press left button, hold briefly, and always release safely."""
    if not IS_WINDOWS:
        return False
    if not send_mouse_move(x, y):
        return False
    time.sleep(0.005)

    dx, dy = _screen_to_abs(x, y)
    flags_base = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    down = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=0,
            dwFlags=MOUSEEVENTF_LEFTDOWN | flags_base,
            time=0,
            dwExtraInfo=0,
        ),
    )
    up = INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=0,
            dwFlags=MOUSEEVENTF_LEFTUP | flags_base,
            time=0,
            dwExtraInfo=0,
        ),
    )
    try:
        if user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT)) != 1:
            return False
        time.sleep(max(0.008, hold_ms / 1000.0))
        return user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT)) == 1
    finally:
        safe_mouse_up()


def is_corner_failsafe_triggered(threshold_px: int = CORNER_FAILSAFE_PX) -> bool:
    """Return True if the pointer sits inside any of the 4 virtual-screen corners."""
    if not IS_WINDOWS:
        return False
    pos = get_cursor_pos()
    if pos is None:
        return False
    px, py = pos
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
    near_left = px < vx + threshold_px
    near_right = px >= vx + vw - threshold_px
    near_top = py < vy + threshold_px
    near_bottom = py >= vy + vh - threshold_px
    return (near_left or near_right) and (near_top or near_bottom)


def is_esc_down() -> bool:
    """Return True if Escape is held or cursor sits in a virtual-screen corner."""
    if not IS_WINDOWS:
        return False
    if user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000:
        return True
    return is_corner_failsafe_triggered()
