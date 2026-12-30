"""Optional system cursor for Windows surfaces above the desktop overlay."""
import ctypes
from ctypes import wintypes as w
import ntpath
import time

from aircursor.input.desktop_input import Input, MouseInput


class CursorInfo(ctypes.Structure):
    _fields_ = [("size", w.DWORD), ("flags", w.DWORD),
                ("cursor", w.HANDLE), ("position", w.POINT)]


class ShellCursor:
    HOSTS = {"startmenuexperiencehost.exe", "searchhost.exe", "textinputhost.exe",
             "shellhost.exe", "shellexperiencehost.exe",
             "tabtip.exe", "osk.exe", "windowsinternal.composableshell.experiences.textinput.inputapp.exe"}
    SHELL_CLASSES = {"IPTip_Main_Window", "OSKMainClass", "ControlCenterWindow"}

    def __init__(self, display_size):
        self.display_size = display_size
        self.user = user = ctypes.WinDLL("user32")
        self.kernel = kernel = ctypes.WinDLL("kernel32")
        user.WindowFromPhysicalPoint.argtypes = [w.POINT]
        user.WindowFromPhysicalPoint.restype = w.HWND
        user.GetAncestor.argtypes = [w.HWND, w.UINT]
        user.GetAncestor.restype = w.HWND
        user.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
        user.GetWindowThreadProcessId.argtypes = [w.HWND, ctypes.POINTER(w.DWORD)]
        user.SetPhysicalCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        user.GetCursorInfo.argtypes = [ctypes.POINTER(CursorInfo)]
        user.SendInput.argtypes = [w.UINT, ctypes.POINTER(Input), ctypes.c_int]
        kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        kernel.OpenProcess.restype = w.HANDLE
        kernel.QueryFullProcessImageNameW.argtypes = [
            w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)]
        kernel.CloseHandle.argtypes = [w.HANDLE]
        self.windows = self.last = None
        self.next_check = self.next_wake = 0.0
        self.allowed = False

    def is_shell(self, pid):
        process = self.kernel.OpenProcess(0x1000, False, pid)  # limited query
        if not process:
            return False
        try:
            path = ctypes.create_unicode_buffer(1024)
            size = w.DWORD(len(path))
            if not self.kernel.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size)):
                return False
            return ntpath.basename(path.value).lower() in self.HOSTS
        finally:
            self.kernel.CloseHandle(process)

    def _mouse_move(self, point):
        # The overlay uses physical pixels on the primary display. Aim at
        # the pixel center, using only MOVE | ABSOLUTE (no mouse buttons).
        x, y = (max(0, min(65535, int((p + .5) * 65536 / size)))
                for p, size in zip(point, self.display_size))
        move = Input(0, MouseInput(x, y, 0, 0x8001, 0, 0))
        return self.user.SendInput(1, ctypes.byref(move), ctypes.sizeof(Input)) == 1

    def follow(self, position, *, after_touch=False):
        if after_touch:
            self.last = None
            self.next_wake = 0
        point = tuple(map(round, position))
        window = self.user.WindowFromPhysicalPoint(w.POINT(*point))
        root = self.user.GetAncestor(window, 2) if window else None  # GA_ROOT
        windows = (window, root)
        now = time.monotonic()
        if windows != self.windows or now >= self.next_check:
            if windows != self.windows:
                self.next_wake = 0
            self.windows = windows
            self.next_check = now + .5
            self.allowed = False
            for hwnd in dict.fromkeys(windows):
                pid = w.DWORD()
                if hwnd:
                    name = ctypes.create_unicode_buffer(128)
                    self.user.GetClassNameW(hwnd, name, len(name))
                    if name.value in self.SHELL_CLASSES:
                        self.allowed = True
                        break
                    self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value and self.is_shell(pid.value):
                    self.allowed = True
                    break
        if not self.allowed:
            self.last = None
            return
        # A touch can suppress the arrow without changing its coordinates.
        # Recheck stationary positions too, including after a keyboard tap.
        wake = self.last is None
        if now >= self.next_wake:
            self.next_wake = now + .10
            info = CursorInfo(ctypes.sizeof(CursorInfo))
            if self.user.GetCursorInfo(ctypes.byref(info)):
                wake = wake or not (info.flags & 1) or (info.position.x, info.position.y) != point
        if wake or self.last != point:
            if self._mouse_move(point) or self.user.SetPhysicalCursorPos(*point):
                self.last = point
