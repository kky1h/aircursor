"""Move restored windows directly, preserving touch for other interactions."""
import ctypes
from ctypes import wintypes as w
import math

from aircursor.tracking.fist import TouchEvent


class WindowDrag:
    TASKBARS = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
    TAP_RADIUS = 10  # physical pixels

    def __init__(self, *, native=False):
        self.native = native
        self.api = api = ctypes.WinDLL("user32", use_last_error=True)
        api.WindowFromPhysicalPoint.argtypes = [w.POINT]
        api.WindowFromPhysicalPoint.restype = w.HWND
        api.GetAncestor.argtypes = [w.HWND, w.UINT]
        api.GetAncestor.restype = w.HWND
        api.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
        api.SendMessageTimeoutW.argtypes = [
            w.HWND, w.UINT, w.WPARAM, w.LPARAM, w.UINT, w.UINT, ctypes.POINTER(ctypes.c_size_t)]
        api.SendMessageTimeoutW.restype = w.LPARAM
        api.GetWindowRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
        api.IsZoomed.argtypes = api.IsIconic.argtypes = [w.HWND]
        api.SetWindowPos.argtypes = [w.HWND, w.HWND, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, w.UINT]
        self.cancel()

    def cancel(self):
        self.pending = None
        self.window = None
        self.moved = False

    def classify_press(self, position):
        x, y = map(round, position)
        hit = self.api.WindowFromPhysicalPoint(w.POINT(x, y))
        if not hit:
            return
        root = self.api.GetAncestor(hit, 2) or hit  # GA_ROOT
        name = ctypes.create_unicode_buffer(128)
        self.api.GetClassNameW(root, name, len(name))
        if name.value in self.TASKBARS:
            self.pending = position
            return
        if self.native or self.api.IsZoomed(root) or self.api.IsIconic(root):
            return
        # Ask once at press time. Only HTCAPTION opts into direct dragging.
        # An unresponsive app, caption button or client area keeps normal touch.
        result = ctypes.c_size_t()
        point = (x & 0xffff) | ((y & 0xffff) << 16)
        if not self.api.SendMessageTimeoutW(root, 0x84, 0, point, 2, 12, ctypes.byref(result)):
            return
        rect = w.RECT()
        if result.value == 2 and self.api.GetWindowRect(root, ctypes.byref(rect)):
            self.window = root
            self.start = self.last = (x, y)
            self.offset = (rect.left - x, rect.top - y)

    def dispatch(self, event, touch):
        if event.kind == "TOUCH DOWN":
            self.cancel()
            self.classify_press(event.position)
            if self.pending is not None or self.window is not None:
                return True
        if self.window is not None:
            if event.kind == "TOUCH MOVE":
                x, y = map(round, event.position)
                if (x, y) == self.last:
                    return True
                # SWP_ASYNCWINDOWPOS | NOACTIVATE | NOZORDER | NOSIZE
                if not self.api.SetWindowPos(self.window, None, x + self.offset[0],
                                             y + self.offset[1], 0, 0, 0x4015):
                    self.cancel()
                    return False
                self.last = (x, y)
                self.moved = True
                return True
            tap = event.kind == "TOUCH UP" and not self.moved
            self.cancel()
            return touch.dispatch(TouchEvent("TOUCH TAP", self.start)) if tap else True
        if self.pending is not None:
            start = self.pending
            if event.kind == "TOUCH CANCEL":
                self.cancel()
                return True
            if math.dist(start, event.position) <= self.TAP_RADIUS:
                if event.kind == "TOUCH UP":
                    self.cancel()
                    return touch.dispatch(TouchEvent("TOUCH TAP", start))
                return True
            self.cancel()
            if not touch.dispatch(TouchEvent("TOUCH DOWN", start)):
                return False
            if event.kind == "TOUCH UP":
                if not touch.dispatch(TouchEvent("TOUCH MOVE", event.position)):
                    return False
        return touch.dispatch(event)
