"""Send a Windows right click at the virtual pointer."""

import ctypes
from ctypes import wintypes


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class Input(ctypes.Structure):
    # MOUSEINPUT is the largest member of the Windows INPUT union.
    _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]


class DesktopInput:
    def __init__(self):
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.move = user32.SetCursorPos
        self.move.argtypes = [ctypes.c_int, ctypes.c_int]
        self.move.restype = wintypes.BOOL
        self.send = user32.SendInput
        self.send.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
        self.send.restype = wintypes.UINT

    def dispatch(self, event):
        if event.kind != "RIGHT CLICK":
            raise ValueError(f"Unknown desktop action: {event.kind}")

        if not self.move(*(round(axis) for axis in event.position)):
            return False
        right_down, right_up = 0x0008, 0x0010
        sent = self._send_packet(right_down, right_up)
        if sent == 1:
            # Windows accepted only the press. Avoid leaving the button down.
            self._send_packet(right_up)
        return sent == 2

    def _send_packet(self, *flags):
        events = (Input * len(flags))(
            *(Input(0, MouseInput(dwFlags=flag)) for flag in flags)
        )
        return self.send(len(events), events, ctypes.sizeof(Input))
