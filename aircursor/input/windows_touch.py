"""One native Windows touchscreen contact controlled by hand gestures."""

import ctypes
import math
import time
from ctypes import wintypes


PT_TOUCH = 2
TOUCH_FEEDBACK_NONE = 3
IN_RANGE = 0x00000002
IN_CONTACT = 0x00000004
CANCELED = 0x00008000
DOWN = 0x00010000
UPDATE = 0x00020000
UP = 0x00040000
ERROR_NOT_READY = 21
ERROR_INVALID_PARAMETER = 87


class PointerInfo(ctypes.Structure):
    # Win32 POINTER_INFO, including the fields filled in by Windows.
    _fields_ = [
        ("pointerType", wintypes.UINT),
        ("pointerId", wintypes.UINT),
        ("frameId", wintypes.UINT),
        ("pointerFlags", wintypes.DWORD),
        ("sourceDevice", wintypes.HANDLE),
        ("hwndTarget", wintypes.HWND),
        ("ptPixelLocation", wintypes.POINT),
        ("ptHimetricLocation", wintypes.POINT),
        ("ptPixelLocationRaw", wintypes.POINT),
        ("ptHimetricLocationRaw", wintypes.POINT),
        ("dwTime", wintypes.DWORD),
        ("historyCount", wintypes.UINT),
        ("InputData", ctypes.c_int32),
        ("dwKeyStates", wintypes.DWORD),
        ("PerformanceCount", ctypes.c_uint64),
        ("ButtonChangeType", ctypes.c_int32),
    ]


class PointerTouchInfo(ctypes.Structure):
    _fields_ = [
        ("pointerInfo", PointerInfo),
        ("touchFlags", wintypes.UINT),
        ("touchMask", wintypes.UINT),
        ("rcContact", wintypes.RECT),
        ("rcContactRaw", wintypes.RECT),
        ("orientation", wintypes.UINT),
        ("pressure", wintypes.UINT),
    ]


class NativeTouch:
    """Translate touch events without positioning the desktop mouse cursor."""

    def __init__(self):
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        initialize = user32.InitializeTouchInjection
        initialize.argtypes = [wintypes.UINT, wintypes.DWORD]
        initialize.restype = wintypes.BOOL
        self._inject = user32.InjectTouchInput
        self._inject.argtypes = [wintypes.UINT, ctypes.POINTER(PointerTouchInfo)]
        self._inject.restype = wintypes.BOOL
        if not initialize(1, TOUCH_FEEDBACK_NONE):
            raise ctypes.WinError(ctypes.get_last_error())
        self._contact = None
        self.last_error = 0

    @property
    def has_contact(self):
        return self._contact is not None

    def dispatch(self, event):
        kind = event.kind
        if kind == "TOUCH CANCEL":
            return self.close()
        if kind == "TOUCH UP":
            if not self.has_contact:
                return False
            if self._end_contact(UP):
                return True
            self._cancel_after_failure()
            return False
        if kind not in ("TOUCH TAP", "TOUCH DOWN", "TOUCH MOVE"):
            raise ValueError(f"Unknown touch action: {kind}")

        if not all(math.isfinite(axis) for axis in event.position):
            self.close()
            return False
        position = tuple(round(axis) for axis in event.position)
        if kind == "TOUCH MOVE":
            if not self.has_contact:
                return False
            if not self._send_frame(position, UPDATE | IN_RANGE | IN_CONTACT):
                self._cancel_after_failure()
                return False
            # Send even stationary updates so Windows keeps the contact alive.
            self._contact = position
            return True

        if self.has_contact and not self.close():
            return False
        if not self._send_frame(position, DOWN | IN_RANGE | IN_CONTACT):
            return False
        self._contact = position
        if kind == "TOUCH TAP" and not self._end_contact(UP):
            self._cancel_after_failure()
            return False
        return True

    def close(self):
        """Cancel any active touch before switching hands or stopping tracking."""
        if self._contact is None:
            return True
        success = self._end_contact(UP | CANCELED)
        if not success and self.last_error == ERROR_INVALID_PARAMETER:
            # Windows may drop a contact after a display change. Start the next drag fresh.
            self._contact = None
        return success

    def _end_contact(self, flags):
        # Windows requires UP to use the last successfully injected pixel.
        if not self._send_frame(self._contact, flags):
            return False
        self._contact = None
        return True

    def _cancel_after_failure(self):
        error = self.last_error
        self.close()
        self.last_error = error

    def _send_frame(self, position, flags):
        contact = PointerTouchInfo()
        contact.pointerInfo.pointerType = PT_TOUCH
        contact.pointerInfo.pointerId = 0
        contact.pointerInfo.pointerFlags = flags
        contact.pointerInfo.ptPixelLocation = wintypes.POINT(*position)
        # Let Windows timestamp each frame. Retry if a quick tap gets duplicate timestamps.
        for attempt in range(4):
            ctypes.set_last_error(0)
            if self._inject(1, ctypes.byref(contact)):
                self.last_error = 0
                return True
            self.last_error = ctypes.get_last_error()
            if self.last_error != ERROR_NOT_READY or attempt == 3:
                break
            time.sleep(0.001)
        return False
