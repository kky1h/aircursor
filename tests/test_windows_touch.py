import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aircursor.input.windows_touch import (
    CANCELED,
    DOWN,
    ERROR_NOT_READY,
    IN_CONTACT,
    IN_RANGE,
    PT_TOUCH,
    TOUCH_FEEDBACK_NONE,
    UP,
    UPDATE,
    NativeTouch,
    PointerInfo,
    PointerTouchInfo,
)


class NativeTouchTests(unittest.TestCase):
    def setUp(self):
        self.frames = []
        self.errors = []
        user32 = SimpleNamespace(
            InitializeTouchInjection=Mock(return_value=True),
            InjectTouchInput=Mock(side_effect=self.record_frame),
        )
        with patch("aircursor.input.windows_touch.ctypes.WinDLL", return_value=user32):
            self.touch = NativeTouch()
        user32.InitializeTouchInjection.assert_called_once_with(1, TOUCH_FEEDBACK_NONE)

    def record_frame(self, count, pointer):
        self.assertEqual(count, 1)
        info = ctypes.cast(pointer, ctypes.POINTER(PointerTouchInfo)).contents.pointerInfo
        self.assertEqual(info.pointerType, PT_TOUCH)
        self.assertEqual(info.pointerId, 0)
        self.assertEqual(info.dwTime, 0)
        self.assertEqual(info.PerformanceCount, 0)
        self.frames.append((info.pointerFlags, info.ptPixelLocation.x, info.ptPixelLocation.y))
        error = self.errors.pop(0) if self.errors else 0
        ctypes.set_last_error(error)
        return not error

    def send(self, kind, position=(50, 70)):
        return self.touch.dispatch(SimpleNamespace(kind=kind, position=position))

    def test_matches_native_layout_on_64_bit_windows(self):
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(PointerInfo.ptPixelLocation.offset, 32)
            self.assertEqual(PointerInfo.PerformanceCount.offset, 80)
            self.assertEqual(ctypes.sizeof(PointerInfo), 96)
            self.assertEqual(ctypes.sizeof(PointerTouchInfo), 144)

    def test_tap_retries_a_too_early_up_at_the_same_pixel(self):
        self.errors = [0, ERROR_NOT_READY, 0]
        self.assertTrue(self.send("TOUCH TAP", (50.6, 70)))
        self.assertEqual(self.frames, [
            (DOWN | IN_RANGE | IN_CONTACT, 51, 70),
            (UP, 51, 70),
            (UP, 51, 70),
        ])
        self.assertFalse(self.touch.has_contact)

    def test_drag_updates_even_without_motion_and_ends_at_last_injected_pixel(self):
        self.assertTrue(self.send("TOUCH DOWN"))
        self.assertTrue(self.send("TOUCH MOVE"))
        self.assertTrue(self.send("TOUCH MOVE", (90, 100)))
        self.assertTrue(self.send("TOUCH UP", (95, 102)))
        self.assertEqual(self.frames, [
            (DOWN | IN_RANGE | IN_CONTACT, 50, 70),
            (UPDATE | IN_RANGE | IN_CONTACT, 50, 70),
            (UPDATE | IN_RANGE | IN_CONTACT, 90, 100),
            (UP, 90, 100),
        ])
        self.assertFalse(self.touch.has_contact)

    def test_move_failure_cancels_at_last_good_pixel(self):
        self.errors = [0, 5, 0]  # DOWN succeeds; UPDATE is rejected.
        self.assertTrue(self.send("TOUCH DOWN"))
        self.assertFalse(self.send("TOUCH MOVE", (55, 75)))
        self.assertEqual(self.frames[-1], (UP | CANCELED, 50, 70))
        self.assertEqual(self.touch.last_error, 5)
        self.assertFalse(self.touch.has_contact)
        self.assertFalse(self.send("TOUCH MOVE"))

    def test_cancel_releases_contact_and_cleanup_is_idempotent(self):
        self.assertTrue(self.send("TOUCH DOWN"))
        self.assertTrue(self.send("TOUCH CANCEL", (0, 0)))
        self.assertTrue(self.touch.close())
        self.assertEqual(self.frames, [
            (DOWN | IN_RANGE | IN_CONTACT, 50, 70),
            (UP | CANCELED, 50, 70),
        ])
