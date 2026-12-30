import ctypes
import unittest
from unittest.mock import Mock

from aircursor.input.desktop_input import DesktopInput, Input
from aircursor.tracking.fist import TouchEvent


class DesktopInputTests(unittest.TestCase):
    def setUp(self):
        self.desktop = DesktopInput.__new__(DesktopInput)
        self.desktop.move = Mock(return_value=True)
        self.desktop.send = Mock(return_value=2)
        self.click = TouchEvent("RIGHT CLICK", (20, 30))

    def test_right_click_at_pointer(self):
        self.assertTrue(self.desktop.dispatch(self.click))
        self.desktop.move.assert_called_once_with(20, 30)
        count, events, size = self.desktop.send.call_args.args
        self.assertEqual(count, 2)
        self.assertEqual(size, 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
        self.assertEqual(size, ctypes.sizeof(Input))
        self.assertEqual([e.mouse.dwFlags for e in events], [8, 16])

    def test_failed_move_skips_click(self):
        self.desktop.move.return_value = False
        self.assertFalse(self.desktop.dispatch(self.click))
        self.desktop.send.assert_not_called()

    def test_partial_click_retries_only_release(self):
        self.desktop.send.side_effect = [1, 1]
        self.assertFalse(self.desktop.dispatch(self.click))
        count, events, _ = self.desktop.send.call_args.args
        self.assertEqual(count, 1)
        self.assertEqual(events[0].mouse.dwFlags, 16)
