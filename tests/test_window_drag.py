import unittest
from unittest.mock import Mock, patch
from aircursor.tracking.fist import TouchEvent
from aircursor.input.window_drag import WindowDrag
from aircursor.input.shell_cursor import ShellCursor


class WindowDragTests(unittest.TestCase):
    def setUp(self):
        with patch("aircursor.input.window_drag.ctypes.WinDLL"):
            self.drag = WindowDrag()
        self.touch = Mock()
        self.api = self.drag.api
        self.api.GetAncestor.return_value = 55
        self.api.IsZoomed.return_value = self.api.IsIconic.return_value = False
        self.window_class = "ApplicationFrameWindow"
        self.api.GetClassNameW.side_effect = self.read_class

    def read_class(self, window, name, size):
        name.value = self.window_class
        return len(name.value)

    def send(self, kind, pos=(100, 80)):
        return self.drag.dispatch(TouchEvent("TOUCH " + kind, pos), self.touch)

    def events(self):
        return [call.args[0] for call in self.touch.dispatch.call_args_list]

    def caption(self):
        def caption(*args):
            args[-1]._obj.value = 2
            return True
        self.api.SendMessageTimeoutW.side_effect = caption

    def test_direct_drag_preserves_grab_offset_and_skips_duplicates(self):
        self.caption()
        def rect(hwnd, out):
            out._obj.left, out._obj.top = 40, 60
            return True
        self.api.GetWindowRect.side_effect = rect
        self.send("DOWN")
        self.send("MOVE", (160, 60))
        self.send("MOVE", (160, 60))
        self.send("UP", (160, 60))
        self.api.SetWindowPos.assert_called_once_with(55, None, 100, 40, 0, 0, 0x4015)
        self.touch.dispatch.assert_not_called()
        self.assertIsNone(self.drag.window)

    def test_caption_cancel_and_tap(self):
        self.caption()
        self.send("DOWN")
        self.send("CANCEL")
        self.send("DOWN")
        self.send("UP")
        self.assertEqual(self.events(), [TouchEvent("TOUCH TAP", (100, 80))])

    def test_window_drag_delivers_native_contact_to_top_edge(self):
        self.drag.native = True
        self.send("DOWN")
        self.send("MOVE", (160, 60))
        self.send("MOVE", (200, 0))
        self.send("UP", (200, 0))
        self.api.SendMessageTimeoutW.assert_not_called()
        self.assertEqual(self.events(), [
            TouchEvent("TOUCH DOWN", (100, 80)), TouchEvent("TOUCH MOVE", (160, 60)),
            TouchEvent("TOUCH MOVE", (200, 0)), TouchEvent("TOUCH UP", (200, 0))])
        self.api.SetWindowPos.assert_not_called()

    def test_client_and_timeout_keep_normal_touch(self):
        for success in (True, False):
            self.api.SendMessageTimeoutW.return_value = success
            self.send("DOWN")
            self.assertIsNone(self.drag.window)
            self.send("UP")
        self.assertEqual(len(self.events()), 4)

    def test_taskbar_tremor_keeps_original_tap_and_cancel_never_clicks(self):
        self.window_class = "Shell_TrayWnd"
        self.send("DOWN")
        self.send("CANCEL")
        self.send("DOWN")
        for _ in range(30):
            self.send("MOVE", (103, 78))
        self.touch.dispatch.assert_not_called()
        self.send("UP", (105, 78))
        self.assertEqual(self.events(), [TouchEvent("TOUCH TAP", (100, 80))])

    def test_secondary_taskbar_drag_keeps_native_start_and_movement(self):
        self.window_class = "Shell_SecondaryTrayWnd"
        self.send("DOWN")
        self.send("MOVE", (102, 80))
        self.send("MOVE", (160, 80))
        self.send("UP", (160, 80))
        self.assertEqual(self.events(), [
            TouchEvent("TOUCH DOWN", (100, 80)), TouchEvent("TOUCH MOVE", (160, 80)),
            TouchEvent("TOUCH UP", (160, 80))])

    def test_unknown_surface_and_touch_failure(self):
        self.api.WindowFromPhysicalPoint.return_value = None
        self.touch.dispatch.return_value = False
        self.assertFalse(self.send("DOWN"))
        self.assertEqual(self.events(), [TouchEvent("TOUCH DOWN", (100, 80))])

    def test_cursor_only_follows_over_shell_hosts(self):
        with patch("aircursor.input.shell_cursor.ctypes.WinDLL"):
            cursor = ShellCursor((1920, 1080))
        cursor.user.SendInput.return_value = 0
        cursor.user.GetWindowThreadProcessId.side_effect = lambda hwnd, pid: setattr(pid._obj, "value", hwnd)
        cursor.user.GetAncestor.return_value = None
        cursor.user.WindowFromPhysicalPoint.side_effect = [1, 2, 2, 1, None]
        cursor.is_shell = Mock(side_effect=lambda pid: pid == 2)
        for x in (5, 6, 6, 7, 8):
            cursor.follow((x, 15))
        cursor.user.SetPhysicalCursorPos.assert_called_once_with(6, 15)
        cursor.user.SendInput.assert_called_once()

    def test_shell_parent_and_touch_suppressed_cursor(self):
        with patch("aircursor.input.shell_cursor.ctypes.WinDLL"):
            cursor = ShellCursor((1920, 1080))
        api = cursor.user
        api.SendInput.return_value = 1
        api.WindowFromPhysicalPoint.return_value = 1
        api.GetAncestor.return_value = 2
        api.GetWindowThreadProcessId.side_effect = lambda h, p: setattr(p._obj, "value", h)
        cursor.is_shell = Mock(side_effect=lambda pid: pid == 2)
        def suppressed(info):
            info._obj.flags = 2
            return True
        api.GetCursorInfo.side_effect = suppressed
        cursor.follow((100, 150))
        api.SetPhysicalCursorPos.assert_not_called()
        packet = api.SendInput.call_args.args[1]._obj.mouse
        self.assertEqual(packet.dwFlags, 0x8001)
        self.assertEqual((packet.dx * 1920 // 65536, packet.dy * 1080 // 65536), (100, 150))
        cursor.follow((100, 150), after_touch=True)
        self.assertEqual(api.SendInput.call_count, 2)

    def test_quick_settings_volume_child_and_exit(self):
        with patch("aircursor.input.shell_cursor.ctypes.WinDLL"):
            cursor = ShellCursor((1920, 1080))
        api = cursor.user
        api.WindowFromPhysicalPoint.side_effect = [1, 1, 3]
        api.GetAncestor.side_effect = [2, 2, 3]
        def window_class(hwnd, buf, size):
            buf.value = {1: "Slider", 2: "ControlCenterWindow", 3: "Desktop"}[hwnd]
        api.GetClassNameW.side_effect = window_class
        api.SendInput.return_value = 1
        cursor.follow((1700, 920))
        cursor.follow((1700, 920), after_touch=True)
        cursor.follow((600, 400))
        self.assertEqual(api.SendInput.call_count, 2)
        self.assertFalse(cursor.allowed)

    def test_quick_settings_hosts(self):
        with patch("aircursor.input.shell_cursor.ctypes.WinDLL"):
            cursor = ShellCursor((1920, 1080))
        for host in ("ShellHost.exe", "ShellExperienceHost.exe", "explorer.exe"):
            def query(handle, flags, path, size):
                path.value = host
                return True
            cursor.kernel.QueryFullProcessImageNameW.side_effect = query
            self.assertEqual(cursor.is_shell(123), host != "explorer.exe")

    def test_keyboard_class_works_without_process_access(self):
        with patch("aircursor.input.shell_cursor.ctypes.WinDLL"):
            cursor = ShellCursor((2560, 1440))
        api = cursor.user
        api.GetClassNameW.side_effect = lambda hwnd, buf, size: setattr(buf, "value", "IPTip_Main_Window")
        api.SendInput.return_value = 1
        cursor.follow((2559, 1439))
        api.SendInput.assert_called_once()
        api.GetWindowThreadProcessId.assert_not_called()
