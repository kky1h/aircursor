import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aircursor.ui.debug_ui import Controls, draw_debug_view, MAX_SCROLL
from aircursor.tracking.joystick import Joystick
from aircursor.tracking.gestures import get_active_action


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.controls = Controls()
        self.joystick = Joystick(1920, 1080, hybrid=True)

    def render(self, shape=(480, 640), **options):
        return draw_debug_view(np.zeros((*shape, 3), np.uint8), [], "RIGHT",
                               self.joystick, "NULL", controls=self.controls, **options)

    def click(self, x, y):
        self.controls.mouse(cv2.EVENT_LBUTTONDOWN, x, y, cv2.EVENT_FLAG_LBUTTON)
        self.controls.mouse(cv2.EVENT_LBUTTONUP, x, y, 0)
        return self.controls.read(255)

    def test_reset_requires_confirmation_and_can_be_cancelled(self):
        self.controls.tab = "settings"
        self.controls.scroll_to(MAX_SCROLL)
        for action in ("reset", "cancel", "reset", "confirm"):
            self.render()
            point = self.controls.targets[action].center()
            self.click(round(point.x()), round(point.y()))
            self.assertEqual(self.controls.reset_requested, action == "confirm")

    def test_general_switches_and_static_guide(self):
        top = self.render()
        self.controls.scroll_to(MAX_SCROLL)
        self.assertEqual(self.controls.scroll, 0)
        self.click(1040, 130)
        self.controls.scroll_to(MAX_SCROLL)
        bottom = self.render()
        self.assertTrue(np.array_equal(top[660:], bottom[660:]))
        self.assertEqual(set(self.controls.info), {"tray"})
        self.controls.preferences.animate = False
        self.controls.lesson = 3
        with patch("aircursor.ui.debug_ui.time.monotonic", return_value=10) as clock:
            start = self.render(guide=True)
            clock.return_value = 11.2
            self.assertTrue(np.array_equal(start, self.render(guide=True)))
        self.assertEqual(self.controls.switch_progress("animate", True, 1), 1)
        self.assertEqual(self.controls.switch_progress("animate", False, 1), 0)

    def test_finger_stats_refresh_four_times_per_second_and_clear_on_loss(self):
        first = ("RIGHT", {}, True, 1.0)
        later = ("RIGHT", {}, False, 0.4)
        sample = self.controls.finger_stats
        self.assertEqual(sample([first], 1.0), (first,))
        self.assertEqual(sample([later], 1.2), (first,))
        self.assertEqual(sample([later], 1.25), (later,))
        self.assertEqual(sample([], 1.26), ())
        self.assertEqual(sample([first], 1.27), (first,))

    def test_status_and_joystick_only_appear_in_details(self):
        with patch("aircursor.ui.debug_ui.draw_joystick") as joystick, patch("aircursor.ui.debug_ui.movement_label", return_value="Still") as movement:
            self.render()
            joystick.assert_not_called()
            movement.assert_not_called()
            self.render(details=True)
            joystick.assert_called_once()
            movement.assert_called_once()

    def test_palm_only(self):
        hands = [("RIGHT", {}, True, 1.0)]
        self.assertEqual(get_active_action(hands, "RIGHT"), "OPEN PALM")
        self.render()
        self.assertEqual(self.click(730, 227), 255)
        self.assertEqual(self.click(117, 36), ord("g"))
        self.assertEqual(self.click(880, 290), 255)

    def test_shortcut_mapping_and_camera_resize(self):
        for shape in ((480, 640), (720, 1280), (480, 320)):
            view = self.render(shape)
            self.assertEqual(self.render(shape, details=True).shape, view.shape)
            self.assertEqual(self.click(100, 100), 255)
            tabs = {"customize", "settings"}
            for x, keys in ((830, "lr123456789nf"), (1040, "madejb")):
                self.click(x, 130)
                panel = self.render(shape)
                self.assertTrue(np.array_equal(view[88:, :720], panel[88:, :720]))
                self.assertEqual(set(self.controls.targets), set(keys + "icogk") | tabs)
                for key in self.controls.targets.keys() - tabs:
                    point = self.controls.targets[key].center()
                    self.assertEqual(self.click(round(point.x()), round(point.y())), ord(key))
                    self.assertEqual(self.controls.read(255), 255)

    def test_scrolling_clears_pinned_help_and_hidden_targets(self):
        settings = self.render()
        self.click(1040, 130)
        self.render()
        self.click(1002, 596)
        self.assertEqual(self.controls.pinned, "b")
        self.controls.scroll_to(MAX_SCROLL)
        self.assertIsNone(self.controls.pinned)
        self.click(830, 130)
        self.assertTrue(np.array_equal(settings[:, :720], self.render()[:, :720]))
        self.assertFalse(self.controls.info)

    def test_shortcuts_list_each_dashboard_action_once(self):
        self.render()
        actions = set(self.controls.targets)
        self.click(1040, 130)
        with patch("aircursor.ui.debug_ui.Panel.keycap") as keycap:
            self.render(shortcuts=True)
        actions.update(self.controls.targets)
        actions.difference_update({"customize", "settings"})
        self.assertCountEqual([call.args[-1] for call in keycap.call_args_list],
                              actions | {"Esc", "q"})

    def test_shortcuts_replace_only_the_preview_and_have_a_back_button(self):
        normal = self.render()
        self.assertEqual(self.click(323, 36), ord("k"))
        shortcuts = self.render(shortcuts=True)
        self.assertFalse(np.array_equal(normal[72:, :720], shortcuts[72:, :720]))
        self.assertTrue(np.array_equal(normal[72:, 720:], shortcuts[72:, 720:]))
        self.assertEqual(self.click(323, 36), ord("k"))

    def test_gesture_lessons_do_not_send_keyboard_actions(self):
        self.render(guide=True)
        for i in range(7):
            point = self.controls.targets[i + 1].center()
            self.assertEqual(self.click(round(point.x()), round(point.y())), 255)
            self.assertEqual(self.controls.lesson, i)
            self.render(guide=True)
        self.render()
        self.assertFalse(any(isinstance(key, int) for key in self.controls.targets))

    def test_guide_is_a_separate_view_with_a_back_button(self):
        normal = self.render()
        guide = self.render(guide=True)
        self.assertFalse(np.array_equal(normal, guide))
        self.assertTrue(np.array_equal(normal[72:, 720:], guide[72:, 720:]))
        self.assertEqual(self.click(117, 36), ord("g"))
        self.assertTrue(np.array_equal(normal[88:], self.render()[88:]))

    def test_info_hover_and_click_leave_switches_unchanged(self):
        self.render()
        self.click(1040, 130)
        base = self.render()
        self.assertEqual(set(self.controls.info), set("madjb"))
        for key, area in self.controls.info.copy().items():
            x, y = area.center().toTuple()
            self.controls.mouse(cv2.EVENT_MOUSEMOVE, x, y, 0)
            self.assertEqual(self.controls.hovered, key)
            tooltip = self.render()
            self.assertTrue(np.any(base[:int(y)-24] != tooltip[:int(y)-24]) or
                            np.any(base[int(y)+24:] != tooltip[int(y)+24:]))
            self.assertEqual(self.click(x, y), 255)
            self.controls.mouse(cv2.EVENT_MOUSEMOVE, 100, 100, 0)
            self.assertFalse(np.array_equal(base, self.render()))
            self.assertEqual(self.click(x, y), 255)
            self.assertIsNone(self.controls.pinned)

    def test_former_info_area_toggles_auto_lighting(self):
        self.controls.tab = "settings"
        self.render()
        self.assertEqual(self.click(1002, 453), ord("e"))

    def test_cursor_contrast_toggle_in_settings(self):
        self.render()
        self.click(1040, 130)
        self.controls.scroll_to(180)
        self.render()
        self.assertNotIn("high_contrast", self.controls.info)
        point = self.controls.targets["high_contrast"].center()
        with patch.object(self.controls.preferences, "toggle") as toggle:
            self.click(round(point.x()), round(point.y()))
            toggle.assert_called_once_with("high_contrast")

    def test_drag_over_switch_scrolls_without_clicking(self):
        self.render()
        self.click(1040, 130)
        self.render()
        self.controls.mouse(cv2.EVENT_LBUTTONDOWN, 1060, 524, 0)
        self.controls.mouse(cv2.EVENT_MOUSEMOVE, 1060, 404, cv2.EVENT_FLAG_LBUTTON)
        self.render()
        self.controls.mouse(cv2.EVENT_LBUTTONUP, 1060, 404, 0)
        self.assertEqual(self.controls.scroll, 120)
        self.assertEqual(self.controls.read(255), 255)
        self.assertEqual(self.click(1060, 404), ord("j"))

    def test_smoothing_options_are_directly_selectable(self):
        self.render()
        for i, level in enumerate((0, .20, .60)):
            self.assertEqual(self.click(802 + i * 117, 516), ord(str(i + 1)))
            self.assertEqual(self.click(802 + i * 117, 421), ord(str(i + 4)))
            self.render(smoothing=level)

    def test_speed_choices_and_press_animation(self):
        with patch("aircursor.ui.debug_ui.time.monotonic", return_value=10) as clock:
            normal = self.render()
            self.assertEqual(self.click(825, 610), ord("n"))
            self.assertEqual(self.click(1005, 610), ord("f"))
            self.joystick.fast = True
            pressed = self.render()
            clock.return_value = 10.09
            halfway = self.render()
            clock.return_value = 10.25
            fast = self.render()
            self.assertFalse(np.array_equal(normal, pressed))
            self.assertFalse(np.array_equal(pressed, halfway))
            self.assertFalse(np.array_equal(halfway, fast))
            self.assertTrue(np.array_equal(normal[:560], fast[:560]))

    def test_switch_animation_reverses_from_current_position(self):
        animate = self.controls.switch_progress
        self.assertEqual(animate("m", False, 0), 0)
        self.assertEqual(animate("m", True, .1), 0)
        self.assertAlmostEqual(animate("m", True, .19), .5)
        self.assertAlmostEqual(animate("m", False, .19), .5)
        self.assertEqual(animate("m", False, .4), 0)

    def test_camera_start_animates_and_fades_into_preview(self):
        def starting():
            return draw_debug_view(None, [], None, self.joystick, "STARTING CAMERA",
                                   controls=self.controls)
        with patch("aircursor.ui.debug_ui.time.monotonic", return_value=10) as clock:
            first = starting()
            clock.return_value = 10.25
            self.assertFalse(np.array_equal(first[310:345, 340:380], starting()[310:345, 340:380]))
            self.assertEqual(self.click(1026, 36), ord("o"))
            self.controls.preview_started = 10.25
            before = self.render()[370, 360, 0]
            clock.return_value = 10.375
            during = self.render()[370, 360, 0]
            clock.return_value = 10.5
            after = self.render()[370, 360, 0]
            self.assertGreater(before, during)
            self.assertGreater(during, after)

    def test_off_view_and_spacing(self):
        view = self.render()
        self.assertEqual(self.click(826, 320), 255)
        self.controls.mouse(cv2.EVENT_LBUTTONDOWN, 900, 36, cv2.EVENT_FLAG_LBUTTON)
        self.controls.mouse(cv2.EVENT_LBUTTONUP, 1030, 36, 0)
        self.assertEqual(self.controls.read(255), 255)
        self.assertEqual(self.click(1026, 36), ord("o"))
        targets = self.controls.targets.copy()
        off = draw_debug_view(np.zeros((480, 640, 3), np.uint8), [], None, self.joystick,
                              "OFF", controls=self.controls)
        self.assertEqual(off.shape, view.shape)
        self.assertFalse(np.array_equal(off[94:532, 24:696], view[94:532, 24:696]))
        blank = draw_debug_view(None, [], None, self.joystick, "OFF", controls=self.controls)
        self.assertTrue(np.array_equal(off[94:646, 24:696], blank[94:646, 24:696]))
        self.assertEqual(self.controls.targets, targets)
        self.assertEqual(self.click(1026, 36), ord("o"))
