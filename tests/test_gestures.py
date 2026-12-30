import math
import unittest
from types import SimpleNamespace

from aircursor.tracking.gestures import (
    get_active_action,
    score_open_palm,
    measure_joystick,
    measure_thumb,
    recognize_palm,
    palm_faces_camera,
)


class ActivationTests(unittest.TestCase):
    def test_tilt_gate_only_applies_to_entry_for_both_hands(self):
        for side, sign in (("RIGHT", 1), ("LEFT", -1)):
            for angle in (0, 30, 40, 90, 180):
                theta = math.radians(angle)
                points = [SimpleNamespace(x=0, y=0, z=0) for _ in range(21)]
                for i, x in ((5, -sign), (17, sign)):
                    points[i] = SimpleNamespace(x=x, y=-math.cos(theta), z=math.sin(theta))
                facing = palm_faces_camera(points, side)
                self.assertEqual(recognize_palm(1, False, facing), angle <= 35)
                self.assertTrue(recognize_palm(.55, True, facing))
                self.assertFalse(recognize_palm(.45, True, facing))
                for i in (5, 17):
                    points[i].y *= 16 / 9
                self.assertEqual(palm_faces_camera(points, side, (720, 1280)), facing)

    def test_bad_geometry_cannot_activate(self):
        points = [SimpleNamespace(x=0, y=0, z=0) for _ in range(21)]
        self.assertFalse(palm_faces_camera(points, "RIGHT"))
        self.assertFalse(palm_faces_camera([], "LEFT"))

    def test_relaxed_palm_ignores_thumb_and_pinky(self):
        fingers = {name: {"openness": value} for name, value in
                   zip(("THUMB", "INDEX", "MIDDLE", "RING", "PINKY"), (0, 80, 80, 45, 0))}
        for value in (0, 100):
            fingers["THUMB"]["openness"] = fingers["PINKY"]["openness"] = value
            self.assertTrue(recognize_palm(score_open_palm(fingers), False))
        fingers["MIDDLE"]["openness"] = 42
        self.assertFalse(recognize_palm(score_open_palm(fingers), False))
        self.assertTrue(recognize_palm(score_open_palm(fingers), True))
        fingers["RING"]["openness"] = 0
        self.assertFalse(recognize_palm(score_open_palm(fingers), True))

    def test_passive_palm_cannot_drive_pointer(self):
        hands = [("LEFT", {}, True, 1), ("RIGHT", {}, False, 0)]
        self.assertEqual(get_active_action(hands, "RIGHT"), "NULL")
        self.assertEqual(get_active_action(hands, "LEFT"), "OPEN PALM")


class PalmTests(unittest.TestCase):
    def test_equal_pixel_motion_on_both_axes_and_no_fingertip_drift(self):
        hand = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
        hand[5].x, hand[17].x = 0.4, 0.6
        start, span = measure_joystick(hand, (480, 640))
        self.assertAlmostEqual(span, 0.2)
        hand[8].x, hand[8].y = 0.2, 0.1
        self.assertEqual(measure_joystick(hand, (960, 1280)), (start, span))
        for p in hand:
            p.x += 30 / 640
            p.y += 30 / 480
        end, _ = measure_joystick(hand, (480, 640))
        self.assertAlmostEqual(end[0] - start[0], end[1] - start[1])


class HandPoseTests(unittest.TestCase):
    def test_index_only_cannot_start_or_sustain_motion(self):
        fingers = {name: {"openness": value} for name, value in
                   (("INDEX", 100), ("MIDDLE", 0), ("RING", 0))}
        score = score_open_palm(fingers)
        for was_open in (False, True):
            recognized = recognize_palm(score, was_open)
            hands = [("RIGHT", fingers, recognized, score)]
            self.assertEqual(get_active_action(hands, "RIGHT"), "NULL")

    def test_thumb_spread_is_detected_even_when_thumb_joint_is_bent(self):
        landmarks = [None] * 21
        for i, x, y, z in (
            (2, 1.75, -0.3, 0), (3, 2, -0.3, 0), (4, 2, 0, 0),
            (5, 1, 0, 0), (17, 0, 0, 0),
        ):
            landmarks[i] = SimpleNamespace(x=x, y=y, z=z)
        splayed, angle = measure_thumb(landmarks, palm_width=1)
        self.assertAlmostEqual(angle, 90)
        self.assertGreaterEqual(splayed, 85)

        landmarks[4] = SimpleNamespace(x=1.15, y=-0.3, z=0)
        tucked, angle = measure_thumb(landmarks, palm_width=1)
        self.assertLess(tucked, 85)
