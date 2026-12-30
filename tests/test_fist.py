import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from aircursor import app as main

from aircursor.tracking.fist import FistTouch, PointHold, SecondaryMode, SecondaryPress
from aircursor.tracking.gestures import score_open_palm
from aircursor.tracking.joystick import Joystick


def pose(openness, angle):
    return {name: dict(openness=openness, pip_angle=angle)
            for name in ("INDEX", "MIDDLE", "RING", "PINKY")}


OPEN = pose(100, 175)
CLOSED = pose(4, 93)
PARTIAL = pose(50, 137)
PEACE = dict(CLOSED, INDEX=OPEN["INDEX"], MIDDLE=OPEN["MIDDLE"])


POINT = dict(CLOSED, INDEX=OPEN["INDEX"], THUMB=CLOSED["INDEX"])


def run_dashboard(background=False, **options):
    window = main.DesktopWindow.return_value
    window.background.return_value = background
    window.poll.side_effect = main.cv2.pollKey
    main.time.perf_counter.return_value = 1.
    main.main(camera=main.open_camera(), preferences=main.Preferences(), **options)


class PointTests(unittest.TestCase):
    def test_point_dispatches_mouse_only_and_toggle_cancels(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), patch.multiple(main, **{name: MagicMock() for name in (
                "open_camera", "PointerOverlay", "cv2", "time", "MotionOutput", "NativeTouch",
                "WindowDrag", "DesktopInput", "HandLandmarker", "CameraLighting", "mp_draw",
                "draw_debug_view", "DesktopWindow", "classify_hand_pose", "palm_faces_camera",
                "measure_joystick",
            )}), patch("builtins.print"):
                frame = np.zeros((80, 80, 3), np.uint8)
                main.open_camera.return_value.read.side_effect = [(frame, i*.1) for i in range(30)]
                main.cv2.cvtColor.return_value = frame
                main.cv2.getWindowProperty.return_value = 1
                keys = [-1]*29 + [ord("q")]
                if not enabled:
                    keys[12] = ord("j")
                main.cv2.pollKey.side_effect = keys
                main.time.monotonic.side_effect = [0, 0] + [i*.1 for i in range(30)]
                overlay = main.PointerOverlay.return_value
                overlay.width, overlay.height = 1200, 800
                overlay.position = (350, 250)
                overlay.snapshot.return_value = (overlay.position, overlay.position)
                detector = main.HandLandmarker.create_from_options.return_value.__enter__.return_value
                detector.detect_for_video.return_value = SimpleNamespace(
                    hand_landmarks=[["primary"]], hand_world_landmarks=[],
                    handedness=[[SimpleNamespace(category_name="Left")]])
                main.classify_hand_pose.side_effect = [(OPEN, 1)]*4 + [(POINT, 0)]*26
                main.measure_joystick.return_value = ((.5, .5), .2)
                run_dashboard(background=True, shell_cursor=False)
                main.draw_debug_view.assert_not_called()
                main.mp_draw.draw_landmarks.assert_not_called()
                overlay.preview.publish_pointer.assert_called()
                self.assertEqual(detector.detect_for_video.call_count, 30)
                calls = main.MotionOutput.return_value.submit.call_args_list
                self.assertTrue(all(c.args[0] is None for c in calls))
                self.assertEqual(calls[-1].kwargs["point_progress"], float(enabled))
                clicks = main.DesktopInput.return_value.dispatch
                self.assertEqual(clicks.call_count, int(enabled))
                if enabled:
                    self.assertEqual(clicks.call_args.args[0].position, (350, 250))

    def test_hold_locks_once_then_requires_release(self):
        hold = PointHold()
        def sample(i, fingers):
            return hold.update(i / 10, {"RIGHT": fingers}, "RIGHT", SecondaryMode.OFF, (i, 5))
        for i in range(12):
            self.assertIsNone(sample(i, POINT))
        event = sample(12, POINT)
        self.assertEqual((event.kind, event.position), ("RIGHT CLICK", (2, 5)))
        for i in range(13, 50):
            self.assertIsNone(sample(i, POINT))
        sample(50, OPEN)
        sample(51, OPEN)
        self.assertIsNone(hold.position)

    def test_modes_interruptions_and_camera_gap(self):
        for mode in SecondaryMode:
            hold = PointHold()
            for i in range(13):
                event = hold.update(i / 10, {"LEFT": POINT, "RIGHT": PEACE},
                                    "RIGHT", mode, (9, 5))
            self.assertEqual(bool(event), mode != SecondaryMode.OFF)
        for interruption in (OPEN, CLOSED, PEACE, None):
            hold = PointHold()
            for i in range(24):
                hand = interruption if i == 12 else POINT
                self.assertIsNone(hold.update(i / 10, {"RIGHT": hand}, "RIGHT", 0, (0, 0)))
            self.assertIsNone(hold.update(4, {"RIGHT": POINT}, "RIGHT", 0, (0, 0)))
            self.assertEqual(hold.progress, 0)


class SecondaryTests(unittest.TestCase):
    def test_dropout_cancels_without_repeating_held_fist(self):
        press = SecondaryPress()
        def sample(t, fingers):
            return press.update(t, fingers, (100, 200))
        self.assertIsNone(sample(0, CLOSED))
        self.assertEqual(sample(.04, CLOSED).kind, "TOUCH DOWN")
        self.assertIsNone(sample(.08, None))
        self.assertTrue(press.contact)
        self.assertEqual(sample(.22, None).kind, "TOUCH CANCEL")
        self.assertIsNone(sample(.26, CLOSED))
        self.assertIsNone(sample(.30, CLOSED))
        sample(.34, OPEN)
        sample(.38, CLOSED)
        self.assertEqual(sample(.42, CLOSED).kind, "TOUCH DOWN")
        self.assertEqual(sample(.46, OPEN).kind, "TOUCH UP")

    def test_overlapping_fists_do_not_transfer_contact(self):
        press = SecondaryPress()
        for i in range(6):
            self.assertIsNone(press.update(.04 * i, CLOSED, (0, 0), busy=i < 3))
        self.assertFalse(press.contact)

    def test_both_primary_choices_and_all_input_modes(self):
        for primary in ("LEFT", "RIGHT"):
            for mode in "789":
                with self.subTest(primary=primary, mode=mode):
                    self.run_sequence(primary, mode)

    def run_sequence(self, primary, mode):
        with patch.multiple(main, **{name: MagicMock() for name in (
            "open_camera", "NativeTouch", "PointerOverlay", "cv2", "time", "WindowDrag",
            "ShellCursor", "MotionOutput", "classify_hand_pose", "measure_joystick",
            "HandLandmarker", "CameraLighting", "mp_draw", "draw_debug_view",
            "DesktopWindow", "palm_faces_camera",
        )}), patch("builtins.print"):
            frame = np.zeros((80, 80, 3), np.uint8)
            main.open_camera.return_value.read.side_effect = [(frame, i * .04) for i in range(22)]
            main.cv2.flip.return_value = main.cv2.cvtColor.return_value = frame
            main.CameraLighting.return_value.apply.return_value = frame
            main.cv2.getWindowProperty.return_value = 1
            main.cv2.pollKey.side_effect = [ord(primary[0].lower()), ord(mode)] + [-1]*19 + [ord("q")]
            main.time.monotonic.side_effect = [i * .04 for i in range(100)]
            overlay = main.PointerOverlay.return_value
            overlay.width, overlay.height = 1200, 800
            overlay.position = (600, 400)
            overlay.snapshot.return_value = (overlay.position, overlay.position)
            detector = main.HandLandmarker.create_from_options.return_value.__enter__.return_value
            # Labels are mirrored. Put the secondary first in the detection list.
            other = "RIGHT" if primary == "LEFT" else "LEFT"
            detector.detect_for_video.return_value = SimpleNamespace(
                hand_landmarks=[["secondary"], ["primary"]], hand_world_landmarks=[],
                handedness=[[SimpleNamespace(category_name=s)] for s in (primary, other)])
            poses = []
            for i in range(22):
                poses.extend([CLOSED if 6 <= i < 13 else OPEN, CLOSED if 17 <= i < 20 else OPEN])
            main.classify_hand_pose.side_effect = [(p, int(p is OPEN)) for p in poses]
            main.measure_joystick.side_effect = [((.5 if i < 9 else .56, .5), .2) for i in range(22)]
            output = main.MotionOutput.return_value
            samples = []
            def record(event, position, follow, **opts):
                samples.append((event.kind if event else None, tuple(position), opts["style"]))
                overlay.position = tuple(position)
                return True
            output.submit.side_effect = record
            run_dashboard()
            events = [(i, kind) for i, (kind, _, _) in enumerate(samples) if kind and kind != "TOUCH MOVE"]
            expected = []
            if mode != "7":
                expected += [(7, "TOUCH DOWN"), (13, "TOUCH UP")]
                self.assertEqual(samples[12][2], "contact")
            if mode != "9":
                expected += [(18, "TOUCH DOWN"), (20, "TOUCH UP")]
            self.assertEqual(events, expected)
            self.assertGreater(samples[12][1][0], samples[7][1][0])
            for call in main.measure_joystick.call_args_list[1:]:
                self.assertEqual(call.args[0], ["primary"])


class FistTests(unittest.TestCase):
    def setUp(self):
        self.touch = FistTouch(1200, 800)

    def frame(self, t, fingers=CLOSED, palm=(.5, .5), cursor=(500, 300), ready=True):
        return self.touch.update(t, palm, fingers, fingers is OPEN, ready, cursor, 1)

    def press(self):
        self.frame(0, OPEN)
        self.frame(.04, PARTIAL)
        self.frame(.08, cursor=(520, 300))
        event = self.frame(.12, cursor=(530, 300))
        self.assertEqual(event.kind, "TOUCH DOWN")
        self.assertEqual(event.position, (500, 300))

    def test_lock_starts_while_palm_still_scores_open(self):
        self.frame(0, OPEN)
        curling = pose(95, 160)
        self.assertEqual(score_open_palm(curling), 1)
        self.assertIsNone(self.touch.update(.04, (.51, .52), curling, True, True,
                                            (501, 303), 1))
        self.assertEqual(self.touch.status, "CLOSING")
        self.touch.update(.08, (.53, .54), PARTIAL, True, False, (510, 310), 1)
        self.frame(.12, cursor=(520, 320), ready=False)
        event = self.frame(.16, cursor=(530, 330), ready=False)
        self.assertEqual(event.kind, "TOUCH DOWN")
        self.assertEqual(event.position, (501, 303))

    def test_single_finger_and_aborted_curl_do_not_press(self):
        self.frame(0, OPEN)
        self.touch.update(.04, (.51, .5), dict(OPEN, INDEX=CLOSED["INDEX"]),
                          True, True, (501, 303), 1)
        self.assertIsNone(self.touch.status)
        self.touch.update(.08, (.51, .5), PARTIAL, True, True, (510, 310), 1)
        self.assertEqual(self.touch.status, "CLOSING")
        self.assertIsNone(self.frame(.12, OPEN))
        self.assertIsNone(self.touch.status)

    def test_final_fist_tightening_does_not_start_drag(self):
        self.press()
        tight = pose(0, 80)
        self.assertEqual(self.frame(.16, tight, (.514, .5)).position, (500, 300))
        self.assertFalse(self.touch.dragging)
        self.assertGreater(self.frame(.20, tight, (.534, .5)).position[0], 500)

    def test_no_press_before_hover_or_from_one_frame(self):
        for i in range(10):
            self.assertIsNone(self.frame(i * .04))
        self.frame(.4, OPEN, ready=False)
        self.frame(.44)
        self.assertIsNone(self.frame(.48))
        self.frame(.52, OPEN)
        self.frame(.56)
        self.assertIsNone(self.frame(.60, OPEN))
        self.assertIsNone(self.touch.status)

    def test_stop_then_relax_and_press_without_reopening(self):
        self.frame(0, OPEN)
        self.touch.arm_after_stop((504, 308), 1.5)
        self.frame(.04, None, palm=None)
        for i in range(2, 24):
            self.assertIsNone(self.frame(i * .04, PARTIAL, ready=False))
            self.assertEqual(self.touch.status, "STOPPED")
        self.assertIsNone(self.frame(.96, ready=False))
        event = self.frame(1, ready=False)
        self.assertEqual(event.kind, "TOUCH DOWN")
        self.assertEqual(event.position, (504, 308))
        self.assertEqual(self.touch.motion.gain, 1.5)
        self.assertEqual(self.frame(1.04, OPEN).kind, "TOUCH UP")

    def test_stop_does_not_arm_a_new_hand_after_tracking_loss(self):
        self.touch.arm_after_stop((504, 308), 1)
        self.frame(0, None, palm=None)
        self.frame(.16, None, palm=None)
        self.assertIsNone(self.frame(.20))
        self.assertIsNone(self.frame(.24))
        self.assertFalse(self.touch.armed)

    def test_peace_holds_cursor_and_arms_next_press_without_expiry(self):
        self.frame(0, OPEN)
        for i in range(1, 61):
            self.assertIsNone(self.frame(i * .04, PEACE, ready=False))
            self.assertEqual(self.touch.status, "PEACE")
        self.frame(2.44, cursor=(540, 300), ready=False)
        event = self.frame(2.48, ready=False)
        self.assertEqual(event.kind, "TOUCH DOWN")
        self.assertEqual(event.position, (500, 300))
        self.assertEqual(self.frame(2.52, PEACE).kind, "TOUCH UP")
        self.assertEqual(self.touch.status, "PEACE")

    def test_peace_alone_arms_fist_at_visible_cursor(self):
        self.touch.update(0, (.5, .5), PEACE, False, False, (500, 300), 1,
                          palm_span=Joystick.REFERENCE_SPAN / 2)
        self.assertEqual(self.touch.gain, 2)
        self.frame(.04, ready=False)
        event = self.frame(.08, cursor=(540, 300), ready=False)
        self.assertEqual(event.kind, "TOUCH DOWN")
        self.assertEqual(event.position, (500, 300))

    def test_peace_survives_brief_tracking_gap_only(self):
        for gap in (.04, .16):
            self.touch.clear()
            self.frame(0, PEACE)
            self.frame(.04, None, None)
            self.frame(.04 + gap)
            event = self.frame(.08 + gap)
            if gap < .12:
                self.assertEqual(event.kind, "TOUCH DOWN")
            else:
                self.assertIsNone(event)

    def test_tap_is_stationary_through_opening(self):
        self.press()
        for i in range(1, 20):
            event = self.frame(.12 + i * .04, palm=(.506, .498))
            self.assertEqual(event.kind, "TOUCH MOVE")
            self.assertEqual(event.position, (500, 300))
        self.assertEqual(self.frame(.92, PARTIAL, (.55, .5)).position, (500, 300))
        event = self.frame(.96, OPEN, (.56, .51))
        self.assertEqual(event.kind, "TOUCH UP")
        self.assertEqual(event.position, (500, 300))
        self.assertIsNone(self.frame(1, OPEN))

    def test_drag_follows_fist_and_stops_without_drift(self):
        self.press()
        event = self.frame(.16, pose(35, 110), (.5, .45))
        self.assertEqual(self.touch.status, "DRAGGING")
        self.assertLess(event.position[1], 300)
        for i in range(1, 15):
            stopped = self.frame(.16 + i * .04, palm=(.5, .45)).position
        self.assertAlmostEqual(stopped[1], 300 - .0484 * 770, delta=.1)
        self.assertAlmostEqual(self.frame(.76, palm=(.5, .45)).position[1], stopped[1], places=4)
        moved = self.frame(.8, palm=(.9, .9)).position
        self.assertLessEqual(moved[0] - stopped[0], Joystick.MAX_SPEED * .04)
        self.assertEqual(self.frame(.84, OPEN).position, moved)

    def test_fist_matches_palm_in_both_modes_at_calibrated_gain(self):
        for hybrid in (False, True):
            palm = Joystick(1200, 800, hybrid=hybrid, directional=True)
            palm.start_at((500, 300), (.5, .5), "RIGHT", 1.6)
            self.touch = FistTouch(1200, 800, controller=palm)
            self.touch.update(0, (.5, .5), OPEN, True, True, (500, 300), 1.6)
            self.frame(.04)
            self.frame(.08)
            for i, dx in enumerate([.006, .008, .010, .012, .02, .04, .06, .08, .10, .12, .12, .12, .05], 1):
                point = (.5 + dx, .5)
                palm.update(point, "RIGHT", .04)
                event = self.frame(.08 + i * .04, palm=point)
                self.assertAlmostEqual(event.position[0], palm.position[0])
                self.assertAlmostEqual(event.position[1], palm.position[1])

    def test_classic_slow_push_cruises_through_dropout_and_stops_at_neutral(self):
        self.touch.controller = Joystick(1200, 800, hybrid=False)
        self.press()
        for i in range(1, 21):
            self.frame(.12 + i * .04, palm=(.5 + .004 * i, .5))
        for i in range(1, 9):
            start = self.frame(.92 + i * .04, palm=(.58, .5)).position
        self.frame(1.28, None, None)
        self.assertEqual(self.frame(1.32, palm=(.58, .5)).position, start)
        for i in range(1, 11):
            held = self.frame(1.32 + i * .04, palm=(.58, .5)).position
        self.assertGreater(held[0] - start[0], 55)
        for i in range(1, 21):
            self.frame(1.72 + i * .04, palm=(.58 - .004 * i, .5))
        stopped = self.frame(2.56).position
        self.assertEqual(self.frame(2.60).position, stopped)
        self.assertEqual(self.frame(2.64, OPEN).kind, "TOUCH UP")

    def test_held_drag_filters_tremor_and_preserves_slow_corrections(self):
        for fps in (15, 30, 60):
            with self.subTest(fps=fps):
                self.touch.clear()
                self.press()
                for i in range(10):
                    start = self.frame(.16 + i * .04, palm=(.53, .5)).position
                positions = []
                for i in range(1, fps + 1):
                    jitter = .0025 * (-1) ** i
                    positions.append(self.frame(.52 + i / fps, palm=(.53 + jitter, .5 - jitter)).position)
                self.assertLess(max(x for x, y in positions) - min(x for x, y in positions), 1)
                self.assertTrue(all(round(y) == round(start[1]) for x, y in positions))
                for i in range(1, fps + 1):
                    end = self.frame(1.52 + i / fps, palm=(.53 + .008 * i / fps, .5))
                # Precision assist scales this slow 6 px adjustment to about 4 px.
                self.assertGreater(end.position[0] - start[0], 3.8)

    def test_fast_scroll_does_not_transmit_sideways_shake(self):
        self.press()
        self.frame(.16, palm=(.5, .52))
        for i in range(1, 10):
            event = self.frame(.16 + i * .04, palm=(.5 + .003 * (-1)**i, .52 + .012 * i))
            self.assertAlmostEqual(event.position[0], 500, delta=1)
            self.assertGreater(event.position[1], 300 + i * 7)

    def test_loss_reanchors_then_cancels_without_a_tap(self):
        self.press()
        self.frame(.16, None, None)
        self.assertEqual(self.frame(.2, palm=(.55, .53)).position, (500, 300))
        self.frame(.24, None, None)
        self.assertEqual(self.frame(.38, None, None).kind, "TOUCH CANCEL")
        self.assertIsNone(self.frame(.42))
        self.assertIsNone(self.frame(.46))

    def test_drag_keeps_moving_with_noisy_finger_and_recovers_short_gap(self):
        self.press()
        start = self.frame(.16, palm=(.52, .5)).position
        noisy = dict(CLOSED, INDEX=OPEN["INDEX"])
        moved = self.frame(.20, noisy, (.54, .5)).position
        self.assertGreater(moved[0], start[0])
        self.assertEqual(self.frame(.24, PARTIAL, (.56, .5)).position, moved)
        recovered = self.frame(.28, CLOSED, (.58, .5)).position
        self.assertGreater(recovered[0], moved[0])
        self.assertLessEqual(recovered[0] - moved[0], Joystick.MAX_SPEED * .04)
        self.assertEqual(self.frame(.32, OPEN).position, recovered)

    def test_drag_uses_primary_speed_toggle(self):
        self.touch.controller = Joystick(1200, 800, hybrid=True)
        self.touch.controller.fast = True
        self.press()
        for i in range(10):
            self.frame(.16 + i * .04, palm=(.75, .5))
        self.assertAlmostEqual(self.touch.motion.velocity[0], Joystick.FAST_MAX_SPEED)

    def test_reset_or_hand_change_cancels_once(self):
        self.press()
        self.assertEqual(self.touch.finish(cancel=True).kind, "TOUCH CANCEL")
        self.assertIsNone(self.touch.finish(cancel=True))
        self.assertIsNone(self.touch.status)

    def test_main_loop_dispatch_and_preview(self):
        poses = [OPEN] * 6 + [CLOSED] * 3 + [OPEN] + [OPEN] * 6 + [CLOSED] * 3 + [OPEN]
        for preview in (False, True):
            with self.subTest(preview=preview), patch.multiple(
                main, **{name: MagicMock() for name in (
                    "open_camera", "NativeTouch", "PointerOverlay", "cv2", "time", "WindowDrag", "ShellCursor",
                    "classify_hand_pose", "measure_joystick", "HandLandmarker",
                    "CameraLighting", "mp_draw", "draw_debug_view", "DesktopWindow",
                )}
            ), patch("builtins.print"):
                frame = np.zeros((80, 80, 3), np.uint8)
                main.WindowDrag.return_value.dispatch.side_effect = lambda event, touch: touch.dispatch(event)
                main.open_camera.return_value.read.side_effect = [(frame, i * .04) for i in range(len(poses))]
                main.cv2.cvtColor.return_value = frame
                main.cv2.flip.return_value = frame
                main.CameraLighting.return_value.apply.return_value = frame
                main.cv2.getWindowProperty.return_value = 1
                keys = [-1] * 9 + [ord("o"), ord("b"), ord("l")] + [-1] * 6 + [ord("o"), -1, ord("q")]
                startup = main.CameraStart(main.open_camera, main.open_camera.return_value.config)
                main.time.sleep.side_effect = lambda _: startup.join(1) if startup.ident else None
                if preview:
                    keys[2] = ord("b")
                main.cv2.pollKey.side_effect = keys
                main.time.monotonic.side_effect = [i * .02 for i in range(80)]
                overlay = main.PointerOverlay.return_value
                overlay.frame_ready = Event()
                overlay.width, overlay.height = 1200, 800
                overlay.position = (500, 300)
                overlay.output_position.return_value = overlay.position
                overlay.snapshot.return_value = (overlay.position, overlay.position)
                detector = main.HandLandmarker.create_from_options.return_value.__enter__.return_value
                points = [SimpleNamespace(x=.5, y=.7, z=0) for _ in range(21)]
                points[5] = SimpleNamespace(x=.4, y=.4, z=0)
                points[17] = SimpleNamespace(x=.6, y=.4, z=0)
                detector.detect_for_video.return_value = SimpleNamespace(
                    hand_landmarks=[points], hand_world_landmarks=[],
                    handedness=[[SimpleNamespace(category_name="Left")]])
                main.classify_hand_pose.side_effect = [(p, int(p is OPEN)) for p in poses]
                main.measure_joystick.return_value = ((.5, .5), .2)
                with patch.object(main, "CameraStart", return_value=startup):
                    run_dashboard(preview_input=preview)
                self.assertEqual(main.open_camera.call_count, 2)
                self.assertEqual(main.open_camera.return_value.release.call_count, 2)
                overlay.hide_pointer.assert_called_once()
                frames = main.draw_debug_view.call_args_list
                self.assertEqual([c.args[0] for c in frames if c.args[2] is None], [None] * 10)
                self.assertEqual(frames[-2].args[4], "STARTING CAMERA")
                self.assertEqual(frames[-1].args[2], "LEFT")
                self.assertFalse(any(c.kwargs["popup"] for c in frames if c.args[4] == "OFF"))
                self.assertEqual(frames[-1].kwargs["popup"], not preview)
                self.assertEqual(overlay.preview.hide.call_count, 2 if preview else 1)
                overlay.preview.publish.assert_called_once_with(side="RIGHT")
                updates = overlay.preview.publish_pointer.call_args_list
                self.assertEqual(len(updates), sum(c.kwargs["popup"] for c in frames))
                self.assertEqual([c.kwargs["side"] for c in updates],
                                 [c.args[2] for c in frames if c.kwargs["popup"]])
                self.assertTrue(any(c.kwargs["aiming"] for c in updates))
                self.assertEqual(detector.detect_for_video.call_count, 11)
                self.assertEqual(main.open_camera.return_value.read.call_count, 11)
                if preview:
                    main.NativeTouch.assert_not_called()
                    main.ShellCursor.assert_not_called()
                else:
                    main.ShellCursor.assert_called_once_with((1200, 800))
                    self.assertTrue(any(c.kwargs.get("publish") for c in overlay.update.call_args_list))
                    calls = main.NativeTouch.return_value.dispatch.call_args_list
                    self.assertEqual([c.args[0].kind for c in calls], ["TOUCH DOWN", "TOUCH UP"])
                self.assertIn("contact", [c.kwargs["style"] for c in overlay.update.call_args_list])
