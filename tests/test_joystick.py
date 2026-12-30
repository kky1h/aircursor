import math
import unittest

from aircursor.tracking.joystick import Joystick


class HybridTests(unittest.TestCase):
    def test_alternating_noise_gets_more_filtering_than_direct_motion(self):
        def shake(assist):
            s = Joystick(2000, 2000, hybrid=True)
            s.start_at((500, 500), (.5, .5), "RIGHT", 1)
            s.precision_assist = assist
            samples = []
            for i in range(60):
                s.update((.5 + (-1)**i * .004, .5), "RIGHT", 1/30)
                samples.append(s.filtered[0])
            return max(samples[10:]) - min(samples[10:])
        self.assertLess(shake(True), shake(False))

    def test_precision_reduces_slow_travel_but_preserves_fast_strokes(self):
        def travel(assist, frames, level=1):
            s = Joystick(2000, 2000, hybrid=True)
            s.start_at((500, 500), (.5, .5), "RIGHT", 1)
            s.precision_assist, s.sensitivity = assist, level
            for i in range(1, frames + 31):
                s.update((.5 + .025 * min(1, i / frames), .5), "RIGHT", 1 / 60)
            return s.position[0] - 500
        self.assertLess(travel(True, 60), .85 * travel(False, 60))
        self.assertAlmostEqual(travel(True, 2), travel(False, 2), delta=.5)
        self.assertLess(travel(True, 60, 0), travel(True, 60))
        self.assertGreater(travel(True, 60, 2), travel(True, 60))

    def test_moderately_fast_sweep_stays_direct_but_fast_push_engages_navigation(self):
        for fps in (20, 30, 60):
            for speed in (.28, .45):
                with self.subTest(fps=fps, speed=speed):
                    stick = Joystick(10000, 10000, hybrid=True)
                    stick.start_at((500, 500), (.5, .5), "RIGHT", 1)
                    for i in range(1, fps + 1):
                        stick.update((.5 + speed * i / fps, .5), "RIGHT", 1 / fps)
                        if speed == .28:
                            self.assertEqual(stick.blend, 0)
                    if speed == .45:
                        self.assertEqual(stick.blend, 1)

    def test_neutral_follows_adjustments_but_holds_during_navigation(self):
        self.move(frames=10)
        for i in range(1, 61):
            self.move(i * .0036)
        self.assertEqual(self.stick.blend, 0)
        self.assertGreater(self.stick.origin[0], .65)
        self.move(.216, frames=45)
        push = .216 + .985 * self.stick.FULL_SPEED_DISTANCE
        self.move(push, frames=30)
        anchor = self.stick.origin
        self.move(push, frames=30)
        self.assertEqual(anchor, self.stick.origin)
        self.assertGreater(self.stick.velocity[0], 600)
        self.assertEqual(self.stick.slowdown, 0)
        self.move(push - .020)
        self.assertGreater(self.stick.slowdown, .5)
        self.assertEqual(self.stick.brake_remaining, 0)

    def test_progressive_color_and_stop(self):
        self.move(frames=10)
        self.move(.04, frames=40)
        self.assertEqual(self.stick.travel_color, 0)
        self.move(.04 + .95 * self.stick.FULL_SPEED_DISTANCE, frames=30)
        self.assertTrue(0 < self.stick.travel_color < 1)
        self.move(.04 + 1.03 * self.stick.FULL_SPEED_DISTANCE, frames=30)
        self.assertEqual(self.stick.travel_color, 1)
        self.move(.08)
        self.assertEqual(self.stick.travel_color, 0)

    def setUp(self):
        self.stick = Joystick(10000, 10000, hybrid=True)

    def move(self, x=0, y=0, frames=1):
        for _ in range(frames):
            self.stick.update((0.5 + x, 0.5 + y), "RIGHT", 1 / 60)

    def test_adaptive_settling_and_mode_switch(self):
        self.move(frames=6)
        self.assertIsNotNone(self.stick.origin)
        self.move(0.03, frames=15)
        saved = self.stick.position.copy()
        self.stick.toggle_mode()
        self.move(frames=6)
        self.assertIsNone(self.stick.origin)
        self.assertEqual(saved, self.stick.position)
        self.stick.toggle_mode()
        for i in range(10):
            self.move(i * 0.012)
        self.assertIsNone(self.stick.origin)
        self.assertEqual(saved, self.stick.position)

    def test_precision_stops_and_recenters_without_drifting(self):
        self.move(frames=10)
        start = self.stick.position[0]
        self.move(0.035, frames=60)
        stopped = self.stick.position[0]
        self.assertGreater(stopped, start)
        self.move(0.035, frames=60)
        self.assertAlmostEqual(stopped, self.stick.position[0], delta=0.01)
        self.assertAlmostEqual(self.stick.origin[0], 0.535, places=5)
        self.move(0.02, frames=15)
        self.assertLess(self.stick.position[0], stopped)

    def test_fine_adjustment_distance_is_independent_of_speed_and_fps(self):
        self.stick.precision_assist = False
        for fps in (20, 30, 60):
            for steps in (1, 5, 20):
                with self.subTest(fps=fps, steps=steps):
                    self.stick.reset()
                    self.move(frames=10)
                    start = self.stick.position[0]
                    for i in range(1, steps + 1):
                        self.stick.update((0.5 + 0.03 * i / steps, 0.5), "RIGHT", 1 / fps)
                    self.move(0.03, frames=60)
                    self.assertAlmostEqual(self.stick.position[0] - start, 21.87, delta=0.1)
                    self.assertEqual(self.stick.response, 0)

    def test_moderate_offset_stops_and_allows_small_correction(self):
        for fps in (20, 30, 60, 120):
            with self.subTest(fps=fps):
                self.stick.reset()
                self.move(frames=10)
                start = self.stick.position[0]
                for _ in range(fps // 2):
                    self.stick.update((.595, .5), "RIGHT", 1 / fps)
                stopped = self.stick.position[0]
                self.assertAlmostEqual(stopped - start, 71.92, delta=.1)
                self.move(.095, frames=60)
                self.assertAlmostEqual(stopped, self.stick.position[0], delta=.01)
                # Allow two 60 Hz samples to cross the tremor filter.
                self.move(.089, frames=2)
                self.assertLess(self.stick.position[0], stopped)

    def test_slow_fine_steps_do_not_accumulate_into_cruise(self):
        self.move(frames=10)
        for i in range(100):
            self.move(.002 * i)
            self.assertEqual(self.stick.blend, 0)

    def test_resume_requires_same_hand_and_nearby_recent_point(self):
        self.move(frames=10)
        self.stick.update(None, "RIGHT", 0.05, missing=True)
        self.assertTrue(self.stick.can_resume("RIGHT", (0.59, 0.5), 0.05))
        self.assertFalse(self.stick.can_resume("LEFT", (0.5, 0.5), 0.05))
        self.assertFalse(self.stick.can_resume("RIGHT", (0.8, 0.5), 0.05))
        self.assertFalse(self.stick.can_resume("RIGHT", (0.5, 0.5), 0.12))
        saved = self.stick.position.copy()
        self.move(0.09, frames=15)
        self.assertIsNone(self.stick.settling_elapsed)
        self.assertEqual(saved, self.stick.position)

    def test_stable_point_arms_within_two_30fps_intervals(self):
        for _ in range(3):
            self.stick.update((0.5, 0.5), "RIGHT", 1 / 30)
        self.assertIsNotNone(self.stick.origin)

    def test_eighty_seven_percent_travel_stays_in_fine_control(self):
        for fps in (15, 30, 60, 120):
            with self.subTest(fps=fps):
                self.stick.reset()
                self.move(frames=10)
                point = (.5 + .87 * self.stick.FULL_SPEED_DISTANCE, .5)
                for i in range(2 * fps):
                    self.stick.update(point, "RIGHT", 1 / fps)
                    self.assertEqual(self.stick.blend, 0)
                    self.assertEqual(self.stick.travel_color, 0)
                    if i == fps:
                        stopped = self.stick.position.copy()
                self.assertAlmostEqual(stopped[0], self.stick.position[0], delta=.01)

    def test_rim_requires_four_fifths_of_apparent_palm_span(self):
        for span in (.10, .20, .35):
            for fraction, at_limit in ((.75, False), (.81, True)):
                with self.subTest(span=span, fraction=fraction):
                    stick = Joystick(3840, 2160, hybrid=True)
                    for _ in range(10):
                        stick.update((.5, .5), "RIGHT", 1 / 30, palm_span=span)
                    for _ in range(15):
                        stick.update((.5 + fraction * span, .5), "RIGHT", 1 / 30, palm_span=span)
                    self.assertEqual(stick.at_limit, at_limit)

    def test_sustained_motion_requires_outer_push_at_different_distances(self):
        for scale in (.5, 1, 1.5):
            for radius in (.87, .92, .94):
                with self.subTest(scale=scale, radius=radius):
                    stick = Joystick(10000, 10000, hybrid=True)
                    span = stick.REFERENCE_SPAN * scale
                    for _ in range(10):
                        stick.update((.5, .5), "RIGHT", 1 / 30, palm_span=span)
                    distance = radius * stick.FULL_SPEED_DISTANCE
                    for _ in range(40):
                        stick.update((.5 + distance * scale, .5), "RIGHT", 1 / 30, palm_span=span)
                    if radius == .87:
                        expected = (distance - stick.PALM_NOISE) * stick.PRECISION_GAIN
                        self.assertAlmostEqual(stick.position[0] - 4999.5, expected, delta=.1)
                    if radius < .93:
                        self.assertAlmostEqual(stick.velocity[0], 0, delta=.01)
                    else:
                        self.assertGreater(stick.velocity[0], 400)

    def test_navigation_continues_and_reverse_swing_brakes(self):
        self.move(frames=10)
        self.move(.99 * self.stick.FULL_SPEED_DISTANCE, frames=40)
        x = self.stick.position[0]
        self.move(.99 * self.stick.FULL_SPEED_DISTANCE, frames=10)
        self.assertGreater(self.stick.position[0], x + 100)
        self.assertGreater(self.stick.response, 0.8)
        self.move(0.06)
        self.assertGreater(self.stick.brake_remaining, 0)
        self.assertEqual(self.stick.velocity, (0, 0))

    def test_delayed_rebound_extends_stop_and_resumes_from_new_neutral(self):
        self.move(frames=10)
        self.move(.18, frames=40)
        self.move(.10)
        saved = self.stick.position.copy()
        self.move(.10, frames=15)
        self.assertGreater(self.stick.brake_remaining, 0)
        self.move(.04, frames=6)
        self.assertGreater(self.stick.brake_remaining, 0)
        self.move(.04, frames=10)
        self.assertEqual(self.stick.brake_remaining, 0)
        self.assertEqual(self.stick.position, saved)
        self.assertAlmostEqual(self.stick.origin[0], .54)
        self.move(.05)
        self.assertGreater(self.stick.position[0], saved[0])

    def test_continued_motion_cannot_extend_stop_indefinitely(self):
        self.move(frames=10)
        self.move(.18, frames=40)
        self.move(.10)
        saved = self.stick.position.copy()
        for i in range(33):  # 550 ms at 60 fps
            self.move(.10 + .01 * (-1)**i)
            self.assertEqual(self.stick.position, saved)
        self.assertEqual(self.stick.brake_remaining, 0)
        self.assertAlmostEqual(self.stick.brake_elapsed, .55)
        self.move(.13)
        self.assertGreater(self.stick.position[0], saved[0])

    def test_short_flick_during_push_absorbs_rebound_then_reanchors(self):
        for fps in (20, 30, 60, 120):
            for dx, dy in ((1, 0), (0, -1), (-0.8, 0.6)):
                with self.subTest(fps=fps, direction=(dx, dy)):
                    stick = Joystick(10000, 10000, hybrid=True)

                    def push(distance):
                        stick.update((0.5 + distance * dx, 0.5 + distance * dy),
                                     "RIGHT", 1 / fps)

                    for _ in range(fps):
                        push(0)
                    outer = stick.FULL_SPEED_DISTANCE - .002
                    stop = outer - .030
                    for _ in range(fps // 2):
                        push(outer)
                    push(outer + .006)
                    saved = stick.position.copy()
                    push(stop)
                    self.assertGreater(stick.brake_remaining, 0)
                    for i in range(round(.23 * fps)):
                        push(stop - .11 * math.sin(math.pi * (i + 1) / (.23 * fps)))
                        self.assertEqual(stick.position, saved)
                    for _ in range(fps):
                        push(stop)
                    self.assertEqual(stick.position, saved)
                    push(outer)
                    self.assertNotEqual(stick.position, saved)

    def test_precision_reversal_is_not_a_brake(self):
        self.move(frames=10)
        self.move(.04, frames=3)
        self.move(.005)
        self.assertEqual(self.stick.brake_remaining, 0)
        self.assertLess(self.stick.velocity[0], 0)

    def test_low_speed_reversal_in_transition_does_not_lock(self):
        self.move(frames=10)
        self.stick.sensitivity = 0
        self.move(.945 * self.stick.FULL_SPEED_DISTANCE, frames=40)
        self.assertLess(self.stick.velocity[0], self.stick.BRAKE_MIN_SPEED)
        self.assertGreater(self.stick.velocity[0], 40)
        self.move(.08)
        self.assertEqual(self.stick.brake_remaining, 0)
        self.assertLess(self.stick.velocity[0], 0)

    def test_full_speed_color_signal_only_at_outer_rim(self):
        self.move(frames=10)
        self.move(.955 * self.stick.FULL_SPEED_DISTANCE, frames=25)
        self.assertFalse(self.stick.at_limit)
        self.move(.19, frames=25)
        self.assertTrue(self.stick.at_limit)
        self.move(.10)
        self.assertFalse(self.stick.at_limit)
        self.assertGreater(self.stick.brake_remaining, 0)

    def test_jitter_and_tracking_gap_produce_no_pad_jump(self):
        self.move(frames=10)
        start = self.stick.position.copy()
        for i in range(30):
            self.move((-1)**i * 0.001)
        self.stick.update(None, "RIGHT", 0.04, missing=True)
        self.move(0.03, frames=10)
        self.assertEqual(start, self.stick.position)

    def test_pullback_from_full_speed_holds_progressively_slower_speeds(self):
        for fps in (20, 30, 60, 120):
            for fast in (False, True):
                with self.subTest(fps=fps, fast=fast):
                    stick = Joystick(20000, 20000, hybrid=True)
                    stick.fast = fast
                    def move(fraction):
                        x = .5 + fraction * stick.FULL_SPEED_DISTANCE
                        stick.update((x, .5), "RIGHT", 1 / fps)
                        self.assertEqual(stick.brake_remaining, 0)

                    for _ in range(fps):
                        move(0)
                    for _ in range(fps):
                        move(1)
                    previous = stick.velocity[0]
                    for target in (.9, .8, .7, .6):
                        frames = fps // 5
                        for i in range(frames):
                            move(target + .1 * (1 - (i + 1) / frames))
                        for _ in range(fps):
                            move(target)
                        self.assertGreater(stick.velocity[0], 0)
                        self.assertLess(stick.velocity[0], previous)
                        previous = stick.velocity[0]

    def test_short_correction_at_full_speed_does_not_trigger_stop(self):
        self.move(frames=10)
        push = self.stick.FULL_SPEED_DISTANCE
        self.move(push, frames=40)
        self.move(push - .028, frames=30)
        self.assertEqual(self.stick.brake_remaining, 0)
        self.assertGreater(self.stick.velocity[0], 0)
        self.assertLess(self.stick.velocity[0], self.stick.MAX_SPEED)

    def test_gentle_return_does_not_reverse_or_keep_creeping(self):
        self.move(frames=10)
        push = .99 * self.stick.FULL_SPEED_DISTANCE
        self.move(push, frames=40)
        for i in range(1, round((push - .07) * 1000) + 1):
            self.move(push - i * 0.001)
            self.assertGreaterEqual(self.stick.velocity[0], 0)
        self.move(0.07, frames=60)
        self.assertAlmostEqual(self.stick.velocity[0], 0, delta=0.01)
        self.assertAlmostEqual(self.stick.origin[0], 0.57, delta=0.001)

    def test_assist_reduces_cross_axis_motion_and_preserves_diagonals(self):
        def travel(y, enabled):
            self.stick.reset()
            self.stick.directional = enabled
            self.move(frames=10)
            initial = self.stick.position[1]
            self.move(0.04, y, frames=20)
            return self.stick.position[1] - initial
        self.assertLess(travel(0.003, True), travel(0.003, False) / 2)
        self.assertAlmostEqual(travel(0.04, True), travel(0.04, False))


class JoystickTests(unittest.TestCase):
    def test_fast_edge_approach_eases_and_reaches_every_edge_and_corner(self):
        for fast in (False, True):
            for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1),
                         (1, 1), (1, -1), (-1, 1), (-1, -1)):
                with self.subTest(fast=fast, x=x, y=y):
                    stick = Joystick(1920, 1080, hybrid=True)
                    stick.fast = fast
                    stick.blend = 1
                    speed = stick.FAST_MAX_SPEED if fast else stick.MAX_SPEED
                    stick.velocity = tuple(d * speed / math.hypot(x, y) for d in (x, y))
                    edge = [1919 if x > 0 else 0, 1079 if y > 0 else 0]
                    stick.position = [p - d * 55 for p, d in zip(edge, (x, y))]
                    start = stick.position.copy()
                    stick._move(1 / 60)
                    travel = math.dist(stick.position, start)
                    self.assertLess(travel, speed / 60)
                    self.assertGreaterEqual(travel, .75 * speed / 60 - 1e-6)
                    for _ in range(12):
                        stick._move(1 / 60)
                    self.assertEqual(stick.position, edge)

    def test_edge_does_not_slow_fine_parallel_or_departing_moves(self):
        stick = Joystick(1920, 1080, hybrid=True)
        for blend, velocity in ((1, (-800, 0)), (1, (0, 800)), (1, (200, 0)), (0, (800, 0))):
            stick.position = [1890, 540]
            stick.velocity = velocity
            stick.blend = blend
            stick._move(.02)
            self.assertEqual(stick.position, [1890 + velocity[0] * .02, 540 + velocity[1] * .02])

    def test_speed_toggle_only_boosts_outer_travel(self):
        for hybrid in (True, False):
            stick = Joystick(10000, 10000, hybrid=hybrid)
            self.assertFalse(stick.fast)
            fine = []
            for fast in (False, True):
                stick.fast = fast
                stick.start_at((500, 500), (.5, .5), "RIGHT", 1)
                for _ in range(12):
                    stick.update((.56, .5), "RIGHT", 1 / 30)
                fine.append(tuple(stick.position))
                for _ in range(30):
                    stick.update((.75, .5), "RIGHT", 1 / 30)
                self.assertAlmostEqual(stick.velocity[0], 1425 if fast else 800)
            self.assertEqual(fine[0], fine[1])

    def test_distance_compensation_including_overshoot_and_braking(self):
        def simulate(scale):
            stick = Joystick(10000, 10000)
            def move(offset):
                stick.update((0.5 + offset * scale, 0.5), "RIGHT", 1 / 60,
                             palm_span=stick.REFERENCE_SPAN * scale)
            for offset in (0, 0.08, 0.24):
                for _ in range(60):
                    move(offset)
            move(0.23)
            self.assertLess(stick.velocity[0], stick.MAX_SPEED)
            move(0.15)
            self.assertGreater(stick.brake_remaining, 0)
            return stick.position[0]

        reference = simulate(1)
        for scale in (0.5, 1.5, 2):
            self.assertAlmostEqual(simulate(scale), reference)

    def test_gain_rejects_outlier_locks_then_resets_and_clamps(self):
        stick = Joystick(1920, 1080)
        for span in [0.01] + [stick.REFERENCE_SPAN / 2] * 10:
            stick.update((0.5, 0.5), "RIGHT", 0.04, palm_span=span)
        stick.update((0.5, 0.5), "RIGHT", 0.04, palm_span=0.5)
        self.assertEqual(stick.gain, 2)
        for span, expected in [(0.01, 3), (0.8, 0.5)]:
            stick.update(None, "RIGHT", 0.04)
            stick.update((0.5, 0.5), "RIGHT", 0.04, palm_span=span)
            self.assertEqual(stick.gain, expected)

    def test_missing_frame_pauses_motion_without_resetting_origin(self):
        stick = self.moving_stick()
        origin = stick.origin
        before = stick.position.copy()
        stick.update(None, "RIGHT", 0.05, missing=True)
        self.assertTrue(stick.paused)
        self.assertEqual(stick.velocity, (0, 0))
        stick.update((0.7, 0.5), "RIGHT", 0.05)
        self.assertEqual(stick.position, before)
        self.assertEqual(stick.origin, origin)
        stick.update((0.7, 0.5), "RIGHT", 0.05)
        self.assertGreater(stick.position[0], before[0])

    def test_missing_frame_preserves_only_observed_settling_time(self):
        stick = Joystick(1920, 1080)
        for _ in range(3):
            stick.update((0.5, 0.5), "RIGHT", 0.1)
        stick.update(None, "RIGHT", 0.05, missing=True)
        stick.update((0.5, 0.5), "RIGHT", 0.05)
        self.assertAlmostEqual(stick.settling_elapsed, 0.2)
        stick.update((0.5, 0.5), "RIGHT", 0.06)
        self.assertIsNotNone(stick.origin)

    def test_rearm_after_long_gap_distant_return_or_hand_change(self):
        for tip, side, dt in [((0.7, 0.5), "RIGHT", 0.12),
                              ((0.1, 0.5), "RIGHT", 0.04),
                              ((0.7, 0.5), "LEFT", 0.04),
                              (None, "RIGHT", 0.04)]:
            with self.subTest(tip=tip, side=side, dt=dt):
                stick = self.moving_stick()
                stick.update(None, "RIGHT", 0.05, missing=True)
                stick.update(tip, side, dt)
                self.assertIsNone(stick.origin)
                self.assertFalse(stick.paused)

    def test_continued_loss_releases_pointer(self):
        stick = self.moving_stick()
        for _ in range(4):
            stick.update(None, "RIGHT", 0.05, missing=True)
        self.assertIsNone(stick.origin)
        self.assertFalse(stick.paused)

    def moving_stick(self, fps=60):
        stick = Joystick(10000, 10000)
        self.arm(stick)
        for _ in range(fps):
            stick.update((0.7, 0.5), "RIGHT", 1 / fps)
        return stick

    def test_reverse_swing_stops_and_absorbs_follow_through(self):
        for fps in (30, 60, 120):
            with self.subTest(fps=fps):
                stick = self.moving_stick(fps)
                for i in range(1, round(fps * 0.08) + 1):
                    stick.update((0.7 - i / fps, 0.5), "RIGHT", 1 / fps)
                self.assertGreater(stick.brake_remaining, 0)
                self.assertEqual(stick.velocity, (0, 0))
                saved = stick.position.copy()
                for _ in range(round(fps * 0.1)):
                    stick.update((0.62, 0.5), "RIGHT", 1 / fps)
                self.assertEqual(stick.position, saved)
                for _ in range(fps):
                    stick.update((0.62, 0.5), "RIGHT", 1 / fps)
                self.assertEqual(stick.velocity, (0, 0))
                stick.update((0.8, 0.5), "RIGHT", 1 / fps)
                for _ in range(10):
                    stick.update((0.8, 0.5), "RIGHT", 1 / fps)
                self.assertGreater(stick.position[0], saved[0])

    def test_slow_return_and_sideways_motion_do_not_brake(self):
        stick = self.moving_stick()
        speed = math.hypot(*stick.velocity)
        for i in range(1, 31):
            stick.update((0.7 - i * 0.001, 0.5), "RIGHT", 1 / 60)
            self.assertEqual(stick.brake_remaining, 0)
        self.assertLess(math.hypot(*stick.velocity), speed)
        stick = self.moving_stick()
        stick.update((0.7, 0.55), "RIGHT", 1 / 60)
        self.assertEqual(stick.brake_remaining, 0)

    def arm(self, stick, point=(0.5, 0.5), hand="RIGHT"):
        for _ in range(20):
            stick.update(point, hand, 1 / 60)
        self.assertEqual(stick.origin, point)

    def test_gesture_formation_does_not_move_pointer(self):
        stick = Joystick(1920, 1080)
        center = stick.position.copy()
        stick.update((0.5, 0.5), "RIGHT", 0.03)
        for i in range(1, 11):
            stick.update((0.5 + i * 0.02, 0.5), "RIGHT", 0.03)
            self.assertEqual(stick.position, center)
        self.assertIsNotNone(stick.origin)
        for _ in range(20):
            stick.update((0.7, 0.5), "RIGHT", 0.03)
        self.assertEqual(stick.position, center)
        stick.update((0.9, 0.5), "RIGHT", 0.03)
        self.assertGreater(stick.position[0], center[0])

    def test_interrupted_settling_starts_delay_again(self):
        stick = Joystick(1920, 1080)
        stick.update((0.5, 0.5), "RIGHT", 0.1)
        stick.update((0.6, 0.5), "RIGHT", 0.1)
        stick.update(None, "RIGHT", 0.1)
        self.assertIsNone(stick.settling_elapsed)
        stick.update((0.8, 0.5), "RIGHT", 0.1)
        self.assertIsNone(stick.origin)
        self.arm(stick, (0.8, 0.5))

    def test_overshoot_moves_origin_and_return_immediately_slows(self):
        for direction in ((1, 0), (-1, 0), (0, 1), (0.6, 0.8)):
            with self.subTest(direction=direction):
                stick = Joystick(10000, 10000)
                self.arm(stick)
                far = tuple(0.5 + component * 0.4 for component in direction)
                for _ in range(120):
                    stick.update(far, "RIGHT", 1 / 60)
                self.assertAlmostEqual(math.hypot(*stick.displacement),
                                       stick.FULL_SPEED_DISTANCE)
                self.assertAlmostEqual(math.hypot(*stick.velocity), stick.MAX_SPEED)
                self.assertNotEqual(stick.origin, (0.5, 0.5))
                inward = tuple(value - component * 0.02
                               for value, component in zip(far, direction))
                stick.update(inward, "RIGHT", 1 / 60)
                self.assertLess(math.hypot(*stick.velocity), stick.MAX_SPEED)
                neutral = stick.origin
                for _ in range(120):
                    stick.update(neutral, "RIGHT", 1 / 60)
                self.assertEqual(stick.velocity, (0, 0))

    def test_anchor_dead_zone_and_held_displacement(self):
        stick = Joystick(1920, 1080)
        center = stick.position.copy()
        self.arm(stick)
        stick.update((0.51, 0.5), "RIGHT", 1 / 30)
        self.assertEqual(stick.position, center)
        for _ in range(10):
            stick.update((0.7, 0.5), "RIGHT", 1 / 30)
        first = stick.position[0]
        stick.update((0.7, 0.5), "RIGHT", 1 / 30)
        self.assertGreater(stick.position[0], first)
        self.assertEqual(stick.position[1], center[1])

    def test_pause_reanchor_switch_and_reset(self):
        stick = Joystick(1920, 1080)
        self.arm(stick)
        stick.update((0.7, 0.5), "RIGHT", 0.03)
        saved = stick.position.copy()
        stick.update(None, "RIGHT", 0.03)
        self.assertEqual(stick.velocity, (0, 0))
        stick.update((0.2, 0.2), "RIGHT", 0.03)
        self.assertEqual(stick.position, saved)
        stick.update((0.8, 0.8), "LEFT", 0.03)
        self.assertEqual(stick.position, saved)
        self.assertIsNone(stick.origin)
        self.arm(stick, (0.8, 0.8), "LEFT")
        self.assertEqual(stick.origin, (0.8, 0.8))
        stick.reset()
        self.assertEqual(stick.position, [959.5, 539.5])
        self.assertIsNone(stick.origin)

    def test_speed_boundaries_and_frame_rate(self):
        def simulate(fps):
            stick = Joystick(10000, 10000)
            self.arm(stick)
            for _ in range(fps):
                stick.update((0.6, 0.5), "RIGHT", 1 / fps)
            return stick.position[0]
        self.assertAlmostEqual(simulate(30), simulate(60), delta=10)
        stick = Joystick(100, 100)
        self.arm(stick)
        for _ in range(100):
            stick.update((0, 0), "RIGHT", 0.03)
        self.assertEqual(stick.position, [0, 0])
        self.assertLessEqual(sum(v * v for v in stick.velocity) ** 0.5,
                             stick.MAX_SPEED + 1e-6)


if __name__ == "__main__":
    unittest.main()
