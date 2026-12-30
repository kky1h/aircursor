import math
import multiprocessing
import unittest
from types import SimpleNamespace

from aircursor.ui.hand_popup import HandPreview, PopupMotion, fit_hand
from aircursor.ui.hand_model import HandModel, natural_directions
import numpy as np


class PopupTests(unittest.TestCase):
    def test_idle_hand_is_centered_smaller_and_darker(self):
        for side in ("left", "right"):
            model = HandModel(side)
            pose = model.rest[model.JOINTS] @ model.palm.T @ model.idle_frame
            active = model.render(pose, 96)
            idle = model.render(None, 96, live=0)
            alpha = idle[:, :, 3]
            for axis in (0, 1):
                center = np.average(np.arange(96), weights=alpha.sum(axis=axis))
                self.assertAlmostEqual(center, 47.5, delta=.1)
            self.assertLess(alpha.sum(), active[:, :, 3].sum())
            self.assertLess(idle[alpha == 255, :3].mean(),
                            active[active[:, :, 3] == 255, :3].mean())

    def test_idle_palm_opens_and_rotates_into_tracked_pose(self):
        for side in ("left", "right"):
            model = HandModel(side)
            idle = model.render(None, 96, live=0)
            self.assertGreater(np.count_nonzero(idle[:, :, 3]), 1000)
            pose = model.rest[model.JOINTS] @ model.palm.T @ model.idle_frame
            pose = pose @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
            halfway = model.render(pose, 96, live=.5)
            self.assertFalse(np.array_equal(idle, halfway))
            self.assertFalse(np.array_equal(halfway, model.render(pose, 96)))
            np.testing.assert_array_equal(idle, model.render(pose, 96, live=0))

    def test_transition_reverses_without_reset_on_brief_tracking_loss(self):
        self.preview.publish((400, 800), self.hand, side="LEFT")
        sample = self.preview.buffer[:]
        motion = PopupMotion()
        for _ in range(4):
            motion.advance(sample, False, .04)
        self.assertAlmostEqual(motion.live, .5)
        motion.advance(None, False, .04)
        self.assertTrue(0 < motion.live < .5)
        self.assertTrue(motion.pose)
        motion.advance(sample, False, .04)
        self.assertAlmostEqual(motion.live, .5)
        for _ in range(6):
            motion.advance(None, False, .04)
        self.assertEqual(motion.live, 0)
        self.assertEqual(motion.hand, -1)

    def test_stray_tip_and_sideways_knuckle_keep_open_fingers_relaxed(self):
        points = np.zeros((21, 3))
        for i, root in enumerate((5, 9, 13, 17)):
            points[root:root+4, 0] = .03 - i * .02
            points[root:root+4, 1] = [.08, .12, .145, .16]
        clean = natural_directions(points, np.eye(3), 1)
        points[8] = [.06, .12, .01]
        points[14] = [-.06, .095, 0]
        noisy = natural_directions(points, np.eye(3), 1)
        self.assertLess(np.max(np.abs(noisy[1:] - clean[1:])), .25)
        np.testing.assert_allclose(np.linalg.norm(noisy, axis=2), 1, atol=1e-6)

    def test_peace_sign_preserves_independent_finger_groups(self):
        points = np.zeros((21, 3))
        for i, root in enumerate((5, 9, 13, 17)):
            points[root:root+4, 0] = .03 - i * .02
            points[root:root+4, 1] = [.08, .12, .145, .16] if i < 2 else [.08, .09, .065, .05]
            if i >= 2:
                points[root:root+4, 2] = [0, .04, .045, .03]
        pose = natural_directions(points, np.eye(3), 1)
        self.assertTrue(np.all(pose[1:3, :, 1] > .85))
        self.assertTrue(np.all(pose[3:, 2, 1] < -.75))

    def test_both_webxr_rigs_follow_finger_curl_and_fit_inside_ring(self):
        for side in ("left", "right"):
            model = HandModel(side)
            pose = model.rest[model.JOINTS] @ model.palm.T
            pose[:, 1:] *= -1
            landmarks = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in pose]
            self.preview.publish((400, 800), self.hand, side=side.upper(), world=landmarks)
            motion = PopupMotion()
            motion.advance(self.preview.buffer[:], False, .016)
            self.assertEqual(motion.hand, 1 if side == "right" else -1)
            opened = model.render(motion.pose, 96)
            self.assertEqual(opened.shape, (96, 96, 4))
            self.assertGreater(np.count_nonzero(opened[:, :, 3]), 1000)
            for root in range(5, 21, 4):
                pose[root+1:root+4] = pose[root] + np.array(
                    [[0, -.01, -.04], [0, .015, -.045], [0, .028, -.03]])
            curled = model.render(pose, 96)
            self.assertGreater(np.count_nonzero(opened != curled), 1500)
            for img in (opened, curled):
                y, x = np.nonzero(img[:, :, 3])
                self.assertLess(np.hypot(x - 48, y - 48).max(), 48)

    def test_degenerate_palm_uses_skeleton_fallback(self):
        self.assertIsNone(HandModel("right").render(np.zeros((21, 3))))

    def setUp(self):
        self.hand = [SimpleNamespace(x=.3 + i * .01, y=.2 + i * .02) for i in range(21)]
        self.preview = HandPreview(multiprocessing.get_context())

    def test_wide_frame_preserves_distances_and_fits_ring(self):
        coords = fit_hand((400, 800), self.hand)
        self.assertEqual(len(coords), 42)
        self.assertAlmostEqual(coords[0], coords[1])
        self.assertAlmostEqual(max(math.hypot(x, y) for x, y in
                                   zip(coords[::2], coords[1::2])), 39)

    def test_idle_preview_tracks_selection_without_a_detected_palm(self):
        for side, sign in (("LEFT", -1), ("RIGHT", 1), ("LEFT", -1)):
            self.preview.publish_pointer((400, 800), None, side=side, aiming=False)
            self.assertEqual(self.preview.version.value, 1)
            self.assertEqual(self.preview.buffer[45], sign)

    def test_invalid_landmarks_return_to_idle(self):
        self.preview.publish((400, 800), self.hand)
        self.assertGreater(self.preview.version.value, 1)
        self.hand[3].x = math.nan
        self.preview.publish((400, 800), self.hand)
        self.assertEqual(self.preview.version.value, 1)
        self.preview.hide()
        self.assertEqual(self.preview.version.value, 0)

    def test_crossfade_hover_and_press(self):
        motion = PopupMotion()
        self.preview.publish((400, 800), self.hand, travel=1, pressed=True)
        # Track for two frames so one lost frame is mid-transition.
        for _ in range(2):
            motion.advance(self.preview.buffer[:], True, .016)
        for value in (motion.live, motion.active, motion.travel, motion.hover, motion.press):
            self.assertGreater(value, 0)
            self.assertLess(value, 1)
        points = motion.points
        motion.advance(None, False, .016)
        self.assertEqual(motion.points, points)
        for _ in range(40):
            motion.advance(None, False, .016)
        self.assertFalse(motion.points)
        self.assertEqual(motion.live, 0)
        self.assertEqual(motion.press, 0)

    def test_pointer_preview_needs_open_palm_before_press(self):
        def update(aiming, side="RIGHT"):
            self.preview.publish_pointer((400, 800), self.hand, side=side,
                                         aiming=aiming, pressed=not aiming)
            return self.preview.version.value

        self.assertEqual(update(False), 1)
        self.assertGreater(update(True), 1)
        self.assertGreater(update(False), 1)
        self.assertEqual(self.preview.buffer[44], 1)
        self.assertEqual(update(False, "LEFT"), 1)
        self.assertGreater(update(True, "LEFT"), 1)
        self.preview.publish_pointer((400, 800), None, side="LEFT", aiming=False)
        self.assertEqual(update(False, "LEFT"), 1)
        self.assertGreater(update(True), 1)
        self.preview.hide()
        self.assertEqual(update(False), 1)

    def test_passive_hand_has_neutral_ring(self):
        self.preview.publish((400, 800), self.hand, active=False, travel=1)
        motion = PopupMotion()
        motion.advance(self.preview.buffer[:], False, .016)
        self.assertTrue(motion.points)
        self.assertEqual(motion.active, 0)
        self.assertEqual(motion.travel, 0)
