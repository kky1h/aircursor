import math
import time
import unittest
from types import SimpleNamespace
import numpy as np

from aircursor.ui.debug_ui import draw_debug_view
from aircursor.tracking.joystick import Joystick
from aircursor.ui.pointer_overlay import MAX_TRAIL, PointerCenter, PointerColor, PointerMotion, PointerOverlay, droplet


class PointerTests(unittest.TestCase):
    def test_high_contrast_preserves_transition_and_increases_luminance(self):
        color = PointerColor()
        for target in (0, .5, 1):
            normal = color.advance(target, .2)
            bright = color.advance(target, 0, high_contrast=True)
            self.assertEqual(color.progress, target)
            weights = (.2126, .7152, .0722)
            self.assertGreater(np.dot(bright, weights), np.dot(normal, weights))
            self.assertEqual(color.advance(target, 0), normal)

    def test_color_eases_in_and_reverses_without_jumping(self):
        color = PointerColor()
        self.assertEqual(color.advance(False, .1), color.BLUE)
        middle = color.advance(True, .09)
        self.assertTrue(color.BLUE[0] < middle[0] < color.PURPLE[0])
        self.assertLess(color.advance(False, .01)[0], middle[0])
        self.assertEqual(color.advance(True, .2), color.PURPLE)
        self.assertEqual(color.advance(False, .2), color.BLUE)

    def test_press_fills_and_release_reopens_at_rest(self):
        center = PointerCenter()
        center.advance(0, 0, .5)
        radii = [center.advance(0, 0, .01, pressing=True) for _ in range(40)]
        self.assertTrue(0 < radii[0] < center.MAX_RADIUS)
        self.assertEqual(radii, sorted(radii, reverse=True))
        self.assertEqual(radii[-1], 0)
        self.assertEqual(center.advance(0, 0, .5), center.MAX_RADIUS)

    def test_center_opens_at_rest_and_closes_on_motion(self):
        center = PointerCenter()
        radii = [center.advance(0, 0, 0.01) for _ in range(40)]
        self.assertEqual(radii[:7], [0] * 7)
        self.assertEqual(radii, sorted(radii))
        self.assertTrue(0 < radii[18] < 12)
        self.assertEqual(radii[-1], 12)
        sizes = [32 * center.scale(radius) for radius in radii]
        self.assertEqual(sizes[0], 32)
        self.assertEqual(sizes[-1], 26)
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        closing = [center.advance(1, 0, 0.01) for _ in range(16)]
        self.assertTrue(0 < closing[5] < 12)
        self.assertEqual(closing[-1], 0)
        self.assertEqual(center.scale(closing[-1]), 1)
        self.assertEqual(center.advance(0, 10, 0.1), 0)

    def test_motion_stops_at_target_and_is_independent_of_frame_rate(self):
        def simulate(fps):
            motion = PointerMotion((0, 0))
            for _ in range(fps // 10):
                motion.advance((40, 0), 1 / fps)
            midway = motion.position[0]
            self.assertTrue(0 < midway < 40)
            for _ in range(fps):
                before = motion.position[0]
                motion.advance((40, 0), 1 / fps)
                self.assertTrue(before <= motion.position[0] <= 40)
            self.assertEqual(motion.position, (40, 0))
            return midway
        self.assertAlmostEqual(simulate(30), simulate(120))

    def test_trail_limit_and_disabled_smoothing(self):
        motion = PointerMotion((0, 0))
        motion.advance((300, 400), 0.01)
        self.assertLess(math.hypot(*motion.position), 1)
        for _ in range(60):
            motion.advance((300, 400), 1 / 120)
            self.assertLessEqual(math.dist(motion.position, motion.tracker), MAX_TRAIL + 1e-6)
        self.assertEqual(motion.position, motion.tracker)
        motion.advance((10, 20), 0.01, 0)
        self.assertEqual(motion.position, (10, 20))
        self.assertEqual(motion.tracker, motion.position)

    def test_steady_motion_between_20fps_camera_samples(self):
        motion = PointerMotion((0, 0))
        gaps = []
        for tick in range(120):
            target = (30 * (tick // 6), 0)
            before = motion.position[0]
            motion.advance(target, 1 / 120)
            if tick >= 60:
                self.assertAlmostEqual(motion.position[0] - before, 5, delta=0.2)
                gaps.append(motion.tracker[0] - motion.position[0])
        self.assertGreater(min(gaps), 11)
        self.assertLess(max(gaps) - min(gaps), 2)

    def test_shape_bounds(self):
        for distance in range(61):
            rect = droplet(distance).boundingRect()
            self.assertAlmostEqual(rect.left(), -16, delta=0.01)
            self.assertAlmostEqual(rect.right(), max(16, distance + 5), delta=0.01)

    def test_taper_never_widens_again_toward_the_tip(self):
        for distance in range(12, int(MAX_TRAIL) + 1):
            path = droplet(distance)
            # The last two curves go from the tip back to the widest point.
            upper = [path.elementAt(i) for i in range(path.elementCount() - 7,
                                                      path.elementCount())]
            for a, b in zip(upper, upper[1:]):
                self.assertLessEqual(b.x, a.x + 1e-6)
                self.assertLessEqual(b.y, a.y + 1e-6)

    def test_pointer_only_dashboard(self):
        canvas = draw_debug_view(np.zeros((480, 640, 3), np.uint8), [], "RIGHT",
                                 Joystick(1920, 1080), "NULL", pointer=(950, 530))
        self.assertGreater(canvas.shape[1], 640)


def smoke_test():
    """Run manually to exercise the transparent desktop window without input."""
    overlay = PointerOverlay()
    try:
        center = overlay.position
        overlay.preview.publish()
        time.sleep(.25)
        points = [SimpleNamespace(x=.5 + .2 * math.cos(i), y=.5 + .3 * math.sin(i))
                  for i in range(21)]
        overlay.preview.publish((480, 640), points)
        for target, style in (((0, 0), "precision"),
                              ((overlay.width - 1, overlay.height - 1), "active"),
                              (center, "lost")):
            overlay.update(target, show=True, style=style, travel_color=float(style == "active"))
            time.sleep(0.45)
            assert math.dist(overlay.position, target) < 0.1
        overlay.update((0, 0), smoothing=0, style="inactive")
        time.sleep(0.1)
        # A reverse flick clears smoothing without moving either circle.
        stop = overlay.position
        assert stop == (0, 0)
        overlay.update(stop, reset=True, smoothing=0.5)
        for _ in range(30):
            time.sleep(0.005)
            assert overlay.snapshot() == (stop, stop)
        overlay.update(center, reset=True, style="settling")
        time.sleep(0.1)
        assert overlay.position == center
        overlay.hide_pointer()
        time.sleep(.1)
        assert overlay.process.is_alive() and not overlay.visible
        assert overlay.preview.version.value > 0
    finally:
        overlay.close()
    assert overlay.process.exitcode == 0


if __name__ == "__main__":
    smoke_test()
