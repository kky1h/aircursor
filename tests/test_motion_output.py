import time
from threading import Event
import unittest
from unittest.mock import Mock

from aircursor.tracking.fist import TouchEvent
from aircursor.input.motion_output import MotionOutput
from aircursor.ui.pointer_overlay import PointerOverlay


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.overlay, self.drag, self.touch, self.shell = Mock(), Mock(), Mock(), Mock()
        self.output = MotionOutput(self.overlay, self.drag, self.touch, self.shell)

    def events(self):
        return [call.args[0] for call in self.drag.dispatch.call_args_list]

    def test_close_before_camera_start(self):
        self.output.close()
        self.touch.close.assert_called_once()

    def test_sleeping_output_still_cancels_touch_when_renderer_stalls(self):
        self.overlay.frame_ready = Event()
        self.overlay.output_position.return_value = None
        cancelled = Event()
        self.touch.close.side_effect = cancelled.set
        self.output.start()
        try:
            self.output.submit(TouchEvent("TOUCH DOWN", (20, 30)), (20, 30), False)
            self.assertTrue(cancelled.wait(1))
            self.assertFalse(self.output.contact)
            self.assertEqual(len(self.events()), 1)
        finally:
            self.output.close()

    def test_secondary_press_preserves_primary_smoothing(self):
        self.output.submit(TouchEvent("TOUCH DOWN", (10, 10)), (40, 10), True,
                           continuous=True, reset=False)
        self.assertFalse(self.overlay.update.call_args.kwargs["reset"])
        self.overlay.output_position.return_value = (25, 10)
        self.output._frame(self.output.last_sample + .01)
        self.output.submit(TouchEvent("TOUCH UP", (25, 10)), (45, 10), True)
        self.assertEqual(self.events(), [TouchEvent("TOUCH DOWN", (10, 10)),
                                         TouchEvent("TOUCH MOVE", (25, 10)),
                                         TouchEvent("TOUCH UP", (25, 10))])


    def test_shell_follows_displayed_frames_only_while_hovering(self):
        self.output.submit(None, (200, 300), True)
        self.overlay.output_position.return_value = (80, 90)
        self.output._frame(1)
        self.output.submit(None, (200, 300), False)
        self.output._frame(2)
        self.shell.follow.assert_called_once_with((80, 90))

    def test_shell_resumes_only_after_touch_release(self):
        point = (100, 200)
        self.output.submit(TouchEvent("TOUCH DOWN", point), point, False)
        self.overlay.output_position.return_value = point
        self.output._frame(self.output.last_sample)
        self.shell.follow.assert_not_called()
        self.output.submit(TouchEvent("TOUCH UP", point), point, True)
        self.shell.follow.assert_called_once_with(point, after_touch=True)
        self.output._frame(self.output.last_sample + .3)
        self.shell.follow.assert_called_once()

    def test_edges_and_final_pixel_are_ordered(self):
        self.output.submit(TouchEvent("TOUCH DOWN", (10, 10)), (10, 10), False)
        self.output.submit(TouchEvent("TOUCH MOVE", (40, 10)), (40, 10), False)
        self.overlay.output_position.side_effect = [None, (20, 10), (20, 10), (25, 10)]
        for i in range(4):
            self.output._frame(self.output.last_sample + i * .008)
        self.output.submit(TouchEvent("TOUCH UP", (40, 10)), (40, 10), False)
        self.overlay.output_position.return_value = (30, 10)
        self.overlay.output_position.side_effect = None
        self.output._frame(10)
        self.assertEqual(self.events(), [TouchEvent("TOUCH DOWN", (10, 10)),
                         TouchEvent("TOUCH MOVE", (20, 10)), TouchEvent("TOUCH MOVE", (25, 10)),
                         TouchEvent("TOUCH MOVE", (40, 10)), TouchEvent("TOUCH UP", (40, 10))])

    def test_failed_move_cancels_and_disarms(self):
        self.output.submit(TouchEvent("TOUCH DOWN", (0, 0)), (0, 0), False)
        self.overlay.output_position.return_value = (5, 0)
        self.drag.dispatch.return_value = False
        self.output._frame(2)
        self.assertFalse(self.output.contact)
        self.touch.close.assert_called_once()
        self.assertFalse(self.output.submit(TouchEvent("TOUCH UP", (6, 0)), (6, 0), False))
        self.assertEqual(len(self.events()), 2)


def smoke_test():
    """Real overlay clock and simulated 25 Hz camera, no OS input."""
    overlay = PointerOverlay()
    drag = Mock()
    output = MotionOutput(overlay, drag, Mock(), Mock())
    output.start()
    try:
        x, y = overlay.position
        output.submit(TouchEvent("TOUCH DOWN", (x, y)), (x, y), False,
                      show=True, style="contact")
        time.sleep(.08)
        for i in range(1, 21):
            target = (x + i * 12, y)
            output.submit(TouchEvent("TOUCH MOVE", target), target, False,
                          style="contact", smoothing=.07)
            time.sleep(.04)
        output.submit(TouchEvent("TOUCH UP", target), target, False, reset=True)
        time.sleep(.06)
        events = [c.args[0] for c in drag.dispatch.call_args_list]
        assert events[-1].kind == "TOUCH UP"
        points = [e.position[0] for e in events]
        assert max(points) <= target[0] and points[-1] == target[0]
        assert all(b >= a for a, b in zip(points, points[1:]) if a < target[0])
        print("20 camera moves produced", len(set(points)) - 1, "distinct movement positions")
        assert len(set(points)) > 21
    finally:
        output.close()
        overlay.close()


if __name__ == "__main__":
    smoke_test()
