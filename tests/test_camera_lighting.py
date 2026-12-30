import unittest

import numpy as np

from aircursor.tracking.camera_lighting import CameraLighting


class CameraLightingTests(unittest.TestCase):
    def test_backlit_hand_keeps_color_and_gains_brightness(self):
        frame = np.full((240, 320, 3), 235, dtype=np.uint8)
        frame[:, :140] = (20, 35, 55)
        result = CameraLighting().apply(frame)
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, frame.dtype)
        blue, green, red = result[120, 60]
        self.assertTrue(blue < green < red)
        self.assertGreater(green, 45)
        self.assertLess(result[120, 270, 0], 255)

    def test_balanced_frame_is_unchanged(self):
        frame = np.full((240, 320, 3), 90, dtype=np.uint8)
        frame[:, 160:] = 210
        np.testing.assert_array_equal(CameraLighting().apply(frame), frame)

    def test_dim_finger_stands_out_against_dim_background(self):
        frame = np.full((240, 320, 3), 30, dtype=np.uint8)
        frame[:, 150:170] = 42
        result = CameraLighting().apply(frame)
        self.assertGreater(int(result[120, 160, 0]) - int(result[120, 140, 0]), 12)
