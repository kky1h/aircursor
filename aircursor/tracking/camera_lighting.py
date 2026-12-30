"""Adjust camera luminance before both hand tracking and preview."""

import cv2
import numpy as np


class CameraLighting:
    def __init__(self):
        self.local_contrast = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        self.levels = np.arange(256, dtype=np.float32) / 255
        self.previous = None

    def apply(self, frame):
        # Sample the darker areas too, so a bright window doesn't hide a dim hand.
        sample = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
        low, shadow, high = np.percentile(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY),
                                          (10, 25, 90))
        # Ease changes in exposure as the hand moves across the frame.
        target = np.clip([(75 - shadow) / 60, (110 - (high - low)) / 90], 0, 1)
        if self.previous is not None:
            target = self.previous * 0.85 + target * 0.15
        self.previous = target
        lift, contrast = target
        if max(lift, contrast) < 0.02:
            return frame

        y, cr, cb = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb))
        # A gentle curve lifts shadows while keeping black and white fixed.
        curve = np.rint(255 * self.levels ** (1 - 0.32 * lift)).astype(np.uint8)
        light = cv2.LUT(y, curve)
        # Limit local enhancement so webcam noise doesn't dominate the image.
        amount = 0.35 * max(lift, contrast)
        detail = self.local_contrast.apply(light)
        light = cv2.addWeighted(light, 1 - amount, detail, amount, 0)
        return cv2.cvtColor(cv2.merge((light, cr, cb)), cv2.COLOR_YCrCb2BGR)
