"""Check a packaged build without opening a camera or sending input."""
import numpy as np

from aircursor.app import BaseOptions, HandLandmarker, HandLandmarkerOptions, mp
from aircursor.paths import ASSETS
from aircursor.tracking.joystick import Joystick
from aircursor.ui.debug_ui import draw_debug_view, guide_pose
from aircursor.ui.desktop_window import app_icon
from aircursor.ui.pointer_overlay import PointerOverlay
from PySide6.QtGui import QIcon


def check_bundle():
    for icon in (app_icon(), QIcon(str(ASSETS / "icons" / "camera-off.ico"))):
        if icon.pixmap(32).isNull():
            raise RuntimeError("Missing Windows icon")
    for side in ("left", "right"):
        if guide_pose(side, 0).isNull():
            raise RuntimeError(f"Could not render the {side} hand")
    model = ASSETS / "hand_landmarker.task"
    options = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with HandLandmarker.create_from_options(options) as detector:
        detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
    overlay = PointerOverlay()
    try:
        stick = Joystick(overlay.width, overlay.height, hybrid=True)
        draw_debug_view(frame, [], "RIGHT", stick, "NULL", preview=True)
        overlay.update(stick.position, show=False)
    finally:
        overlay.close()
    if overlay.process.exitcode != 0:
        raise RuntimeError("Pointer process failed to shut down")
