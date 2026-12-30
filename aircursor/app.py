"""Run the AirCursor dashboard, hand tracker and Windows input loop."""

import logging
import os
import time
from contextlib import ExitStack
from dataclasses import replace

# Set the log level before MediaPipe loads TensorFlow.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp

from aircursor.input.desktop_input import DesktopInput
from aircursor.input.motion_output import MotionOutput
from aircursor.input.shell_cursor import ShellCursor
from aircursor.input.window_drag import WindowDrag
from aircursor.input.windows_touch import NativeTouch
from aircursor.paths import ASSETS
from aircursor.settings import APP_NAME, Preferences
from aircursor.tracking.camera_lighting import CameraLighting
from aircursor.tracking.camera_stream import CameraStart, open_camera
from aircursor.tracking.fist import FistTouch, PointHold, SecondaryMode, SecondaryPress, peace_pose, point_pose
from aircursor.tracking.gestures import (
    PALM_ENTER_CONFIDENCE, classify_hand_pose, get_active_action, measure_joystick,
    palm_faces_camera, recognize_palm,
)
from aircursor.tracking.joystick import Joystick
from aircursor.ui.debug_ui import Controls, draw_debug_view
from aircursor.ui.desktop_window import DesktopWindow
from aircursor.ui.pointer_overlay import PointerOverlay, SMOOTHING_LEVELS


BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

mp_draw = mp.tasks.vision.drawing_utils
HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS


def apply_motion_settings(joystick, prefs):
    if joystick.hybrid != prefs.hybrid:
        joystick.toggle_mode()
    joystick.precision_assist = prefs.precision_assist
    joystick.directional = prefs.directional
    joystick.fast = prefs.fast
    joystick.sensitivity = prefs.sensitivity


def main(preview_input=False, shell_cursor=True, native_window_drag=False, *,
         server=None, preferences=None, camera=None):

    desktop_overlay = None
    output = None
    touchscreen = None
    controls = Controls(preferences or Preferences.load())
    prefs = controls.preferences
    window = DesktopWindow(controls, server)
    cap = camera
    closing = None
    opening = None
    camera_wanted = cap is not None or controls.preferences.camera
    camera_failed = False

    preferred_camera = cap.config if cap is not None else None

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(ASSETS / "hand_landmarker.task")
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        # These thresholds detect hands. Gesture checks decide when to accept input.
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )

    try:
        desktop_overlay = PointerOverlay(deferred=True)
        preview = desktop_overlay.preview
        preview.configure_layout(prefs.popup_large, prefs.popup_center)
        if cap is not None:
            desktop_overlay.start()
        display_size = desktop_overlay.width, desktop_overlay.height
        joystick = Joystick(*display_size, hybrid=prefs.hybrid)
        apply_motion_settings(joystick, prefs)
        fist = FistTouch(*display_size, controller=joystick)
        point = PointHold()
        secondary = SecondaryPress()
        secondary_mode = SecondaryMode(prefs.secondary_mode)
        drag = WindowDrag(native=native_window_drag) if not preview_input else None
        fallback = ShellCursor(display_size) if shell_cursor and not preview_input else None
        if not preview_input:
            try:
                touchscreen = NativeTouch()
            except OSError:
                logging.exception("Windows touch input unavailable. Switching to preview.")
                window.notify("Windows touch is unavailable. AirCursor will run in preview only.")
                preview_input = True
                drag = None
        desktop_input = None
        if drag is not None:
            output = MotionOutput(desktop_overlay, drag, touchscreen, fallback)
        input_blocked_until = 0
        frame_interval = tracking_ms = 0.0

        with ExitStack() as tracking:
            landmarker = None
            output_started = False
            stream_failure = None
            empty_since = last_detection = None

            print(f"{APP_NAME} is ready.")
            print("Press K for keyboard shortcuts.")
            lighting = CameraLighting() if prefs.auto_lighting else None
            smoothing = SMOOTHING_LEVELS[prefs.smoothing]
            print("Preview only." if preview_input else "Fist touch enabled. Open your hand to release.")

            start_time = time.monotonic()
            selected_hand = prefs.primary_hand if cap is not None else None
            reset_pending = False
            details = False
            guide = False
            shortcuts = False
            recognized_last_frame = set()
            previous_time = time.monotonic()
            last_stamp = -1
            last_preview = 0.0
            popup_enabled = prefs.popup
            last_hand = prefs.primary_hand
            if cap is not None and popup_enabled:
                preview.publish(side=last_hand)
            first_frame = True
            previous_animation = None
            idle_status = None
            redraw_until = 0

            while True:
                key = 255 if first_frame else controls.read(window.poll())
                first_frame = False
                background = window.background()
                if controls.preferences.animate != previous_animation:
                    previous_animation = controls.preferences.animate
                    desktop_overlay.preview.animate.value = previous_animation
                if key == ord("i"):
                    details = guide or shortcuts or not details
                    guide = shortcuts = False
                if key == ord("g"):
                    shortcuts = False
                    guide = not guide
                if key == ord("k"):
                    guide = False
                    shortcuts = not shortcuts
                if key == 27:
                    guide = shortcuts = False

                if preview.layout_changed.is_set() is True:
                    preview.layout_changed.clear()
                    large, center = preview.read_layout()
                    try:
                        prefs.update(popup_large=large, popup_center=center)
                        controls.save_error = False
                    except OSError:
                        controls.save_error = True
                if key == ord("q"):
                    break
                if closing is not None and closing.closed:
                    closing = None
                if key == ord("o") or stream_failure:
                    camera_wanted = not camera_wanted and not stream_failure
                    camera_failed = stream_failure or False
                    stream_failure = None
                    if opening is not None and not camera_wanted:
                        opening.cancelled.set()
                    if cap is not None:
                        # Let the camera worker finish its read without blocking the dashboard.
                        closing, cap = cap, None
                        closing.release(timeout=0)
                        if closing.closed:
                            closing = None
                        last_hand = selected_hand
                        selected_hand = None
                        desktop_overlay.preview.hide()
                        if output:
                            output.cancel()
                        elif touchscreen:
                            touchscreen.close()
                        fist.clear()
                        point.clear()
                        secondary = SecondaryPress()
                        joystick.position[:] = desktop_overlay.position
                        joystick.release()
                        recognized_last_frame.clear()
                        desktop_overlay.hide_pointer()
                        empty_since = last_detection = None
                        controls._stats = ()
                        # Release the model and its last camera data while off.
                        tracking.close()
                        landmarker = None
                if key == ord("c"):
                    reset_pending = True
                reset_settings = controls.reset_requested
                controls.reset_requested = False
                changed = reset_settings
                try:
                    if reset_settings:
                        prefs.reset()
                    elif 0 <= key < 255 and (key != ord("b") or selected_hand is not None):
                        changed = prefs.handle_key(chr(key))
                    if changed:
                        controls.save_error = False
                except OSError:
                    controls.save_error = True
                if changed:
                    apply_motion_settings(joystick, prefs)
                    smoothing = SMOOTHING_LEVELS[prefs.smoothing]
                    if prefs.auto_lighting != (lighting is not None):
                        lighting = CameraLighting() if prefs.auto_lighting else None
                    if reset_settings:
                        preview.configure_layout(prefs.popup_large, prefs.popup_center)
                        controls.animations.clear()
                    if reset_settings or key in (ord("j"), ord("l"), ord("r")):
                        point.clear()
                    if reset_settings or prefs.secondary_mode != secondary_mode:
                        point.clear()
                        if output and (fist.contact or secondary.contact):
                            output.cancel()
                        fist.clear()
                        secondary.cancel(desktop_overlay.position)
                        secondary_mode = SecondaryMode(prefs.secondary_mode)
                    last_hand = prefs.primary_hand
                    if cap is not None:
                        if prefs.popup and (last_hand != selected_hand or not popup_enabled):
                            preview.publish(side=last_hand)
                        elif popup_enabled and not prefs.popup:
                            preview.hide()
                        selected_hand = last_hand
                    popup_enabled = prefs.popup

                if opening is not None and not opening.is_alive() and (
                        opening.cancelled.is_set() or opening.result is None or desktop_overlay.initialized()):
                    if opening.cancelled.is_set():
                        # Off may arrive just after the worker completed.
                        closing = opening.result
                        if closing is not None:
                            closing.release(timeout=0)
                    elif opening.result is None:
                        camera_wanted = False
                        camera_failed = "CAMERA UNAVAILABLE"
                    else:
                        cap = opening.result
                        preferred_camera = cap.config
                        selected_hand = last_hand
                        previous_time = time.monotonic()
                        controls.preview_started = previous_time
                        frame_interval = tracking_ms = 0.0
                    opening = None

                window.set_camera(camera_wanted, cap is not None)
                if cap is None:
                    if camera_wanted and closing is None and opening is None:
                        desktop_overlay.start()
                        opening = CameraStart(open_camera, preferred_camera)
                        opening.start()
                    if background:
                        idle_status = None
                        if opening or closing:
                            time.sleep(.05)
                        else:
                            window.wait_for_input()
                        continue
                    status = ("STARTING CAMERA" if camera_wanted else
                              "CLOSING CAMERA" if closing or opening else
                              camera_failed or "OFF")
                    # Let the dashboard sleep once its animations finish.
                    signature = (status, controls.hot, controls.hovered, controls.pressed,
                                 controls.pinned, controls.released_at, controls.tab, controls.scroll)
                    clock = time.perf_counter()
                    if key != 255 or signature != idle_status:
                        redraw_until = clock + .25
                        idle_status = signature
                    elif clock > redraw_until and not (controls.preferences.animate and
                                                       (guide or camera_wanted)):
                        if opening or closing:
                            # Camera threads finish independently of Qt events.
                            time.sleep(.025)
                        else:
                            window.wait_for_input()
                        continue
                    dashboard = draw_debug_view(
                        None, [], None, joystick, status, preview=preview_input,
                        auto_lighting=lighting is not None, smoothing=smoothing,
                        controls=controls, details=details, guide=guide, shortcuts=shortcuts,
                        popup=False, secondary_mode=secondary_mode, preferred_hand=last_hand,
                    )
                    window.present(dashboard)
                    time.sleep(.025)
                    continue

                if not desktop_overlay.initialized():
                    time.sleep(.015)
                    continue
                if landmarker is None:
                    try:
                        landmarker = tracking.enter_context(HandLandmarker.create_from_options(options))
                    except (OSError, ValueError, RuntimeError):
                        logging.exception("Hand tracking initialization failed")
                        stream_failure = "TRACKING ERROR"
                        continue
                if output and not output_started:
                    output.start()
                    output_started = True
                pressing = fist.contact or secondary.contact
                sample = cap.read(timeout=.03)
                if sample is None and not cap.stopped:
                    stalled = time.monotonic() - previous_time
                    if stalled < (.25 if pressing else 2.0):
                        continue
                if sample is None and pressing and not cap.stopped:
                    # Release the press if camera frames stop arriving.
                    fist.finish(cancel=True)
                    secondary.cancel(desktop_overlay.position)
                    if output:
                        output.cancel()
                    continue
                if sample is None:
                    logging.warning("Camera stream stopped or timed out")
                    stream_failure = "CAMERA UNAVAILABLE"
                    continue
                img, observation_time = sample
                # Scan less often until either hand returns.
                if (empty_since is not None and observation_time - empty_since > 1.5
                        and observation_time - last_detection < (1 / 12 if background else 1 / 20)):
                    continue

                try:
                    if img is None or not img.size:
                        raise ValueError("Empty camera frame")
                    img = cv2.flip(img, 1)
                    if lighting is not None:
                        img = lighting.apply(img)
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                except (cv2.error, ValueError, TypeError, RuntimeError):
                    logging.exception("Cannot process camera frame")
                    stream_failure = "CAMERA UNAVAILABLE"
                    continue

                # MediaPipe requires a later timestamp for every video frame.
                frame_timestamp_ms = max(last_stamp + 1, int((observation_time - start_time) * 1000))
                last_stamp = frame_timestamp_ms

                try:
                    detection_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
                except (RuntimeError, ValueError, OSError):
                    logging.exception("Hand tracking failed")
                    stream_failure = "TRACKING ERROR"
                    continue
                last_detection = observation_time
                if detection_result and detection_result.hand_landmarks:
                    empty_since = None
                elif empty_since is None:
                    empty_since = observation_time

                now = time.monotonic()
                # Ignore gestures from delayed frames.
                if now - observation_time > .25:
                    if now - previous_time > 2:
                        stream_failure = "CAMERA UNAVAILABLE"
                    continue
                dt = now - previous_time
                frame_interval += (dt - frame_interval) * (0.1 if frame_interval else 1)
                tracking_ms += (1000 * (now - observation_time) - tracking_ms) * (0.1 if tracking_ms else 1)
                hands_debug = []
                preview_hands = []
                preview_world = None
                active_fingers = None
                turn_palm = False
                palm, palm_span = None, None
                active_landmarks = None
                recognized_this_frame = set()

                if (
                    detection_result
                    and detection_result.hand_landmarks
                ):
                    for hand_index, hand_landmarks in enumerate(
                        detection_result.hand_landmarks
                    ):

                        # World coordinates preserve depth when a finger points at the camera.
                        world_landmarks = None
                        if (
                            detection_result.hand_world_landmarks
                            and hand_index
                            < len(detection_result.hand_world_landmarks)
                        ):
                            world_landmarks = (
                                detection_result.hand_world_landmarks[hand_index]
                            )

                        fingers, confidence = classify_hand_pose(
                            world_landmarks or hand_landmarks
                        )

                        handedness = "UNKNOWN"
                        if (
                            detection_result.handedness
                            and hand_index < len(detection_result.handedness)
                            and detection_result.handedness[hand_index]
                        ):
                            handedness = detection_result.handedness[
                                hand_index
                            ][0].category_name.upper()
                            # Swap the labels to match the mirrored preview.
                            if handedness == "LEFT":
                                handedness = "RIGHT"
                            elif handedness == "RIGHT":
                                handedness = "LEFT"

                        active = handedness == selected_hand and active_landmarks is None
                        if active:
                            active_fingers = fingers
                            palm, palm_span = measure_joystick(hand_landmarks, img.shape)
                        resumed = (active and joystick.hybrid and
                                   joystick.can_resume(handedness, palm, dt))
                        continuing = resumed or (handedness in recognized_last_frame and
                                                 (not active or joystick.hand == handedness))
                        facing = continuing or palm_faces_camera(
                            world_landmarks or hand_landmarks, handedness,
                            None if world_landmarks else img.shape)
                        recognized = recognize_palm(confidence, continuing, facing)
                        if active:
                            turn_palm = not facing and confidence >= PALM_ENTER_CONFIDENCE
                        if peace_pose(fingers) or (prefs.right_click and point_pose(fingers)):
                            recognized = False
                        if recognized and handedness in ("LEFT", "RIGHT"):
                            recognized_this_frame.add(handedness)

                        hands_debug.append(
                            (
                                handedness,
                                fingers,
                                recognized,
                                confidence,
                            )
                        )
                        if active:
                            active_landmarks = hand_landmarks
                            preview_world = world_landmarks

                        if not (background or guide or shortcuts):
                            preview_hands.append((hand_landmarks, active))

                recognized_last_frame = recognized_this_frame
                active_action = get_active_action(hands_debug, selected_hand)
                reset_pointer, reset_pending = reset_pending, False
                if reset_pointer:
                    joystick.reset()
                aiming = active_action == "OPEN PALM"
                can_aim = True
                lock_pointer = False
                right_event = None
                was_pointing = point.position is not None
                if (not prefs.right_click or reset_pointer
                        or fist.contact or secondary.contact or now - observation_time > .25):
                    point.clear()
                else:
                    right_event = point.update(
                        observation_time, {s: f for s, f, _, _ in hands_debug},
                        selected_hand, secondary_mode, desktop_overlay.position)
                pointing = point.position is not None
                if pointing:
                    if not was_pointing:
                        fist.clear()
                        secondary.cancel(desktop_overlay.position)
                    lock_pointer = not was_pointing
                    joystick.position[:] = point.position
                    event = None
                    can_aim = False
                else:
                    previous_status = fist.status
                    was_dragging = fist.dragging
                    drag_braking = fist.motion.brake_remaining > 0
                    secondary_event = None
                    if reset_pointer or joystick.hand not in (None, selected_hand):
                        event = fist.finish(cancel=True)
                        secondary_event = secondary.cancel(desktop_overlay.position)
                    else:
                        event = None
                        if secondary_mode != SecondaryMode.ONLY and not secondary.contact:
                            event = fist.update(
                                observation_time, palm, active_fingers, aiming,
                                joystick.origin is not None, desktop_overlay.position, joystick.gain,
                                palm_span=palm_span, dt=dt,
                            )
                        if secondary_mode != SecondaryMode.OFF:
                            other = "LEFT" if selected_hand == "RIGHT" else "RIGHT"
                            other_fingers = next((f for side, f, _, _ in hands_debug if side == other), None)
                            secondary_event = secondary.update(
                                observation_time, other_fingers, desktop_overlay.position,
                                busy=fist.contact or event is not None,
                            )
                            if secondary.contact:
                                fist.clear()
                    if fist.status or event:
                        can_aim = False
                        lock_pointer = previous_status is None or fist.status is None
                        # Stop at the visible cursor so smoothing cannot move it after release.
                        if event and was_dragging and (
                            event.kind == "TOUCH UP" or
                            (event.kind == "TOUCH MOVE" and not drag_braking
                             and fist.motion.brake_remaining > 0)
                        ):
                            fist.position = tuple(desktop_overlay.position)
                            fist.motion.position[:] = fist.position
                            event = replace(event, position=fist.position)
                            lock_pointer = True
                        if not reset_pointer:
                            joystick.position[:] = fist.position
                    if secondary_event:
                        event = secondary_event
                was_braking = joystick.brake_remaining > 0
                joystick.update(
                    palm if aiming and can_aim else None,
                    selected_hand,
                    dt,
                    palm_span=palm_span,
                    missing=can_aim and (active_landmarks is None or
                                         (joystick.hybrid and not aiming)),
                )
                brake_started = not was_braking and joystick.brake_remaining > 0
                if brake_started:
                    # Discard queued smoothing travel at the visible cursor.
                    joystick.position[:] = desktop_overlay.position
                    if secondary_mode != SecondaryMode.ONLY and not secondary.contact:
                        fist.arm_after_stop(joystick.position, joystick.gain)
                elif fist.stopped and any(joystick.velocity):
                    fist.stopped = False
                    fist.gain = joystick.gain
                previous_time = now
                display_action = fist.status or active_action
                if secondary.contact:
                    display_action = "SECONDARY PRESS"
                if turn_palm and display_action == "NULL":
                    display_action = "TURN PALM"
                if now < input_blocked_until:
                    display_action = "INPUT BLOCKED"
                if display_action == "OPEN PALM" and joystick.origin is None:
                    display_action = "SETTLING"
                pressing = fist.contact or secondary.contact
                if pointing:
                    display_action = "RIGHT CLICK" if point.fired else "POINT HOLD"
                style = ("precision" if pointing else
                         "contact" if pressing else
                         "precision" if fist.paused else
                         "closing" if fist.status else
                         "lost" if active_landmarks is None else
                         "inactive" if not aiming else
                         "settling" if joystick.origin is None else
                         "precision" if joystick.hybrid and joystick.blend < 0.5 else "active")
                motion = fist.motion if fist.contact else joystick
                effective = smoothing * (1 - 0.40 * motion.response)
                if motion.hybrid:
                    # Fine motion is already filtered by the palm tracker.
                    effective = smoothing * (0.35 + 0.25 * motion.response)
                animation = dict(
                    show=aiming or reset_pointer or fist.paused or pressing or pointing,
                    point_progress=point.progress,
                    high_contrast=controls.preferences.high_contrast,
                    travel_color=motion.travel_color if fist.missing is None and fist.opening is None else 0,
                    smoothing=effective * (1 - .55 * motion.slowdown),
                    reset=reset_pointer or brake_started or lock_pointer, style=style,
                )
                if selected_hand is None:
                    display_action = "OFF"
                elif output is None:
                    desktop_overlay.update(joystick.position, **animation)
                elif not output.submit(event, joystick.position,
                                       (aiming and can_aim) or pointing or fist.paused or
                                       fist.status == "CLOSING" or bool(event and event.kind == "TOUCH UP"),
                                       continuous=secondary.contact, **animation):
                    print(f"Touch input interrupted: {touchscreen.last_error}")
                    fist.clear()
                    secondary.cancel(desktop_overlay.position)
                    input_blocked_until = now + 1.0
                elif right_event:
                    if desktop_input is None:
                        desktop_input = DesktopInput()
                    if not desktop_input.dispatch(right_event):
                        display_action = "INPUT BLOCKED"
                        print("Windows blocked the right click.")
                # Keep input at camera speed, even when the dashboard is hidden.
                if now - last_preview >= 1 / (24 if pressing else 40):
                    last_preview = now
                    popup_visible = popup_enabled and selected_hand is not None
                    if popup_visible:
                        desktop_overlay.preview.publish_pointer(
                            img.shape, active_landmarks,
                            side=selected_hand, aiming=aiming, world=preview_world,
                            travel=animation["travel_color"], pressed=pressing,
                        )
                    if background:
                        continue
                    for landmarks, active in preview_hands:
                        mp_draw.draw_landmarks(
                            img, landmarks, HAND_CONNECTIONS,
                            landmark_drawing_spec=mp_draw.DrawingSpec(
                                color=(219, 200, 175) if active else (192, 192, 192),
                                thickness=1, circle_radius=2),
                            connection_drawing_spec=mp_draw.DrawingSpec(
                                color=(218, 211, 200) if active else (164, 164, 164), thickness=1),
                        )
                    img = draw_debug_view(
                        img, hands_debug, selected_hand, motion, display_action, preview=preview_input,
                        auto_lighting=lighting is not None, smoothing=smoothing,
                        pointer=desktop_overlay.position if details else None,
                        controls=controls, details=details, guide=guide,
                        shortcuts=shortcuts, popup=popup_visible, secondary_mode=secondary_mode,
                        fps=1 / max(frame_interval, 0.001), tracking_ms=tracking_ms,
                    )
                    window.present(img)

    except KeyboardInterrupt:
        print("\nProgram interrupted.")

    finally:
        # Always release the camera and close the window, even if a driver fails.
        with ExitStack() as cleanup:
            cleanup.callback(window.shutdown)
            if desktop_overlay is not None:
                cleanup.callback(desktop_overlay.close)
            if closing is not None:
                cleanup.callback(closing.release)
            if cap is not None:
                cleanup.callback(cap.release)
            if touchscreen is not None:
                cleanup.callback(touchscreen.close)
            if output is not None:
                cleanup.callback(output.close)
            if opening is not None:
                opening.cancelled.set()
                opening.join(timeout=1)
                if not opening.is_alive() and opening.result is not None:
                    opening.result.release()
