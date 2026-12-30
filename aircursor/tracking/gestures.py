"""Measure palm position and finger poses from MediaPipe landmarks."""
import math

# A tucked thumb can stay almost straight, so allow more extension.
FINGER_CLOSED_THRESHOLD = 55
THUMB_CLOSED_THRESHOLD = 75
# Fingers pointing at the camera often look slightly bent.
OPEN_THRESHOLD = 65
THUMB_OPEN_THRESHOLD = 85
PALM_ENTER_CONFIDENCE = 0.90
PALM_HOLD_CONFIDENCE = 0.50
PALM_ENTRY_TILT = 35  # degrees away from facing the camera


def distance(point_a, point_b):
    """Measure 3D distance in the landmarks' coordinate system."""
    return math.sqrt(
        (point_a.x - point_b.x) ** 2
        + (point_a.y - point_b.y) ** 2
        + (point_a.z - point_b.z) ** 2
    )


def joint_angle(point_a, joint, point_c):
    """Return a 3D joint angle in degrees (0 to 180)."""
    vector_a = (
        point_a.x - joint.x,
        point_a.y - joint.y,
        point_a.z - joint.z,
    )
    vector_c = (
        point_c.x - joint.x,
        point_c.y - joint.y,
        point_c.z - joint.z,
    )

    length_a = math.sqrt(sum(component ** 2 for component in vector_a))
    length_c = math.sqrt(sum(component ** 2 for component in vector_c))

    if length_a == 0 or length_c == 0:
        return 0.0

    cosine = (
        sum(a * c for a, c in zip(vector_a, vector_c))
    ) / (length_a * length_c)

    # Floating-point rounding can produce values just outside acos's range.
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def percentage_between(value, closed_value, open_value):
    percentage = (value - closed_value) / (open_value - closed_value) * 100
    return max(0.0, min(100.0, percentage))


def state_from_openness(
    openness,
    closed_threshold=FINGER_CLOSED_THRESHOLD,
    open_threshold=OPEN_THRESHOLD,
):
    if openness <= closed_threshold:
        return "CLOSED"
    if openness >= open_threshold:
        return "OPEN"
    return "MID"


def classify_finger(landmarks, mcp, pip, dip, tip):
    """Estimate finger openness from the knuckle, joints and tip."""
    pip_angle = joint_angle(landmarks[mcp], landmarks[pip], landmarks[dip])
    dip_angle = joint_angle(landmarks[pip], landmarks[dip], landmarks[tip])

    # A straight finger has the same length along its joints as from base to tip.
    direct_length = distance(landmarks[mcp], landmarks[tip])
    chain_length = (
        distance(landmarks[mcp], landmarks[pip])
        + distance(landmarks[pip], landmarks[dip])
        + distance(landmarks[dip], landmarks[tip])
    )
    straightness = direct_length / chain_length if chain_length else 0.0
    openness = percentage_between(straightness, 0.72, 0.96)

    return {
        "state": state_from_openness(openness),
        "openness": openness,
        "straightness": straightness * 100,
        "pip_angle": pip_angle,
        "dip_angle": dip_angle,
    }


def palm_faces_camera(points, hand, frame_shape=None):
    """Use the wrist and outer two knuckles to estimate the palm normal."""
    if hand not in ("LEFT", "RIGHT") or len(points) < 18:
        return False
    # Image landmarks use frame width for x and depth. Scale y to match.
    aspect = frame_shape[0] / frame_shape[1] if frame_shape is not None else 1
    wrist = points[0]
    def edge(point):
        return point.x - wrist.x, (point.y - wrist.y) * aspect, point.z - wrist.z

    ax, ay, az = edge(points[5])
    bx, by, bz = edge(points[17])
    nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    length = math.hypot(nx, ny, nz)
    # Hand labels have already been swapped for the mirrored view.
    facing = nz if hand == "RIGHT" else -nz
    return (math.isfinite(length) and length > 1e-10 and
            facing / length >= math.cos(math.radians(PALM_ENTRY_TILT)))


def recognize_palm(confidence, was_open, facing=True):
    if was_open:
        return confidence >= PALM_HOLD_CONFIDENCE
    return facing and confidence >= PALM_ENTER_CONFIDENCE


def score_open_palm(fingers):
    """Allow natural thumb and pinky positions and a partly curled ring finger."""
    return min(
        1.0,
        fingers["INDEX"]["openness"] / OPEN_THRESHOLD,
        fingers["MIDDLE"]["openness"] / OPEN_THRESHOLD,
        fingers["RING"]["openness"] / 45,
    )



def measure_thumb(landmarks, palm_width):
    tip, index, pinky = landmarks[4], landmarks[5], landmarks[17]
    angle = joint_angle(landmarks[2], landmarks[3], tip)
    if not palm_width:
        return 0.0, angle

    tip_distance = distance(tip, index) / palm_width
    # A bent thumb can still stick out sideways.
    outward = sum(
        (getattr(tip, axis) - getattr(index, axis))
        * (getattr(index, axis) - getattr(pinky, axis))
        for axis in ("x", "y", "z")
    ) / palm_width ** 2
    extent = percentage_between(tip_distance, 0.55, 1.05)
    straightness = percentage_between(angle, 90, 165)
    spread = percentage_between(outward, 0.25, 0.65)
    return min(extent, max(straightness, spread)), angle


def classify_hand_pose(landmarks):
    """Return finger measurements and the open palm score."""
    fingers = {
        "INDEX": classify_finger(landmarks, 5, 6, 7, 8),
        "MIDDLE": classify_finger(landmarks, 9, 10, 11, 12),
        "RING": classify_finger(landmarks, 13, 14, 15, 16),
        "PINKY": classify_finger(landmarks, 17, 18, 19, 20),
    }

    palm_width = distance(landmarks[5], landmarks[17])
    thumb_openness, thumb_angle = measure_thumb(landmarks, palm_width)
    fingers["THUMB"] = {
        "state": state_from_openness(
            thumb_openness,
            closed_threshold=THUMB_CLOSED_THRESHOLD,
            open_threshold=THUMB_OPEN_THRESHOLD,
        ),
        "openness": thumb_openness,
        "straightness": None,
        "pip_angle": thumb_angle,
        "dip_angle": None,
    }

    return fingers, score_open_palm(fingers)


def palm_center(landmarks):
    points = [landmarks[i] for i in (0, 5, 9, 13, 17)]
    return (sum(p.x for p in points) / len(points),
            sum(p.y for p in points) / len(points))


def palm_span_pixels(landmarks, width, height):
    def length(a, b):
        return math.hypot((landmarks[a].x - landmarks[b].x) * width,
                          (landmarks[a].y - landmarks[b].y) * height)

    # Wrist-to-knuckle length remains useful when the palm turns edge-on.
    return max(length(5, 17), 0.85 * length(9, 0))


def measure_joystick(landmarks, frame_shape):
    """Express both axes and apparent palm size in units of frame width."""
    height, width = frame_shape[:2]
    x, y = palm_center(landmarks)
    span = palm_span_pixels(landmarks, width, height)
    if not (0 <= x <= 1 and 0 <= y <= 1 and 1 <= span <= math.hypot(width, height)):
        return None, None
    return (x, y * height / width), span / width


def get_active_action(hands_debug, selected_hand):
    """Only the primary palm can steer the pointer."""
    active_hand = next(
        (hand for hand in hands_debug if hand[0] == selected_hand),
        None,
    )

    if active_hand is None:
        return "NULL"

    return "OPEN PALM" if active_hand[2] else "NULL"
