"""Pose and shade the two bundled WebXR hand meshes for the small popup."""
import json
import struct

import cv2
import numpy as np

from aircursor.paths import ASSETS


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def palm_frame(points):
    forward = unit(points[9] - points[0])
    normal = unit(np.cross(points[5] - points[17], forward))
    return np.stack((np.cross(forward, normal), forward, normal))


def finger_frames(bones, across):
    # Preserve each finger's bend axis even when the tip folds back on itself.
    along = unit(bones)
    normal = unit(np.cross(across, along))
    return np.stack((np.cross(along, normal), along, normal), axis=1)


def natural_directions(points, frame, palm_sign, live=1.):
    """Infer coordinated curls in palm space, independent of camera angle."""
    local = (points - points[0]) @ frame.T
    span = max(np.linalg.norm(local[5] - local[17]), 1e-6)
    fingers = local[5:].reshape(4, 4, 3)
    bones = np.diff(fingers, axis=1)
    lengths = np.linalg.norm(bones, axis=2)
    measured = unit(bones)

    # Estimate curl mostly from the longer segments because the tip is often hidden.
    weights = np.clip(lengths / span * 10, 0, 1) * [0.48, 0.40, 0.12]
    forward = (measured[:, :, 1] * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), .001)
    curl = np.clip((.98 - forward) / 1.32, 0, 1)
    # A misplaced tip alone shouldn't curl an otherwise straight finger.
    curl = np.minimum(curl, .06 + 1.6 * (1 - measured[:, :2, 1].mean(axis=1)))
    neighbors = np.array([curl[1], (curl[0] + curl[2]) / 2,
                          (curl[1] + curl[3]) / 2, curl[2]])
    reliability = np.clip(weights.sum(axis=1) / .8, 0, 1)
    # If a joint jumps across the hand, estimate curl from nearby fingers.
    sideways = np.abs(measured[:, :2, 0]).max(axis=1)
    reliability *= np.clip((.85 - sideways) / .35, 0, 1)
    curl = neighbors + (curl - neighbors) * reliability * [.97, .94, .86, .89]

    # Limit sideways motion at the knuckle so fingers cannot cross.
    spread = np.arctan2(measured[:, 0, 0], np.maximum(.1, measured[:, 0, 1]))
    fan = np.deg2rad([9, 2, -5, -13])
    spread = (fan + live * .55 * reliability * np.clip(spread - fan, -.13, .13)) * (1 - live * curl)
    bend = live * np.deg2rad([3, 8, 11] + curl[:, None] * [73, 147, 197])
    result = np.empty((5, 3, 3), dtype=np.float32)
    result[1:, :, 0] = np.sin(spread[:, None]) * np.cos(bend)
    result[1:, :, 1] = np.cos(spread[:, None]) * np.cos(bend)
    result[1:, :, 2] = palm_sign * np.sin(bend)

    # Use finger curl to estimate the thumb position when a fist hides it.
    reach = (.7 * local[4, 0] + .3 * local[3, 0]) / span
    folded = np.clip((1.05 - reach) / .91, 0, 1)
    folded = live * max(folded, .79 * curl.mean())
    arc = np.deg2rad([23, 15, 8] + folded * np.array([48, 121, 172]))
    lift = np.deg2rad([49, 45, 43] - folded * np.array([14, 16, 35]))
    result[0] = np.stack((np.cos(arc) * np.cos(lift), np.sin(lift),
                          palm_sign * np.sin(arc) * np.cos(lift)), axis=1)
    return result @ frame


class HandModel:
    # MediaPipe skips the four non-thumb metacarpals in the WebXR rig.
    JOINTS = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14,
                       16, 17, 18, 19, 21, 22, 23, 24])
    BONES = JOINTS[1:].reshape(5, 4)[:, :3].ravel()
    SIZE = 288

    def __init__(self, side):
        self.palm_sign = 1 if side == "right" else -1
        self.idle_frame = np.diag([-self.palm_sign, -1, -self.palm_sign]).astype(np.float32)
        # These particular GLBs use tightly packed, non-interleaved arrays.
        data = (ASSETS / "webxr" / f"{side}.glb").read_bytes()
        length = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + length])

        def array(index, dtype, width):
            accessor = doc["accessors"][index]
            view = doc["bufferViews"][accessor["bufferView"]]
            offset = 28 + length + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            return np.frombuffer(data, dtype, accessor["count"] * width, offset).reshape(-1, width)

        vertices = array(0, "<f4", 3)
        joints = array(3, "u1", 4)
        weights = array(4, "<f4", 4)
        self.faces = array(5, "<u2", 1).reshape(-1, 3).astype(np.intp)
        inverse = array(6, "<f4", 16).reshape(-1, 4, 4).transpose(0, 2, 1)
        rest = np.linalg.inv(inverse)[:, :3, 3]
        if side == "left":
            rest = rest[::-1]
            joints = 24 - joints
        self.rest = rest - rest[0]
        self.palm = palm_frame(rest[self.JOINTS])
        self.joints = joints.astype(np.intp)
        self.weights = weights[..., None]
        self.offsets = (vertices[:, None] - rest[joints]) * self.weights
        bones = self.rest[self.BONES + 1] - self.rest[self.BONES]
        self.lengths = np.linalg.norm(bones, axis=1).reshape(5, 3, 1)
        # The thumb bends across the palm, the other fingers toward it.
        axes = np.repeat(self.palm[0][None], 15, axis=0)
        axes[:3] = self.palm[1]
        self.axes = axes
        self.bind = finger_frames(bones, axes)
        self.palette = [(int(v * .90), int(v * .95), v, 255) for v in range(256)]

    def pose(self, points, live=1.):
        if live == 0:
            target = self.idle_frame
            points = self.rest[self.JOINTS] @ self.palm.T @ target
        else:
            target = palm_frame(points)
            if np.linalg.norm(target[2]) < .9:
                return None
            target[2] *= -1  # mirrored camera
        directions = natural_directions(points, target, self.palm_sign, live)
        if 0 < live < 1:
            # Rotate the palm as a unit so a half turn cannot flatten the fingers.
            rotation, _ = cv2.Rodrigues(self.idle_frame.T @ target)
            blended = self.idle_frame @ cv2.Rodrigues(rotation * live)[0]
            directions = directions @ target.T @ blended
            target = blended
        palm = self.palm.T @ target
        centers = self.rest @ palm
        rotations = np.repeat(palm[None], 25, axis=0)
        axes = self.axes @ palm
        frames = finger_frames(directions.reshape(-1, 3), axes)
        frames[:, 2] *= -1
        rotations[self.BONES] = self.bind.transpose(0, 2, 1) @ frames
        # Rebuild each chain with the mesh's own bone lengths.
        roots = self.JOINTS[1:].reshape(5, 4)[:, 0]
        ends = roots[:, None] + np.arange(1, 4)
        centers[ends] = centers[roots, None] + np.cumsum(unit(directions) * self.lengths, axis=1)
        rotations[ends[:, -1]] = rotations[ends[:, -2]]
        rotated = np.einsum("vki,vkij->vkj", self.offsets, rotations[self.joints])
        return (rotated + centers[self.joints] * self.weights).sum(axis=1)

    def render(self, points, size=SIZE, live=1.):
        vertices = self.pose(np.asarray(points, np.float32).reshape(21, 3) if live else None, live)
        if vertices is None:
            return None
        center = (vertices.max(axis=0) + vertices.min(axis=0)) * .5
        vertices -= center
        xy = vertices[:, :2]
        radius = max(.085, np.linalg.norm(xy, axis=1).max())
        idle = 1 - live
        scale = self.SIZE * .46 * (1 - .12 * idle) / radius
        screen = np.rint(xy * scale + self.SIZE / 2).astype(np.int32)
        triangles = vertices[self.faces]
        normals = unit(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]))
        # Reflected winding. Draw visible facets from far to near, with
        # an upper-left key light and a softer frontal fill.
        visible = np.flatnonzero(normals[:, 2] > 0)
        order = visible[np.argsort(-triangles[visible, :, 2].mean(axis=1))]
        light = normals[order] @ np.array([.42, .55, .72], np.float32)
        shades = (np.clip(137 + 106 * light, 92, 242) * (1 - .18 * idle)).astype(np.uint8)
        image = np.zeros((self.SIZE, self.SIZE, 4), np.uint8)
        for polygon, shade in zip(screen[self.faces[order]], shades):
            cv2.fillConvexPoly(image, polygon, self.palette[shade])
        if idle:
            # Center the visible hand so the extended thumb does not push the palm aside.
            moments = cv2.moments(image[:, :, 3])
            if moments["m00"]:
                mid = (self.SIZE - 1) / 2
                dx = idle * (mid - moments["m10"] / moments["m00"])
                dy = idle * (mid - moments["m01"] / moments["m00"])
                transform = np.float32([[1, 0, dx], [0, 1, dy]])
                image = cv2.warpAffine(image, transform, (self.SIZE, self.SIZE))
        if size < self.SIZE:
            return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        return image
