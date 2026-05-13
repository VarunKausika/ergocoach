"""Pure geometry calculations on COCO keypoint arrays (shape: 17 x 3, columns: x, y, conf)."""

from __future__ import annotations

import numpy as np

# COCO keypoint indices
NOSE = 0
LEFT_EYE, RIGHT_EYE = 1, 2
LEFT_EAR, RIGHT_EAR = 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10

_MIN_CONF = 0.3


def _visible(kps: np.ndarray, *indices: int, min_conf: float = _MIN_CONF) -> bool:
    return all(kps[i, 2] >= min_conf for i in indices)


def _angle_with_vertical(vec: np.ndarray) -> float:
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return 0.0
    cos_a = np.dot(vec, [0.0, -1.0]) / norm   # [0,-1] = up in image coords
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def _angle_with_horizontal(vec: np.ndarray) -> float:
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return 0.0
    cos_a = abs(np.dot(vec, [1.0, 0.0])) / norm
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def compute_neck_angle(kps: np.ndarray) -> float | None:
    """Angle between ear-midpoint → shoulder-midpoint vector and the vertical. < 20° is healthy."""
    if not _visible(kps, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER):
        return None
    ear_mid = (kps[LEFT_EAR, :2] + kps[RIGHT_EAR, :2]) / 2
    shoulder_mid = (kps[LEFT_SHOULDER, :2] + kps[RIGHT_SHOULDER, :2]) / 2
    return _angle_with_vertical(ear_mid - shoulder_mid)


def compute_shoulder_symmetry(kps: np.ndarray) -> float | None:
    """Abs Y-diff between shoulders, normalized by shoulder width. < 0.1 is healthy."""
    if not _visible(kps, LEFT_SHOULDER, RIGHT_SHOULDER):
        return None
    width = abs(kps[RIGHT_SHOULDER, 0] - kps[LEFT_SHOULDER, 0])
    if width < 1.0:
        return None
    return float(abs(kps[LEFT_SHOULDER, 1] - kps[RIGHT_SHOULDER, 1]) / width)


def compute_head_tilt(kps: np.ndarray) -> float | None:
    """Angle of the ear-to-ear line vs horizontal. < 10° is healthy."""
    if not _visible(kps, LEFT_EAR, RIGHT_EAR):
        return None
    return _angle_with_horizontal(kps[RIGHT_EAR, :2] - kps[LEFT_EAR, :2])


def compute_screen_distance(kps: np.ndarray, baseline: float | None = None) -> float | None:
    """
    Ratio of shoulder-width to eye-width.
    With baseline: returns ratio / baseline (1.0 = same as calibrated distance).
    Without baseline: returns raw ratio (not directly scoreable).
    """
    if not _visible(kps, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_EYE, RIGHT_EYE):
        return None
    shoulder_w = float(np.linalg.norm(kps[RIGHT_SHOULDER, :2] - kps[LEFT_SHOULDER, :2]))
    eye_w = float(np.linalg.norm(kps[RIGHT_EYE, :2] - kps[LEFT_EYE, :2]))
    if eye_w < 1.0:
        return None
    ratio = shoulder_w / eye_w
    return ratio / baseline if baseline else ratio


def compute_shoulder_hunch(kps: np.ndarray, baseline: float | None = None) -> float | None:
    """
    Average vertical distance from ear to shoulder, normalized by shoulder width.
    With baseline: returns ratio / baseline (1.0 = same as calibration, > 1 = more hunched).
    Without baseline: returns raw normalized value.
    """
    if not _visible(kps, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER):
        return None
    width = abs(kps[RIGHT_SHOULDER, 0] - kps[LEFT_SHOULDER, 0]) + 1e-6
    left_drop = kps[LEFT_SHOULDER, 1] - kps[LEFT_EAR, 1]
    right_drop = kps[RIGHT_SHOULDER, 1] - kps[RIGHT_EAR, 1]
    raw = float((left_drop + right_drop) / 2.0 / width)
    return raw / baseline if baseline else raw


def compute_wrist_position(kps: np.ndarray) -> float | None:
    """
    Average (wrist_y - elbow_y). Positive = wrists below elbows (good).
    Negative = wrists raised above elbows (bad ergonomics).
    """
    offsets = []
    for wrist, elbow in ((LEFT_WRIST, LEFT_ELBOW), (RIGHT_WRIST, RIGHT_ELBOW)):
        if _visible(kps, wrist, elbow):
            offsets.append(float(kps[wrist, 1] - kps[elbow, 1]))
    return float(np.mean(offsets)) if offsets else None


def extract_all_metrics(kps: np.ndarray, calibration: dict | None = None) -> dict:
    cal = calibration or {}
    has_cal = bool(cal)
    return {
        "neck_angle": compute_neck_angle(kps),
        "shoulder_symmetry": compute_shoulder_symmetry(kps),
        "head_tilt": compute_head_tilt(kps),
        "screen_distance_proxy": compute_screen_distance(kps, cal.get("baseline_distance_ratio")) if has_cal else None,
        "shoulder_hunch": compute_shoulder_hunch(kps, cal.get("baseline_hunch_distance")) if has_cal else None,
        "wrist_position": compute_wrist_position(kps),
    }