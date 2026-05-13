import numpy as np
import pytest

from ergovision.keypoint_geometry import (
    LEFT_EAR, LEFT_EYE, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST,
    RIGHT_EAR, RIGHT_EYE, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST,
    compute_neck_angle, compute_shoulder_symmetry, compute_head_tilt,
    compute_screen_distance, compute_wrist_position,
)


def _kps(points: dict) -> np.ndarray:
    """Build a (17, 3) keypoint array; unspecified points have confidence 0."""
    kps = np.zeros((17, 3), dtype=np.float32)
    for idx, (x, y) in points.items():
        kps[idx] = [x, y, 0.95]
    return kps


# ── Neck angle ────────────────────────────────────────────────────────

def test_neck_angle_upright():
    # Ears directly above shoulders → near 0°
    kps = _kps({LEFT_EAR: (150, 100), RIGHT_EAR: (250, 100),
                  LEFT_SHOULDER: (150, 200), RIGHT_SHOULDER: (250, 200)})
    assert compute_neck_angle(kps) < 5.0

def test_neck_angle_forward():
    # Ears shifted forward → angle > 0°
    kps = _kps({LEFT_EAR: (100, 100), RIGHT_EAR: (200, 100),
                  LEFT_SHOULDER: (150, 200), RIGHT_SHOULDER: (250, 200)})
    assert compute_neck_angle(kps) > 10.0

def test_neck_angle_missing_returns_none():
    assert compute_neck_angle(np.zeros((17, 3))) is None


# ── Shoulder symmetry ─────────────────────────────────────────────────

def test_shoulder_symmetry_level():
    kps = _kps({LEFT_SHOULDER: (100, 200), RIGHT_SHOULDER: (300, 200)})
    assert compute_shoulder_symmetry(kps) < 0.01

def test_shoulder_symmetry_uneven():
    kps = _kps({LEFT_SHOULDER: (100, 180), RIGHT_SHOULDER: (300, 220)})
    assert compute_shoulder_symmetry(kps) > 0.1

def test_shoulder_symmetry_missing_returns_none():
    assert compute_shoulder_symmetry(np.zeros((17, 3))) is None


# ── Head tilt ─────────────────────────────────────────────────────────

def test_head_tilt_level():
    kps = _kps({LEFT_EAR: (100, 150), RIGHT_EAR: (300, 150)})
    assert compute_head_tilt(kps) < 2.0

def test_head_tilt_tilted():
    kps = _kps({LEFT_EAR: (100, 140), RIGHT_EAR: (300, 170)})
    assert compute_head_tilt(kps) > 5.0

def test_head_tilt_missing_returns_none():
    assert compute_head_tilt(np.zeros((17, 3))) is None


# ── Screen distance ───────────────────────────────────────────────────

def test_screen_distance_missing_returns_none():
    assert compute_screen_distance(np.zeros((17, 3))) is None

def test_screen_distance_normalized():
    kps = _kps({LEFT_SHOULDER: (50, 200), RIGHT_SHOULDER: (250, 200),
                  LEFT_EYE: (120, 100), RIGHT_EYE: (180, 100)})
    raw = compute_screen_distance(kps, baseline=None)
    assert raw is not None and raw > 0
    normalized = compute_screen_distance(kps, baseline=raw)
    assert normalized == pytest.approx(1.0, abs=0.01)


# ── Wrist position ────────────────────────────────────────────────────

def test_wrist_position_good():
    # Wrists below elbows (higher Y in image)
    kps = _kps({LEFT_ELBOW: (100, 200), LEFT_WRIST: (100, 240),
                  RIGHT_ELBOW: (300, 200), RIGHT_WRIST: (300, 240)})
    assert compute_wrist_position(kps) > 0  # positive = good

def test_wrist_position_bad():
    # Wrists above elbows
    kps = _kps({LEFT_ELBOW: (100, 240), LEFT_WRIST: (100, 200),
                  RIGHT_ELBOW: (300, 240), RIGHT_WRIST: (300, 200)})
    assert compute_wrist_position(kps) < 0  # negative = bad

def test_wrist_position_missing_returns_none():
    assert compute_wrist_position(np.zeros((17, 3))) is None
