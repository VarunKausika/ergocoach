import pytest

from ergovision.scoring import (
    _piecewise_score,
    _wrist_score,
    compute_composite_score,
)


# ── Piecewise score ───────────────────────────────────────────────────

def test_piecewise_zero_is_perfect():
    assert _piecewise_score(0, 20, 40) == 100.0

def test_piecewise_at_good_max_is_70():
    assert _piecewise_score(20, 20, 40) == pytest.approx(70.0, abs=0.1)

def test_piecewise_at_bad_max_is_zero():
    assert _piecewise_score(40, 20, 40) == pytest.approx(0.0, abs=0.1)

def test_piecewise_beyond_bad_clamps_to_zero():
    assert _piecewise_score(100, 20, 40) == 0.0


# ── Wrist score ───────────────────────────────────────────────────────

def test_wrist_positive_is_100():
    assert _wrist_score(30) == 100.0

def test_wrist_zero_is_100():
    assert _wrist_score(0) == 100.0

def test_wrist_negative_degrades():
    assert _wrist_score(-10) < 100.0
    assert _wrist_score(-10) > 0.0

def test_wrist_very_negative_clamps_to_zero():
    assert _wrist_score(-100) == 0.0


# ── Composite score ───────────────────────────────────────────────────

def test_composite_all_perfect():
    metrics = {
        "neck_angle": 0.0,
        "shoulder_symmetry": 0.0,
        "head_tilt": 0.0,
        "screen_distance_proxy": 1.0,
        "shoulder_hunch": 1.0,
        "wrist_position": 20.0,
    }
    score, _ = compute_composite_score(metrics)
    assert score > 90.0

def test_composite_all_bad():
    metrics = {
        "neck_angle": 50.0,
        "shoulder_symmetry": 0.5,
        "head_tilt": 30.0,
        "screen_distance_proxy": 2.0,
        "shoulder_hunch": 2.0,
        "wrist_position": -60.0,
    }
    score, _ = compute_composite_score(metrics)
    assert score < 20.0

def test_composite_none_metrics_skipped():
    score, sub = compute_composite_score({"neck_angle": 5.0})
    assert 0.0 <= score <= 100.0
    assert sub["neck"] is not None
    assert sub["symmetry"] is None

def test_composite_custom_weights():
    metrics = {
        "neck_angle": 0.0,         # perfect neck
        "shoulder_symmetry": 0.5,  # bad symmetry
    }
    score_neck_only, _ = compute_composite_score(
        metrics,
        weights={"neck": 1.0, "symmetry": 0.0, "tilt": 0.0, "distance": 0.0, "hunch": 0.0, "wrist": 0.0},
    )
    assert score_neck_only == pytest.approx(100.0, abs=0.1)

def test_composite_empty_metrics_returns_zero():
    score, _ = compute_composite_score({})
    assert score == 0.0
