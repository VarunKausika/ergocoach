"""Composite ergonomic score (0–100) from per-metric sub-scores."""

from __future__ import annotations

DEFAULT_WEIGHTS = {
    "neck": 0.30,
    "symmetry": 0.15,
    "tilt": 0.10,
    "distance": 0.15,
    "hunch": 0.20,
    "wrist": 0.10,
}


def _piecewise_score(value: float, good_max: float, bad_max: float) -> float:
    """Maps value → [0, 100]. value=0 → 100, value=good_max → 70, value=bad_max → 0."""
    if value <= good_max:
        return 100.0 - (30.0 * value / good_max)
    return max(0.0, 70.0 * (1.0 - (value - good_max) / (bad_max - good_max)))


def _wrist_score(offset: float) -> float:
    """Positive offset = wrists at/below elbows (good). Negative = wrists raised (bad)."""
    if offset >= 0:
        return 100.0
    return max(0.0, 100.0 + offset * 2.0)  # -2 pts per pixel raised


def compute_composite_score(
    metrics: dict, weights: dict | None = None
) -> tuple[float, dict]:
    """
    Returns (composite_score, sub_scores_dict).
    None values in metrics are skipped and their weight is redistributed.
    """
    w = weights or DEFAULT_WEIGHTS
    sub: dict[str, float | None] = {}

    def _angle(key: str, metric_key: str, good_max: float, bad_max: float) -> None:
        val = metrics.get(metric_key)
        sub[key] = _piecewise_score(val, good_max, bad_max) if val is not None else None

    _angle("neck",     "neck_angle",          20.0, 40.0)
    _angle("symmetry", "shoulder_symmetry",   0.10, 0.25)
    _angle("tilt",     "head_tilt",           10.0, 25.0)

    # Calibration-relative ratio: 1.0 = baseline, deviation scored
    dist = metrics.get("screen_distance_proxy")
    sub["distance"] = _piecewise_score(abs(dist - 1.0), 0.2, 0.6) if dist is not None else None

    # Calibration-relative hunch: 1.0 = baseline, higher = more hunched
    hunch = metrics.get("shoulder_hunch")
    sub["hunch"] = _piecewise_score(max(0.0, hunch - 1.0), 0.1, 0.4) if hunch is not None else None

    wrist = metrics.get("wrist_position")
    sub["wrist"] = _wrist_score(wrist) if wrist is not None else None

    # Weighted average, redistributing weight from None sub-scores
    total_w = sum(w.get(k, 0.0) for k, s in sub.items() if s is not None)
    weighted_sum = sum(w.get(k, 0.0) * s for k, s in sub.items() if s is not None)
    composite = round(weighted_sum / total_w, 1) if total_w > 0 else 0.0
    return composite, sub