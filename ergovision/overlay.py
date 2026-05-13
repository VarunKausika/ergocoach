"""OpenCV drawing helpers — skeleton overlay and HUD."""

from __future__ import annotations

import cv2
import numpy as np

# COCO upper-body skeleton connections (index pairs)
_SKELETON = [
    (0, 1), (0, 2),          # nose → eyes
    (1, 3), (2, 4),          # eyes → ears
    (3, 5), (4, 6),          # ears → shoulders
    (5, 6),                  # shoulder bar
    (5, 7), (7, 9),          # left arm
    (6, 8), (8, 10),         # right arm
]

_GREEN  = (0, 210, 0)
_YELLOW = (0, 210, 210)
_RED    = (0, 60, 220)
_WHITE  = (220, 220, 220)
_GREY   = (130, 130, 130)
_DARK   = (18, 18, 18)


def _score_color(score: float) -> tuple[int, int, int]:
    if score >= 75:
        return _GREEN
    if score >= 50:
        return _YELLOW
    return _RED


def draw_skeleton(frame: np.ndarray, kps: np.ndarray, min_conf: float = 0.3) -> np.ndarray:
    out = frame.copy()
    for a, b in _SKELETON:
        if kps[a, 2] >= min_conf and kps[b, 2] >= min_conf:
            cv2.line(out,
                     (int(kps[a, 0]), int(kps[a, 1])),
                     (int(kps[b, 0]), int(kps[b, 1])),
                     _GREEN, 2, cv2.LINE_AA)
    for i in range(11):  # upper-body only
        if kps[i, 2] >= min_conf:
            cv2.circle(out, (int(kps[i, 0]), int(kps[i, 1])), 5, (0, 80, 255), -1, cv2.LINE_AA)
    return out


def draw_hud(
    frame: np.ndarray,
    score: float,
    metrics: dict,
    session_elapsed_sec: float,
    last_break_sec: float | None,
    paused: bool = False,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    hud_h = 130

    # Semi-transparent HUD background
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - hud_h), (w, h), _DARK, -1)
    cv2.addWeighted(overlay, 0.85, out, 0.15, 0, out)

    color = _score_color(score)
    label = "GOOD" if score >= 75 else ("FAIR" if score >= 50 else "POOR")

    # Score text
    cv2.putText(out, f"SCORE  {score:.0f} / 100   [{label}]",
                (14, h - hud_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    # Score bar
    bar_x, bar_y, bar_w, bar_h2 = 14, h - hud_h + 40, 220, 12
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h2), (55, 55, 55), -1)
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + int(bar_w * score / 100), bar_y + bar_h2), color, -1)

    # Per-metric row
    metric_defs = [
        ("Neck",  metrics.get("neck_angle"),         "°",  20.0, True),
        ("Sym",   metrics.get("shoulder_symmetry"),  "",   0.10, True),
        ("Tilt",  metrics.get("head_tilt"),          "°",  10.0, True),
        ("Wrist", metrics.get("wrist_position"),     "px", 0.0,  False),  # positive is good
    ]
    x = 14
    for name, val, unit, threshold, lower_is_better in metric_defs:
        if val is not None:
            good = (val <= threshold) if lower_is_better else (val >= threshold)
            c = _GREEN if good else _RED
            mark = "+" if good else "!"
            text = f"{name}:{val:.1f}{unit}{mark}"
        else:
            c = _GREY
            text = f"{name}:--"
        cv2.putText(out, text, (x, h - hud_h + 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, c, 1, cv2.LINE_AA)
        x += 115

    # Session / break info
    m, s = divmod(int(session_elapsed_sec), 60)
    brk_str = f"{int(last_break_sec // 60)}m ago" if last_break_sec is not None else "none"
    cv2.putText(out, f"Session: {m}m {s:02d}s   |   Last break: {brk_str}",
                (14, h - hud_h + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.48, _WHITE, 1, cv2.LINE_AA)

    # Controls
    cv2.putText(out, "[P] Pause  [Q] Quit",
                (w - 190, h - hud_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.44, _GREY, 1, cv2.LINE_AA)

    if paused:
        cv2.putText(out, "PAUSED — press R to resume",
                    (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, _YELLOW, 2, cv2.LINE_AA)

    return out
