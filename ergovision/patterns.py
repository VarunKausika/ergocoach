"""Temporal pattern analysis — fatigue slope, worst hour, break recovery, insights."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import numpy as np


def compute_fatigue_slope(timestamps: list[float], scores: list[float]) -> float:
    """Linear regression of score vs. hours since session start. Returns pts/hour (negative = degrading)."""
    if len(timestamps) < 10:
        return 0.0
    t0 = timestamps[0]
    hours = np.array([(t - t0) / 3600.0 for t in timestamps])
    scores_arr = np.array(scores, dtype=float)
    A = np.vstack([hours, np.ones(len(hours))]).T
    slope, _ = np.linalg.lstsq(A, scores_arr, rcond=None)[0]
    return round(float(slope), 2)


def compute_worst_hour(timestamps: list[float], scores: list[float]) -> int | None:
    """Returns the clock hour (0–23) with the lowest average score."""
    if not timestamps:
        return None
    hourly: defaultdict[int, list[float]] = defaultdict(list)
    for t, s in zip(timestamps, scores):
        hourly[datetime.fromtimestamp(t).hour].append(s)
    return min(hourly, key=lambda h: float(np.mean(hourly[h]))) if hourly else None


def compute_recovery_effect(breaks: list[dict], samples: list[dict]) -> dict:
    """Average score change in the 5 minutes before vs. after each break."""
    effects = []
    for brk in breaks:
        start, end = brk.get("start_time", 0), brk.get("end_time", 0)
        pre = [s["composite_score"] for s in samples
               if start - 300 < s["timestamp"] < start and s.get("composite_score") is not None]
        post = [s["composite_score"] for s in samples
                if end < s["timestamp"] < end + 300 and s.get("composite_score") is not None]
        if pre and post:
            effects.append({
                "duration_min": brk.get("duration_sec", 0) / 60.0,
                "improvement": float(np.mean(post)) - float(np.mean(pre)),
            })
    avg_imp = round(float(np.mean([e["improvement"] for e in effects])), 1) if effects else 0.0
    return {"avg_improvement": avg_imp, "by_duration": effects}


def rolling_average(scores: list[float], timestamps: list[float], window_sec: float = 300.0) -> list[float]:
    if not scores:
        return []
    ts = np.array(timestamps)
    arr = np.array(scores)
    return [float(np.mean(arr[(ts >= t - window_sec) & (ts <= t)])) for t in ts]


def generate_insights(
    timestamps: list[float],
    scores: list[float],
    breaks: list[dict],
    samples: list[dict],
) -> list[str]:
    insights: list[str] = []

    slope = compute_fatigue_slope(timestamps, scores)
    if slope < -5:
        insights.append(f"Posture degrades ~{abs(slope):.0f} pts/hr of continuous sitting.")

    worst_h = compute_worst_hour(timestamps, scores)
    if worst_h is not None:
        insights.append(f"Worst posture hour: {worst_h}:00–{worst_h + 1}:00.")

    recovery = compute_recovery_effect(breaks, samples)
    if recovery["avg_improvement"] > 3:
        insights.append(f"Breaks improve your score by ~{recovery['avg_improvement']:.0f} pts on average.")

    return insights
