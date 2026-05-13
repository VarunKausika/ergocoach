"""Context-aware nudge engine — evaluates recent samples and fires desktop notifications."""

from __future__ import annotations

import time

import numpy as np


class NudgeEngine:
    def __init__(self, config: dict):
        self.min_interval_sec: float = config.get("min_nudge_interval_sec", 300)
        self.poor_threshold: float = config.get("poor_posture_threshold", 50)
        self.break_reminder_min: float = config.get("break_reminder_min", 90)
        self._last_nudge: float = 0.0

    def evaluate(self, recent_samples: list[dict], sitting_since: float) -> str | None:
        """Returns a nudge message string, or None if it's too soon or nothing to report."""
        now = time.time()
        if now - self._last_nudge < self.min_interval_sec:
            return None

        # Sustained poor posture over the last 60 seconds
        last_60 = [s for s in recent_samples
                   if now - s["timestamp"] < 60 and s.get("composite_score") is not None]
        if last_60 and np.mean([s["composite_score"] for s in last_60]) < self.poor_threshold:
            self._last_nudge = now
            worst = min(last_60, key=lambda s: s["composite_score"])
            if worst.get("neck_angle") and worst["neck_angle"] > 30:
                return "Your neck is quite far forward — try raising your monitor height."
            if worst.get("shoulder_symmetry") and worst["shoulder_symmetry"] > 0.2:
                return "You're leaning to one side. Try centering yourself in your chair."
            return "Your posture could use some attention. Sit back and adjust."

        # Long unbroken sitting streak
        sitting_min = (now - sitting_since) / 60.0
        if sitting_min >= self.break_reminder_min:
            self._last_nudge = now
            return f"You've been sitting for {int(sitting_min)} minutes — time for a break!"

        # Positive reinforcement: good posture for 30+ minutes
        last_30m = [s for s in recent_samples
                    if now - s["timestamp"] < 1800 and s.get("composite_score") is not None]
        if len(last_30m) >= 5 and all(s["composite_score"] > 80 for s in last_30m):
            self._last_nudge = now
            minutes = len(last_30m) * 30 // 60
            return f"Great posture for {minutes}+ minutes — keep it up!"

        return None
