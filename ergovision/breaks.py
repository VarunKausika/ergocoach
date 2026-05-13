"""Break detection — tracks absences from frame and marks them as breaks."""

from __future__ import annotations

import time

import numpy as np


class BreakDetector:
    def __init__(self, min_duration_sec: float = 120.0):
        self.min_duration_sec = min_duration_sec
        self._absence_start: float | None = None
        self._active_break: dict | None = None
        self.completed_breaks: list[dict] = []

    @property
    def is_on_break(self) -> bool:
        return self._active_break is not None

    @property
    def absence_seconds(self) -> float:
        return (time.time() - self._absence_start) if self._absence_start else 0.0

    def update(self, person_detected: bool, recent_scores: list[float]) -> dict | None:
        """
        Call on every inference tick.
        Returns a completed break dict when the user returns after a qualifying absence,
        otherwise returns None.
        """
        now = time.time()

        if not person_detected:
            if self._absence_start is None:
                self._absence_start = now
            elif self.absence_seconds >= self.min_duration_sec and self._active_break is None:
                pre_score = float(np.mean(recent_scores[-10:])) if recent_scores else 0.0
                self._active_break = {"start_time": self._absence_start, "pre_score": pre_score}
        else:
            if self._active_break is not None:
                brk = self._active_break.copy()
                brk["end_time"] = now
                brk["duration_sec"] = now - brk["start_time"]
                brk["post_score"] = float(np.mean(recent_scores[:5])) if recent_scores else 0.0
                self.completed_breaks.append(brk)
                self._active_break = None
                self._absence_start = None
                return brk
            self._absence_start = None

        return None
