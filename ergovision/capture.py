"""Main OpenCV capture loop — integrates inference, scoring, overlay, persistence, and nudges."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ergovision import database as db
from ergovision.breaks import BreakDetector
from ergovision.inference_engine import InferenceEngine
from ergovision.keypoint_geometry import extract_all_metrics
from ergovision.nudges import NudgeEngine
from ergovision.overlay import draw_hud, draw_skeleton
from ergovision.scoring import compute_composite_score


def _notify(title: str, message: str) -> None:
    try:
        from plyer import notification
        notification.notify(title=title, message=message, app_name="ErgoVision", timeout=8)
    except Exception:
        pass


class CaptureLoop:
    def __init__(
        self,
        config: dict,
        conn,
        session_id: str,
        calibration: dict | None = None,
    ):
        self._config = config
        self._conn = conn
        self._session_id = session_id
        self._calibration = calibration or {}

        self._engine = InferenceEngine(
            model_id=config.get("model_id", "yolov8x-pose-640"),
            api_key=config.get("api_key"),
        )
        self._breaks = BreakDetector(
            min_duration_sec=config.get("break_min_duration_sec", 120)
        )
        self._nudges = NudgeEngine(config.get("notifications", {}))

        self._inference_interval: float = config.get("inference_interval_sec", 1.0)
        self._last_inference_at: float = 0.0
        self._last_db_save_at: float = 0.0

        self._last_kps: np.ndarray | None = None
        self._last_metrics: dict = {}
        self._last_score: float = 0.0

        self._sitting_since: float = time.time()
        self._last_break_end: float | None = None

        # In-memory ring buffer for nudge evaluation (last 5 minutes)
        self._recent_samples: list[dict] = []
        # Full score/timestamp history for session summary
        self._all_scores: list[float] = []
        self._all_timestamps: list[float] = []

        self._paused = False
        self._running = True

    # ------------------------------------------------------------------
    def run(self, webcam_id: int = 0) -> None:
        cap = cv2.VideoCapture(webcam_id)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam device {webcam_id}")

        session_start = time.time()
        print(f"[+] Capture started. Press Q to quit, P to pause, R to resume.")

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    print("[!] Webcam read failed — retrying...")
                    time.sleep(0.1)
                    continue

                now = time.time()

                if not self._paused:
                    self._maybe_infer(frame, now)

                display = draw_skeleton(frame, self._last_kps) if self._last_kps is not None else frame.copy()
                display = draw_hud(
                    display,
                    self._last_score,
                    self._last_metrics,
                    now - session_start,
                    (now - self._last_break_end) if self._last_break_end else None,
                    paused=self._paused,
                )

                cv2.imshow("ErgoVision", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("p"):
                    self._paused = True
                elif key == ord("r"):
                    self._paused = False

        finally:
            cap.release()
            cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    def _maybe_infer(self, frame: np.ndarray, now: float) -> None:
        if now - self._last_inference_at < self._inference_interval:
            return
        self._last_inference_at = now

        kps = self._engine.infer(frame)
        person_detected = kps is not None

        if person_detected:
            self._last_kps = kps
            self._last_metrics = extract_all_metrics(kps, self._calibration)
            self._last_score, _ = compute_composite_score(
                self._last_metrics,
                self._config.get("scoring", {}).get("weights"),
            )
            self._all_scores.append(self._last_score)
            self._all_timestamps.append(now)

        # Break detection
        completed = self._breaks.update(person_detected, self._all_scores[-20:])
        if completed:
            self._last_break_end = completed["end_time"]
            self._sitting_since = now
            db.insert_break(
                self._conn, self._session_id,
                completed["start_time"], completed["end_time"],
                completed.get("pre_score", 0.0), completed.get("post_score", 0.0),
            )

        # Persist sample every 30 seconds
        if now - self._last_db_save_at >= 30.0:
            self._last_db_save_at = now
            sample = {"timestamp": now, **self._last_metrics, "composite_score": self._last_score}
            self._recent_samples.append(sample)
            # Drop samples older than 5 minutes from memory
            cutoff = now - 300.0
            self._recent_samples = [s for s in self._recent_samples if s["timestamp"] >= cutoff]
            db.insert_sample(self._conn, self._session_id, self._last_metrics, self._last_score, person_detected)

        # Nudge evaluation
        nudge = self._nudges.evaluate(self._recent_samples, self._sitting_since)
        if nudge:
            _notify("ErgoVision", nudge)

    # ------------------------------------------------------------------
    def get_session_data(self) -> dict:
        samples = db.get_session_samples(self._conn, self._session_id)
        scores = [s["composite_score"] for s in samples if s.get("composite_score") is not None]
        timestamps = [s["timestamp"] for s in samples if s.get("composite_score") is not None]
        return {
            "samples": samples,
            "scores": scores,
            "timestamps": timestamps,
            "breaks": self._breaks.completed_breaks,
        }
