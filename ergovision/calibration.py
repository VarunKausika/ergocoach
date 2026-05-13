"""First-run calibration — captures 5 seconds of good posture to set personal baselines."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ergovision.keypoint_geometry import (
    LEFT_SHOULDER, RIGHT_SHOULDER,
    compute_screen_distance,
    compute_shoulder_hunch,
    compute_neck_angle,
)

CALIBRATION_DURATION = 5.0


def run_calibration(
    cap: cv2.VideoCapture,
    engine,
    duration: float = CALIBRATION_DURATION,
) -> dict | None:
    """
    Displays a countdown prompt in the OpenCV window and captures baseline metrics.
    Returns calibration dict, or None if skipped / not enough frames detected.
    """
    frames_kps: list[np.ndarray] = []
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        elapsed = time.time() - start
        remaining = max(0.0, duration - elapsed)

        display = frame.copy()
        cv2.rectangle(display, (0, 0), (display.shape[1], 110), (10, 10, 10), -1)
        cv2.putText(display, "CALIBRATION — Sit up straight & look at camera",
                    (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)
        cv2.putText(display, f"Hold for {remaining:.1f}s ...",
                    (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("ErgoVision — Calibration", display)

        if elapsed < duration:
            kps = engine.infer(frame)
            if kps is not None:
                frames_kps.append(kps)
        else:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            return None

    cv2.destroyAllWindows()

    if len(frames_kps) < 3:
        print("[!] Not enough frames during calibration — using defaults.")
        return None

    mean_kps: np.ndarray = np.mean(np.stack(frames_kps), axis=0)

    baseline: dict = {}

    neck = compute_neck_angle(mean_kps)
    if neck is not None:
        baseline["baseline_neck_angle"] = round(neck, 2)

    dist = compute_screen_distance(mean_kps)
    if dist is not None:
        baseline["baseline_distance_ratio"] = round(dist, 4)

    hunch = compute_shoulder_hunch(mean_kps)
    if hunch is not None:
        baseline["baseline_hunch_distance"] = round(hunch, 4)

    sw = abs(float(mean_kps[RIGHT_SHOULDER, 0]) - float(mean_kps[LEFT_SHOULDER, 0]))
    baseline["baseline_shoulder_width"] = round(sw, 2)

    return baseline
