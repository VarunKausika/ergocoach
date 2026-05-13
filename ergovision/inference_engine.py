"""Thin wrapper around Roboflow inference for YOLO-Pose keypoint extraction."""

from __future__ import annotations

import numpy as np

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
_NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(KEYPOINT_NAMES)}


class InferenceEngine:
    def __init__(self, model_id: str, api_key: str | None = None):
        from inference import get_model
        print(f"[*] Loading model {model_id} (downloads on first run)...")
        self._model = get_model(model_id=model_id, api_key=api_key)
        print("[+] Model ready.")

    def infer(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Run pose inference on a BGR frame.
        Returns a (17, 3) float32 array [x, y, confidence] for the primary person,
        or None if nobody is detected.
        """
        results = self._model.infer(frame)[0]
        if not results.predictions:
            return None
        pred = max(results.predictions, key=lambda p: p.confidence)
        kps = np.zeros((17, 3), dtype=np.float32)
        for kp in pred.keypoints:
            idx = _NAME_TO_IDX.get(kp.class_name)
            if idx is not None:
                kps[idx] = [kp.x, kp.y, kp.confidence]
        return kps