import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

_DEFAULTS: dict = {
    "webcam_id": 0,
    "model_id": "yolov8x-pose-640",
    "inference_interval_sec": 1.0,
    "confidence_threshold": 0.5,
    "rolling_window_sec": 300,
    "break_min_duration_sec": 120,
    "api_key": None,
    "scoring": {
        "weights": {
            "neck": 0.30,
            "symmetry": 0.15,
            "tilt": 0.10,
            "distance": 0.15,
            "hunch": 0.20,
            "wrist": 0.10,
        }
    },
    "notifications": {
        "min_nudge_interval_sec": 300,
        "poor_posture_threshold": 50,
        "break_reminder_min": 90,
    },
    "dashboard": {"port": 8050},
    "database": {"path": "data/ergovision.db"},
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(path: str = "config.yaml") -> dict:
    cfg = _deep_merge({}, _DEFAULTS)
    if Path(path).exists():
        with open(path) as f:
            user = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, user)
    env_key = os.environ.get("ROBOFLOW_API_KEY")
    if env_key:
        cfg["api_key"] = env_key
    return cfg
