"""ErgoVision entry point — starts webcam capture loop + Dash dashboard."""

from __future__ import annotations

import argparse
import sys

import cv2

from ergovision import database as db
from ergovision.calibration import run_calibration
from ergovision.capture import CaptureLoop
from ergovision.config import load_config
from ergovision.dashboard import start_dashboard
from ergovision.inference_engine import InferenceEngine
from ergovision.patterns import compute_fatigue_slope, compute_worst_hour, generate_insights


def main() -> None:
    parser = argparse.ArgumentParser(description="ErgoVision — Real-Time Ergonomics Coach")
    parser.add_argument("--config",        default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--webcam",        type=int, default=None, help="Webcam device ID override")
    parser.add_argument("--no-dashboard",  action="store_true",    help="Skip Dash dashboard")
    parser.add_argument("--recalibrate",   action="store_true",    help="Force re-calibration")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.webcam is not None:
        config["webcam_id"] = args.webcam

    if not config.get("api_key"):
        print("[!] ROBOFLOW_API_KEY not set.")
        print("    $env:ROBOFLOW_API_KEY='your_key'   (PowerShell)")
        print("    Only needed for the first model weight download.")

    # Database
    db_path = config["database"]["path"]
    conn = db.get_connection(db_path)
    db.init_db(conn)
    session_id = db.create_session(conn)
    print(f"[+] Session: {session_id}")

    # Calibration
    calibration: dict | None = None
    if not args.recalibrate:
        calibration = db.load_calibration(conn)

    if calibration is None:
        print("[*] No calibration found — running first-run calibration.")
        cap = cv2.VideoCapture(config["webcam_id"])
        engine = InferenceEngine(config["model_id"], config.get("api_key"))
        calibration = run_calibration(cap, engine)
        cap.release()
        if calibration:
            db.save_calibration(conn, calibration)
            print(f"[+] Calibration saved: {calibration}")
        else:
            print("[!] Calibration skipped — distance/hunch metrics will be disabled.")
            calibration = {}
    else:
        print("[+] Loaded existing calibration.")

    # Dashboard
    if not args.no_dashboard:
        port = config["dashboard"]["port"]
        print(f"[+] Dashboard → http://127.0.0.1:{port}")
        start_dashboard(db_path, session_id, port=port)

    # Capture loop (blocking)
    loop = CaptureLoop(config, conn, session_id, calibration)
    try:
        loop.run(webcam_id=config["webcam_id"])
    except KeyboardInterrupt:
        pass
    finally:
        data = loop.get_session_data()
        scores, timestamps = data["scores"], data["timestamps"]
        summary = {
            "avg_score":     round(sum(scores) / len(scores), 1) if scores else 0.0,
            "min_score":     min(scores) if scores else 0.0,
            "max_score":     max(scores) if scores else 0.0,
            "time_good_sec": sum(30 for s in scores if s >= 75),
            "time_fair_sec": sum(30 for s in scores if 50 <= s < 75),
            "time_poor_sec": sum(30 for s in scores if s < 50),
            "fatigue_slope": compute_fatigue_slope(timestamps, scores),
            "worst_hour":    compute_worst_hour(timestamps, scores),
        }
        db.close_session(conn, session_id, summary)
        conn.close()

        print(f"\n[+] Session complete. Avg score: {summary['avg_score']}")
        insights = generate_insights(timestamps, scores, data["breaks"], data["samples"])
        if insights:
            print("\n[Insights]")
            for i in insights:
                print(f"  • {i}")


if __name__ == "__main__":
    main()
