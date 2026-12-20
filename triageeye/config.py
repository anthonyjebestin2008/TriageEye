"""All tunable thresholds in one place. Speeds are in *frame widths per second*
so they transfer between camera resolutions (calibrate per camera in production)."""
import os
from dataclasses import dataclass


@dataclass
class Config:
    # --- camera metadata (shown in the triage brief) ---
    camera_id: str = "CAM-DEMO-01"
    camera_name: str = "Demo junction (IIT Madras campus, sample coordinates)"
    lat: float = 12.9916
    lon: float = 80.2336

    # --- detection backend ---
    backend: str = "color"            # "color" (synthetic demo) | "yolo" (real footage)
    yolo_weights: str = "yolov8n.pt"
    yolo_conf: float = 0.35
    fire_weights: str = ""            # optional custom YOLO weights with a 'fire' class
    process_width: int = 960          # frames are downscaled to this width
    fps: float = 25.0

    # --- crash rule ---
    v_min: float = 0.08               # min pre-impact speed (frame widths / s)
    contact_margin_px: int = 2
    confirm_window_s: float = 2.0     # time after contact to see an abrupt stop / person down
    drop_ratio: float = 0.35          # "abrupt stop" = speed < drop_ratio * pre-impact peak
    pair_cooldown_s: float = 15.0
    crash_global_cooldown_s: float = 10.0

    # --- person-down rule ---
    lying_aspect: float = 1.15        # width/height of the person box
    still_speed: float = 0.015
    still_seconds: float = 4.0

    # --- fire rule (colour + flicker heuristic) ---
    fire_min_area_frac: float = 0.0008
    fire_flicker_min: float = 0.15
    fire_confirm_s: float = 1.0
    fire_reset_s: float = 3.0

    # --- incidents / evidence ---
    merge_window_s: float = 30.0
    pre_roll_s: float = 5.0
    post_roll_s: float = 6.0
    record_clips: bool = True         # False = snapshots only (used by the evaluation script)
    out_dir: str = "runs"
    pin: str = os.environ.get("TRIAGEEYE_PIN", "1108")   # dispatcher PIN (demo default!)
    webhook_url: str = os.environ.get("TRIAGEEYE_WEBHOOK", "")
