"""Rendering helpers: privacy blur (pixelation) and annotation."""
import cv2
import numpy as np

from .models import VEHICLES

COLORS = {"person": (255, 0, 255), "motorcycle": (255, 120, 0), "bicycle": (255, 120, 0),
          "car": (0, 200, 0), "bus": (0, 200, 0), "truck": (0, 200, 0)}


def _pixelate(roi, block: int = 10):
    h, w = roi.shape[:2]
    if h < 2 or w < 2:
        return roi
    small = cv2.resize(roi, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def privacy_blur(frame, tracks_light):
    """Irreversibly pixelate people (whole box) and the plate zone (lower 40%) of vehicles."""
    out = frame.copy()
    H, W = out.shape[:2]
    for cls, (x1, y1, x2, y2) in tracks_light:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if cls == "person":
            out[y1:y2, x1:x2] = _pixelate(out[y1:y2, x1:x2])
        elif cls in VEHICLES:
            ys = y1 + int(0.6 * (y2 - y1))
            out[ys:y2, x1:x2] = _pixelate(out[ys:y2, x1:x2], 8)
    return out


def annotate(frame, tracks_light, banner=None, fire_box=None, ids=None):
    out = frame
    for i, (cls, (x1, y1, x2, y2)) in enumerate(tracks_light):
        col = COLORS.get(cls, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
        label = cls if ids is None else f"{cls}#{ids[i]}"
        cv2.putText(out, label, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
    if fire_box:
        x1, y1, x2, y2 = fire_box
        cv2.rectangle(out, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 140, 255), 2)
        cv2.putText(out, "FIRE", (x1, max(12, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 140, 255), 2, cv2.LINE_AA)
    if banner:
        cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 200), -1)
        cv2.putText(out, banner, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def render(frame, tracks_light, banner=None, fire_box=None, blur=True, ids=None):
    base = privacy_blur(frame, tracks_light) if blur else frame.copy()
    return annotate(base, tracks_light, banner, fire_box, ids)


def to_jpeg(img, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""
