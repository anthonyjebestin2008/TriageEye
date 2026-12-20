"""Fire detection.

Baseline = colour + *flicker* heuristic. Flicker is measured per blob after aligning the
previous blob on its centroid, so a rigidly moving orange object (auto-rickshaw,
traffic cone, hi-vis jacket) is NOT flagged, while a flame whose shape changes every
frame is. For production, pass custom fire/smoke YOLO weights (cfg.fire_weights)."""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .models import Box


@dataclass
class FireState:
    present: bool = False
    confirmed: bool = False
    box: Optional[Box] = None
    flicker: float = 0.0


class HeuristicFireDetector:
    MAX_BLOBS = 5

    def __init__(self, cfg):
        self.cfg = cfg
        self.prev = []          # list of (centroid, full-frame blob mask)
        self.ema = 0.0
        self.since = None
        self.last_present = None
        self.k = np.ones((3, 3), np.uint8)

    def reset(self):
        self.prev = []
        self.ema = 0.0
        self.since = self.last_present = None

    def update(self, frame, t) -> FireState:
        cfg = self.cfg
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array((5, 150, 170)), np.array((25, 255, 255)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k)
        min_px = max(30, int(cfg.fire_min_area_frac * mask.size))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[: self.MAX_BLOBS]
        blobs, best_flicker, best_box = [], 0.0, None
        match_r = 0.10 * mask.shape[1]
        for i in order:
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            cen = (float(cents[i][0]), float(cents[i][1]))
            blob = (lab == i).astype(np.uint8)
            blobs.append((cen, blob))
            bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            if bx <= 1 or by <= 1 or bx + bw >= mask.shape[1] - 1 or bh + by >= mask.shape[0] - 1:
                continue                      # partly out of frame: shape change != flicker
            if not self.prev:
                continue
            pc, pm = min(self.prev, key=lambda p: (p[0][0] - cen[0]) ** 2 + (p[0][1] - cen[1]) ** 2)
            if ((pc[0] - cen[0]) ** 2 + (pc[1] - cen[1]) ** 2) ** 0.5 > match_r:
                continue                      # no counterpart in previous frame: cannot judge
            dx, dy = int(round(cen[0] - pc[0])), int(round(cen[1] - pc[1]))
            shifted = np.roll(np.roll(pm, dy, axis=0), dx, axis=1)   # align on centroid
            fl = cv2.countNonZero(cv2.bitwise_xor(shifted, blob)) / float(area)
            if fl > best_flicker:
                x, y, w, h = (int(stats[i, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                         cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
                best_flicker, best_box = fl, (x, y, x + w, y + h)
        self.prev = blobs
        self.ema = 0.5 * self.ema + 0.5 * best_flicker
        present = best_box is not None and self.ema >= cfg.fire_flicker_min
        st = FireState(present=present, box=best_box if present else None,
                       flicker=round(self.ema, 3))
        if present:
            self.last_present = t
            if self.since is None:
                self.since = t
            st.confirmed = (t - self.since) >= cfg.fire_confirm_s
        elif self.since is not None and (self.last_present is None or
                                         t - self.last_present > cfg.fire_reset_s):
            self.since = None
        return st


class YoloFireDetector:  # pragma: no cover (needs custom weights)
    """Optional: custom YOLO weights trained on fire/smoke (class names containing
    'fire' or 'smoke'). Same interface as the heuristic detector."""

    def __init__(self, cfg):
        from ultralytics import YOLO
        self.cfg = cfg
        self.model = YOLO(cfg.fire_weights)
        self.since = None
        self.last_present = None

    def reset(self):
        self.since = self.last_present = None

    def update(self, frame, t) -> FireState:
        res = self.model.predict(frame, conf=0.4, verbose=False)[0]
        best = None
        for b in res.boxes:
            name = str(res.names[int(b.cls)]).lower()
            if "fire" in name or "smoke" in name:
                box = tuple(int(v) for v in b.xyxy[0].tolist())
                if best is None or float(b.conf) > best[0]:
                    best = (float(b.conf), box)
        st = FireState(present=best is not None, box=best[1] if best else None)
        if st.present:
            self.last_present = t
            self.since = self.since if self.since is not None else t
            st.confirmed = (t - self.since) >= self.cfg.fire_confirm_s
        elif self.since is not None and t - (self.last_present or t) > self.cfg.fire_reset_s:
            self.since = None
        return st


def make_fire_detector(cfg):  # noqa: F811  (overrides the simple factory above)
    return YoloFireDetector(cfg) if cfg.fire_weights else HeuristicFireDetector(cfg)
