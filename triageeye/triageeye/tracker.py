"""Small centroid tracker with per-track speed history (no extra dependencies)."""
import math
from collections import deque
from typing import Dict, List

from .models import Detection

GROUP = {"person": "person", "bicycle": "two_wheeler", "motorcycle": "two_wheeler",
         "car": "vehicle", "bus": "vehicle", "truck": "vehicle"}


class Track:
    def __init__(self, tid: int, det: Detection, t: float, fw: int):
        self.id = tid
        self.cls = det.cls
        self.box = det.box
        self.born = t
        self.last_seen = t
        self.fw = fw
        self.hist = deque()     # (t, cx, cy)
        self.speeds = deque()   # (t, speed)  in frame widths / s
        self.speed = 0.0
        self._push(t)

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def wh(self):
        x1, y1, x2, y2 = self.box
        return max(1, x2 - x1), max(1, y2 - y1)

    def _push(self, t: float):
        cx, cy = self.center
        self.hist.append((t, cx, cy))
        while self.hist and t - self.hist[0][0] > 3.0:
            self.hist.popleft()
        ref = None
        for (th, x, y) in self.hist:          # earliest sample inside the last 0.5 s
            if t - th <= 0.5:
                ref = (th, x, y)
                break
        if ref is not None and t - ref[0] >= 0.2:
            dt = t - ref[0]
            self.speed = math.hypot(cx - ref[1], cy - ref[2]) / dt / self.fw
        self.speeds.append((t, self.speed))
        while self.speeds and t - self.speeds[0][0] > 3.0:
            self.speeds.popleft()

    def update(self, det: Detection, t: float):
        self.cls, self.box, self.last_seen = det.cls, det.box, t
        self._push(t)

    def peak(self, t: float, window: float) -> float:
        vals = [s for (ts, s) in self.speeds if t - ts <= window]
        return max(vals) if vals else 0.0

    def age(self, t: float) -> float:
        return t - self.born


class CentroidTracker:
    def __init__(self, max_dist_frac: float = 0.10, max_age_s: float = 1.0):
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1
        self.max_dist_frac = max_dist_frac
        self.max_age_s = max_age_s

    def reset(self):
        self.tracks.clear()

    def update(self, dets: List[Detection], t: float, fw: int) -> List[Track]:
        max_dist = self.max_dist_frac * fw
        pairs = []
        for tid, tr in self.tracks.items():
            for di, d in enumerate(dets):
                if GROUP.get(tr.cls) != GROUP.get(d.cls):
                    continue
                dx = tr.center[0] - (d.box[0] + d.box[2]) / 2.0
                dy = tr.center[1] - (d.box[1] + d.box[3]) / 2.0
                dist = math.hypot(dx, dy)
                if dist <= max_dist:
                    pairs.append((dist, tid, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for dist, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            self.tracks[tid].update(dets[di], t)
            used_t.add(tid)
            used_d.add(di)
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks[self.next_id] = Track(self.next_id, d, t, fw)
                self.next_id += 1
        for tid in [k for k, v in self.tracks.items() if t - v.last_seen > self.max_age_s]:
            del self.tracks[tid]
        return [tr for tr in self.tracks.values() if tr.last_seen == t]
