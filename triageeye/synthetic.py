"""Deterministic synthetic CCTV scenes so the whole pipeline can be demonstrated and
tested without any real footage. Objects are coloured boxes (the 'color' detector
backend recognises them); fire is a flickering orange polygon.

  python -m triageeye.synthetic --all demo/        # write all demo videos
"""
import argparse
import math
import os
from typing import Dict, Iterator

import cv2
import numpy as np

W, H, FPS, DUR = 640, 360, 25, 14.0
BIKE, CAR, PERSON = (255, 80, 0), (0, 200, 0), (255, 0, 255)
ORANGE = (0, 120, 255)

# Ground truth used by tools/evaluate.py and the tests.
TRUTH: Dict[str, dict] = {
    "crash_bike":       {"incident": True,  "crash": True,  "persons_down": 1, "fire": False, "two_wheeler": True,  "pedestrian": False, "hit_and_run": False},
    "crash_pedestrian": {"incident": True,  "crash": True,  "persons_down": 1, "fire": False, "two_wheeler": False, "pedestrian": True, "hit_and_run": False},
    "hit_and_run":      {"incident": True,  "crash": True,  "persons_down": 1, "fire": False, "two_wheeler": False, "pedestrian": True, "hit_and_run": True},
    "fire_crash":       {"incident": True,  "crash": True,  "persons_down": 1, "fire": True,  "two_wheeler": True,  "pedestrian": False, "hit_and_run": False},
    "collapse":         {"incident": True,  "crash": False, "persons_down": 1, "fire": False, "two_wheeler": False, "pedestrian": False, "hit_and_run": False},
    "normal_traffic":   {"incident": False},
    "near_miss":        {"incident": False},
}
SCENARIOS = list(TRUTH)


def _rect(img, cx, cy, w, h, col):
    x1, y1 = int(round(cx - w / 2)), int(round(cy - h / 2))
    cv2.rectangle(img, (x1, y1), (x1 + int(w) - 1, y1 + int(h) - 1), col, -1)


def _background():
    bg = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(bg, (0, 300), (W, H), (110, 110, 110), -1)          # pavement
    for y in (120, 250):
        for x in range(0, W, 60):
            cv2.line(bg, (x, y), (x + 30, y), (230, 230, 230), 2)
    return bg


def _exp_stop(v, dt, tau=0.08):          # distance travelled after impact
    return v * tau * (1 - math.exp(-max(dt, 0) / tau))


def _fire(img, cx, cy, r, rs):
    for scale, col in ((1.0, (0, 120, 255)), (0.6, (0, 170, 255))):
        pts = []
        for k in range(12):
            a = 2 * math.pi * k / 12
            rr = r * scale * (0.65 + 0.7 * rs.rand())
            pts.append((int(cx + rr * math.cos(a)), int(cy + rr * math.sin(a) * 1.3)))
        cv2.fillPoly(img, [np.array(pts, np.int32)], col)


def _scene(name: str, seed: int):
    rs = np.random.RandomState(seed)
    j = lambda lo, hi: float(rs.uniform(lo, hi))
    T = j(4.0, 5.0)
    p = {"T": T, "vb": j(130, 170), "vc": j(110, 140), "cx": j(300, 360), "by": j(180, 200),
         "cy": j(180, 200), "vcar": j(150, 190), "fire_dt": j(1.5, 2.5)}
    return p


def frames(name: str, seed: int = 0, noise: float = 4.0) -> Iterator[np.ndarray]:
    p = _scene(name, seed)
    bg = _background()
    rs = np.random.RandomState(1000 + seed)
    n = int(DUR * FPS)
    for i in range(n):
        t = i / FPS
        img = bg.copy()
        if name in ("crash_bike", "fire_crash"):
            T, vb, vc, cx, by = p["T"], p["vb"], p["vc"], p["cx"], p["by"]
            x_hit, y_hit = cx - 52, by - 25
            dt = t - T
            bx = x_hit - vb * (T - t) if dt < 0 else x_hit + _exp_stop(vb, dt)
            cy = y_hit - vc * (T - t) if dt < 0 else y_hit + _exp_stop(vc, dt)
            _rect(img, cx, cy, 34 * 2 + 2, 34, CAR)
            _rect(img, bx, by, 40, 22, BIKE)
            if dt < 0:
                _rect(img, bx, by - 21, 12, 26, PERSON)
            else:
                f = min(dt / 0.35, 1.0)
                rx = bx + (x_hit + 45 - bx) * f
                ry = (by - 21) + (by + 20 - (by - 21)) * f
                if dt < 0.35:
                    _rect(img, rx, ry, 12, 26, PERSON)
                else:
                    _rect(img, x_hit + 45, by + 20, 34, 14, PERSON)
            if name == "fire_crash" and dt > p["fire_dt"]:
                _fire(img, cx + 15, by - 40, 14 + 3 * min(dt - p["fire_dt"], 3), rs)
        elif name in ("crash_pedestrian", "hit_and_run"):
            T = p["T"] + 0.5
            vcar, py0 = p["vcar"], 20.0
            vp = (163 - py0) / T
            px = 400.0
            car_x_hit = px - 35 + 3
            dt = t - T
            if dt < 0:
                carx = car_x_hit - vcar * (T - t)
                pedy = py0 + vp * t
            else:
                carx = car_x_hit + (_exp_stop(vcar, dt, 0.25) if name == "crash_pedestrian" else vcar * dt)
                pedy = 163
            _rect(img, carx, 190, 70, 34, CAR)
            if dt < 0:
                _rect(img, px, pedy, 12, 26, PERSON)
            elif dt < 0.3:
                f = dt / 0.3
                _rect(img, px - 25 * f, 163 + 60 * f, 12, 26, PERSON)
            else:
                _rect(img, px - 25, 223, 34, 14, PERSON)
        elif name == "collapse":
            T = p["T"]
            px = 220 + (30 * t if t < T else 30 * T)
            if t < T:
                _rect(img, px, 200, 12, 26, PERSON)
            else:
                _rect(img, px + 4, 206, 34, 14, PERSON)
            _rect(img, (t * 120) % (W + 100) - 50, 150, 70, 34, CAR)   # traffic keeps flowing
        elif name == "normal_traffic":
            _rect(img, (t * (130 + 10 * seed) - 80) % (W + 160) - 80, 150, 70, 34, CAR)
            _rect(img, W - ((t * 160 + 100) % (W + 120)) + 40, 230, 40, 22, BIKE)
            _rect(img, W - ((t * 150 + 300) % (W + 120)) + 40, 150 + 70, 40, 22, BIKE)
            _rect(img, (t * 140 + 250) % (W + 120) - 60, 150, 46, 28, ORANGE)   # orange rickshaw
            _rect(img, 520, 320, 14, 20, ORANGE)                                # traffic cone
            _rect(img, 30 + 30 * t % 600, 330, 12, 26, PERSON)                  # pedestrian on pavement
            stop = min(1.0, max(0.0, (t - 6) / 3.0))                            # a car brakes smoothly
            _rect(img, 100 + (140 * 6) * 0.6 + 140 * 3 * (1 - stop / 2) * stop, 190, 70, 34, CAR)
        elif name == "near_miss":
            # car brakes hard; a bike crosses in front of its nose with a ~12 px gap (no contact)
            T, vcar = p["T"], p["vcar"]
            x_f = p["cx"]                                   # final (stopped) car x
            x_T = x_f - vcar * 0.3
            carx = x_T - vcar * (T - t) if t < T else x_T + _exp_stop(vcar, t - T, 0.3)
            _rect(img, carx, 190, 70, 34, CAR)
            bike_x = x_f + 35 + 12 + 20
            bike_y = 190 + 110 * (t - (T + 0.2))
            _rect(img, bike_x, bike_y, 40, 22, BIKE)
        if noise:
            img = np.clip(img.astype(np.float32) + rs.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        yield img


def write_video(path: str, name: str, seed: int = 0):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames(name, seed):
        w.write(f)
    w.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", metavar="OUT_DIR", help="write every scenario (seed 0) to OUT_DIR")
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--out", default="scenario.mp4")
    a = ap.parse_args()
    if a.all:
        os.makedirs(a.all, exist_ok=True)
        for s in SCENARIOS:
            write_video(os.path.join(a.all, f"{s}.mp4"), s)
            print("wrote", s)
    elif a.scenario:
        write_video(a.out, a.scenario)
        print("wrote", a.out)
