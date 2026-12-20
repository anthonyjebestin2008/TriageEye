import json
import math
import os

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "hospitals.json")


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def nearest(lat, lon, path: str = DATA, avg_kmph: float = 30.0):
    """Nearest hospital by straight-line distance. ETA is a rough estimate only."""
    with open(path, encoding="utf-8") as f:
        hospitals = json.load(f)["hospitals"]
    best = min(hospitals, key=lambda h: haversine_km(lat, lon, h["lat"], h["lon"]))
    d = haversine_km(lat, lon, best["lat"], best["lon"])
    return {"name": best["name"], "lat": best["lat"], "lon": best["lon"],
            "distance_km": round(d, 1), "eta_min_estimate": max(1, round(d / avg_kmph * 60)),
            "note": "straight-line distance; ETA is a rough estimate"}
