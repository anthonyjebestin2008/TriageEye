"""Turns raw events into the 'triage brief' a dispatcher reads in 5 seconds.

The severity score is a transparent, rule-based HEURISTIC to help a human dispatcher
prioritise - it is NOT a clinical triage tool and never replaces the dispatcher."""
from typing import Dict, List

from .models import TWO_WHEELERS

LEVELS = ((70, "CRITICAL"), (40, "HIGH"), (0, "MEDIUM"))


def summarize_flags(events: List[dict]) -> Dict:
    f = {"crash": False, "fire": False, "persons_down": 0, "riders_down": 0,
         "pedestrians_down": 0, "two_wheeler": False, "pedestrian": False,
         "hit_and_run_suspected": False, "vehicles": 0}
    classes = []
    for e in events:
        d = e["details"]
        if e["kind"] == "crash":
            f["crash"] = True
            for p in d.get("involved", []):
                classes.append(p["cls"])
                if p["cls"] in TWO_WHEELERS or (p["cls"] == "person" and p.get("rider")):
                    f["two_wheeler"] = True
                if p["cls"] == "person" and not p.get("rider"):
                    f["pedestrian"] = True

        elif e["kind"] == "person_down":
            f["persons_down"] += 1
            if d.get("rider"):
                f["riders_down"] += 1
                f["two_wheeler"] = True
            else:
                f["pedestrians_down"] += 1
                if f["crash"]:
                    f["pedestrian"] = True
        elif e["kind"] == "fire":
            f["fire"] = True
        elif e["kind"] == "hit_and_run":
            f["hit_and_run_suspected"] = True
    f["vehicles"] = sum(1 for c in classes if c != "person")
    f["vehicle_vs_vehicle"] = f["vehicles"] >= 2
    f["involved_classes"] = classes
    return f


def score(flags: Dict):
    s, why = 0, []
    if flags["crash"]:
        s += 35; why.append("collision confirmed (+35)")
    if flags["persons_down"]:
        s += 35; why.append("person down & motionless (+35)")
        extra = flags["persons_down"] - 1
        if extra:
            s += 10 * extra; why.append(f"{extra} more person(s) down (+{10*extra})")
    if flags["fire"]:
        s += 30; why.append("fire detected (+30)")
    if flags["two_wheeler"]:
        s += 10; why.append("two-wheeler involved: unprotected rider (+10)")
    if flags["pedestrian"]:
        s += 10; why.append("pedestrian involved (+10)")
    s = min(s, 100)
    level = next(name for th, name in LEVELS if s >= th)
    return s, level, why


def headline(flags: Dict) -> str:
    parts = []
    if flags["crash"]:
        who = []
        if flags["two_wheeler"]:
            who.append("two-wheeler")
        if flags["pedestrian"]:
            who.append("pedestrian")
        if flags["vehicle_vs_vehicle"] and not who:
            who.append("vehicle-vehicle")
        parts.append("Collision (" + " + ".join(who or ["road users"]) + ")")
    if flags["persons_down"]:
        n = flags["persons_down"]
        parts.append(f"{n} person{'s' if n > 1 else ''} down and motionless")
    if flags["hit_and_run_suspected"]:
        parts.append("POSSIBLE HIT-AND-RUN (vehicle did not stop)")
    if flags["fire"]:
        parts.append("FIRE at scene")
    return "; ".join(parts) or "Incident"


def guidance(flags: Dict) -> Dict[str, str]:
    en = ["Help is being dispatched. Please call 108/112 if you can.",
          "Do not move the injured person unless there is fire or traffic danger.",
          "Do not remove the rider's helmet.",
          "Keep traffic away and switch on hazard lights."]
    ta = ["உதவி அனுப்பப்படுகிறது. முடிந்தால் 108 அல்லது 112 ஐ அழைக்கவும்.",
          "தீ அல்லது போக்குவரத்து ஆபத்து இல்லாவிட்டால் காயமடைந்தவரை நகர்த்த வேண்டாம்.",
          "ஓட்டுநரின் ஹெல்மெட்டை கழற்ற வேண்டாம்.",
          "போக்குவரத்தை விலக்கி வைக்கவும்."]
    if flags["fire"]:
        en.insert(1, "FIRE: stay far from the vehicles and fuel.")
        ta.insert(1, "தீ: வாகனங்கள் மற்றும் எரிபொருளிலிருந்து விலகி இருங்கள்.")
    return {"en": " ".join(en), "ta": " ".join(ta)}
