"""Merges events into incidents, builds/updates the triage brief, saves evidence."""
import os
import time

import cv2

from . import hospitals, triage, viz
from .models import Event


class IncidentManager:
    def __init__(self, cfg, store, recorder, notifier, run_dir, log=print):
        self.cfg, self.store, self.recorder = cfg, store, recorder
        self.notifier, self.run_dir, self.log = notifier, run_dir, log
        self.active = None
        self.last_t = -1e9

    def handle(self, ev: Event, frame, tracks, fire_box, t):
        tl_tracks = [(tr.cls, tr.box) for tr in tracks]
        ids = [tr.id for tr in tracks]
        new = self.active is None or (t - self.last_t) > self.cfg.merge_window_s
        if new:
            inc_id = self.store.new_id()
            ev_dir = os.path.join(self.run_dir, "evidence", inc_id)
            os.makedirs(ev_dir, exist_ok=True)
            hosp = hospitals.nearest(self.cfg.lat, self.cfg.lon)
            if ev.kind == "crash":
                t_impact = ev.data["t_contact"]
            elif ev.kind == "person_down":
                t_impact = ev.data["t_down_start"]
            else:
                t_impact = t
            inc = {"id": inc_id, "status": "OPEN",
                   "camera": {"id": self.cfg.camera_id, "name": self.cfg.camera_name,
                              "lat": self.cfg.lat, "lon": self.cfg.lon},
                   "events": [], "hospital": hosp,
                   "evidence": {"dir": ev_dir},
                   "timeline": {"impact_video_t": round(t_impact, 2),
                                "confirmed_video_t": round(t, 2),
                                "detection_delay_s": round(t - t_impact, 2),
                                "alert_wall": time.time(), "dispatch_wall": None}}
            self.active = inc
        inc = self.active
        self.last_t = t
        inc["events"].append({"kind": ev.kind, "t": round(ev.t, 2), "details": ev.data})
        prev_level = inc.get("severity", {}).get("level")
        flags = triage.summarize_flags(inc["events"])
        sc, level, why = triage.score(flags)
        inc["flags"] = flags
        inc["severity"] = {"score": sc, "level": level, "reasons": why}
        inc["summary"] = f"{level}: {triage.headline(flags)}. Nearest hospital: " \
                         f"{inc['hospital']['name']} (~{inc['hospital']['distance_km']} km)."
        inc["guidance"] = triage.guidance(flags)
        self._save_evidence(inc, new, frame, tl_tracks, ids, fire_box, t)
        self.store.put(inc)
        if new:
            self.notifier.notify(inc, "NEW")
        elif level != prev_level:
            self.notifier.notify(inc, f"ESCALATED {prev_level}->{level}")
        return inc

    def banner(self):
        inc = self.active
        if inc and inc["status"] == "OPEN":
            return f"{inc['id']}  {inc['severity']['level']}  {triage.headline(inc['flags'])}"
        return None

    def _save_evidence(self, inc, new, frame, tl_tracks, ids, fire_box, t):
        d = inc["evidence"]["dir"]
        banner = f"{inc['id']} {inc['severity']['level']}"
        pub = viz.render(frame, tl_tracks, banner, fire_box, blur=True, ids=ids)
        cln = viz.render(frame, tl_tracks, banner, fire_box, blur=False, ids=ids)
        suffix = "" if new else "_latest"
        cv2.imwrite(os.path.join(d, f"snapshot_public{suffix}.jpg"), pub)
        cv2.imwrite(os.path.join(d, f"snapshot_clean{suffix}.jpg"), cln)
        inc["evidence"]["snapshot_public"] = "snapshot_public.jpg"
        inc["evidence"]["snapshot_clean"] = "snapshot_clean.jpg"
        if not new:
            inc["evidence"]["snapshot_public_latest"] = "snapshot_public_latest.jpg"
            inc["evidence"]["snapshot_clean_latest"] = "snapshot_clean_latest.jpg"
        else:
            paths = self.recorder.start(t, d)
            if paths:
                inc["evidence"]["clip_public"] = "clip_public.mp4"
                inc["evidence"]["clip_clean"] = "clip_clean.mp4"
