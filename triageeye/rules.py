"""Event engine: turns tracks + fire state into crash / person-down / fire events.

Design choices (why not 'blood detection'):
  * Crash = two road users make CONTACT after one was moving fast, AND within 2 s
    either one stops abruptly or a person ends up lying down. Contact alone is not
    enough (occlusion, overtaking), a sudden stop alone is not enough (red light).
  * Person-down = a person box that is wide (lying) and motionless for N seconds.
  * Riders (person boxes that overlap a two-wheeler from the moment they appear) are
    treated as companions of that bike, so rider+bike overlap never counts as a crash.
"""
from typing import Dict, FrozenSet, List, Set, Tuple

from .config import Config
from .models import Event, TWO_WHEELERS, VEHICLES


def _contact(a, b, margin: int) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return (ax1 - margin < bx2 and bx1 - margin < ax2 and
            ay1 - margin < by2 and by1 - margin < ay2)


class EventEngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.seen_separate: Set[FrozenSet[int]] = set()
        self.in_contact: Set[FrozenSet[int]] = set()
        self.pending: Dict[FrozenSet[int], dict] = {}
        self.cooldown: Dict[FrozenSet[int], float] = {}
        self.companions: Dict[int, int] = {}          # person id -> two-wheeler id
        self.lying_since: Dict[int, float] = {}
        self.down_emitted: Set[int] = set()
        self.last_crash_t = -1e9
        self.watch = []                               # pending hit-and-run checks
        self.fire_emitted = False
        self.fire_last_seen = -1e9

    # ------------------------------------------------------------------
    def update(self, tracks, fire, t: float) -> List[Event]:
        events: List[Event] = []
        by_id = {tr.id: tr for tr in tracks}
        events += self._crash(tracks, by_id, t)
        events += self._person_down(tracks, t)
        events += self._fire(fire, t)
        events += self._hit_and_run(by_id, t)
        return events

    def _hit_and_run(self, by_id, t) -> List[Event]:
        """After a vehicle-vs-person crash: if the vehicle has NOT stopped (or has left the
        scene) once the confirmation window has passed, flag a possible hit-and-run."""
        out = []
        for w in list(self.watch):
            if t < w["t_end"]:
                continue
            self.watch.remove(w)
            running = [vid for vid, pk in w["peaks"].items()
                       if vid not in by_id or by_id[vid].speed >= self.cfg.drop_ratio * pk]
            if running:
                out.append(Event("hit_and_run", t, {"vehicle_ids": running}))
        return out

    # ------------------------------------------------------------------
    def is_rider(self, person_id: int) -> bool:
        return person_id in self.companions

    def _crash(self, tracks, by_id, t) -> List[Event]:
        cfg, out = self.cfg, []
        movers = [tr for tr in tracks if tr.cls in VEHICLES or tr.cls == "person"]
        now_contact: Set[FrozenSet[int]] = set()
        for i in range(len(movers)):
            for j in range(i + 1, len(movers)):
                a, b = movers[i], movers[j]
                if a.cls == "person" and b.cls == "person":
                    continue
                key = frozenset((a.id, b.id))
                touching = _contact(a.box, b.box, cfg.contact_margin_px)
                if not touching:
                    self.seen_separate.add(key)
                    continue
                now_contact.add(key)
                if key not in self.seen_separate:
                    # overlapped since birth => rider/bike pair, not a collision
                    p, v = (a, b) if a.cls == "person" else (b, a)
                    if p.cls == "person" and v.cls in TWO_WHEELERS:
                        self.companions[p.id] = v.id
                    continue
                if key in self.in_contact or key in self.pending:
                    continue
                if t < self.cooldown.get(key, -1e9):
                    continue
                if a.age(t) < 0.8 or b.age(t) < 0.8:
                    continue
                pre = max(a.peak(t, 1.5), b.peak(t, 1.5))
                if pre >= cfg.v_min:
                    self.pending[key] = {"t0": t, "a": a.id, "b": b.id,
                                         "peaks": {a.id: a.peak(t, 1.5), b.id: b.peak(t, 1.5)}}
        self.in_contact = now_contact

        for key, p in list(self.pending.items()):
            if t - p["t0"] > cfg.confirm_window_s:
                del self.pending[key]
                continue
            parts = [by_id[i] for i in (p["a"], p["b"]) if i in by_id]
            reason = None
            for tr in parts:
                pk = p["peaks"][tr.id]
                if pk >= cfg.v_min and tr.speed < cfg.drop_ratio * pk:
                    reason = "abrupt_stop"
                if tr.cls == "person":
                    w, h = tr.wh
                    if w / float(h) >= cfg.lying_aspect:
                        reason = "person_down"
            if reason and t - self.last_crash_t >= cfg.crash_global_cooldown_s:
                self.last_crash_t = t
                self.cooldown[key] = t + cfg.pair_cooldown_s
                del self.pending[key]
                veh = [tr for tr in parts if tr.cls in VEHICLES and p["peaks"][tr.id] >= cfg.v_min]
                if veh and any(tr.cls == "person" for tr in parts):
                    # decide LATER whether the vehicle stopped (hit-and-run check)
                    self.watch.append({"t_end": t + cfg.confirm_window_s + 0.5,
                                       "peaks": {tr.id: p["peaks"][tr.id] for tr in veh}})
                involved = [{"id": tr.id, "cls": tr.cls,
                             "rider": tr.cls == "person" and self.is_rider(tr.id)}
                            for tr in parts]
                out.append(Event("crash", t, {
                    "t_contact": p["t0"], "reason": reason, "involved": involved,
                    "pre_impact_speed": round(max(p["peaks"].values()), 3)}))
            elif reason:
                del self.pending[key]
        return out

    def _person_down(self, tracks, t) -> List[Event]:
        cfg, out = self.cfg, []
        for tr in tracks:
            if tr.cls != "person":
                self.lying_since.pop(tr.id, None)
                continue
            w, h = tr.wh
            lying = w / float(h) >= cfg.lying_aspect and tr.speed <= cfg.still_speed
            if not lying:
                self.lying_since.pop(tr.id, None)
                continue
            start = self.lying_since.setdefault(tr.id, t)
            if t - start >= cfg.still_seconds and tr.id not in self.down_emitted:
                self.down_emitted.add(tr.id)
                out.append(Event("person_down", t, {
                    "track_id": tr.id, "t_down_start": start,
                    "still_for_s": round(t - start, 1), "rider": self.is_rider(tr.id)}))
        return out

    def _fire(self, fire, t) -> List[Event]:
        if fire.present:
            self.fire_last_seen = t
        elif self.fire_emitted and t - self.fire_last_seen > self.cfg.fire_reset_s:
            self.fire_emitted = False
        if fire.confirmed and not self.fire_emitted:
            self.fire_emitted = True
            return [Event("fire", t, {"box": fire.box, "flicker": fire.flicker})]
        return []
