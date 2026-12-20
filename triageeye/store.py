import json
import os
import threading
import time
from typing import Dict, List, Optional


class IncidentStore:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.lock = threading.RLock()
        self.items: Dict[str, dict] = {}
        self.order: List[str] = []
        os.makedirs(run_dir, exist_ok=True)

    def new_id(self) -> str:
        return time.strftime("INC-%Y%m%d-%H%M%S-") + str(len(self.order) + 1)

    def put(self, inc: dict):
        with self.lock:
            if inc["id"] not in self.items:
                self.order.append(inc["id"])
            self.items[inc["id"]] = inc
            self._persist()

    def get(self, inc_id: str) -> Optional[dict]:
        with self.lock:
            return self.items.get(inc_id)

    def list(self) -> List[dict]:
        with self.lock:
            return [self.items[i] for i in reversed(self.order)]

    def dispatch(self, inc_id: str) -> Optional[dict]:
        with self.lock:
            inc = self.items.get(inc_id)
            if inc is None:
                return None
            if inc["timeline"].get("dispatch_wall") is None:
                now = time.time()
                tl = inc["timeline"]
                tl["dispatch_wall"] = now
                tl["alert_to_dispatch_s"] = round(now - tl["alert_wall"], 1)
                tl["impact_to_dispatch_s"] = round(tl["detection_delay_s"] + tl["alert_to_dispatch_s"], 1)
                inc["status"] = "DISPATCHED"
                self._persist()
            return inc

    def _persist(self):
        tmp = os.path.join(self.run_dir, "incidents.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.list(), f, indent=2, ensure_ascii=False)
        os.replace(tmp, os.path.join(self.run_dir, "incidents.json"))
