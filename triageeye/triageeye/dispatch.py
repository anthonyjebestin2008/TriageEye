"""Notification layer. In this PoC it LOGS the brief and optionally POSTs it to a webhook.
It never contacts real emergency services; a real deployment would integrate with the
state's ERSS-112 / 108 control room through an agreed API."""
import json
import os
import threading
import time


class Notifier:
    def __init__(self, cfg, run_dir: str, log=print):
        self.cfg, self.log = cfg, log
        self.path = os.path.join(run_dir, "dispatch_log.jsonl")

    def notify(self, inc: dict, kind: str):
        sev = inc["severity"]
        self.log(f"[ALERT:{kind}] {inc['id']} {sev['level']} ({sev['score']}) - {inc['summary']}")
        rec = {"ts": time.time(), "kind": kind, "incident": inc["id"],
               "severity": sev, "summary": inc["summary"], "camera": inc["camera"],
               "hospital": inc.get("hospital")}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.cfg.webhook_url:
            threading.Thread(target=self._post, args=(rec,), daemon=True).start()

    def _post(self, rec):  # pragma: no cover (needs network)
        try:
            import requests
            requests.post(self.cfg.webhook_url, json=rec, timeout=5)
        except Exception as e:
            self.log(f"[webhook failed] {e}")
