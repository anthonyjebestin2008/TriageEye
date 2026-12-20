"""Main loop: frames -> detect -> track -> rules -> incidents -> evidence."""
import os
import threading
import time

import cv2

from .config import Config
from .detectors import make_detector
from .dispatch import Notifier
from .fire import make_fire_detector
from .incidents import IncidentManager
from .recorder import ClipRecorder
from .rules import EventEngine
from .store import IncidentStore
from .tracker import CentroidTracker


class SharedState:
    """Latest frame + live status, shared between the pipeline and the web server."""

    def __init__(self, store, cfg):
        self.store, self.cfg = store, cfg
        self.lock = threading.Lock()
        self._latest = None
        self.seq = 0
        self.status = {"frames": 0, "fps": 0.0, "source": "", "running": False,
                       "backend": cfg.backend, "camera": cfg.camera_id}

    def publish(self, frame, tracks_light, ids, banner, fire_box):
        with self.lock:
            self._latest = (frame, tracks_light, ids, banner, fire_box)
            self.seq += 1

    def latest(self):
        with self.lock:
            return self.seq, self._latest


class IterSource:
    """Wrap a frame generator (used by tests / evaluation)."""

    def __init__(self, gen, fps):
        self.gen, self.fps, self.is_file = gen, fps, True

    def read(self):
        try:
            return True, next(self.gen)
        except StopIteration:
            return False, None

    def release(self):
        pass


class CvSource:
    def __init__(self, source):
        src = int(source) if str(source).isdigit() else source
        self.is_file = isinstance(src, str) and os.path.isfile(src)
        self.src = src
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open video source: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0

    def read(self):
        return self.cap.read()

    def rewind(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def release(self):
        self.cap.release()


class Pipeline:
    def __init__(self, cfg: Config, source, run_dir=None, state=None, realtime=False,
                 loop=False, log=print):
        self.cfg, self.realtime, self.loop, self.log = cfg, realtime, loop, log
        self.source = source if hasattr(source, "read") else CvSource(source)
        self.fps = float(self.source.fps) or cfg.fps
        self.run_dir = run_dir or os.path.join(cfg.out_dir, time.strftime("run-%Y%m%d-%H%M%S"))
        self.store = IncidentStore(self.run_dir)
        self.state = state or SharedState(self.store, cfg)
        self.detector = make_detector(cfg)
        self.fire = make_fire_detector(cfg)
        self.tracker = CentroidTracker()
        self.engine = EventEngine(cfg)
        self.recorder = ClipRecorder(cfg, self.fps)
        self.notifier = Notifier(cfg, self.run_dir, log)
        self.incidents = IncidentManager(cfg, self.store, self.recorder, self.notifier,
                                         self.run_dir, log)
        self.stop_flag = threading.Event()

    def run(self):
        cfg, st = self.cfg, self.state.status
        st["running"], st["source"] = True, str(getattr(self.source, "src", "synthetic"))
        idx, offset, t0, t_start = 0, 0.0, time.time(), time.time()
        try:
            while not self.stop_flag.is_set():
                ok, frame = self.source.read()
                if not ok:
                    if self.loop and getattr(self.source, "is_file", False) and hasattr(self.source, "rewind"):
                        self.source.rewind()
                        offset += idx / self.fps + 1.0
                        idx = 0
                        self.tracker.reset(); self.engine.reset(); self.fire.reset()
                        ok, frame = self.source.read()
                    if not ok:
                        break
                h, w = frame.shape[:2]
                if w > cfg.process_width:
                    frame = cv2.resize(frame, (cfg.process_width, int(h * cfg.process_width / w)))
                fw = frame.shape[1]
                t = offset + (idx / self.fps if self.source.is_file else time.time() - t_start)
                tracks = self.tracker.update(self.detector.detect(frame), t, fw)
                fire = self.fire.update(frame, t)
                for ev in self.engine.update(tracks, fire, t):
                    self.incidents.handle(ev, frame, tracks, fire.box if fire.present else None, t)
                tl = [(tr.cls, tr.box) for tr in tracks]
                self.recorder.feed(t, frame, tl)
                self.state.publish(frame, tl, [tr.id for tr in tracks], self.incidents.banner(),
                                   fire.box if fire.present else None)
                idx += 1
                st["frames"] += 1
                st["fps"] = round(st["frames"] / max(time.time() - t0, 1e-6), 1)
                if self.realtime:
                    target = t0 + (st["frames"] / self.fps)
                    time.sleep(max(0.0, target - time.time()))
        finally:
            self.recorder.close()
            self.source.release()
            st["running"] = False
        return self.store.list()
