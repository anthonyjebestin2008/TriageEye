"""Ring-buffer clip recorder: saves pre-roll + post-roll around an incident, in two
versions - 'clean' (dispatcher only) and 'public' (faces/plates pixelated)."""
import os
import shutil
import subprocess
import threading
from collections import deque

import cv2
import numpy as np

from . import viz


def _open_writer(path, fps, size):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    return w if w.isOpened() else None


def _transcode_h264(path):
    """Browsers cannot play OpenCV's mp4v. If ffmpeg is installed, convert to H.264."""
    if not shutil.which("ffmpeg"):
        return
    tmp = path + ".h264.mp4"
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                       check=True, timeout=120)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)


class ClipRecorder:
    def __init__(self, cfg, fps: float):
        self.cfg = cfg
        self.fps = fps
        self.buf = deque()            # (t, jpg bytes, tracks_light)
        self.active = []              # dicts with writers + end time

    def feed(self, t, frame, tracks_light):
        if not self.cfg.record_clips:
            return
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return
        item = (t, jpg.tobytes(), tracks_light)
        self.buf.append(item)
        while self.buf and t - self.buf[0][0] > self.cfg.pre_roll_s:
            self.buf.popleft()
        for rec in list(self.active):
            self._write(rec, frame, tracks_light)
            if t >= rec["end_t"]:
                self._close(rec)

    def start(self, t, out_dir):
        """Begin a clip: dump the pre-roll buffer, then keep recording post-roll."""
        if not self.cfg.record_clips or not self.buf:
            return {}
        os.makedirs(out_dir, exist_ok=True)
        first = cv2.imdecode(np.frombuffer(self.buf[0][1], np.uint8), cv2.IMREAD_COLOR)
        size = (first.shape[1], first.shape[0])
        paths = {"clean": os.path.join(out_dir, "clip_clean.mp4"),
                 "public": os.path.join(out_dir, "clip_public.mp4")}
        rec = {"end_t": t + self.cfg.post_roll_s, "size": size, "paths": paths,
               "clean": _open_writer(paths["clean"], self.fps, size),
               "public": _open_writer(paths["public"], self.fps, size)}
        for (_, jpg, tl) in list(self.buf):          # includes the current frame
            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            self._write(rec, frame, tl)
        self.active.append(rec)
        return paths

    def _write(self, rec, frame, tracks_light):
        if rec["clean"] is not None:
            rec["clean"].write(frame)
        if rec["public"] is not None:
            rec["public"].write(viz.privacy_blur(frame, tracks_light))

    def _close(self, rec):
        for k in ("clean", "public"):
            if rec[k] is not None:
                rec[k].release()
                threading.Thread(target=_transcode_h264, args=(rec["paths"][k],), daemon=True).start()
        if rec in self.active:
            self.active.remove(rec)

    def close(self):
        for rec in list(self.active):
            self._close(rec)
