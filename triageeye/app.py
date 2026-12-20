"""CLI entry point:  python -m triageeye --source demo/crash_bike.mp4"""
import argparse
import threading
import time
import webbrowser

from .config import Config
from .pipeline import Pipeline
from .server import serve


def main(argv=None):
    ap = argparse.ArgumentParser(prog="triageeye", description="CCTV crash triage PoC")
    ap.add_argument("--source", required=True, help="video file, RTSP URL or webcam index")
    ap.add_argument("--backend", choices=["color", "yolo"], default="color",
                    help="'color' for the synthetic demo videos, 'yolo' for real footage")
    ap.add_argument("--yolo-weights", default="yolov8n.pt")
    ap.add_argument("--fire-weights", default="", help="optional custom fire/smoke YOLO weights")
    ap.add_argument("--camera-id", default="CAM-DEMO-01")
    ap.add_argument("--camera-name", default="Demo junction")
    ap.add_argument("--lat", type=float, default=12.9916)
    ap.add_argument("--lon", type=float, default=80.2336)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--loop", action="store_true", help="replay the video forever (demo mode)")
    ap.add_argument("--fast", action="store_true", help="do not pace to real time")
    ap.add_argument("--no-server", action="store_true", help="headless: just print alerts")
    ap.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    a = ap.parse_args(argv)

    cfg = Config(backend=a.backend, yolo_weights=a.yolo_weights, fire_weights=a.fire_weights,
                 camera_id=a.camera_id, camera_name=a.camera_name, lat=a.lat, lon=a.lon)
    pipe = Pipeline(cfg, a.source, realtime=not a.fast, loop=a.loop)
    if a.no_server:
        pipe.run()
        return
    srv = serve(pipe.state, a.host, a.port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://{a.host}:{a.port}"
    print(f"Dashboard: {url}   (dispatcher PIN: {cfg.pin})")
    if a.open:
        webbrowser.open(url)
    try:
        pipe.run()
        if not a.loop:
            print("Video finished - dashboard stays up. Press Ctrl+C to quit.")
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pipe.stop_flag.set()
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
