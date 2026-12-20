# TriageEye
TriageEye: turns existing roadside CCTV into 10-second crash triage briefs for emergency dispatch. Detects crashes, motionless victims, fire and possible hit-and-run, with privacy-pixelated evidence, severity scoring and a golden-hour clock. Python + OpenCV (+ optional YOLO). Hackathon PoC.
# TriageEye — from "a crash was filmed" to "responders know what they are driving into"

**IIT Madras Road Safety Hackathon · Theme 3: Emergency Care that Saves Crash Victims**
(focus: two-wheeler riders and pedestrians) · Deliverable: Proof of Concept (working software prototype)

Existing CCTV can *record* a crash, but nobody is watching, and raw video does not tell an
ambulance dispatcher who is hurt, how badly, or what hazards are on site.
**TriageEye turns a CCTV feed into a 10-second triage brief** and sends it to a dispatcher.

| What a dispatcher gets | How it is produced |
|---|---|
| Crash confirmed (not just "motion") | object tracking: contact **plus** abrupt stop or person down |
| Who is hurt: rider / pedestrian, how many | rider-vs-pedestrian logic, person-down detection |
| Victim state: motionless on the ground for N s | box-shape + stillness rule (pose model is a drop-in upgrade) |
| Hazard: fire | colour + flicker heuristic (or custom YOLO fire weights) |
| Possible hit-and-run (vehicle did not stop) | deferred check after the confirmation window |
| Severity score with reasons | transparent rule-based score (not clinical triage) |
| Where + nearest hospital | camera GPS + hospital list |
| Bystander voice guidance in English / Tamil | browser speech synthesis ("don't remove the helmet…") |
| Privacy by default | faces and number-plate zones pixelated; unmasked only behind a PIN |
| **Golden-hour clock** | impact → alert → dispatch, measured live |

![sample brief](docs/sample_snapshot_public.jpg)
*Pixelated public view (synthetic scene). The dispatcher view shows the unmasked frame.*

## Quick start (3 commands)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # opencv-python + numpy are enough
python -m triageeye --source demo/crash_bike.mp4 --loop --open
```

Open http://127.0.0.1:8000 . Enter dispatcher PIN **1108** (demo default; set `TRIAGEEYE_PIN`)
to see unmasked footage and press **Dispatch ambulance (simulated)**.

Other demo videos in `demo/`: `crash_pedestrian`, `hit_and_run`, `fire_crash`, `collapse`,
`normal_traffic`, `near_miss` (the last two must produce **no** alert).

Useful flags: `--fast` (don't pace to real time) · `--no-server` (headless, prints alerts) ·
`--camera-id/--camera-name/--lat/--lon` · `--backend yolo`.

Tests (about 1–2 min) and evaluation:
```bash
python -m unittest discover -s tests -v
python tools/evaluate.py --seeds 3        # writes results/eval_results.{md,json}
python -m triageeye.synthetic --all demo  # regenerate demo videos
```

## Architecture

```
 CCTV / video file / RTSP
        │
        ▼
 Detector (color | YOLO) ──► CentroidTracker ──► EventEngine ──────────► Events
                                  │                 crash · person_down · fire · hit_and_run
                                  │                          │
                       Fire detector (flicker / YOLO) ───────┘
                                                              ▼
 ClipRecorder (pre/post-roll,          IncidentManager: merge events (30 s window),
  clean + pixelated copies) ◄────────  severity score, hospital, guidance, timeline
                                                              │
                                   ┌──────────────────────────┴───────────────┐
                                   ▼                                          ▼
                     Notifier (log + optional webhook)        Web dashboard (stdlib HTTP server)
                                                              live MJPEG · briefs · PIN-gated evidence
                                                              speak guidance · dispatch · golden-hour clock
```

### Detection rules (and why not "blood detection")
Blood detection is fragile (red clothes, night, compression). TriageEye uses signals that survive real footage:

* **Crash** = two road users make *contact* after one was moving fast, **and** within 2 s one stops abruptly
  or a person ends up lying down. Contact alone (occlusion, overtaking) or a stop alone (red light) is not enough.
  Riders overlapping their own bike from the moment they appear are treated as companions, not collisions.
* **Person down** = a wide (lying) person box that stays still for 4 s.
* **Fire** = orange blob whose *shape changes every frame*. Flicker is measured per blob after aligning on its
  centroid, so a moving orange rickshaw or a static cone is not flagged. Blobs touching the frame edge are ignored.
* **Hit-and-run** = vehicle-vs-person crash where the vehicle is still moving (or gone) when the window closes.
* **Severity** = collision +35, person down +35 (+10 each extra), fire +30, two-wheeler +10, pedestrian +10;
  ≥70 CRITICAL, ≥40 HIGH, else MEDIUM. A heuristic to help a human dispatcher; **not clinical triage**.

### Repository layout
```
triageeye/            package (config, tracker, detectors, fire, rules, triage, incidents,
                      recorder, viz, server, pipeline, synthetic, app, static/index.html)
tools/evaluate.py     scenario evaluation      tests/        unit + integration + HTTP tests
demo/                 7 synthetic videos       data/hospitals.json   SAMPLE hospital list
docs/                 submission answers, sample frames        results/   evaluation output
```

### HTTP API
`GET /api/status` · `GET /api/incidents` · `GET /stream.mjpg[?pin=]` · `GET /evidence/<id>/<file>`
(`clean*` files need `?pin=`) · `POST /api/incidents/<id>/dispatch` (header `X-Pin`).

## Dependencies
Python 3.9+, `opencv-python`, `numpy`. Optional: `ultralytics` (real footage), `requests` (webhook).
The server uses only the Python standard library. Optional `ffmpeg` on PATH converts saved clips to H.264 so browsers can play them.

## Running on real CCTV footage
```bash
pip install ultralytics
python -m triageeye --source your_clip.mp4 --backend yolo --camera-id CAM-12 --lat 13.00 --lon 80.23
# optional custom fire/smoke weights:  --fire-weights fire_smoke.pt
```
Thresholds (speeds are in frame-widths/second) live in `triageeye/config.py` and must be calibrated per camera.

## Evaluation (synthetic scenes, 3 seeds each)
See `results/eval_results.md`: 21/21 runs gave the correct incident decision (15 incidents detected, 6 clean scenes silent),
median impact→alert ≈ 0.3 s for crashes (4 s for a collapse by design).
**These numbers only show that the rules and plumbing work on scenes with known ground truth. They are NOT an accuracy claim for real footage.**

## Limitations (please read)
* **The YOLO backend has not been run in the development sandbox** (no internet there). It follows the standard
  ultralytics API but needs validation on real clips; expect to tune thresholds.
* Fire detection is a colour/flicker **baseline**; real deployments need a trained fire/smoke model. Sunsets, flames on screens and
  strong orange lighting can fool it.
* "Person down" uses box shape. People sitting, crouching, or seen from an overhead angle can be mis-judged; a pose model would help.
* Tracking is a simple centroid tracker: heavy occlusion, dense traffic and ID switches degrade crash logic.
* Speeds are in image space and depend on camera angle. Night, rain and low-resolution video are untested.
* Pixelation is a heuristic (person boxes and the lower 40% of vehicles), not guaranteed plate/face redaction. Dispatcher PIN is a demo-grade control.
* Hospital list is **sample data with approximate coordinates**; ETA is straight-line distance only.
* Dispatch is **simulated**. It never contacts 108/112; real integration needs agreement with the state control room.
* Severity is a transparent heuristic, not a medical assessment. A human dispatcher always decides.

## Roadmap
Pose-based victim state, trained fire/smoke + crash models, night/rain robustness, multi-camera correlation,
integration with ERSS-112, edge deployment (Jetson), voice output through roadside speakers.

