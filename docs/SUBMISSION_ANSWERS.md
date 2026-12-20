# Submission form answers (draft – edit before submitting)

**1. Theme** — 3: Emergency Care that Saves Crash Victims (with a focus on two-wheeler riders and pedestrians).

**2. Problem definition** — Crash victims often wait too long for help because nobody reports the crash, or the report lacks location,
number of victims and hazards. CCTV already films many junctions but is passive, and raw video does not tell dispatchers who is hurt or what to prepare for.

**3. Road users and place** — Two-wheeler riders and pedestrians, at urban junctions and highway stretches that already have cameras,
especially at night and in low-traffic hours when no witness is around.

**4. Proposed solution** — TriageEye runs on existing CCTV. It confirms a crash (contact + abrupt stop / person down), detects motionless victims,
fire and possible hit-and-run, then sends a privacy-safe triage brief (severity with reasons, location, nearest hospital, snapshot and clip) to the dispatcher
and plays multilingual guidance for bystanders. It also measures impact → alert → dispatch time.

**5. Novelty** — Most CCTV systems stop at "accident detected" or "fire detected" and forward raw video. TriageEye (a) reports victim condition and hazards as a
structured brief, (b) distinguishes riders from pedestrians and flags hit-and-run, (c) avoids unreliable blood detection, (d) is privacy-first (pixelated by default, unmasked only
for the dispatcher), (e) speaks bystander first-aid guidance in English and Tamil, and (f) logs a golden-hour clock so authorities can measure response delay.
(Claim: novel *combination*; check the literature once more before stating "first".)

**6. Road safety impact** — Target: shorten crash → dispatch time and improve dispatcher preparedness. Measure: impact→alert latency, impact→dispatch time,
precision/recall of detection and false alarms per camera per day, on a pilot camera set versus a baseline of manual reporting.

**7. Evidence** — Cite: MoRTH "Road Accidents in India" (latest annual report): total deaths, share of two-wheeler riders and pedestrians **[FILL exact figures + page]**;
WHO Global Status Report on Road Safety **[FILL]**; literature on post-crash response time and survival **[FILL]**.
Own evidence: evaluation on synthetic scenes (`results/eval_results.md`) – state clearly that real-footage validation is future work, plus any real clips you test.

**8. Feasibility** — Deployed by municipal/traffic authorities on existing cameras with a small edge GPU box per cluster; integrates with the 108/112 control room.
Rough cost: **[FILL – estimate edge box + engineering + connectivity per site]**. Software is open Python (OpenCV/YOLO), no per-camera licence.
