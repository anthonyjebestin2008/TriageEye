"""Run every synthetic scenario with several random seeds and report results.

    python tools/evaluate.py --seeds 5          # writes results/eval_results.{md,json}

IMPORTANT: this measures the *rules and plumbing* on synthetic scenes (known ground
truth). It is NOT an accuracy claim for real CCTV footage - see README 'Limitations'."""
import argparse
import json
import os
import statistics
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from triageeye import synthetic                      # noqa: E402
from triageeye.config import Config                  # noqa: E402
from triageeye.pipeline import IterSource, Pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    rows, tp = [], dict(tp=0, fn=0, fp=0, tn=0)
    for name in synthetic.SCENARIOS:
        truth = synthetic.TRUTH[name]
        ok_inc = ok_flags = 0
        delays, levels = [], []
        for seed in range(a.seeds):
            cfg = Config(record_clips=False)
            p = Pipeline(cfg, IterSource(synthetic.frames(name, seed), synthetic.FPS),
                         run_dir=tempfile.mkdtemp(), log=lambda *x: None)
            incs = p.run()
            detected = len(incs) >= 1
            if truth["incident"]:
                tp["tp" if detected else "fn"] += 1
            else:
                tp["fp" if detected else "tn"] += 1
            ok_inc += detected == truth["incident"]
            if truth["incident"] and detected:
                f = incs[0]["flags"]
                if (all(f[k] == truth[k] for k in ("crash", "persons_down", "fire", "two_wheeler", "pedestrian"))
                        and f["hit_and_run_suspected"] == truth["hit_and_run"] and len(incs) == 1):
                    ok_flags += 1
                delays.append(incs[0]["timeline"]["detection_delay_s"])
                levels.append(incs[0]["severity"]["level"])
            elif not truth["incident"] and detected:
                levels.append("FALSE ALARM")
        rows.append({"scenario": name, "runs": a.seeds, "incident_correct": ok_inc,
                     "flags_exact": ok_flags if truth["incident"] else None,
                     "median_alert_delay_s": round(statistics.median(delays), 2) if delays else None,
                     "levels": sorted(set(levels))})
        print(rows[-1])
    prec = tp["tp"] / max(tp["tp"] + tp["fp"], 1)
    rec = tp["tp"] / max(tp["tp"] + tp["fn"], 1)
    summary = {"confusion": tp, "precision": round(prec, 3), "recall": round(rec, 3),
               "seeds": a.seeds, "note": "synthetic scenes only"}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(os.path.join(a.out, "eval_results.json"), "w"), indent=2)
    md = ["# Evaluation on synthetic scenes", "",
          "_Measures the rules and plumbing against known ground truth. **Not** a real-world accuracy claim._", "",
          "| Scenario | Runs | Incident decision correct | Flags exactly right | Median impact→alert (s) | Severity |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['scenario']} | {r['runs']} | {r['incident_correct']}/{r['runs']} | "
                  f"{'' if r['flags_exact'] is None else str(r['flags_exact']) + '/' + str(r['runs'])} | "
                  f"{r['median_alert_delay_s'] if r['median_alert_delay_s'] is not None else '–'} | "
                  f"{', '.join(r['levels']) or '–'} |")
    md += ["", f"Incident-level: TP={tp['tp']} FN={tp['fn']} FP={tp['fp']} TN={tp['tn']} "
               f"→ precision {prec:.2f}, recall {rec:.2f} over {a.seeds} seeds per scenario.", ""]
    open(os.path.join(a.out, "eval_results.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
