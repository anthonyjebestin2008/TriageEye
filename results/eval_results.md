# Evaluation on synthetic scenes

_Measures the rules and plumbing against known ground truth. **Not** a real-world accuracy claim._

| Scenario | Runs | Incident decision correct | Flags exactly right | Median impact→alert (s) | Severity |
|---|---|---|---|---|---|
| crash_bike | 3 | 3/3 | 3/3 | 0.32 | CRITICAL |
| crash_pedestrian | 3 | 3/3 | 3/3 | 0.36 | CRITICAL |
| hit_and_run | 3 | 3/3 | 3/3 | 0.36 | CRITICAL |
| fire_crash | 3 | 3/3 | 3/3 | 0.32 | CRITICAL |
| collapse | 3 | 3/3 | 3/3 | 4.0 | MEDIUM |
| normal_traffic | 3 | 3/3 |  | – | – |
| near_miss | 3 | 3/3 |  | – | – |

Incident-level: TP=15 FN=0 FP=0 TN=6 → precision 1.00, recall 1.00 over 3 seeds per scenario.
