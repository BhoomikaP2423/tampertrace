# Evaluation results (synthetic data)

Test set: 1000 clean logs and 100 tampered logs per technique. Detection is per file: did the method raise an alert on the log?

| Technique | Rules | Isolation Forest | Rules + IF | Supervised RF (technique held out) |
|---|---|---|---|---|
| delete_block | 85% | 90% | 90% | 0% |
| backdate_block | 100% | 86% | 100% | 100% |
| reorder_block | 100% | 34% | 100% | 88% |
| duplicate_block | 100% | 1% | 100% | 100% |
| **False-positive rate (clean logs)** | 0% | 2% | 2% | 0% |

Precision at a 1:1 mix of tampered and clean logs: rules 100%, iso 96%, rules+iso 98%.

## Deletions by size (Rules + IF)

| Deleted block | Files | Detected |
|---|---|---|
| 10-40 lines | 21 | 52% |
| 41-100 lines | 21 | 100% |
| 101-200 lines | 58 | 100% |

## How to read this

- All logs and all tampering are **synthetic** and made by the same authors as the detector. High numbers show the checks work on these patterns; they do not show how a real attacker would fare.
- About a quarter of the clean logs contain a benign quiet period, which the silence rule must not flag. The Isolation Forest alert threshold is set at the 99th percentile of clean training scores, so it flags roughly 1% of clean logs by design.
- Small deletions are hard to catch: a few missing lines look like normal variation. An attacker who fills the gap with forged lines would also evade these checks; cross-artifact checks are needed for that.
- The supervised baseline is trained on the other three techniques and tested on the held-out one, to check generalisation. It misses held-out deletions entirely, while the rules still catch most of them: fixed forensic rules transfer to new techniques better than a model that only saw other techniques.

Run time: 20.0 s.
