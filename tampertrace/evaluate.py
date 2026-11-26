"""Evaluation on synthetic data: rules vs ML vs combined, with held-out techniques.

IMPORTANT: all data here is synthetic. Results show how the detector behaves on
tampering *we generated*, not on real attackers.
"""
from __future__ import annotations

import random
import time
from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from . import tamper
from .features import extract
from .logs import generate_clean, parse_lines
from .model import Detector
from .rules import analyze_log, worst_severity

START = 1_780_000_000.0


def _clean_logs(n: int, rng: random.Random, lo: int = 800, hi: int = 1600) -> List[List[str]]:
    return [generate_clean(rng, rng.randint(lo, hi), START) for _ in range(n)]


def _featurize(logs: List[List[str]]):
    X, rule_hit, parsed = [], [], []
    for lines in logs:
        p = parse_lines(lines)
        X.append(extract(p))
        rule_hit.append(worst_severity(analyze_log(p)) >= 2)  # MEDIUM or HIGH
    return np.array(X), np.array(rule_hit)


def _tampered(technique: str, n: int, rng: random.Random):
    logs, infos = [], []
    for _ in range(n):
        lines = generate_clean(rng, rng.randint(800, 1600), START)
        new, info = tamper.apply(technique, lines, rng)
        logs.append(new)
        infos.append(info)
    return logs, infos


def run(seed: int = 0, n_clean_train: int = 300, n_clean_test: int = 1000, n_tamper_train: int = 100,
        n_tamper_test: int = 100, log=print) -> Dict:
    t0 = time.time()
    rng = random.Random(seed)
    Xc_train, _ = _featurize(_clean_logs(n_clean_train, rng))
    Xc_test, rules_clean = _featurize(_clean_logs(n_clean_test, rng))
    det = Detector(seed=seed).fit(Xc_train)
    iso_clean = det.predict(Xc_test)

    tr_X, te_X, te_rules, te_info = {}, {}, {}, {}
    for tech in tamper.TECHNIQUES:
        logs, _ = _tampered(tech, n_tamper_train, rng)
        tr_X[tech], _ = _featurize(logs)
        logs, infos = _tampered(tech, n_tamper_test, rng)
        te_X[tech], te_rules[tech] = _featurize(logs)
        te_info[tech] = infos
    log(f"data ready in {time.time() - t0:.0f}s")

    res = {"techniques": {}, "fpr": {}, "n": {"clean_test": n_clean_test, "tamper_test": n_tamper_test}}
    rf_fpr = []
    for tech in tamper.TECHNIQUES:
        iso_hit = det.predict(te_X[tech])
        r = {"rules": float(te_rules[tech].mean()), "iso": float(iso_hit.mean()),
             "rules+iso": float((te_rules[tech] | iso_hit).mean())}
        # supervised baseline, leave this technique out of training
        Xtr = [Xc_train] + [tr_X[t] for t in tamper.TECHNIQUES if t != tech]
        ytr = np.concatenate([np.zeros(len(Xc_train))] + [np.ones(len(tr_X[t])) for t in tamper.TECHNIQUES if t != tech])
        rf = RandomForestClassifier(n_estimators=200, random_state=seed, class_weight="balanced").fit(np.vstack(Xtr), ytr)
        r["supervised_held_out"] = float(rf.predict(te_X[tech]).mean())
        rf_fpr.append(float(rf.predict(Xc_test).mean()))
        res["techniques"][tech] = r

    res["fpr"] = {"rules": float(rules_clean.mean()), "iso": float(iso_clean.mean()),
                  "rules+iso": float((rules_clean | iso_clean).mean()), "supervised_held_out": float(np.mean(rf_fpr))}

    # precision at a 1:1 mix of tampered and clean logs (so it does not depend on how many clean logs we test)
    res["precision"] = {}
    for k in ("rules", "iso", "rules+iso"):
        rec = float(np.mean([res["techniques"][t][k] for t in tamper.TECHNIQUES]))
        res["precision"][k] = rec / (rec + res["fpr"][k]) if rec + res["fpr"][k] else 0.0

    # recall for deletions by size (rules+iso)
    buckets = {"10-40 lines": (10, 40), "41-100 lines": (41, 100), "101-200 lines": (101, 200)}
    iso_hit = det.predict(te_X["delete_block"])
    combined = te_rules["delete_block"] | iso_hit
    res["delete_by_size"] = {}
    for name, (lo, hi) in buckets.items():
        idx = [i for i, inf in enumerate(te_info["delete_block"]) if lo <= inf["count"] <= hi]
        res["delete_by_size"][name] = {"n": len(idx), "recall": float(np.mean([combined[i] for i in idx])) if idx else None}
    res["seconds"] = round(time.time() - t0, 1)
    return res


def to_markdown(res: Dict) -> str:
    pct = lambda v: f"{100 * v:.0f}%"
    n = res["n"]
    lines = ["# Evaluation results (synthetic data)", "",
             f"Test set: {n['clean_test']} clean logs and {n['tamper_test']} tampered logs per technique. "
             "Detection is per file: did the method raise an alert on the log?", "",
             "| Technique | Rules | Isolation Forest | Rules + IF | Supervised RF (technique held out) |", "|---|---|---|---|---|"]
    for t, r in res["techniques"].items():
        lines.append(f"| {t} | {pct(r['rules'])} | {pct(r['iso'])} | {pct(r['rules+iso'])} | {pct(r['supervised_held_out'])} |")
    f = res["fpr"]
    lines += [f"| **False-positive rate (clean logs)** | {pct(f['rules'])} | {pct(f['iso'])} | {pct(f['rules+iso'])} | {pct(f['supervised_held_out'])} |", "",
              "Precision at a 1:1 mix of tampered and clean logs: " + ", ".join(f"{k} {pct(v)}" for k, v in res["precision"].items()) + ".", "",
              "## Deletions by size (Rules + IF)", "", "| Deleted block | Files | Detected |", "|---|---|---|"]
    for name, d in res["delete_by_size"].items():
        lines.append(f"| {name} | {d['n']} | {pct(d['recall']) if d['recall'] is not None else 'n/a'} |")
    lines += ["", "## How to read this", "",
              "- All logs and all tampering are **synthetic** and made by the same authors as the detector. "
              "High numbers show the checks work on these patterns; they do not show how a real attacker would fare.",
              "- About a quarter of the clean logs contain a benign quiet period, which the silence rule must not flag. "
              "The Isolation Forest alert threshold is set at the 99th percentile of clean training scores, so it flags roughly 1% of clean logs by design.",
              "- Small deletions are hard to catch: a few missing lines look like normal variation. "
              "An attacker who fills the gap with forged lines would also evade these checks; cross-artifact checks are needed for that.",
              "- The supervised baseline is trained on the other three techniques and tested on the held-out one, to check generalisation. "
              "It misses held-out deletions entirely, while the rules still catch most of them: fixed forensic rules transfer to new techniques better than a model that only saw other techniques.", "",
              f"Run time: {res['seconds']} s."]
    return "\n".join(lines)
