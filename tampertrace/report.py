"""Explainable report: verdict, findings with reasons, timeline."""
from __future__ import annotations

import json
from typing import Dict, List, Optional

from .rules import Flag, SEV_RANK

NOTE = ("These are indicators for an investigator to verify, not proof of tampering. "
        "Check the listed benign explanations before drawing conclusions.")


def build_report(target: str, flags: List[Flag], ml: Optional[Dict] = None, notes: Optional[List[str]] = None) -> Dict:
    worst = max((SEV_RANK[f.severity] for f in flags), default=0)
    ml_hit = bool(ml and ml.get("anomalous"))
    if worst >= 3:
        verdict = "SUSPICIOUS"
    elif worst >= 1 or ml_hit:
        verdict = "REVIEW"
    else:
        verdict = "NO INDICATORS FOUND"
    timeline = sorted((f for f in flags if f.at), key=lambda f: f.at)
    return {"target": target, "verdict": verdict, "flags": [f.to_dict() for f in flags],
            "ml": ml, "timeline": [{"at": f.at, "code": f.code, "line": f.line_start} for f in timeline],
            "notes": notes or [], "disclaimer": NOTE}


def render_text(rep: Dict) -> str:
    bar = "=" * 70
    out = [bar, " TAMPERTRACE REPORT", bar, f" Target  : {rep['target']}", f" Verdict : {rep['verdict']}"]
    ml = rep.get("ml")
    if ml:
        out.append(f" ML score: {ml['score']:.3f}  (threshold {ml['threshold']:.3f})  "
                   f"{'ANOMALOUS' if ml['anomalous'] else 'within normal range'}")
    out.append("-" * 70)
    if not rep["flags"]:
        out.append(" No rule-based indicators.")
    for f in rep["flags"]:
        where = ""
        if f.get("line_start"):
            where = f"  (line {f['line_start']}" + (f"-{f['line_end']}" if f.get("line_end") and f["line_end"] != f["line_start"] else "") + ")"
        tgt = f" [{f['target']}]" if f.get("target") else ""
        out.append(f" [{f['severity']}] {f['code']}{tgt}{where}")
        out.append(f"     why   : {f['message']}")
        if f.get("benign_explanations"):
            out.append(f"     rule out: {f['benign_explanations']}")
    if ml and ml.get("drivers"):
        out.append("-" * 70)
        out.append(" What made the ML layer unusual (vs clean logs):")
        for d in ml["drivers"]:
            out.append(f"   - {d['feature']}: value {d['value']:.3f}, robust z {d['robust_z']:+.1f}")
    if rep["timeline"]:
        out.append("-" * 70)
        out.append(" Timeline of flagged events:")
        for e in rep["timeline"]:
            out.append(f"   {e['at']}  {e['code']}" + (f"  (line {e['line']})" if e.get("line") else ""))
    for n in rep.get("notes", []):
        out.append(f" note: {n}")
    out += ["-" * 70, " " + rep["disclaimer"], bar]
    return "\n".join(out)


def render_json(rep: Dict) -> str:
    return json.dumps(rep, indent=2)
