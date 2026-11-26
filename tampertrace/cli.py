"""Command line interface: python -m tampertrace <command>"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

from . import __version__, tamper
from .features import extract
from .filemeta import (build_manifest, check_file_timestamps, cross_check_log, load_manifest,
                       save_manifest, verify_manifest)
from .logs import fmt_ts, generate_clean, parse_file, parse_lines
from .model import Detector
from .report import build_report, render_json, render_text
from .rules import analyze_log

DEFAULT_MODEL = "models/detector.joblib"


def _write(path: str, lines) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def cmd_train(args) -> None:
    rng = random.Random(args.seed)
    start = 1_780_000_000.0
    X = [extract(parse_lines(generate_clean(rng, rng.randint(800, 1600), start))) for _ in range(args.n)]
    det = Detector(seed=args.seed).fit(X)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    det.save(args.out)
    print(f"trained on {args.n} synthetic clean logs; saved {args.out} (alert threshold {det.threshold:.3f})")


def cmd_demo(args) -> None:
    """Create a folder with a clean log plus four tampered logs and a reference manifest."""
    out = args.out
    os.makedirs(out, exist_ok=True)
    rng = random.Random(args.seed)
    start = round(time.time()) - 2 * 86400  # logs end ~1-2 days ago, before the files are written
    originals = {"server_clean.log": None, "server_deleted.log": "delete_block", "server_backdated.log": "backdate_block",
                 "server_reordered.log": "reorder_block", "server_replayed.log": "duplicate_block"}
    base = {name: generate_clean(rng, 1500, start, benign_lull=False) for name in originals}
    for name, lines in base.items():
        _write(os.path.join(out, name), lines)
    manifest = build_manifest(out)             # reference snapshot BEFORE tampering
    save_manifest(manifest, os.path.join(out, "manifest.json"))
    forced = {"delete_block": {"k": 120}, "backdate_block": {"k": 60, "shift": 5400},
              "reorder_block": {"k": 50}, "duplicate_block": {"k": 40}}
    for name, tech in originals.items():
        if not tech:
            continue
        p = os.path.join(out, name)
        old = os.stat(p)
        new, info = tamper.apply(tech, base[name], rng, **forced[tech])
        _write(p, new)
        if tech == "delete_block":              # attacker restores the old modified time
            os.utime(p, ns=(old.st_atime_ns, old.st_mtime_ns))
        if tech == "backdate_block":            # attacker sets mtime earlier than the last log entry
            last = parse_file(p).times[-1]
            os.utime(p, (last - 3 * 3600, last - 3 * 3600))
    print(f"demo data written to {out}/ (clean + 4 tampered logs + manifest.json)")
    print("try:")
    print(f"  python -m tampertrace analyze {out}/server_clean.log --manifest {out}/manifest.json")
    print(f"  python -m tampertrace analyze {out}/server_deleted.log --manifest {out}/manifest.json")
    print(f"  python -m tampertrace verify {out} --manifest {out}/manifest.json")


def _ml_block(parsed, model_path):
    if not model_path or not os.path.isfile(model_path):
        return None, "ML layer skipped (no trained model found; run: python -m tampertrace train)"
    det = Detector.load(model_path)
    x = extract(parsed)
    score = float(det.score(x)[0])
    anomalous = score > det.threshold
    return {"score": score, "threshold": det.threshold, "anomalous": anomalous,
            "drivers": det.explain(x) if anomalous else []}, None


def cmd_analyze(args) -> int:
    parsed = parse_file(args.path)
    flags = analyze_log(parsed, gap_c=args.gap_c)
    flags += check_file_timestamps(args.path)
    flags += cross_check_log(args.path, parsed, tz_offset_h=args.tz_offset)
    notes = []
    if args.manifest:
        man = load_manifest(args.manifest)
        flags += verify_manifest(os.path.dirname(os.path.abspath(args.path)), man, only=os.path.basename(args.path))
    ml, skip = _ml_block(parsed, args.model or (DEFAULT_MODEL if os.path.isfile(DEFAULT_MODEL) else None))
    if skip:
        notes.append(skip)
    rep = build_report(args.path, flags, ml, notes)
    print(render_json(rep) if args.json else render_text(rep))
    return 0


def cmd_verify(args) -> int:
    man = load_manifest(args.manifest)
    flags = verify_manifest(args.directory, man)
    rep = build_report(args.directory, flags)
    print(render_json(rep) if args.json else render_text(rep))
    return 0


def cmd_manifest(args) -> int:
    man = build_manifest(args.directory)
    save_manifest(man, args.out)
    print(f"manifest of {len(man['files'])} files written to {args.out}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import run, to_markdown
    res = run(seed=args.seed)
    md = to_markdown(res)
    print(md)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(md + "\n")
        print(f"\nwritten to {args.out}")
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="tampertrace", description="Explainable tamper checks for logs and file metadata.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="train the anomaly model on synthetic clean logs")
    p.add_argument("--out", default=DEFAULT_MODEL); p.add_argument("--n", type=int, default=300); p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("demo", help="create demo logs (clean + tampered) and a manifest")
    p.add_argument("--out", default="demo_data"); p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("analyze", help="analyze one log file")
    p.add_argument("path"); p.add_argument("--model"); p.add_argument("--manifest")
    p.add_argument("--tz-offset", type=float, default=0.0, help="hours the log's clock is ahead of UTC")
    p.add_argument("--gap-c", type=float, default=18.0, help="silence sensitivity (lower = more sensitive)")
    p.add_argument("--json", action="store_true"); p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("verify", help="check a folder against a reference manifest")
    p.add_argument("directory"); p.add_argument("--manifest", required=True)
    p.add_argument("--json", action="store_true"); p.set_defaults(func=cmd_verify)

    p = sub.add_parser("manifest", help="record a reference manifest for a folder")
    p.add_argument("directory"); p.add_argument("--out", default="manifest.json"); p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("evaluate", help="run the synthetic evaluation")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default="docs/RESULTS.md")
    p.set_defaults(func=cmd_evaluate)

    args = ap.parse_args(argv)
    sys.exit(args.func(args) or 0)
