"""Tampering simulators used for demos, tests and evaluation.

Each function takes a list of log lines and returns (new_lines, info).
They are for generating *test data* for the detector.
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

from .logs import TS_LEN, fmt_ts, parse_ts

TECHNIQUES = ["delete_block", "backdate_block", "reorder_block", "duplicate_block"]


def delete_block(lines: List[str], rng: random.Random, k: int | None = None) -> Tuple[List[str], Dict]:
    n = len(lines)
    k = min(k if k is not None else rng.randint(10, 200), n // 4)
    s = rng.randint(int(0.1 * n), int(0.9 * n) - k)
    return lines[:s] + lines[s + k:], {"technique": "delete_block", "start": s, "count": k}


def backdate_block(lines: List[str], rng: random.Random, k: int | None = None,
                   shift: int | None = None) -> Tuple[List[str], Dict]:
    n = len(lines)
    k = min(k if k is not None else rng.randint(10, 100), n // 4)
    shift = shift if shift is not None else rng.randint(600, 7200)
    s = rng.randint(int(0.1 * n), int(0.9 * n) - k)
    out = list(lines)
    for i in range(s, s + k):
        t = parse_ts(out[i])
        if t is not None:
            out[i] = fmt_ts(t - shift) + out[i][TS_LEN:]
    return out, {"technique": "backdate_block", "start": s, "count": k, "shift_s": shift}


def reorder_block(lines: List[str], rng: random.Random, k: int | None = None) -> Tuple[List[str], Dict]:
    n = len(lines)
    k = min(k if k is not None else rng.randint(10, 60), n // 4)
    s = rng.randint(int(0.1 * n), int(0.9 * n) - k)
    block = lines[s:s + k]
    rng.shuffle(block)
    return lines[:s] + block + lines[s + k:], {"technique": "reorder_block", "start": s, "count": k}


def duplicate_block(lines: List[str], rng: random.Random, k: int | None = None) -> Tuple[List[str], Dict]:
    n = len(lines)
    k = min(k if k is not None else rng.randint(10, 60), n // 4)
    s = rng.randint(int(0.1 * n), int(0.5 * n))
    p = rng.randint(s + k, int(0.9 * n))
    block = lines[s:s + k]
    return lines[:p] + block + lines[p:], {"technique": "duplicate_block", "start": s, "count": k, "insert_at": p}


_FUNCS = {f.__name__: f for f in (delete_block, backdate_block, reorder_block, duplicate_block)}


def apply(technique: str, lines: List[str], rng: random.Random, **params) -> Tuple[List[str], Dict]:
    if technique not in _FUNCS:
        raise ValueError(f"unknown technique {technique!r}; choose from {TECHNIQUES}")
    return _FUNCS[technique](lines, rng, **params)
