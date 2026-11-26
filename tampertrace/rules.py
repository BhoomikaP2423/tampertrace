"""Rule-based forensic consistency checks for logs.

Rules report *indicators*, each with a human-readable reason and the benign
explanations an investigator should rule out. They are not proof of tampering.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

from .features import ORDER_TOL_S, gap_stats
from .logs import ParsedLog, fmt_ts

BENIGN = {
    "TIMESTAMP_ORDER": "clock adjustment (NTP step), logs merged from several sources, time zone or DST change",
    "LARGE_GAP": "genuine quiet period (night, maintenance), service stopped, log rotation or truncation",
    "DUPLICATE_LINES": "log replay or forwarding retries, a collector that re-sends entries",
    "UNPARSEABLE_LINES": "multi-line messages, a different log format mixed in, binary noise",
    "HASH_MISMATCH": "legitimate update after the reference hash was recorded",
    "CONTENT_CHANGED_MTIME_NOT_ADVANCED": "restore from backup that preserves timestamps, tools that reset mtime",
    "TIMESTAMP_CHANGED_CONTENT_SAME": "file copied or touched, backup or sync tools that rewrite times",
    "FILE_MISSING": "file moved, renamed or deleted by a normal process",
    "NEW_FILE": "file added after the reference was recorded",
    "MTIME_IN_FUTURE": "wrong system clock when the file was written",
    "MTIME_AFTER_CTIME": "system clock was changed after the file was written",
    "ZERO_NANOSECONDS": "tools or file systems that store whole seconds only (FAT, zip, some syncs)",
    "MTIME_BEFORE_LAST_ENTRY": "time zone mismatch between the log and the file system, wrong tz offset setting",
}


@dataclass
class Flag:
    code: str
    severity: str                  # HIGH | MEDIUM | LOW
    message: str
    target: Optional[str] = None   # file name, when relevant
    line_start: Optional[int] = None  # 1-based
    line_end: Optional[int] = None
    at: Optional[str] = None       # timestamp string for the timeline

    @property
    def benign(self) -> str:
        return BENIGN.get(self.code, "")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["benign_explanations"] = self.benign
        return d


SEV_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}


def _groups(indices: List[int]) -> List[List[int]]:
    """Group sorted integers into runs of consecutive-ish values (gap <= 2)."""
    groups: List[List[int]] = []
    for i in indices:
        if groups and i - groups[-1][-1] <= 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def analyze_log(parsed: ParsedLog, *, gap_c: float = 18.0, min_gap_s: float = 60.0,
                dup_min: int = 3) -> List[Flag]:
    """Run log consistency checks. `gap_c` sets how many 'typical gaps' beyond
    ln(n) a silence must exceed before it is flagged."""
    flags: List[Flag] = []
    n = len(parsed.times)
    if len(parsed.raw) and parsed.unparsed / len(parsed.raw) > 0.05:
        flags.append(Flag("UNPARSEABLE_LINES", "LOW",
                          f"{parsed.unparsed} of {len(parsed.raw)} lines have no readable timestamp"))
    if n < 30:
        return flags

    st = gap_stats(parsed.times)
    gaps, fwd, runmax, mu = st["gaps"], st["fwd"], st["runmax"], st["mu"]
    idxs, times = parsed.idxs, parsed.times

    # 1) timestamps that go backwards
    back_pos = [i for i in range(len(gaps)) if gaps[i] < -ORDER_TOL_S]
    for grp in _groups(back_pos):
        worst = float(-min(gaps[i] for i in grp))
        a, b = idxs[grp[0]] + 1, idxs[grp[-1] + 1] + 1
        flags.append(Flag("TIMESTAMP_ORDER", "HIGH",
                          f"{len(grp)} timestamp(s) go backwards (largest jump {worst / 60:.1f} min)",
                          line_start=a, line_end=b, at=fmt_ts(times[grp[0] + 1])))

    # 2) unexplained silence
    threshold = max(min_gap_s, mu * (math.log(n) + gap_c))
    for i in range(len(fwd)):
        if fwd[i] > threshold:
            sev = "HIGH" if fwd[i] > 2 * threshold else "MEDIUM"
            flags.append(Flag("LARGE_GAP", sev,
                              f"{fwd[i] / 60:.1f} min of silence; typical gap here is {mu:.1f} s "
                              f"(flag threshold {threshold / 60:.1f} min)",
                              line_start=idxs[i] + 1, line_end=idxs[i + 1] + 1, at=fmt_ts(runmax[i])))

    # 3) duplicated lines
    seen, dup_lines = set(), []
    for i, line in enumerate(parsed.raw):
        if line in seen:
            dup_lines.append(i)
        seen.add(line)
    if len(dup_lines) >= dup_min:
        flags.append(Flag("DUPLICATE_LINES", "MEDIUM",
                          f"{len(dup_lines)} lines are exact repeats of earlier lines",
                          line_start=dup_lines[0] + 1, line_end=dup_lines[-1] + 1))
    return sorted(flags, key=lambda f: (f.line_start or 0))


def worst_severity(flags: List[Flag]) -> int:
    return max((SEV_RANK[f.severity] for f in flags), default=0)
