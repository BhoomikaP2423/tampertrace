"""File-level checks: hash manifest, timestamp sanity, and log-vs-file cross-checks."""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Optional

from .logs import ParsedLog, fmt_ts
from .rules import Flag


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(directory: str) -> Dict:
    """Record a reference snapshot (hash, size, mtime) of every file in a directory."""
    files = {}
    for name in sorted(os.listdir(directory)):
        p = os.path.join(directory, name)
        if os.path.isfile(p) and name != "manifest.json":
            st = os.stat(p)
            files[name] = {"sha256": sha256_file(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return {"created": fmt_ts(time.time()), "files": files}


def save_manifest(manifest: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)


def load_manifest(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def verify_manifest(directory: str, manifest: Dict, only: Optional[str] = None) -> List[Flag]:
    """Compare files against the reference manifest."""
    flags: List[Flag] = []
    ref = manifest["files"]
    names = [only] if only else sorted(set(ref) | {n for n in os.listdir(directory)
                                                      if os.path.isfile(os.path.join(directory, n)) and n != "manifest.json"})
    for name in names:
        p = os.path.join(directory, name)
        if name not in ref:
            if os.path.isfile(p):
                flags.append(Flag("NEW_FILE", "LOW", "file is not in the reference manifest", target=name))
            continue
        if not os.path.isfile(p):
            flags.append(Flag("FILE_MISSING", "HIGH", "file in the manifest is missing", target=name))
            continue
        st = os.stat(p)
        same_hash = sha256_file(p) == ref[name]["sha256"]
        old_mtime = ref[name]["mtime_ns"]
        if not same_hash:
            flags.append(Flag("HASH_MISMATCH", "HIGH", "content differs from the reference hash", target=name))
            if st.st_mtime_ns <= old_mtime:
                flags.append(Flag("CONTENT_CHANGED_MTIME_NOT_ADVANCED", "HIGH",
                                  "content changed but modified time did not move forward", target=name))
        elif st.st_mtime_ns != old_mtime:
            flags.append(Flag("TIMESTAMP_CHANGED_CONTENT_SAME", "MEDIUM",
                              "modified time differs from the reference but content is identical", target=name))
    return flags


def check_file_timestamps(path: str, now: Optional[float] = None) -> List[Flag]:
    """Timestamp sanity checks that need no reference. Behaviour depends on the file system."""
    now = time.time() if now is None else now
    name = os.path.basename(path)
    st = os.stat(path)
    flags: List[Flag] = []
    if st.st_mtime > now + 60:
        flags.append(Flag("MTIME_IN_FUTURE", "HIGH", "modified time is in the future", target=name,
                          at=fmt_ts(st.st_mtime)))
    elif st.st_mtime > st.st_ctime + 2:
        flags.append(Flag("MTIME_AFTER_CTIME", "HIGH",
                          "modified time is later than the inode change time, which normal writes cannot cause",
                          target=name, at=fmt_ts(st.st_mtime)))
    if st.st_size > 0 and st.st_mtime_ns % 1_000_000_000 == 0:
        flags.append(Flag("ZERO_NANOSECONDS", "LOW",
                          "modified time has exactly zero fractional seconds", target=name))
    return flags


def cross_check_log(path: str, parsed: ParsedLog, tz_offset_h: float = 0.0, tol_s: float = 60.0) -> List[Flag]:
    """A file cannot be last modified before the last entry written into it."""
    if not parsed.times:
        return []
    last_entry_utc = parsed.times[-1] - tz_offset_h * 3600
    mtime = os.stat(path).st_mtime
    if mtime < last_entry_utc - tol_s:
        gap_h = (last_entry_utc - mtime) / 3600
        return [Flag("MTIME_BEFORE_LAST_ENTRY", "HIGH",
                     f"file modified time is {gap_h:.1f} h earlier than its last log entry",
                     target=os.path.basename(path), line_start=parsed.idxs[-1] + 1, at=fmt_ts(last_entry_utc))]
    return []
