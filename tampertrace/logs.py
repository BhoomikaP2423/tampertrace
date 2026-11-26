"""Parsing and synthetic generation of simple syslog-style logs.

Line format:  YYYY-MM-DD HH:MM:SS <message...>   (timestamps treated as UTC)
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

TS_LEN = 19  # length of "YYYY-MM-DD HH:MM:SS"
_LINE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2}) ")
_day_cache: dict = {}


def _day_epoch(y: int, m: int, d: int) -> float:
    key = (y, m, d)
    val = _day_cache.get(key)
    if val is None:
        val = datetime(y, m, d, tzinfo=timezone.utc).timestamp()
        _day_cache[key] = val
    return val


def parse_ts(line: str) -> Optional[float]:
    """Return the epoch seconds (UTC) at the start of a line, or None."""
    m = _LINE_RE.match(line)
    if not m:
        return None
    y, mo, d, h, mi, s = (int(x) for x in m.groups())
    try:
        return _day_epoch(y, mo, d) + h * 3600 + mi * 60 + s
    except ValueError:
        return None


def fmt_ts(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class ParsedLog:
    raw: List[str]        # all lines
    idxs: List[int]       # 0-based indices of lines with a valid timestamp
    times: List[float]    # epoch seconds for those lines

    @property
    def unparsed(self) -> int:
        return len(self.raw) - len(self.idxs)


def parse_lines(lines: List[str]) -> ParsedLog:
    idxs, times = [], []
    for i, line in enumerate(lines):
        t = parse_ts(line)
        if t is not None:
            idxs.append(i)
            times.append(t)
    return ParsedLog(list(lines), idxs, times)


def parse_file(path: str) -> ParsedLog:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    return parse_lines(lines)


# ---------------------------------------------------------------- generator
_USERS = ["alice", "bob", "carol", "dave", "deploy", "backup", "svc_web"]
_PATHS = ["index.html", "api/v1/items", "login", "static/app.js", "health", "api/v1/orders"]
_CMDS = ["/usr/bin/logrotate /etc/logrotate.conf", "run-parts /etc/cron.hourly", "/opt/backup/run.sh"]


def _ip(rng: random.Random) -> str:
    return f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def _message(rng: random.Random) -> str:
    r = rng.random()
    pid = rng.randint(1000, 65000)
    if r < 0.28:
        return f"sshd[{pid}]: Accepted publickey for {rng.choice(_USERS)} from {_ip(rng)} port {rng.randint(1024, 65535)}"
    if r < 0.42:
        return f"sshd[{pid}]: Failed password for invalid user {rng.choice(_USERS)} from {_ip(rng)} port {rng.randint(1024, 65535)}"
    if r < 0.58:
        return f"CRON[{pid}]: (root) CMD ({rng.choice(_CMDS)} #{rng.randint(1, 99999)})"
    if r < 0.72:
        return f"systemd[1]: Started Session {rng.randint(1, 99999)} of user {rng.choice(_USERS)}."
    if r < 0.86:
        return f"nginx[{pid}]: {_ip(rng)} GET /{rng.choice(_PATHS)}?id={rng.randint(1, 99999)} 200 {rng.randint(100, 9000)}"
    return f"kernel: [{rng.randint(1000, 99999)}.{rng.randint(100000, 999999)}] eth0: link status {rng.choice(['up', 'down'])} seq={rng.randint(1, 99999)}"


def generate_clean(rng: random.Random, n_lines: int = 1500, start_epoch: float = 1_780_000_000.0,
                   host: str = "srv01", benign_lull: bool = True) -> List[str]:
    """Synthetic clean log: Poisson-like arrivals with slow rate changes and,
    sometimes, a benign quiet period (like a night-time lull)."""
    base_rate = rng.uniform(0.12, 0.6)  # events per second
    expected_span = n_lines / base_rate
    lull = None
    if benign_lull and rng.random() < 0.25:
        l0 = start_epoch + rng.uniform(0.2, 0.6) * expected_span
        lull = (l0, l0 + rng.uniform(300, 600))
    t = start_epoch
    factor, seg_end = 1.0, t
    lines: List[str] = []
    while len(lines) < n_lines:
        if t >= seg_end:
            factor = rng.uniform(0.6, 1.6)
            seg_end = t + rng.uniform(300, 1200)
        rate = base_rate * factor
        if lull and lull[0] <= t <= lull[1]:
            rate *= 0.35
        t += rng.expovariate(rate)
        lines.append(f"{fmt_ts(t)} {host} {_message(rng)}")
    return lines
