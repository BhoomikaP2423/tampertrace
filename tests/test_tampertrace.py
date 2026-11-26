import os
import random
import tempfile
import unittest

from tampertrace import tamper
from tampertrace.features import FEATURE_NAMES, extract
from tampertrace.filemeta import build_manifest, check_file_timestamps, cross_check_log, verify_manifest
from tampertrace.logs import generate_clean, parse_lines, parse_ts, fmt_ts
from tampertrace.model import Detector
from tampertrace.rules import analyze_log, worst_severity

START = 1_780_000_000.0


def codes(flags):
    return {f.code for f in flags}


class TestLogs(unittest.TestCase):
    def test_timestamp_roundtrip(self):
        self.assertEqual(parse_ts(fmt_ts(START) + " host msg"), START)

    def test_clean_log_is_ordered_and_parses(self):
        lines = generate_clean(random.Random(1), 500, START)
        p = parse_lines(lines)
        self.assertEqual(p.unparsed, 0)
        self.assertEqual(p.times, sorted(p.times))


class TestRules(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(3)
        self.lines = generate_clean(self.rng, 1500, START, benign_lull=False)

    def test_clean_logs_rarely_flagged(self):
        hits = 0
        for s in range(60):
            lines = generate_clean(random.Random(100 + s), 1200, START)
            hits += worst_severity(analyze_log(parse_lines(lines))) >= 2
        self.assertLessEqual(hits, 2)

    def test_large_deletion_flagged(self):
        new, _ = tamper.apply("delete_block", self.lines, self.rng, k=150)
        self.assertIn("LARGE_GAP", codes(analyze_log(parse_lines(new))))

    def test_backdating_flagged(self):
        new, _ = tamper.apply("backdate_block", self.lines, self.rng, k=60, shift=3600)
        self.assertIn("TIMESTAMP_ORDER", codes(analyze_log(parse_lines(new))))

    def test_reordering_flagged(self):
        new, _ = tamper.apply("reorder_block", self.lines, self.rng, k=50)
        self.assertIn("TIMESTAMP_ORDER", codes(analyze_log(parse_lines(new))))

    def test_duplicate_block_flagged(self):
        new, _ = tamper.apply("duplicate_block", self.lines, self.rng, k=40)
        self.assertIn("DUPLICATE_LINES", codes(analyze_log(parse_lines(new))))

    def test_unknown_technique_rejected(self):
        with self.assertRaises(ValueError):
            tamper.apply("nope", self.lines, self.rng)


class TestFeaturesAndModel(unittest.TestCase):
    def test_feature_vector_shape(self):
        x = extract(parse_lines(generate_clean(random.Random(2), 400, START)))
        self.assertEqual(len(x), len(FEATURE_NAMES))

    def test_detector_scores_tampering_higher(self):
        rng = random.Random(5)
        X = [extract(parse_lines(generate_clean(rng, 1000, START))) for _ in range(120)]
        det = Detector(n_estimators=100).fit(X)
        base = generate_clean(rng, 1000, START, benign_lull=False)
        bad, _ = tamper.apply("delete_block", base, rng, k=180)
        s_clean = det.score(extract(parse_lines(base)))[0]
        s_bad = det.score(extract(parse_lines(bad)))[0]
        self.assertGreater(s_bad, s_clean)


class TestFileChecks(unittest.TestCase):
    def test_manifest_detects_changes(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.log"), os.path.join(d, "b.log")
            for p in (a, b):
                with open(p, "w") as fh:
                    fh.write("original\n")
            man = build_manifest(d)
            self.assertEqual(verify_manifest(d, man), [])
            old = os.stat(a)
            with open(a, "w") as fh:
                fh.write("edited!!\n")
            os.utime(a, ns=(old.st_atime_ns, old.st_mtime_ns))   # attacker restores mtime
            c = codes(verify_manifest(d, man))
            self.assertIn("HASH_MISMATCH", c)
            self.assertIn("CONTENT_CHANGED_MTIME_NOT_ADVANCED", c)
            os.remove(b)
            self.assertIn("FILE_MISSING", codes(verify_manifest(d, man)))

    def test_touch_only_is_medium(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.log")
            with open(p, "w") as fh:
                fh.write("x\n")
            man = build_manifest(d)
            os.utime(p, (1_600_000_000, 1_600_000_000))
            fl = verify_manifest(d, man)
            self.assertEqual(codes(fl), {"TIMESTAMP_CHANGED_CONTENT_SAME"})

    def test_future_mtime_and_cross_check(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.log")
            lines = generate_clean(random.Random(1), 100, START)
            with open(p, "w") as fh:
                fh.write("\n".join(lines) + "\n")
            parsed = parse_lines(lines)
            os.utime(p, (START - 7200, START - 7200))   # modified before its last entry
            self.assertIn("MTIME_BEFORE_LAST_ENTRY", codes(cross_check_log(p, parsed)))
            future = os.stat(p).st_ctime + 10 * 86400
            os.utime(p, (future, future))
            self.assertIn("MTIME_IN_FUTURE", codes(check_file_timestamps(p)))


if __name__ == "__main__":
    unittest.main()
