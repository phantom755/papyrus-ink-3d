"""From recto, run python test_regions.py. Use --runner for the installed inference comparison."""

import argparse
import json
import sys
import unittest

import regions

RUNNER = None


class Planning(unittest.TestCase):
    def test_totals(self):
        scans = list(regions.catalogue())
        self.assertEqual(len(set(k for k, _, _ in scans)), 13)
        rows = [next(regions.jobs(*s, 1, 6)) for s in scans]
        self.assertEqual(sum(r["distinct_crops"] for r in rows), 3122805)
        self.assertEqual(sum(r["scheduled_before_empty_skip"] for r in rows), 4143947)
        selected = next(r for r in rows if r["scroll"] == "0211")
        self.assertEqual(selected["bounds_zyx"][0], (12944, 19416))
        self.assertEqual(selected["input_extent_zyx"][0], [12800, 19416])

    def test_splits_and_groups(self):
        for scan in regions.catalogue():
            code, shape, start = scan
            for group in (1, 2, 6, 128):
                full = next(regions.jobs(*scan, 1, group))
                for n in (1, 2, 3, 7):
                    jobs = list(regions.jobs(*scan, n, group))
                    self.assertEqual(len(jobs), n)
                    self.assertEqual(sum(j["output_blocks"] for j in jobs), full["output_blocks"])
                    cursor = start
                    for job in jobs:
                        lo, hi = job["bounds_zyx"][0]
                        self.assertEqual(lo, cursor)
                        self.assertTrue(hi > lo and (hi == shape[0] or hi % 128 == 0))
                        self.assertEqual(job["scroll"], code)
                        self.assertGreaterEqual(job["scheduled_before_empty_skip"], job["distinct_crops"])
                        for size, req, got in zip(shape, job["bounds_zyx"], job["input_extent_zyx"], strict=True):
                            self.assertTrue(0 <= got[0] <= req[0] < req[1] <= got[1] <= size)
                        cursor = hi
                        if RUNNER:
                            ref = RUNNER.describe(shape, job["bounds_zyx"], group)
                            for key in ("output_blocks", "output_uncompressed_bytes",
                                        "distinct_crops", "scheduled_before_empty_skip"):
                                self.assertEqual(job[key], ref[key])
                    self.assertEqual(cursor, shape[0])

    def test_bad_inputs(self):
        for args in [(0, 0, 1), (-1, 200, 1), (0, 2, 2), (1, 10, 0)]:
            with self.assertRaises(ValueError):
                regions.parts(*args)
        with self.assertRaises(ValueError):
            regions.describe((1, 1, 1), ((0, 1),) * 3, 0)

    def test_1447_evaluation_blocks(self):
        data = json.loads((regions.ROOT / "evaluation" / "blocks.json").read_text())
        upper = (1 + max(t[0] for rows in data.values() for t in rows)) * 128
        self.assertEqual(upper, 14464)
        self.assertLess(upper, next(s for code, _, s in regions.catalogue() if code == "1447"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", action="store_true", help="also compare to runner/infer.py")
    args = parser.parse_args()
    if args.runner:
        sys.path.insert(0, str(regions.ROOT / "runner"))
        import infer as RUNNER
    unittest.main(argv=[sys.argv[0]], verbosity=2)
