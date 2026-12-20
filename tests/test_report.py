"""Checks of the offline tables and plot, including paired-sample constraints."""

import copy
import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import report


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = report.HERE / "docs" / "comparison-0841.json"
        cls.rows = list(report.read(cls.path))
        cls.means = list(report.summarize(cls.rows))
        cls.data = json.loads(cls.path.read_bytes())

    def test_unweighted_segment_average(self):
        rows = [r for r in self.rows if r["method"] == "fused" and r["subset"] == "all"]
        (mean,) = [
            r for r in self.means if r["method"] == "fused" and r["subset"] == "all"
        ]
        self.assertEqual(len(rows), 3)
        self.assertEqual((mean["points"], mean["positives"]), (60213, 16041))
        self.assertAlmostEqual(mean["roc_auc"], sum(r["roc_auc"] for r in rows) / 3)
        self.assertAlmostEqual(mean["broad"], 0.04894, places=5)
        self.assertTrue(0.69930 < mean["ap"] < 0.69932)
        self.assertGreater(mean["support"], 0.90)

    def test_require_identical_counts(self):
        values = copy.deepcopy(next(iter(self.data["regions"].values()))["all"])
        values["simple"]["positives"] -= 1
        with self.assertRaisesRegex(ValueError, "same samples"):
            list(report.extract("0841", "segment", "all", values, 4))

    def test_bad_input(self):
        with self.assertRaisesRegex(ValueError, "Repeated"):
            list(report.summarize(self.rows + self.rows))
        with self.assertRaises(ValueError):
            list(report.summarize([]))
        for x in (None, float("nan"), -1.0, 1.01, float("inf")):
            with self.subTest(value=x), self.assertRaises(ValueError):
                report.fraction(x, "metric")

    def test_complete_record(self):
        docs = report.HERE / "docs"
        rows = self.rows + list(report.read(docs / "comparison-1447.json"))
        means = list(report.summarize(rows))
        fused = [r for r in means if r["scroll"] == "1447" and r["method"] == "fused"]
        (all_points,) = [r for r in fused if r["subset"] == "all"]
        (separate,) = [r for r in fused if r["subset"] == "outside_both"]
        self.assertEqual(
            (
                all_points["points"],
                all_points["positives"],
                all_points["matched_points"],
            ),
            (1772261, 444319, 393452),
        )
        self.assertEqual(
            (separate["points"], separate["matched_points"]), (693640, 139909)
        )
        self.assertAlmostEqual(all_points["roc_auc"], 0.79649, places=5)
        self.assertAlmostEqual(all_points["matched_offset"], 1.8953, places=4)
        self.assertEqual(
            report.chart(means), (docs / "comparison.svg").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            report.csv_table(path, rows + means)
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                (docs / "results.csv").read_text(encoding="utf-8"),
            )

    def test_valid_svg_and_table(self):
        root = ET.fromstring(report.chart(self.means))
        prefix = "{http://www.w3.org/2000/svg}"
        self.assertEqual(len(root.findall(".//" + prefix + "circle")), 16)
        self.assertIn("PHerc. 0841", " ".join(root.itertext()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            report.csv_table(path, self.rows + self.means)
            with path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 32)
            self.assertEqual(rows[-1]["scroll"], "0841")
            self.assertEqual(rows[-1]["region"], "mean")
            self.assertEqual(rows[-1]["points"], "37991")
