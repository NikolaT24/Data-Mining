"""Small, offline checks of the time split, labels and published queue counts."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import forecast as f


T = f.CUTOFFS[-1]
MINUTE = pd.Timedelta(minutes=1)


def line(at, customer="001", invoice="100001", **changes):
    fields = dict(
        InvoiceNo=invoice,
        StockCode="12345A",
        Description="Cup",
        Quantity=2,
        InvoiceDate=at,
        UnitPrice=3.5,
        CustomerID=customer,
        Country="United Kingdom",
    )
    return {**fields, **changes}


class SaleTests(unittest.TestCase):
    def test_checksum_rejects_another_workbook_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.xlsx"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "original"):
                f.load(path)

    def test_filters_and_exact_duplicates(self):
        rows = [
            line(T), line(T), line(T, StockCode="12346"),
            line(T, customer=None), line(T, invoice="C100001"),
            line(T, StockCode="POST"), line(T, Quantity=-1),
            line(T, UnitPrice=0), line(f.END),
        ]
        kept = f.clean(pd.DataFrame(rows))
        self.assertEqual(kept.StockCode.tolist(), ["12345A", "12346"])
        self.assertEqual(kept.gross.sum(), 14)

    def test_historical_features_and_half_open_label_window(self):
        t = f.CUTOFFS[-2]
        rows = [
            line(t - f.LOOKBACK - MINUTE, invoice="100000"),
            line(t - f.LOOKBACK),
            line(t - f.HORIZON, invoice="100002"),
            line(t, invoice="100003"),
            line(t - MINUTE, "002", "100004"),
            line(t + f.HORIZON, "002", "100005"),
            line(t + f.HORIZON - MINUTE, "003", "100006"),
            line(t - 2 * f.DAY, "003", "100007"),
            line(t + MINUTE, "004", "100008"),
        ]
        sales = f.clean(pd.DataFrame(rows))
        x, y = f.snapshot(sales, t)
        self.assertEqual(y.tolist(), [1, 0, 1])
        self.assertEqual(x.iloc[0].to_dict(), {
            "invoices": 2, "products": 1, "units": 4, "spend": 14,
            "recency": 30, "span": 60, "mean_basket": 7, "recent_invoices": 1,
        })
        self.assertAlmostEqual(x.recency.iloc[1], 1 / 1440)
        before, blank = f.snapshot(sales[sales.InvoiceDate < t], t)
        pd.testing.assert_frame_equal(x, before)
        self.assertFalse(blank.any())

    def test_no_label_overlap_or_partial_day(self):
        for earlier, later in zip(f.CUTOFFS, f.CUTOFFS[1:]):
            self.assertEqual(earlier + f.HORIZON, later)
        self.assertGreaterEqual(f.CUTOFFS[0] - f.LOOKBACK, pd.Timestamp("2010-12-01"))
        self.assertEqual(f.CUTOFFS[-1] + f.HORIZON, pd.Timestamp("2011-12-09"))


class RankingTests(unittest.TestCase):
    def test_floor_queue_and_stable_ties(self):
        y = np.array([0, 1, 1, 1, 0, 0])
        scores = np.array([1, 3, 3, 1, 1, 2])
        order = f.ranking(scores)
        self.assertEqual(order[:2].tolist(), [1, 2])
        self.assertEqual(f.at_budget(y, order), {"reviewed": 1, "hits": 1, "precision": 1})
        with self.assertRaises(ValueError):
            f.at_budget(y, order, 5)

    def test_tied_boundary_hit_range(self):
        y = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
        scores = np.array([4, 2, 2, 2, 1, 1, 1, 1, 1, 1])
        self.assertEqual(f.frequency_ties(y, scores), {
            "invoices_at_boundary": 2, "tied_customers": 3,
            "remaining_slots": 1, "min_hits": 1, "max_hits": 2,
        })

    @patch.object(f, "DRAWS", 50)
    def test_paired_bootstrap_for_identical_scores(self):
        y = np.array([0, 0, 1, 1, 0] * 5)
        scores = np.arange(len(y))
        self.assertEqual(f.interval(y, scores, scores), [0, 0])

    @patch.object(f, "DRAWS", 5)
    def test_changing_test_labels_cannot_change_validation(self):
        # Alternate buying months so that each cohort contains both classes.
        rows = [
            line(f.CUTOFFS[0] + month * f.HORIZON, str(i), str(200000 + 100 * month + i))
            for month in range(-3, 9)
            for i in range(100)
            if (i + month) % 2 == 0
        ]
        first = f.benchmark(pd.DataFrame(rows))
        second = f.benchmark(pd.DataFrame(rows + [line(T + f.DAY, "1", "399999")]))
        self.assertEqual(first["validation"], second["validation"])
        self.assertEqual(first["selected"], second["selected"])
        self.assertEqual(first["test"]["customers"], 100)
        self.assertEqual(first["test"]["positives"], 50)
        self.assertEqual(second["test"]["positives"], 51)

    def test_published_results_agree_with_selection_and_queues(self):
        report = json.loads(Path(__file__).with_name("results.json").read_text())
        validation = report["validation"]
        test = report["test"]
        self.assertEqual(report["refit_rows"], report["train_rows"] + validation["customers"])
        candidates = f.models()
        winner = max(candidates, key=lambda name: validation["metrics"][name]["hits"])
        self.assertEqual(report["selected"], winner)
        self.assertEqual(test["end_exclusive"], str(f.END.date()))
        self.assertEqual(report["budget_percent"], f.BUDGET)
        self.assertEqual([p["percent"] for p in test["curve"]], list(range(5, 51, 5)))
        for name, metric in test["metrics"].items():
            last, previous_k = 0, 0
            for point in test["curve"]:
                k = test["customers"] * point["percent"] // 100
                self.assertEqual(k, point["reviewed"])
                self.assertLessEqual(last, point[name])
                self.assertLessEqual(point[name] - last, k - previous_k)
                self.assertLessEqual(point[name], test["positives"])
                if point["percent"] == f.BUDGET:
                    self.assertEqual(metric["hits"], point[name])
                    self.assertEqual(metric["reviewed"], k)
                    self.assertEqual(metric["precision"], round(point[name] / k, 6))
                last, previous_k = point[name], k


if __name__ == "__main__":
    unittest.main()
