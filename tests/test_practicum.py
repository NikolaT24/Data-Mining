"""Exercise the optional numerical examples using small, local fixtures."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
import unittest

PRACTICUM = Path(__file__).resolve().parents[1] / "Practicum"


class Practicum(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "install NumPy for the self-organizing maps")
    def test_som_cycles_over_every_sample(self):
        import numpy as np

        for name in ("Kohonen-map.py", "SOM-clustering.py"):
            with self.subTest(script=name):
                som = runpy.run_path(str(PRACTICUM / name))["MiniSom"](3, 4, 2, random_seed=0)
                data = np.array([[0., 0.], [1., 1.]])
                som.random_weights_init(data[:1])
                som.train_batch(data[:1], 2)
                np.testing.assert_array_equal(som.distance_map(), np.zeros((3, 4)))
                som.train_batch(data, 2)
                self.assertGreater(np.linalg.norm(som.weights), 0)

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "install PyTorch and NumPy for MovieLens")
    def test_movie_ratings_and_partial_batch(self):
        import torch

        model = runpy.run_path(str(PRACTICUM / "movie_rbm.py"))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "u1.base").write_text("1 1 4 0\n2 2 2 0\n")
            (root / "u1.test").write_text("1 3 2 0\n")
            train, test = model["load_split"](root)
        self.assertEqual(train.tolist(), [[1, -1, -1], [-1, 0, -1]])
        self.assertEqual(test.tolist(), [[-1, -1, 0], [-1, -1, -1]])
        torch.manual_seed(42)
        rbm = model["RBM"](3, 5)
        loss = model["train_epoch"](rbm, train)
        self.assertTrue(0 <= loss <= 1)
        self.assertEqual(tuple(rbm.W.shape), (5, 3))
        self.assertTrue(torch.isfinite(rbm.W).all())


@unittest.skipUnless(find_spec("sklearn") and find_spec("pandas") and find_spec("matplotlib"),
                     "install the benchmark requirements for the preprocessing tests")
class Preprocessing(unittest.TestCase):
    def test_churn_single_prediction_and_unseen_country(self):
        import numpy as np

        processor = runpy.run_path(str(PRACTICUM / "customer-churn-ANN.py"))["make_preprocessor"]()
        train = np.array([
            [600, "France", "Male", 40, 3, 60000, 2, 1, 1, 50000],
            [400, "Germany", "Female", 41, 1, 200, 1, 0, 0, 10000],
            [500, "Spain", "Male", 20, 4, 50, 2, 1, 0, 20000],
        ], dtype=object)
        features = processor.fit_transform(train)
        self.assertEqual(features.shape, (3, 13))
        np.testing.assert_allclose(processor.transform([train[0].tolist()]), features[:1])
        unseen = train[:1].copy()
        unseen[0, 1] = "Italy"
        self.assertEqual(processor.transform(unseen).shape, (1, 13))

    def test_review_vocabulary_excludes_held_out_words(self):
        vectorize = runpy.run_path(str(PRACTICUM / "NLP.py"))["vectorize"]
        train, test = vectorize(["good", "bad"], ["unseen unseen", "good"])
        self.assertEqual(train.shape, (2, 2))
        self.assertEqual(test.sum(axis=1).tolist(), [0, 1])

    def test_ad_selection_uses_actual_dataset_shape(self):
        import numpy as np

        select = runpy.run_path(str(PRACTICUM / "random-selection-baseline.py"))["select_ads"]
        self.assertEqual(select(np.array([[1], [1], [0]])), ([0, 0, 0], 2))

    def test_dbscan_noise_is_not_a_cluster(self):
        import numpy as np

        suite = runpy.run_path(str(PRACTICUM / "Final-Project/mega-data-mining-suite.py"))
        score = suite["dbscan_scores"]
        points = np.array([[0.0], [0.1], [10.0], [10.1], [1000.0]])
        self.assertIsNone(score(points, np.array([0, 0, 0, 0, -1]), 0.2))
        row = score(points, np.array([0, 0, 1, 1, -1]), 0.2)
        self.assertEqual((row["clusters"], row["noise_points"]), (2, 1))
        clean = score(points[:4], np.array([0, 0, 1, 1]), 0.2)
        self.assertGreater(clean["silhouette"], 0.98)
        self.assertAlmostEqual(row["silhouette"], 0.8 * clean["silhouette"])

    def test_segment_exports_use_distinct_rows_and_features(self):
        import json
        import pandas as pd
        from unittest.mock import patch

        suite = runpy.run_path(str(PRACTICUM / "Final-Project/mega-data-mining-suite.py"))
        export = suite["export_diagnostics"]
        values = list(range(10)) + [0]
        df = pd.DataFrame({"target": [v % 2 for v in values], "x": values,
                           "y": [-v for v in values], "z": [v + 1 for v in values]})
        original = df.copy()
        with TemporaryDirectory() as folder, patch.dict(export.__globals__, OUTPUT_DIR=Path(folder)):
            root = Path(folder)
            export(df)
            audit = json.loads((root / "audit_block_all.json").read_text())
            self.assertEqual((audit["rows"], audit["duplicate_total"]), (11, 1))
            for block, expected in enumerate(([0, 1, 2], [3, 4], [5, 6], [7, 8], [9, 0]), start=1):
                audit = json.loads((root / f"audit_block_{block}.json").read_text())
                self.assertEqual(audit["rows"], len(expected))
                report = pd.read_csv(root / f"segment_report_{block}.csv", index_col="column")
                self.assertAlmostEqual(report.loc["x", "mean"], sum(expected) / len(expected))
            sample = pd.read_csv(root / "enriched_dataset_sample.csv")
            self.assertEqual(len(sample.columns), len(df.columns) + 9)
            for i, col in enumerate(("x", "y", "z"), start=1):
                self.assertTrue(sample[f"{col}_abs_{i}"].equals(df[col].abs()))
                self.assertTrue(sample[f"{col}_squared_{i}"].equals(df[col] ** 2))
                self.assertTrue(sample[f"{col}_rank_{i}"].equals(df[col].rank()))
        pd.testing.assert_frame_equal(df, original)
