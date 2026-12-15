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
