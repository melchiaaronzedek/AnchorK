import os
import unittest
from unittest.mock import patch

import numpy as np

from anchork import Index
from anchork._gpu import _merge


class TestIndex(unittest.TestCase):
    def test_ties_and_updates(self):
        for metric, expected in [("ip", [2, 1]), ("l2", [0, 1])]:
            ix = Index(2, metric)
            x = np.eye(2)
            ix.add(x)
            x[:] = 42
            self.assertEqual(ix.search([[1, 1]], 1)[1].tolist(), [[0]])
            ix.add([[1, 1]])
            self.assertEqual(ix.ntotal, 3)
            d, i = ix.search([[1, 1]], 2)
            self.assertEqual((d.dtype, i.dtype), (np.float32, np.int64))
            np.testing.assert_array_equal(i, [[2, 0]])
            np.testing.assert_array_equal(d, [expected])
            ix.reset()
            self.assertEqual(ix.ntotal, 0)
            self.assertEqual(ix.search([[0, 0]], 2)[1].tolist(), [[-1, -1]])
            ix.add([[0, 0]])
            d, i = ix.search([[0, 0]], 2)
            self.assertEqual(i.tolist(), [[0, -1]])
            self.assertEqual(d[0, 1], -np.inf if metric == "ip" else np.inf)
            self.assertEqual(ix.search(np.empty((0, 2)), 3)[0].shape, (0, 3))

    def test_round_once_before_ranking(self):
        ix = Index(3)
        ix.add([[1, 0, 0], [1, 2.0**-24, 0], [1, 2.0**-24, 2.0**-90]])
        d, i = ix.search([[1, 1, 1]], 3)
        self.assertEqual(i.tolist(), [[2, 0, 1]])
        self.assertEqual(d.tolist(), [[1 + 2.0**-23, 1, 1]])

    def test_cancellation_and_subnormal(self):
        ix = Index(3)
        ix.add([[2.0**100, 1, -2.0**100], [0, 2.0**-149, 0]])
        d, _ = ix.search([[1, 1, 1], [1, 0.5, 1]], 2)
        self.assertEqual(d.tolist(), [[1, 2.0**-149], [0.5, 0]])

    def test_random(self):
        rng = np.random.default_rng(372)
        x = rng.integers(-7, 8, (101, 8)).astype(np.float32)
        q = rng.integers(-7, 8, (9, 8)).astype(np.float32)
        for metric in ("ip", "l2"):
            ix = Index(8, metric)
            ix.add(x)
            d, i = ix.search(q, 7)
            values = q @ x.T if metric == "ip" else ((q[:, None] - x)**2).sum(2)
            expected = np.argsort(-values if metric == "ip" else values, kind="stable")[:, :7]
            np.testing.assert_array_equal(i, expected)
            np.testing.assert_array_equal(d, np.take_along_axis(values, expected, 1))

    def test_merge(self):
        parts = [(np.array([[1, 1]]), np.array([[0, 1]])),
                 (np.array([[2, 1]]), np.array([[2, 3]]))]
        self.assertEqual(_merge(parts, 3, "ip")[1].tolist(), [[2, 0, 1]])
        self.assertEqual(_merge(parts, 3, "l2")[1].tolist(), [[0, 1, 3]])

    def test_validation(self):
        for kwargs in [dict(order="compat"), dict(gpus=[]), dict(gpus=[0, 0]),
                       dict(order="compat", gpus=[0, 1]), dict(metric="cosine")]:
            with self.assertRaises(ValueError):
                Index(2, **kwargs)
        ix = Index(2)
        for bad in [[[1]], [[np.nan, 0]], [[np.inf, 0]], [1, 2]]:
            with self.assertRaises(ValueError):
                ix.add(bad)
        with self.assertRaises(ValueError):
            ix.search([[1, 2]], 0)
        with self.assertRaises(ValueError):
            Index(2, "l2", "compat", 0).add([[0, 0.5]])

    @patch.dict(os.environ, {}, clear=True)
    def test_gpu_request_cannot_fall_back(self):
        ix = Index(2, gpus=0)
        ix.add([[1, 2]])
        with self.assertRaisesRegex(RuntimeError, "ANCHORK_ENGINE"):
            ix.search([[1, 2]], 1)
