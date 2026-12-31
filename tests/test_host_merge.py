"""Compare the optional native merge with NumPy, including uneven shards."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from anchork._gpu import _merge
from anchork._merge import load_merge, merge


@unittest.skipUnless(shutil.which("gcc"), "native build requires GCC")
class TestHostMerge(unittest.TestCase):
    def test_sorted_shards(self):
        source = Path(__file__).resolve().parents[1] / "anchork/merge/topk.c"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            self.assertIsNone(load_merge(root))
            (root / "merge").mkdir()
            subprocess.run(["gcc", "-shared", "-Wall", "-Werror", "-O3", "-fPIC",
                            str(source), "-o", str(root / "merge/libmerge.so")], check=True)
            fn = load_merge(root)
            rng = np.random.default_rng(1729)
            for metric in ("ip", "l2"):
                for groups in (2, 3, 4, 8):
                    parts = []
                    for g in range(groups):
                        d = rng.integers(-3, 4, (32, 10 + g)).astype(np.float32)
                        d[0] = np.inf
                        d[1] = -np.inf
                        d[2, ::2] = -0.0
                        ids = (np.arange(d.shape[1], dtype=np.int64) + (groups-g)*100)
                        rank = np.argsort(-d if metric == "ip" else d, axis=1, kind="stable")
                        parts.append((np.take_along_axis(d, rank, 1), ids[rank]))
                    for k in (1, 9, 10, sum(x.shape[1] for x, _ in parts)):
                        expected = _merge(parts, k, metric)
                        actual = merge(fn, parts, k, metric)
                        for a, b in zip(actual, expected, strict=True):
                            self.assertEqual(a.tobytes(), b.tobytes())
