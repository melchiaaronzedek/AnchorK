import threading
import unittest

from anchork import Index
from anchork._gpu import _dispatch


class TestParallel(unittest.TestCase):
    def setUp(self):
        self.index = Index(1, gpus=[0, 1])
        self.addCleanup(self.index.reset)
        self.key = (8, 2)
        self.tasks = [0, 1]

    def run_tasks(self, fn):
        return _dispatch(self.index, self.key, self.tasks, fn)

    def test_overlap_and_order(self):
        parent = threading.get_ident()
        self.assertEqual(self.run_tasks(lambda _: threading.get_ident()), [parent, parent])
        barrier = threading.Barrier(2, timeout=5)

        def task(i):
            barrier.wait()
            return i, threading.get_ident()

        results = self.run_tasks(task)
        self.assertEqual([r[0] for r in results], self.tasks)
        self.assertEqual(len({r[1] for r in results}), 2)
        self.index.parallel = False
        self.assertEqual(self.run_tasks(lambda _: threading.get_ident()), [parent, parent])

    def test_warmup_invalidation(self):
        self.run_tasks(int)
        self.run_tasks(int)
        self.index.add([[1]])
        self.assertFalse(self.index._warm)
        self.run_tasks(int)
        self.key = (9, 2)
        self.assertNotIn(self.key, self.index._warm)
        self.run_tasks(int)
        self.index.reset()
        self.assertIsNone(self.index._pool)
        self.assertFalse(self.index._warm)

    def test_worker_error(self):
        self.run_tasks(int)
        finished = threading.Event()

        def fail(i):
            if i == 0:
                raise RuntimeError("shard failed")
            finished.set()

        with self.assertRaisesRegex(RuntimeError, "shard failed"):
            self.run_tasks(fail)
        self.assertTrue(finished.is_set())
        self.assertEqual(self.run_tasks(int), self.tasks)
