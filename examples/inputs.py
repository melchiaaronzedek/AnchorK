"""Write two tiles with duplicate vectors for the single-GPU example."""
from pathlib import Path

import numpy as np

out = Path("build/example")
out.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(1729)
tile = rng.integers(0, 8, size=(262144, 96), dtype=np.uint8)
queries = rng.integers(0, 8, size=(16, 96), dtype=np.uint8)
queries[0] = tile[0]
np.save(out / "base.npy", np.tile(tile, (2, 1)).astype(np.float32))
np.save(out / "queries.npy", queries.astype(np.float32))
