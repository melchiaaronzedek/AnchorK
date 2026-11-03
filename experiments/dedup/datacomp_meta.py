"""DataComp small-pool metadata by base row (uid, url, caption, sha256, size). Base rows are the concatenation of
the shards in data/datacomp_shards.txt order (as built by data/prepare_datacomp.py); the metadata parquet files are
read from $ANCHORK_DATA/datacomp/raw/parquet/<shard>.parquet."""
import os
import sys
from functools import lru_cache

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import paths  # noqa: E402

PQ = os.path.join(paths.DATA, "datacomp", "raw", "parquet")
SHARDS = open(os.path.join(paths.REPO, "data", "datacomp_shards.txt")).read().split()
COLS = ["uid", "url", "text", "original_width", "original_height", "sha256", "face_bboxes",
        "clip_b32_similarity_score"]


@lru_cache(maxsize=1)
def _starts():
    rows = [pq.ParquetFile(os.path.join(PQ, f"{s}.parquet")).metadata.num_rows for s in SHARDS]
    return np.concatenate([[0], np.cumsum(rows)])


@lru_cache(maxsize=4)
def _table(si):
    return pq.read_table(os.path.join(PQ, f"{SHARDS[si]}.parquet"), columns=COLS)


def row_meta(row):
    start = _starts()
    si = int(np.searchsorted(start, row, side="right") - 1)
    r = _table(si).slice(int(row - start[si]), 1).to_pylist()[0]
    r["n_faces"] = len(r.pop("face_bboxes") or [])
    r["row"] = int(row)
    r["shard"] = SHARDS[si]
    r["row_in_shard"] = int(row - start[si])
    return r
