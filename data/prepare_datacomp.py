"""Build the DataComp-small CLIP ViT-B/32 files used by the experiments.

  python prepare_datacomp.py RAW_DIR [OUT_DIR]          (OUT_DIR default $ANCHORK_DATA/datacomp)

RAW_DIR holds, for every shard listed in datacomp_shards.txt (from huggingface.co/datasets/mlfoundations/
datacomp_small), b32_img/<shard>.npy and b32_txt/<shard>.npy (the "b32_img" / "b32_txt" members of <shard>.npz,
float16, 512-d) and parquet/<shard>.parquet. download_datacomp.sh fetches them.
Writes
  base.b32_img.fbin       int32 n, int32 512, float32 rows: b32_img of all shards concatenated in list order
  query.b32_txt.100K.fbin first 100,000 rows of the concatenated b32_txt (captions of base rows 0..99,999)
  ids.tsv                 row, shard, row_in_shard, uid
"""
import os
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1]
O = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("ANCHORK_DATA", os.path.join(HERE)), "datacomp")
os.makedirs(O, exist_ok=True)
shards = open(os.path.join(HERE, "datacomp_shards.txt")).read().split()
NQ = 100000
total = sum(np.load(f"{R}/b32_img/{s}.npy", mmap_mode="r").shape[0] for s in shards)
fo = open(f"{O}/base.b32_img.fbin.tmp", "wb"); fo.write(np.array([total, 512], np.int32).tobytes())
fq = open(f"{O}/query.b32_txt.100K.fbin.tmp", "wb"); fq.write(np.array([NQ, 512], np.int32).tobytes())
fi = open(f"{O}/ids.tsv", "w"); fi.write("row\tshard\trow_in_shard\tuid\n")
row = 0; qleft = NQ
for s in shards:
    I = np.load(f"{R}/b32_img/{s}.npy", mmap_mode="r")
    T = np.load(f"{R}/b32_txt/{s}.npy", mmap_mode="r")
    assert I.shape == T.shape and I.shape[1] == 512 and I.dtype == np.float16, (s, I.shape, T.shape, I.dtype)
    uids = pq.read_table(f"{R}/parquet/{s}.parquet", columns=["uid"]).column(0).to_pylist()
    assert len(uids) == I.shape[0], (s, len(uids), I.shape)
    for a in range(0, I.shape[0], 1 << 17):
        fo.write(np.asarray(I[a:a + (1 << 17)], dtype=np.float32).tobytes())
        if qleft > 0:
            take = np.asarray(T[a:a + (1 << 17)], dtype=np.float32)[:qleft]
            fq.write(take.tobytes()); qleft -= len(take)
    for i, u in enumerate(uids):
        fi.write(f"{row + i}\t{s}\t{i}\t{u}\n")
    row += I.shape[0]
    print(s, I.shape[0], row, flush=True)
fo.close(); fq.close(); fi.close()
assert row == total and qleft == 0
os.replace(f"{O}/base.b32_img.fbin.tmp", f"{O}/base.b32_img.fbin")
os.replace(f"{O}/query.b32_txt.100K.fbin.tmp", f"{O}/query.b32_txt.100K.fbin")
print("rows", total)
