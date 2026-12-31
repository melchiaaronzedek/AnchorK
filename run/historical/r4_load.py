"""r4/stale (14 Dec 2026): the one engine loader of every stale-item copy in this folder.

The copies here (arms_v2.py, prof_v2.py, fused32_v2.py, stress_v2.py, dedup_v2.py, v2_scale2.py) are the old harnesses
that hard-coded the frozen engine (v9rc/cand_v9, 279144170a36bb0c, via v9_common.load("v9")); each now calls load()
below instead. load() takes the merged engine tree named by ANCHORK_V2_TREE (must be engine_r4) with its own add-on,
through anchork_v2/v2_common.load("v2") -- the loader of cold_v2.py and best1b_v20.py -- and asserts:
  * rc_hash(tree) == tree/HASH == R4_EXPECT_HASH (default c45d869f9a431c3e),
  * V2.path_check: the engine, add-on and probe files were loaded from that tree,
  * the frozen engine is unchanged (279144170a36bb0c), as every r4 job checks.
early() must run before torch / faiss are imported: it sets the switches cold_v2.py / run_cells_1n.sh use for a v2 role
(CUBLAS_WORKSPACE_CONFIG=:4096:8, ANCHORK_VERDICTS=off unless the caller set them) and pins the tree. Nothing in the
engine trees, v9rc or pdp_best is written (callers run with PYTHONDONTWRITEBYTECODE=1).
"""
import os
import sys

A2 = os.path.join(os.environ["ANCHORK_WORKSPACE"], "code", "experimental", "anchork_v2")
TREE_HASH = {"engine_r4": "c45d869f9a431c3e", "engine_r5": "4dff67338c326faa", "engine_r6": "4ee202b29dc65ae0", "engine_r7": "dca9be17174604c4"}   # 14 Dec: default tree engine_r5
FROZEN = "279144170a36bb0c"


_EARLY = []


def early():
    first = not _EARLY
    _EARLY.append(1)
    os.environ.setdefault("ANCHORK_V2_TREE", "engine_r5")
    if os.environ["ANCHORK_V2_TREE"] not in TREE_HASH and os.environ.get("R4_ALLOW_OTHER_TREE") != "1":
        raise RuntimeError(f"r4/stale: ANCHORK_V2_TREE={os.environ['ANCHORK_V2_TREE']}, expected one of {list(TREE_HASH)}")
    if os.environ.get("R4_NO_CUBLAS_WS") != "1":            # FAISS-only processes: unset, as run_cells_1n.sh's faiss role
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("ANCHORK_VERDICTS", "off")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
    if first and "torch" in sys.modules and os.environ.get("R4_NO_CUBLAS_WS") != "1":
        print("[r4_load] WARNING: torch was imported before early(); CUBLAS_WORKSPACE_CONFIG may not apply", flush=True)


def load():
    """-> (twinflat_v2 module of engine_r4 with its add-on, info dict for the result file)"""
    early()
    if A2 not in sys.path:
        sys.path.insert(0, A2)
    import v2_common as V
    h = V.engine_hash("v2")
    hf = open(os.path.join(V.ENGINE, "HASH")).read().split()[0][:16]
    EXPECT = os.environ.get("R4_EXPECT_HASH", TREE_HASH.get(os.environ["ANCHORK_V2_TREE"], "?"))
    assert h == hf == EXPECT, f"r4/stale: engine hash {h}, HASH file {hf}, expected {EXPECT} (tree {V.ENGINE})"
    fz = V.C9.v9_hash()
    assert fz == FROZEN, f"r4/stale: frozen engine hash {fz} != {FROZEN}"
    tf = V.load("v2")
    pc = V.path_check(tf, "v2")
    assert pc["ok"], f"r4/stale: wrong files loaded: {pc}"
    info = {"engine": "v2", "engine_tree": V.ENGINE, "engine_hash": h, "engine_HASH_file": hf, "frozen_hash": fz,
            "addon_md5": V.md5(V.ADDON), "path_check": pc,
            "env": {k: os.environ.get(k) for k in ("ANCHORK_V2_TREE", "CUBLAS_WORKSPACE_CONFIG", "ANCHORK_VERDICTS",
                                                   "TRITON_CACHE_DIR", "SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES")}}
    return tf, info


def engine_hash_only():
    """CPU check: hash of the tree, without importing the engine"""
    early()
    if A2 not in sys.path:
        sys.path.insert(0, A2)
    import v2_common as V
    return V.engine_hash("v2")
