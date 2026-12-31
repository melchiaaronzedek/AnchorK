"""anchork_v2 harness helpers: load the merged engine (anchork_v2/engine, module twinflat_v2) or one of the merge
steps (steps/step_P, steps/step_PT) with the Track P add-on (engine/addon/v2p_calib.py + engine/probes), or the frozen
engine v9rc/cand_v9 with the v21 add-on (the baseline of every comparison). Read-only on everything it loads."""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["ANCHORK_WORKSPACE"]
V9RC = f"{ROOT}/code/experimental/v9rc"
V21 = f"{ROOT}/code/experimental/v21_startup"
for p in (V9RC,):
    if p not in sys.path:
        sys.path.insert(0, p)
import v9_common as C9  # noqa: E402

ENGINE = os.path.join(HERE, os.environ.get("ANCHORK_V2_TREE", "engine"))   # engine (991a4d33) | engine_r2
ADDON = os.path.join(ENGINE, "addon", "v2p_calib.py")
PROBES = os.path.join(ENGINE, "probes")
FROZEN_HASH = "279144170a36bb0c"
DIRS = {"v2": ENGINE, "stepP": os.path.join(HERE, "steps", "step_P"), "stepPT": os.path.join(HERE, "steps", "step_PT")}


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def engine_hash(tag="v2"):
    return C9.rc_build.rc_hash(DIRS[tag])


def load(tag):
    """'v9' -> frozen engine + v21 add-on; 'v2' | 'stepP' | 'stepPT' -> that tree + the v2p add-on"""
    if tag == "v9":
        if V21 not in sys.path:
            sys.path.insert(0, V21)
        import v21_common
        return v21_common.load()
    return C9._load_pkg("twinflat_" + tag, DIRS[tag], ADDON, "v2p_calib")


def addon_module(tag):
    return sys.modules.get("v21_calib" if tag == "v9" else "v2p_calib")


def path_check(tf, tag):
    ad = addon_module(tag)
    names = getattr(ad, "PROBE_MODULES", ())
    probes = {n: os.path.abspath(sys.modules[n].__file__) for n in names if n in sys.modules}
    rec = {"engine_file": os.path.abspath(tf.__file__), "addon_file": os.path.abspath(ad.__file__) if ad else None,
           "probe_files": probes}
    if tag == "v9":
        rec["ok"] = bool(rec["engine_file"].startswith(os.path.join(V9RC, "cand_v9") + os.sep)
                         and rec["addon_file"] == os.path.join(V21, "addon", "v21_calib.py")
                         and all(v.startswith(os.path.join(V21, "probes") + os.sep) for v in probes.values()))
    else:
        rec["ok"] = bool(rec["engine_file"].startswith(DIRS[tag] + os.sep) and rec["addon_file"] == ADDON
                         and all(v.startswith(PROBES + os.sep) for v in probes.values()))
    return rec


def provenance(extra=None):
    p = C9.provenance(extra)                      # v9rc_hash = the FROZEN engine's hash (must be unchanged)
    p["frozen_hash_ok"] = p.get("v9rc_hash") == FROZEN_HASH
    p["v2_engine_hash"] = engine_hash("v2")
    p["v2_addon_md5"] = md5(ADDON)
    for k in ("ANCHORK_VERDICTS", "ANCHORK_TRITON_PACK", "TRITON_CACHE_DIR", "SLURM_JOB_ID", "SLURM_JOB_NODELIST",
              "OMP_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG", "TWINFLAT_FP16_NORMAL", "TWINFLAT_EMU_GEMM_GUARD",
              "ANCHORK_IL2", "ANCHORK_FREE_CACHE", "ANCHORK_PROPS_CACHE", "TWINFLAT_X32_STORE",
              "TWINFLAT_X32_HILO_MAX_EXC", "ANCHORK_EMU_PROBE_FORCE_FAIL", "CUDA_VISIBLE_DEVICES"):
        p[k] = os.environ.get(k)
    return p
