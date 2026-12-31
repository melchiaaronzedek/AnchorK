"""engine_r2 (PROOF_DELTA gap 5): md5 pins of every file the guarantee rests on that the engine hash rule does not
read. The rule (tpds_fused/rc_build.rc_hash) covers twinflat/*.py, twinflat/*.cu, tieemu/*.py, tieemu/*.cu; this file
is twinflat/_pins.py, so the pins are inside the hash, and the package checks them when it loads the files:

  addon/, probes/    the probe add-on: its verdicts license pass 1 (accumulator heights, GEMM descriptors, fused
                     kernels, graph pass B) and the emulator's score GEMM (PROOF 3.3 hypothesis (A))
  faissprops/        the cudaGetDeviceProperties cache that FAISS's own tile geometry reads (PROOF_DELTA R8)
  *.so               the CUDA libraries built from the hashed .cu files (the chain kernel and both selectors)
  theory/            the worst-case budget read by BOUND = "theory"

Paths are relative to the engine directory (the parent of twinflat/). Plain python, no torch: importable before
torch and testable on a CPU. check() never raises; the callers decide what a mismatch means (twinflat/__init__.py:
PINS = "enforce" | "record" | "off").
"""
import hashlib
import os
import sys

PINS = {
    "addon/v2p_calib.py": "ad6e0de83feae5dc4ab8512a6a8577d5",
    "addon/v9_calib.py": "bc6e3c2a3d27b6496e2e3f3776d15073",
    "probes/a1probe.py": "3edc11dd6a0ed9b7ff2346681a6c9609",
    "probes/calib_probe.py": "3a45fcf1166f7ebd1408422e4f48e9cf",
    "probes/emu_probe.py": "47089c50259c83061eeff1f5a7dacda5",
    "probes/fused_calib.py": "ee23fd3db11ad3080b6a5b45b2c092bb",
    "probes/fused_probe_b.py": "0f74f5c162bd273e7e4e2e1219e35716",
    "probes/fused_probe.py": "781d184c8a6db3844f18426568f256d6",
    "probes/triton_probe.py": "4333922a86217b78fac7d7cb3fd5e8ae",
    "probes/v5_calib.py": "f7b8e21d3682edabf6744c18062faafe",
    "probes/v6_calib.py": "4ea373b082186c0d0f12045c384626cd",
    "faissprops/faissprops.c": "04b6954774f761c0eea19da41716a461",
    "faissprops/libfaissprops.so": "a80cc3164a84ee2003ce01495ca6f224",
    "twinflat/libtdtr.so": "3f9fd2873483771fd35ca2698ed5710f",
    "tieemu/libtieemu.so": "a0766d1e3ea6db18bc60ef8ae05c5bf8",
    "tieemu/libtieemu_l2.so": "0836a52ee176594f512c37db368a9115",
    "theory/bounds.py": "45364efa2b4eb300885a75ef69fcb557",
    "theory/tree_bound.py": "45e80fa8bb1fc4ea632c2382f2f2783f",
}
SHIM = ("faissprops/libfaissprops.so", "faissprops/faissprops.c")
LIB_ENV = {"TDTR_LIB": "twinflat/libtdtr.so", "TIEEMU_LIB": "tieemu/libtieemu.so",
           "TIEEMU_L2_LIB": "tieemu/libtieemu_l2.so"}
ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MD5 = {}


def _md5(rel):
    if rel not in _MD5:
        try:
            h = hashlib.md5()
            with open(os.path.join(ENGINE_DIR, rel), "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            _MD5[rel] = h.hexdigest()
        except OSError as e:
            _MD5[rel] = f"unreadable: {e.__class__.__name__}"
    return _MD5[rel]


def check(names=None):
    """{"ok", "files", "bad": {relative path: md5 found}} for the pinned files `names` (default: all). Each file is
    read once per process."""
    names = list(PINS) if names is None else list(names)
    bad = {n: _md5(n) for n in names if _md5(n) != PINS.get(n)}
    return {"ok": not bad, "files": len(names), "bad": bad}


def _same(a, b):
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, TypeError):
        return False


def _src(fn):
    code = getattr(fn, "__code__", None)
    return getattr(code, "co_filename", None) or getattr(sys.modules.get(getattr(fn, "__module__", None)), "__file__", None)


_PROBE_NAMES = tuple(os.path.basename(n)[:-3] for n in PINS if n.startswith("probes/"))
_HOOKS = {}


def hooks(pkg):
    """Are the probe hooks installed on the package module `pkg` the pinned files of this engine directory?
    calibrate (the add-on wraps it), SHAPE_PROBE, and every probe module of the pinned names that this process has
    imported must come from ENGINE_DIR/addon or ENGINE_DIR/probes; a library path overridden by environment
    (TDTR_LIB, TIEEMU_LIB, TIEEMU_L2_LIB) must be the pinned file. No add-on at all (the engine's own calibrate,
    SHAPE_PROBE None) is fine: nothing outside the hash is in use then. Returns {"ok", "bad": [..]}.
    Cached on the identity of the hooks, the loaded probe modules and the three environment values, so a repeated
    call is a few dictionary lookups (no file-system access)."""
    key = (id(getattr(pkg, "calibrate", None)), id(getattr(pkg, "SHAPE_PROBE", None)),
           tuple(id(sys.modules.get(n)) for n in _PROBE_NAMES), tuple(os.environ.get(e) for e in LIB_ENV))
    hit = _HOOKS.get(id(pkg))
    if hit is not None and hit[0] == key:
        return hit[1]
    bad = []
    own = os.path.abspath(pkg.__file__)
    addons = [os.path.join(ENGINE_DIR, n) for n in PINS if n.startswith("addon/")]
    for name in ("calibrate", "SHAPE_PROBE"):
        fn = getattr(pkg, name, None)
        if fn is None:
            continue
        src = _src(fn)
        if src is None or not (_same(src, own) or any(_same(src, a) for a in addons)):
            bad.append(f"{name} from {src}")
    for n in PINS:
        if n.startswith("probes/"):
            m = sys.modules.get(os.path.basename(n)[:-3])
            f = getattr(m, "__file__", None) if m is not None else None
            if m is not None and not _same(f, os.path.join(ENGINE_DIR, n)):
                bad.append(f"module {os.path.basename(n)[:-3]} from {f}")
    for env, rel in LIB_ENV.items():
        v = os.environ.get(env)
        if v and not _same(v, os.path.join(ENGINE_DIR, rel)):
            bad.append(f"{env}={v}")
    out = {"ok": not bad, "bad": bad}
    _HOOKS[id(pkg)] = (key, out)
    return out


def verdict(pkg):
    """files + hooks, for the calibration record and the enforce test"""
    f, h = check(), hooks(pkg)
    return {"ok": f["ok"] and h["ok"], "files": f["files"], "bad_files": f["bad"], "bad_hooks": h["bad"]}
