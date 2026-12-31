"""anchork_v2 role process: the cold-start protocol of v9rc/cold_v9.py (job 215868), as cold_v2p.py (Track P) and
cold_mem.py (Track M) ran it, for the merged engine. One role per fresh process:

  python cold_v2.py --role NAME --engine {faiss,v9,v2,stepP,stepPT} --data deep --metric ip --n 10000000 --nq 512
                    --qoff 5632 --k 10 --run DIR [--env K=V ...] [--set NAME=PYVALUE ...] [--props 1]
                    [--budget_gib G] [--calls N]

  faiss   FAISS 1.8.0 GpuIndexFlat{IP,L2}, fp32 (reference bytes). --props 1: libfaissprops.so of the merged engine is
          loaded by ctypes and installed (no engine import), the fair baseline for the props-cache fix.
  v9      frozen engine v9rc/cand_v9 (279144170a36bb0c) + v21 add-on
  v2      merged engine anchork_v2/engine + its add-on (engine/addon/v2p_calib.py, engine/probes)
  stepP / stepPT   the intermediate merge trees (steps/), same add-on

--env pairs are put into os.environ before torch / faiss / the engine are imported (the feature switches are
environment variables: TWINFLAT_FP16_NORMAL, TWINFLAT_EMU_GEMM_GUARD, ANCHORK_IL2, ANCHORK_FREE_CACHE,
ANCHORK_PROPS_CACHE, TWINFLAT_X32_STORE, TWINFLAT_X32_HILO_MAX_EXC); "K=" removes K. --set changes module settings
after loading. Protocol: data loading untimed; setup; cold call; 8 warm-up calls; 7 timed calls (torch.cuda.synchronize
around each; host numpy in and out); all 16 outputs saved to DIR/<role>_out.npz. --calls N replaces the 7 timed calls
by N (stall test): every output is then compared in the process with call 0 and only call 0 .. 15 are saved.
Memory (never sampled inside a timed call): NVML device memory by a 10 ms thread (as cold_mem.py), torch counters, and
the persistent index arrays of every shard (fp32 rows, fp16 copy, FAISS replica, hi/lo residual + exception rows, il2
int8 copy + column constants, L2 norms), cross-checked against torch.cuda.memory_allocated at the end.
"""
import argparse
import ast
import json
import os
import sys
import threading
import time
import traceback

T_START = time.perf_counter()


def _early_env():
    """apply --env before any GPU library is imported"""
    av = sys.argv
    out = {}
    if "--env" in av:
        i = av.index("--env") + 1
        while i < len(av) and not av[i].startswith("--"):
            k, v = av[i].split("=", 1)
            if v == "@empty":
                os.environ[k] = ""
            elif v == "":
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
            out[k] = v
            i += 1
    return out


ENV_SET = _early_env()
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["ANCHORK_WORKSPACE"]
V9RC = f"{ROOT}/code/experimental/v9rc"
V21 = f"{ROOT}/code/experimental/v21_startup"
for p in (f"{ROOT}/code/bench", f"{ROOT}/code", V9RC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from role_v9 import load_data  # noqa: E402


class Poller:
    def __init__(self, dev=0, period=0.01):
        import pynvml
        pynvml.nvmlInit()
        self.nv = pynvml
        self.h = pynvml.nvmlDeviceGetHandleByIndex(dev)
        self.period = period
        self.peak = 0
        self.phase_peak = {}
        self.phase = "start"
        self.active = threading.Event(); self.active.set()
        self.stop = False
        self.t = threading.Thread(target=self.run, daemon=True)

    def used(self):
        return int(self.nv.nvmlDeviceGetMemoryInfo(self.h).used)

    def run(self):
        while not self.stop:
            self.active.wait()
            if self.stop:
                break
            u = self.used()
            self.peak = max(self.peak, u)
            self.phase_peak[self.phase] = max(self.phase_peak.get(self.phase, 0), u)
            time.sleep(self.period)

    def set_phase(self, name):
        u = self.used()
        self.peak = max(self.peak, u)
        self.phase_peak[self.phase] = max(self.phase_peak.get(self.phase, 0), u)
        self.phase = name
        return u


def _nb(t):
    return int(t.numel() * t.element_size()) if t is not None and hasattr(t, "numel") else 0


def storage(idx, tf):
    """persistent index arrays per shard (bytes on the GPU unless named host)"""
    import torch
    out = {"shards": []}
    for s in getattr(idx, "_shards", None) or []:
        e = {"N": s.N, "d": s.d}
        host = bool(getattr(s, "x32_host", False))
        e["x32_host_store"] = host
        e["x32_on_gpu_bytes"] = 0 if host else _nb(s.X32)
        e["x32_host_bytes"] = s._hx.nbytes if host else 0
        xl = getattr(s, "Xlp", None)
        e["lowp_bytes"] = _nb(xl)
        e["lowp_shape"] = list(xl.shape) if xl is not None else None
        e["lowp_exact"] = bool(getattr(s, "lowp_exact", False))
        e["fp16_subnormal_elements"] = getattr(s, "fp16_subnormal_elements", None)
        e["faiss_replica_bytes"] = s.N * s.d * 4 if getattr(s, "fidx", None) is not None else 0
        if xl is not None and xl.dtype == torch.float16:      # Track P headline: no subnormal fp16 operand left
            left = 0
            try:
                stepc = max(1024, (32 << 20) // max(1, xl.shape[1]))
                for a0 in range(0, xl.shape[0], stepc):
                    ab = xl[a0:a0 + stepc].abs()
                    left += int(((ab > 0) & (ab < 2.0 ** -14)).sum())
                    del ab
                e["lowp_subnormal_elements_left"] = left
            except torch.OutOfMemoryError:
                e["lowp_subnormal_elements_left"] = "not counted (out of memory)"
        gp = getattr(s, "emu_gemm_probe", None)
        if isinstance(gp, dict):
            e["emu_gemm_probe"] = {k: v for k, v in gp.items() if isinstance(v, (bool, int, float, str, type(None)))}
        hl = getattr(s, "_hl", None)
        e["hilo_lo_bytes"] = _nb(hl.lo) if hl is not None and hl.lo is not None else 0
        e["hilo_exc_bytes"] = _nb(hl.exc) if hl is not None else 0
        e["hilo_exception_rows"] = getattr(hl, "n_exc", None) if hl is not None else None
        e["half_src"] = bool(s._half_src()) if hasattr(s, "_half_src") else None
        il = getattr(s, "_il2", None)
        e["il2_built"] = il not in (None, False)
        e["il2_why_not"] = getattr(s, "_il2_why", None)
        e["il2_bytes"] = (_nb(il.X8) + _nb(il.colc)) if e["il2_built"] else 0
        e["il2_choice"] = {str(k): v for k, v in (getattr(s, "il2_choice", None) or {}).items()}
        e["il2_all_state"] = {str(k): v for k, v in (getattr(s, "il2_all_state", None) or {}).items()}
        small = 0                                    # per-vector arrays (norms, scales): any 1-D float tensor of >= N
        for name in ("xnF", "xn", "xs", "l1x", "xn64"):
            t = getattr(s, name, None)
            if torch.is_tensor(t) and t.is_cuda:
                small += _nb(t)
        e["per_vector_bytes"] = small
        st = getattr(s, "_stage", None) or {}
        e["stage_bytes"] = {str(k): _nb(v) for k, v in st.items() if v is not None}
        for k_ in ("fma_ok", "emu_ok", "tdtr_ok"):
            e[k_] = bool(getattr(s, k_, False))
        e["emu_usable"] = bool(s.emu_usable()) if hasattr(s, "emu_usable") else None
        e["exact16_copy_bytes"] = _nb(getattr(s, "Xex16", None))
        e["exact16_copy"] = getattr(s, "exact16_copy", None)
        e["gpu_index_bytes"] = (e["x32_on_gpu_bytes"] + e["lowp_bytes"] + e["faiss_replica_bytes"] + e["hilo_lo_bytes"] + e["exact16_copy_bytes"]
                                + e["hilo_exc_bytes"] + e["il2_bytes"] + e["per_vector_bytes"])
        e["gpu_index_bytes_no_replica"] = e["gpu_index_bytes"] - e["faiss_replica_bytes"]
        e["gpu_index_bytes_per_element"] = e["gpu_index_bytes"] / max(1, s.N * s.d)
        e["gpu_index_bytes_per_element_no_replica"] = e["gpu_index_bytes_no_replica"] / max(1, s.N * s.d)
        out["shards"].append(e)
    out["x32_stats"] = dict(getattr(tf, "X32_STATS", {}) or {})
    return out


def _clean(st):
    return {k: v for k, v in (st or {}).items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--engine", required=True, choices=("faiss", "v9", "v2", "stepP", "stepPT"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--metric", default="ip")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, required=True)
    ap.add_argument("--qoff", type=int, default=5632)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--calls", type=int, default=0)
    ap.add_argument("--props", type=int, default=0)
    ap.add_argument("--budget_gib", type=float, default=0.0)
    ap.add_argument("--env", nargs="*", default=[])
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    if a.calls:
        a.reps = a.calls
    pol = Poller(0)
    u_proc = pol.used()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import faiss
    import v2_common as V
    os.makedirs(a.run, exist_ok=True)
    out = os.path.join(a.run, f"{a.role}.json")
    rec = {"role": a.role, "engine": a.engine, "args": vars(a), "env_set": ENV_SET, "status": "error",
           "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "faiss": faiss.__version__, "provenance": V.provenance({"role": a.role, "script": "anchork_v2/cold_v2.py"}),
           "gpu_start": V.C9.gpu_check(), "python_imports_s": time.perf_counter() - T_START}
    mem = {"nvml_used_process_start": u_proc}
    rec["mem"] = mem
    t_proc = time.perf_counter()
    tf = None
    idx = None
    props = None
    try:
        X, Q, meta = load_data(a.data, a.metric, a.n, a.nq, a.qoff)
        rec["data"] = meta; rec["load_s"] = time.perf_counter() - t_proc
        d = X.shape[1]
        torch.zeros(1, device="cuda"); torch.cuda.synchronize()
        ballast = None
        if a.budget_gib > 0:
            free0 = torch.cuda.mem_get_info()[0]
            nb = int(free0 - a.budget_gib * 2**30)
            if nb > 0:
                ballast = torch.empty(nb, dtype=torch.uint8, device="cuda")
            mem["ballast_bytes"] = max(0, nb)
            mem["budget_free_after_ballast"] = torch.cuda.mem_get_info()[0]
        mem["nvml_used_after_cuda_init"] = pol.used()
        torch.cuda.reset_peak_memory_stats()
        pol.t.start()
        pol.set_phase("setup")
        torch.cuda.synchronize(); t0 = time.perf_counter()
        if a.engine == "faiss":
            if a.props:
                import ctypes
                props = ctypes.CDLL(os.path.join(V.ENGINE, "faissprops", "libfaissprops.so"))
                props.faissprops_hits.restype = ctypes.c_long
                props.faissprops_real_calls.restype = ctypes.c_long
                rec["props_install"] = int(props.faissprops_install())
            res = faiss.StandardGpuResources(); cfg = faiss.GpuIndexFlatConfig(); cfg.device = 0; cfg.useFloat16 = False
            idx = (faiss.GpuIndexFlatIP if a.metric == "ip" else faiss.GpuIndexFlatL2)(res, d, cfg); idx.add(X)
        else:
            tf = V.load(a.engine)
            rec["paths"] = V.path_check(tf, a.engine)
            if not rec["paths"]["ok"]:
                raise RuntimeError(f"wrong files loaded for engine {a.engine}: {rec['paths']}")
            rec["engine_hash"] = V.C9.rc_build.rc_hash(os.path.dirname(os.path.dirname(os.path.abspath(tf.__file__))))
            for s in a.set:
                name, val = s.split("=", 1)
                tgt = tf
                if "." in name:
                    sub, name = name.split(".", 1)
                    tgt = getattr(tf, sub)
                if not hasattr(tgt, name):
                    raise RuntimeError(f"--set {name}: no such engine setting")
                setattr(tgt, name, ast.literal_eval(val))
            rec["settings"] = {k: getattr(tf, k, None) for k in (
                "TIE_ORDER", "TOPK_KERNEL", "AUTO_DISPATCH", "TDTR", "TDTR_ALL", "PRECISION", "LOWP_COPY", "EMULATE",
                "FALLBACK", "RESERVE", "FAISS_HEADROOM", "EMU_GEMM_GUARD", "IL2", "IL2_ALL", "FREE_CACHE", "X32_STORE",
                "X32_HALF_SRC", "X32_WHOLE", "X32_EMU_STAGE", "X32_HILO_MAX_EXC", "EXACT16_COPY")}
            if hasattr(tf, "_core"):
                rec["settings"]["FP16_NORMAL"] = getattr(tf._core, "FP16_NORMAL", None)
            rec["settings"]["PROPS_CACHE"] = (tf._PROPS is not None) if hasattr(tf, "_PROPS") else None
            host = (tf.IndexFlatIP if a.metric == "ip" else tf.IndexFlatL2)(d)
            idx = tf.index_cpu_to_all_gpus(host, ngpu=1); idx.add(X)
        torch.cuda.synchronize(); rec["setup_s"] = time.perf_counter() - t0
        if a.engine != "faiss" and hasattr(idx, "_ready"):
            orig_ready = idx._ready

            def timed_ready(k, _o=orig_ready):
                t1 = time.perf_counter()
                r = _o(k)
                rec.setdefault("ready_s", time.perf_counter() - t1)
                mem.setdefault("nvml_used_after_ready", pol.used())
                del idx._ready
                return r
            idx._ready = timed_ready
        Ds, Is, times, cstats = [], [], [], []
        n_calls = 1 + a.warm + a.reps
        n_diff_call0 = 0
        D0 = I0 = None
        for j in range(n_calls):
            if j == 0:
                pol.set_phase("cold")
            elif j == 1:
                mem["nvml_used_after_cold"] = pol.set_phase("warm")
                mem["torch_max_reserved_through_cold"] = torch.cuda.max_memory_reserved()
                mem["torch_max_allocated_through_cold"] = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            elif j == 1 + a.warm:
                mem["nvml_used_after_warm"] = pol.set_phase("timed")
                pol.active.clear()                       # no sampling inside timed calls
                time.sleep(0.05)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            D, I = idx.search(Q, a.k)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
            D = np.ascontiguousarray(D, np.float32); I = np.ascontiguousarray(I, np.int64)
            if j == 0:
                D0, I0 = D.copy(), I.copy()
            elif not (np.array_equal(D.view(np.uint32), D0.view(np.uint32)) and np.array_equal(I, I0)):
                n_diff_call0 += 1
            if j < 16:
                Ds.append(D.copy()); Is.append(I.copy())
            if a.engine != "faiss" and (j < 16 or j == n_calls - 1):
                cstats.append(_clean(getattr(idx, "last_stats", None)))
        mem["nvml_used_after_timed"] = pol.used()
        mem["torch_max_reserved_steady"] = torch.cuda.max_memory_reserved()      # warm-up + timed calls
        mem["torch_max_allocated_steady"] = torch.cuda.max_memory_allocated()
        mem["torch_reserved_end"] = torch.cuda.memory_reserved()
        mem["torch_allocated_end"] = torch.cuda.memory_allocated()
        mem["nvml_peak_untimed"] = pol.peak
        mem["nvml_phase_peak"] = dict(pol.phase_peak)
        mem["nvml_peak_minus_cuda_init"] = pol.peak - mem["nvml_used_after_cuda_init"]
        mem["nvml_steady_minus_cuda_init"] = mem["nvml_used_after_warm"] - mem["nvml_used_after_cuda_init"]
        mem["gpu_total"] = torch.cuda.mem_get_info()[1]
        t = np.array(times)
        tt = t[1 + a.warm:] * 1e3
        rec["call_s"] = t.tolist() if len(t) <= 64 else t[:16].tolist()
        rec["timed_ms"] = tt.tolist()
        rec["cold_s"] = float(t[0])
        rec["timed_mean_ms"] = float(tt.mean())
        rec["timed_median_ms"] = float(np.median(tt))
        rec["timed_min_ms"] = float(tt.min())
        rec["timed_max_ms"] = float(tt.max())
        rec["warm_median_ms"] = float(np.median(t[1:1 + a.warm]) * 1e3)
        rec["slow_calls"] = int((tt > 1.5 * tt.min() + 5).sum())      # the stall rule of v22_tiediag / m2_stall.py
        rec["calls_differing_from_call0"] = n_diff_call0
        rec["n_calls"] = n_calls
        rec["all_s"] = float(t.sum())
        np.savez(os.path.join(a.run, f"{a.role}_out.npz"), D=np.stack(Ds), I=np.stack(Is))
        if props is not None:
            rec["props_stats"] = [True, int(props.faissprops_hits()), int(props.faissprops_real_calls())]
        if a.engine != "faiss":
            ad = V.addon_module(a.engine)
            rec["last_stats"] = _clean(getattr(idx, "last_stats", None))
            rec["call_stats"] = cstats
            rec["mode"] = getattr(idx, "mode", None)
            cal = getattr(idx, "calibration", None)
            rec["calibration"] = cal
            rec["calibration_ok"] = [c.get("ok") for c in (cal or [])]
            rec["probe_store"] = dict(getattr(ad, "STATS", {}))
            rec["storage"] = storage(idx, tf)
            rec["props_stats"] = list(tf.props_stats()) if hasattr(tf, "props_stats") else None
            rec["free_queries"] = list(getattr(tf, "FREE_QUERIES", [None]))
            try:
                rec["dispatch"] = str(idx.dispatch_state())
            except Exception:  # noqa: BLE001
                pass
            if a.engine != "v9":
                try:
                    rec["emu_audit"] = ad.emu_gemm_audit(tf)
                    la = list(sys.modules["emu_probe"].LAUNCHES) if "emu_probe" in sys.modules else []
                    rec["emu_probe_launches"] = len(la)
                    rec["emu_probe_pass"] = sum(1 for x in la if x.get("PASS") is True)
                    rec["emu_probe_cells"] = la
                    rec["cublas_determinism"] = tf.cublas_determinism()
                except Exception as e:  # noqa: BLE001
                    rec["emu_audit_error"] = repr(e)
        rec["status"] = "ok"
        sto = (rec.get("storage") or {}).get("shards") or [{}]
        print(f"{a.role} {a.data} Q{a.nq} K{a.k}: setup {rec['setup_s']:.2f}s cold {rec['cold_s']:.3f}s "
              f"timed median {rec['timed_median_ms']:.2f} ms min {rec['timed_min_ms']:.2f} max {rec['timed_max_ms']:.2f} "
              f"slow {rec['slow_calls']}/{len(tt)} diff0 {n_diff_call0} "
              f"B/el {sto[0].get('gpu_index_bytes_per_element', float('nan')):.3f} "
              f"steady {mem['nvml_steady_minus_cuda_init']/2**30:.2f} GiB peak {mem['nvml_peak_minus_cuda_init']/2**30:.2f} GiB "
              f"mode {rec.get('mode')} paths {(rec.get('last_stats') or {}).get('rows_by_path')}", flush=True)
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc()
        print(rec["error"], flush=True)
    finally:
        pol.stop = True; pol.active.set()
        rec["process_s"] = time.perf_counter() - t_proc
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else
                      sorted(x, key=str) if isinstance(x, (set, frozenset)) else str(x))
        os.replace(tmp, out)


if __name__ == "__main__":
    main()
