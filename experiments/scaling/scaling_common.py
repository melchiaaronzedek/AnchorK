"""GPU helpers of the scaling runs: device UUIDs, idle check, NVML power sampling (sampler.py in its own process)
and energy integration over the timed windows."""
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import paths  # noqa: E402

LOGS = os.path.join(paths.SCRATCH, "power")


def gpu_uuids():
    import torch
    return ["GPU-" + str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]


def gpu_snapshot():
    """nvidia-smi view of every GPU this job can see (idle check record)"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,utilization.gpu,memory.used,"
                              "temperature.gpu,clocks.sm,clocks.max.sm,power.limit", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        return [ln.strip() for ln in out.strip().splitlines()]
    except Exception as e:  # noqa: BLE001
        return [str(e)]


class Sampler:
    """sampler.py in its own process; read back with window()"""

    def __init__(self, name, uuids, hz=100):
        os.makedirs(LOGS, exist_ok=True)
        self.path = os.path.join(LOGS, f"power_{name}_{os.getpid()}.tsv")
        self.uuids = uuids
        self.p = subprocess.Popen([sys.executable, os.path.join(HERE, "sampler.py"), self.path, "--hz", str(hz),
                                   "--uuids", ",".join(uuids)])
        time.sleep(2.0)

    def stop(self):
        try:
            self.p.terminate(); self.p.wait(10)
        except Exception:  # noqa: BLE001
            pass

    def _read(self):
        """incremental: parse only the lines written since the last call"""
        if not hasattr(self, "_rows"):
            self._rows, self._hdr, self._off, self._ex = [], [], 0, []
        with open(self.path) as f:
            f.seek(self._off)
            chunk = f.read()
        cut = chunk.rfind("\n") + 1
        self._off += len(chunk[:cut].encode())
        for ln in chunk[:cut].splitlines():
            if ln.startswith("#"):
                self._hdr.append(ln.strip()); continue
            p = ln.split("\t")
            if len(p) < 4:
                continue
            try:
                self._rows.append((float(p[0]), p[1], float(p[2]), float(p[3])))
                if len(p) >= 8 and p[5] != "":
                    self._ex.append((float(p[0]), p[1], int(p[5]), int(p[6]), int(p[7])))
            except ValueError:
                continue
        return self._rows, self._hdr

    def window(self, t0, t1=None, uuids=None):
        """per GPU over one interval (t0, t1) or a list of intervals t0 = [(a, b), ...] (the timed calls only, gaps
        between calls excluded): samples, achieved Hz, energy (trapezoid of instant power; and the NVML energy
        counter's delta), average and peak power"""
        iv = [(t0, t1)] if t1 is not None else [tuple(x) for x in t0]
        time.sleep(0.6)                                     # let the sampler flush past the last interval
        rows, header = self._read()
        out = {}
        dur = sum(b - a for a, b in iv)
        for u in (uuids or self.uuids):
            us = u[:12]
            S = [(t, p, e) for t, uu, p, e in rows if uu == us and iv[0][0] - 0.2 <= t <= iv[-1][1] + 0.2]
            if len(S) < 2:
                out[u] = {"samples": len(S)}
                continue
            t = np.array([x[0] for x in S]); p = np.array([x[1] for x in S]); e = np.array([x[2] for x in S])
            ej, ec, ns, pk = 0.0, 0.0, 0, []
            for a, b in iv:
                m = (t > a) & (t < b)
                tt = np.concatenate([[a], t[m], [b]])
                pp = np.concatenate([[np.interp(a, t, p)], p[m], [np.interp(b, t, p)]])
                ej += float(np.trapz(pp, tt))
                ec += float(np.interp(b, t, e) - np.interp(a, t, e))
                ns += int(m.sum())
                if m.any():
                    pk.append(float(p[m].max()))
            ex = [x for x in self._ex if x[1] == us and any(a_ <= x[0] <= b_ for a_, b_ in iv)]
            thr = sorted({x[3] for x in ex})
            out[u] = {"samples": ns, "hz": ns / max(dur, 1e-9), "energy_J_trapz": ej, "energy_J_counter": ec,
                      "avg_W": ej / max(dur, 1e-9), "peak_W": max(pk) if pk else None,
                      "sm_clock_MHz_min_med_max": ([min(x[2] for x in ex), float(np.median([x[2] for x in ex])),
                                                    max(x[2] for x in ex)] if ex else None),
                      "throttle_reasons_seen": [hex(t_) for t_ in thr], "temp_C_max": max((x[4] for x in ex), default=None)}
        return {"t0": iv[0][0], "t1": iv[-1][1], "dur_s": dur, "intervals": len(iv), "per_gpu": out,
                "sampler_header": header[:1]}

    def idle(self, secs=6.0):
        t0 = time.time(); time.sleep(secs); t1 = time.time()
        return self.window(t0, t1)


def energy_summary(win, ncalls, idle=None):
    """totals over the GPUs of a window of ncalls timed calls: J per call (trapz and counter), above-idle J per call,
    average and peak power (sum over GPUs; peak = max of per-GPU peaks summed is not meaningful -> per-GPU max)"""
    pg = win["per_gpu"]
    ok = [v for v in pg.values() if "energy_J_trapz" in v]
    if not ok:
        return {"error": "no samples"}
    Jt = sum(v["energy_J_trapz"] for v in ok); Jc = sum(v["energy_J_counter"] for v in ok)
    res = {"gpus": len(ok), "J_per_call_trapz": Jt / ncalls, "J_per_call_counter": Jc / ncalls,
           "avg_W_total": Jt / win["dur_s"], "avg_W_per_gpu": [v["avg_W"] for v in ok],
           "peak_W_per_gpu": [v["peak_W"] for v in ok], "hz_min": min(v["hz"] for v in ok),
           "timed_s": win["dur_s"],
           "sm_clock_MHz_min_med_max_per_gpu": [v.get("sm_clock_MHz_min_med_max") for v in ok],
           "throttle_reasons_per_gpu": [v.get("throttle_reasons_seen") for v in ok],
           "temp_C_max_per_gpu": [v.get("temp_C_max") for v in ok]}
    if idle:
        pidle = {u: v.get("avg_W") for u, v in idle["per_gpu"].items()}
        P0 = sum(pidle.get(u, 0) or 0 for u in pg if "energy_J_trapz" in pg[u])
        res["idle_W_total"] = P0
        res["J_per_call_above_idle"] = (Jt - P0 * win["dur_s"]) / ncalls
    return res


def gpu_idle_check(max_used_gib=2.0, wait_s=600):
    """wait (up to wait_s) until every allocated GPU has <= max_used_gib in use by anyone; returns the record"""
    import torch
    rec = []
    t0 = time.time()
    while True:
        used = []
        for i in range(torch.cuda.device_count()):
            f, t = torch.cuda.mem_get_info(i)
            used.append((t - f) / 2**30)
        rec.append({"t": time.time(), "used_GiB": used})
        if max(used) <= max_used_gib or time.time() - t0 > wait_s:
            break
        time.sleep(30)
    return {"idle": max(rec[-1]["used_GiB"]) <= max_used_gib, "checks": rec, "snapshot": gpu_snapshot()}
