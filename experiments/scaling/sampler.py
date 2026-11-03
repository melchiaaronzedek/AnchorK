"""NVML power sampler, run as its own process next to a benchmark (no GIL sharing with the timed code).

  python sampler.py OUT.tsv [--hz 100] [--uuids U1,U2,...]

One line per GPU per sample: epoch_s  gpu_uuid_short  power_W  energy_J  [power_avg_W sm_clock throttle temp]
  power_W   instantaneous power (NVML field NVML_FI_DEV_POWER_INSTANT = 186) when the driver supports it, else
            nvmlDeviceGetPowerUsage (about a 1 s average on Hopper; the header line says which one is used)
  energy_J  nvmlDeviceGetTotalEnergyConsumption (mJ counter since driver load) / 1000
Header lines start with '#'. Stops on SIGTERM / SIGINT. Only GPUs whose UUID is in --uuids are sampled (default:
every GPU NVML shows; under a batch scheduler NVML may show the whole node)."""
import argparse
import ctypes
import signal
import sys
import time

import pynvml as N

FI_POWER_INSTANT = 186
FI_POWER_AVERAGE = 185

STOP = False


def _stop(*_):
    global STOP
    STOP = True


def field(h, fid):
    try:
        v = N.nvmlDeviceGetFieldValues(h, [fid])[0]
        if v.nvmlReturn != 0:
            return None
        # value type 1 = unsigned int, 3 = unsigned long long, 0 = double
        vt = int(v.valueType)
        if vt == 0:
            return float(v.value.dVal)
        if vt in (1,):
            return float(v.value.uiVal)
        if vt in (2,):
            return float(v.value.ulVal)
        if vt in (3,):
            return float(v.value.ullVal)
        return float(v.value.uiVal)
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--hz", type=float, default=100.0)
    ap.add_argument("--uuids", default="")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop); signal.signal(signal.SIGINT, _stop)
    N.nvmlInit()
    want = [u.strip() for u in a.uuids.split(",") if u.strip()]
    hs = []
    for i in range(N.nvmlDeviceGetCount()):
        h = N.nvmlDeviceGetHandleByIndex(i)
        u = N.nvmlDeviceGetUUID(h)
        u = u.decode() if isinstance(u, bytes) else u
        if want and not any(u.startswith(w) or w.startswith(u) for w in want):
            continue
        hs.append((u, h))
    inst_ok = all(field(h, FI_POWER_INSTANT) is not None for _, h in hs)
    drv = N.nvmlSystemGetDriverVersion()
    drv = drv.decode() if isinstance(drv, bytes) else drv
    f = open(a.out, "w", buffering=1 << 16)
    f.write(f"# driver {drv}; power source {'NVML_FI_DEV_POWER_INSTANT' if inst_ok else 'nvmlDeviceGetPowerUsage'}; "
            f"target {a.hz} Hz; gpus {[u for u, _ in hs]}\n")
    f.write("# epoch_s\tuuid\tpower_W\tenergy_J\tpower_avg_W\tsm_clock_MHz\tthrottle_reasons\ttemp_C (last 4: every 10th sample)\n")
    f.flush()
    dt = 1.0 / a.hz
    nxt = time.time()
    n = 0
    while not STOP:
        for u, h in hs:
            t = time.time()
            p = field(h, FI_POWER_INSTANT) if inst_ok else None
            if p is None:
                p = float(N.nvmlDeviceGetPowerUsage(h))
            e = float(N.nvmlDeviceGetTotalEnergyConsumption(h))
            ex = ""
            if n % 10 == 0:
                pa = field(h, FI_POWER_AVERAGE)
                try:
                    clk = N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)
                except Exception:  # noqa: BLE001
                    clk = -1
                try:
                    thr = N.nvmlDeviceGetCurrentClocksThrottleReasons(h)
                except Exception:  # noqa: BLE001
                    thr = -1
                try:
                    tmp = N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)
                except Exception:  # noqa: BLE001
                    tmp = -1
                ex = f"{'' if pa is None else f'{pa/1000:.3f}'}\t{clk}\t{thr}\t{tmp}"
            f.write(f"{t:.4f}\t{u[:12]}\t{p/1000:.3f}\t{e/1000:.3f}\t{ex}\n")
        n += 1
        if n % 50 == 0:
            f.flush()
        nxt += dt
        s = nxt - time.time()
        if s > 0:
            time.sleep(s)
        else:
            nxt = time.time()
    f.flush(); f.close()
    N.nvmlShutdown()


if __name__ == "__main__":
    main()
