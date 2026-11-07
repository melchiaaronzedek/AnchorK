"""Billion-scale distributed exact search, one process per GPU, NCCL between all processes (NVLink inside a node,
InfiniBand between nodes).

  <launcher> python dist.py --role ROLE --ds deep --n 1000000000 --ks 10,100,1000 --rdv SHARED_DIR --name NAME \
      [--refdir DIR] [--bdir DIR] ...
The launcher starts one process per GPU and sets RANK, WORLD_SIZE and LOCAL_RANK (e.g. torchrun, or a batch
scheduler's per-task variables mapped to these names; see run_two_node.sh). --rdv must be a fresh directory on a
file system all nodes share (rank 0 writes its address there).

Roles (one per run; run_two_node.sh runs them one after another in the same allocation):
  ref     sharded semantics: W contiguous ranges bounds[s] = N s / W (one shard per GPU), each a
          faiss.GpuIndexFlat{IP,L2}; labels translated; faiss.merge_knn_results on rank 0. Writes the reference bytes
          (--refdir, --save_ref 1) of role anchork.
  reft    as ref, but each shard's answer computed by FAISS's own per-tile program (bfKnn per column tile with the
          call's 512-row query tiles, then FAISS's pair pass): for shards where FAISS's single call does not fit.
  anchork sharded semantics with one AnchorK GpuIndexFlat{IP,L2} per shard (same partition, translation and merge),
          compared with the ref bytes on every timed call (rows, and every shard list).
  faissb  single-GPU semantics from FAISS's own per-tile lists ("RL" in the paper): tile-aligned partition,
          unmodified bfKnn per 262,144-column tile with the call's query tiles, row-partitioned all-to-all of the
          lists, FAISS 1.8.0's pair pass (tieemu, verbatim FAISS headers). Query rows go in chunks of whole 512-row
          query tiles (identical SGEMM shapes; needed at K = 1000).
  anchorkb single-GPU semantics with AnchorK's own per-tile lists (tile-aligned partition, one AnchorK index per GPU):
          1. every GPU: AnchorK search of its tiles with k = K + 1 (FAISS's bytes of that range, keys exact);
          2. rank 0 gathers the (K + 1)-lists and forms each row's K + 1 best keys. A row whose K + 1 best keys are
             pairwise distinct is fixed: FAISS's single-GPU answer is its K best (key, id) in key order (every tile
             list holds the tile's top K exactly and the pair pass is an exact K-selection, so with distinct keys the
             selection has one admissible output). Its answer comes from step 2.
          3. the other rows (tie rows, broadcast to all ranks) need FAISS's pair pass over all per-tile lists. Each
             GPU builds the lists of its tiles for those rows: IP: TDTR (anchork/tdtr.py with its pair pass
             intercepted: certified per-tile cut, exact FMA re-score, FAISS's own tile list for flagged (row, tile)
             pairs); a row TDTR does not answer, or one in an unverified partial query tile, gets FAISS's tile lists
             (bfKnn per tile, exact query-tile shape); L2: FAISS's tile lists, or with --l2_emu TieEmu-L2's tile
             lists where the engine verified the emulator for this k (1: and chose it; 2: also where it timed FAISS
             faster on a small sample). The local K-th key is <= the global one, so the flags are a superset of
             single-GPU TDTR's flags (docs/TDTR_PROOF.md, Lemma 5). Lists go row-partitioned to their owners
             (all_to_all), the owner runs FAISS's pair pass, rank 0 gathers. Tie rows are processed in chunks sized
             from the free memory, or of --tie_chunk rows.
          With --tie_skip F, a call whose k saw at least F nq tied rows in an earlier call skips steps 1-2 and rebuilds
          the lists of every row in step 3 (that first-pass work would be thrown away).
  anchorkc canonical (score, identifier) order (canon_patch.py) on any tile-aligned partition: every GPU searches its
          rows, rank 0 gathers the K-lists and sorts by (score, identifier). No per-tile lists, no pair pass. Its keys
          are compared with faissb's (keys_equal_*_rows); identifiers may differ on ties, so vs_faissb is not its check.
  single  unmodified single-GPU FAISS over all N rows (smoke tests only; W = 1).
--tile_split W0,...,W_{N-1} (roles faissb, anchorkb, anchorkc): contiguous tile ranges in these proportions instead of
equal ones. The bytes stay single-GPU FAISS's; compare with an equal-share run's bytes through --oldb.
Byte identity (D bits, I, order) is checked on every timed call against the named references (--refdir, --bdir,
--ref_b, --ref_single, --oldref, --oldb: stored bytes of earlier runs). Timing: warm calls (ref / faissb / single 1,
anchork / anchorkb 8), --reps timed calls, median and bootstrap 95% interval. Writes $ANCHORK_RESULTS/two_node/
<name>.json (rank 0).
"""
import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import types
from datetime import timedelta

RANK = int(os.environ.get("RANK", 0))
W = int(os.environ.get("WORLD_SIZE", 1))
LOCAL = int(os.environ.get("LOCAL_RANK", 0))
# BF_ROTATE_GPUS=1: this process's GPU listed first (CUDA_VISIBLE_DEVICES must list the node's GPUs, the same list in
# every process of the node). Every process on a node otherwise leaves about 0.5 GiB on the node's first listed GPU, and
# near the memory limit that shard runs short and falls back to its slow path.
if os.environ.get("BF_ROTATE_GPUS") == "1":
    _v = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(_v[LOCAL:] + _v[:LOCAL])
    LOCAL = 0
# one Triton cache per process: processes of one node compiling the same kernel into one cache can race
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(tempfile.gettempdir(), f"anchork_triton_rank{RANK}"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import faiss  # noqa: E402
from common import paths, util  # noqa: E402
from distlib import DS, base_for, read_rows, read_queries, same_rows, tstats  # noqa: E402
from distlib import tile_cols_for, load_rows_to, bfknn  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
FLT_MAX = 3.4028234663852886e38


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}] r{RANK}", *a, flush=True)


def smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.used,memory.total,"
                               "utilization.gpu,clocks.sm", "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=30).stdout.strip().splitlines()
    except Exception as e:  # noqa: BLE001
        return [str(e)]


def ip_of(ifname):
    """IPv4 address of a network interface (None: the address the host name resolves to)"""
    if not ifname:
        return socket.gethostbyname(socket.gethostname())
    out = subprocess.run(["ip", "-o", "-4", "addr", "show", ifname], capture_output=True, text=True).stdout.split()
    return out[3].split("/")[0]


def load_ak():
    """AnchorK with the settings of the distributed runs, and the settings record"""
    mod = util.load_anchork()
    mod.AUTO_DISPATCH = False      # every row answered by AnchorK itself
    mod.WARM_KERNELS = False
    mod.THRESHOLD = None
    mod.TOPK_KERNEL = mod.DEFAULT_TOPK
    mod.LOG = True
    info = {kk: getattr(mod, kk, None) for kk in ("TOPK_KERNEL", "TDTR", "TDTR_ALL", "LOWP_COPY", "FALLBACK",
                                                   "EMULATE", "REPLICA_MODE", "SHAPE_GUARD", "PRECISION",
                                                   "FAISS_OOM", "FAISS_OOM_CHECK_K")}
    return mod, info


def apply_flags(mod, flags):
    for kv in filter(None, flags.split(",")):
        kk, v = kv.split("=")
        tgt = mod
        if kk.startswith("tdtr."):
            tgt, kk = mod._tdtr, kk[5:]
        cur = getattr(tgt, kk)
        if v in ("True", "False", "None"):
            v = {"True": True, "False": False, "None": None}[v]
        elif not isinstance(cur, str) and cur is not None:
            v = type(cur)(v)
        setattr(tgt, kk, v)


def mem(dev):
    f, t = torch.cuda.mem_get_info(dev)
    return {"free": int(f), "total": int(t), "torch_reserved": int(torch.cuda.memory_reserved(dev)),
            "torch_allocated": int(torch.cuda.memory_allocated(dev))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["ref", "reft", "anchork", "faissb", "anchorkb", "anchorkc", "single"], required=True)
    ap.add_argument("--ds", choices=list(DS), required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--nq", type=int, default=10000)
    ap.add_argument("--ks", default="10,100,1000")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warm", type=int, default=-1)
    ap.add_argument("--flags", default="", help="AnchorK settings KEY=VAL,... (tdtr.KEY for the tdtr module)")
    ap.add_argument("--rdv", required=True, help="fresh directory for the rendezvous file")
    ap.add_argument("--master_if", default=os.environ.get("ANCHORK_IFACE", ""),
                    help="network interface whose address rank 0 publishes (default: host name address)")
    ap.add_argument("--refdir", default="", help="R bytes k{k}.npz: ref writes (--save_ref 1), others compare")
    ap.add_argument("--save_ref", type=int, default=0)
    ap.add_argument("--oldref", default="", help="older R bytes of the same partition (ref replays compare)")
    ap.add_argument("--ref_b", default="", help="stored one-node single-GPU-semantics bytes tileb_k{k}.npz (all rows)")
    ap.add_argument("--ref_single", default="", help="single-GPU FAISS bytes single_um_k{k}_all.npz (2048 rows)")
    ap.add_argument("--bdir", default="", help="single-GPU-semantics bytes of this run: faissb writes faissb_k{k}.npz, "
                                               "anchorkb compares with them and writes anchorkb_k{k}.npz")
    ap.add_argument("--qchunk", type=int, default=0, help="faissb: query rows per chunk (multiple of 512; 0 = auto)")
    ap.add_argument("--tie_budget", type=float, default=0.30, help="anchorkb: fraction of free memory for tie lists")
    ap.add_argument("--l2_emu", type=int, default=0, help="anchorkb, L2: tied rows' per-tile lists from the engine's "
                    "TieEmu-L2 where it chose and verified the emulator for this k; otherwise FAISS lists")
    ap.add_argument("--tie_chunk", type=int, default=0, help="anchorkb: rows per tie-list call (0: from --tie_budget)")
    ap.add_argument("--tile_split", default="", help="comma-separated weights, one per rank: contiguous tile ranges")
    ap.add_argument("--tie_skip", type=float, default=0.0, help="anchorkb: when the previous call at this k had at least "
                    "this fraction of tied rows, skip the first pass and rebuild the lists of every row (0: never)")
    ap.add_argument("--xport", choices=["nccl", "gloo"], default="nccl",
                    help="ref/anchork: transport of the K-lists (gloo = host memory over TCP, no GPU memory for NCCL)")
    ap.add_argument("--oldb", default="", help="stored single-GPU-semantics bytes faissb_k{k}.npz of an earlier run")
    ap.add_argument("--name", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    global OUT
    OUT = paths.results("two_node", f"{a.name}.json")
    tiled_ref = a.role == "reft"                 # sharded reference by FAISS's per-tile program
    if tiled_ref:
        a.role = "ref"
    l2 = DS[a.ds]["metric"] == "l2"
    torch.cuda.set_device(LOCAL)
    dev = torch.device("cuda", LOCAL)
    host = socket.gethostname()
    # ---- rendezvous + NCCL
    mf = os.path.join(a.rdv, "master.json")
    if RANK == 0:
        os.makedirs(a.rdv, exist_ok=True)
        so = socket.socket(); so.bind(("", 0)); port = so.getsockname()[1]; so.close()
        json.dump({"ip": ip_of(a.master_if), "port": port}, open(mf + ".tmp", "w")); os.replace(mf + ".tmp", mf)
    else:
        t0 = time.time()
        while not os.path.exists(mf):
            assert time.time() - t0 < 900, "rendezvous"
            time.sleep(0.5)
        time.sleep(0.5)
    m_ = json.load(open(mf))
    if W > 1:
        if a.xport == "gloo":
            assert a.role in ("ref", "anchork")
            os.environ.setdefault("GLOO_SOCKET_IFNAME", a.master_if)
            dist.init_process_group("gloo", init_method=f"tcp://{m_['ip']}:{m_['port']}", rank=RANK, world_size=W,
                                    timeout=timedelta(seconds=7200))
        else:
            dist.init_process_group("nccl", init_method=f"tcp://{m_['ip']}:{m_['port']}", rank=RANK, world_size=W,
                                    timeout=timedelta(seconds=7200), device_id=dev)
        hosts = [None] * W
        dist.all_gather_object(hosts, host)
    else:
        hosts = [host]
    other = [hosts[g] != host for g in range(W)]
    log(f"role {a.role} {a.ds} n={a.n} W={W} host {host} gpu {LOCAL} ({torch.cuda.get_device_name(LOCAL)}); "
        f"hosts {hosts}")
    smi0 = smi()

    def barrier():
        if W > 1:
            dist.barrier()
        torch.cuda.synchronize(dev)

    def gather_obj(o):
        if W == 1:
            return [o]
        out = [None] * W
        dist.all_gather_object(out, o)
        return out

    CDEV = torch.device("cpu") if a.xport == "gloo" else dev      # device of the tensors handed to the transport

    def rmax(v):                                   # max over ranks of a float (every rank gets it)
        if W == 1:
            return v
        t = torch.tensor([v], dtype=torch.float64, device=CDEV)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t.item())

    def rmin_int(v):
        if W == 1:
            return int(v)
        t = torch.tensor([int(v)], dtype=torch.int64, device=CDEV)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item())

    path = base_for(a.ds, a.n)
    Q = read_queries(a.ds, a.nq)
    nq, d = Q.shape
    Qd = torch.from_numpy(Q).to(dev)
    TR, TC = tile_cols_for(d, dev)
    nT = -(-a.n // TC)
    qn = None
    if l2:
        assert np.array_equal(Q, np.round(Q)) and Q.min() >= 0 and Q.max() <= 255
        qn_host = (Q.astype(np.float64) ** 2).sum(1)
        assert qn_host.max() < 2 ** 24
        qn = torch.from_numpy(qn_host.astype(np.float32)).to(dev)
    tfmod, tfinfo = (None, {})
    if a.role in ("anchork", "anchorkb", "anchorkc"):
        tfmod, tfinfo = load_ak()
        apply_flags(tfmod, a.flags)
        tfinfo["flags"] = a.flags
        if a.role == "anchorkc":
            import canon_patch
            tfinfo["policy"] = canon_patch.install(tfmod)
    # ---- partition and build
    if a.role in ("ref", "anchork"):
        bounds = [a.n * s // W for s in range(W + 1)]
        R0, R1 = bounds[RANK], bounds[RANK + 1]
    elif a.role == "single":
        assert W == 1
        R0, R1 = 0, a.n
        bounds = [0, a.n]
    else:
        tiles = [(nT * g // W, nT * (g + 1) // W) for g in range(W)]
        if a.tile_split:                         # unequal contiguous ranges; every rank keeps at least one tile
            wt = np.array([float(x) for x in a.tile_split.split(",")], dtype=np.float64)
            assert len(wt) == W and (wt > 0).all(), "tile_split needs one positive weight per rank"
            cut = np.round(np.cumsum(wt) / wt.sum() * nT).astype(np.int64)
            cut = [0] + [int(c) for c in cut]
            for g in range(1, W):
                cut[g] = max(cut[g], cut[g - 1] + 1)
            cut[W] = nT
            assert all(cut[g + 1] > cut[g] for g in range(W)), cut
            tiles = [(cut[g], cut[g + 1]) for g in range(W)]
        t_0, t_1 = tiles[RANK]
        nt = t_1 - t_0
        R0, R1 = t_0 * TC, min(a.n, t_1 * TC)
        bounds = [tiles[g][0] * TC for g in range(W)] + [a.n]
    tb = time.time()
    build = {"rows": [R0, R1]}
    sh = None
    Xg = None
    if tiled_ref:
        assert not l2, "reft: inner product only"
        Xg = load_rows_to(path, R0, R1, LOCAL)
        res = faiss.StandardGpuResources()
        ix = TiledRef(Xg, res, LOCAL, dev, l2, TR, TC)
        build["reference"] = ("FAISS bfKnn per column tile (each tile alone, the call's own 512-row query tiles) + "
                              "FAISS 1.8.0's incrementIndex + BlockSelectPair (tieemu, verbatim FAISS headers)")
    elif a.role in ("ref", "single"):
        X = read_rows(path, R0, R1)
        res = faiss.StandardGpuResources()
        cfg = faiss.GpuIndexFlatConfig(); cfg.device = LOCAL
        ix = (faiss.GpuIndexFlatL2 if l2 else faiss.GpuIndexFlatIP)(res, d, cfg)
        ix.add(X)
        del X
    elif a.role == "faissb":
        Xg = load_rows_to(path, R0, R1, LOCAL)
        res = faiss.StandardGpuResources()
        if l2:
            for c0 in range(0, len(Xg), 1 << 24):
                xc = Xg[c0:c0 + (1 << 24)]
                assert torch.equal(xc, xc.round()) and float(xc.min()) >= 0 and float(xc.max()) <= 255
            del xc
    else:
        X = read_rows(path, R0, R1)
        build["read_s"] = time.time() - tb
        with torch.cuda.device(LOCAL):
            ix = (tfmod.GpuIndexFlatL2 if l2 else tfmod.GpuIndexFlatIP)(d, [LOCAL])
            ix.add(X)
            for k in ks:
                ix._ready(k + 1 if a.role == "anchorkb" else k)
            assert ix.mode == "anchork", f"rank {RANK}: not on the AnchorK path ({ix.mode})"
            sh = ix._shards[0]
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        build["shard"] = {kk: getattr(sh, kk, None) for kk in ("N", "d", "DP", "tile_cols", "tile_rows", "prec",
                                                               "fma_ok", "col_tail_ok", "tdtr_ok", "emu_ok",
                                                               "lowp_exact", "force_nocopy", "zero_canon")}
        build["shard"]["fp16_copy"] = getattr(sh, "Xlp", None) is not None
        build["shard"]["faiss_replica"] = getattr(sh, "fidx", None) is not None
        build["fallback"] = getattr(ix, "fallback", None)
        build["calibration_ok"] = [c_.get("ok") for c_ in (ix.calibration or [])]
        build["calibration_probe_s"] = [c_.get("probe_seconds") for c_ in (ix.calibration or [])]
        if a.role in ("anchorkb", "anchorkc"):
            assert sh.tile_cols == TC and sh.tile_rows == TR, (sh.tile_cols, TC, sh.tile_rows, TR)
    build["build_s"] = time.time() - tb
    build["mem_after_build"] = mem(dev)
    log(f"rows [{R0}, {R1}) built in {build['build_s']:.0f}s; free {build['mem_after_build']['free']/2**30:.1f} GiB"
        + (f"; shard {build['shard']}" if 'shard' in build else ""))
    nq_full = nq - nq % TR                          # rows [nq_full, nq) form FAISS's partial last query tile
    part_ok = True
    if a.role == "anchorkb" and (not l2 or a.l2_emu) and nq % TR:
        part_ok = bool(sh.height_ok(nq % TR))       # AnchorK's own check: that height gives full-tile bits
    use_tdtr = bool(a.role == "anchorkb" and not l2 and sh.tdtr_usable())
    if a.role == "anchorkb":
        build["tdtr_usable"] = use_tdtr
    # NCCL allocates its buffers lazily at the first use of a peer pair; once AnchorK's search has filled torch's
    # cache that allocation can fail, and an explicit p2p warm-up is not reliable. So during the untimed warm calls
    # torch's cache is returned to the driver before every communication (prep_comm); the timed calls run with every
    # channel already open and do not call it.
    info = gather_obj({"rank": RANK, "host": host, "gpu": LOCAL, "smi_before": smi0, "build": build,
                       "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "partial_height_ok": part_ok,
                       "use_tdtr": use_tdtr})
    out = None
    if RANK == 0:
        out = {"provenance": util.provenance({"note": a.note, "anchork_settings": tfinfo}),
               "role": a.role, "dataset": a.ds, "base": path, "query": DS[a.ds]["query"], "metric": DS[a.ds]["metric"],
               "n": a.n, "d": d, "nq": nq, "world": W, "hosts": hosts, "nodes": sorted(set(hosts)),
               "gpus_per_node": {h: hosts.count(h) for h in set(hosts)}, "bounds": bounds, "tile_rows": TR,
               "tile_cols": TC, "tiles": nT, "ks": ks, "nccl_version": ".".join(map(str, torch.cuda.nccl.version())), "transport": a.xport,
               "env": {kk: v for kk, v in os.environ.items() if kk.startswith(("NCCL_", "GLOO_"))},
               "ranks": info, "cells": []}
        if a.role in ("faissb", "anchorkb", "anchorkc"):
            out["tiles_per_rank"] = tiles
            out["tile_split"] = a.tile_split
    keep_max = not l2

    # ---- helpers: GPU-staged point-to-point
    WARMPHASE = [True]

    def prep_comm():
        if WARMPHASE[0]:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()

    def send_t(t, dst):
        dist.send(t.contiguous().to(CDEV), dst)

    def recv_t(shape, dtype, src):
        t = torch.empty(shape, dtype=dtype, device=CDEV)
        dist.recv(t, src)
        return t

    def cmp_file(D, I, f):
        if not f or not os.path.exists(f):
            return None
        z = np.load(f)
        Dr, Ir = z["D"], z["I"]
        n_ = min(len(Dr), len(D))
        idn = same_rows(D[:n_], I[:n_], Dr[:n_], Ir[:n_])
        return {"file": f, "rows": int(n_), "byte_identical": int(idn.sum()),
                "same_D_bits": int((D[:n_].view(np.int32) == Dr[:n_].view(np.int32)).all(1).sum())}

    def anchork_state():
        """this rank's AnchorK state after a cell (delegation paths, TieEmu / TDTR choices, FAISS out-of-memory
        counters)"""
        ls = dict(getattr(ix, "last_stats", {}) or {})
        o = {"rank": RANK, "rows_by_path": ls.get("rows_by_path"), "faiss_rows_by_reason": ls.get("faiss_rows_by_reason"),
             "emulated_rows": ls.get("emulated_rows"), "emu_faiss_rows": ls.get("emu_faiss_rows"),
             "tie_rows": ls.get("tie_rows"), "delegated_rows": ls.get("delegated_rows")}
        if sh is not None:
            o.update(emu_choice={str(kk): v for kk, v in sh.emu_choice.items()},
                     emu_verified={str(kk): v for kk, v in sh.emu_verified.items()},
                     tdtr_choice={str(kk): v for kk, v in sh.tdtr_choice.items()},
                     emu_usable=bool(sh.emu_usable()) if hasattr(sh, "emu_usable") else None,
                     faiss_oom=dict(getattr(sh, "faiss_oom", None) or {}))
            l2m = sys.modules.get(tfmod.__name__ + ".l2")
            o["tieemu_l2_loaded"] = bool(l2m is not None and getattr(l2m, "_TIEEMU_L2", None) is not None)
        return o

    # ================================================================ sharded semantics: ref / anchork
    def fresh():
        """before every call, outside the timed region: return torch's cache to the driver, so each call starts from
        the state of the first one (AnchorK sizes its batches from the driver's free memory; with the previous call's
        cache still held, batches can run out of memory and be split or delegated)"""
        if tfmod is not None:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()

    def call_a(k):
        fresh()
        barrier()
        t0 = time.perf_counter()
        D, I = ix.search(Q, k)
        I = np.where(I >= 0, I + R0, I)
        torch.cuda.synchronize(dev)
        t_local = time.perf_counter() - t0
        rec = {"t_local": t_local}
        prep_comm()
        if RANK != 0:
            ts = time.perf_counter()
            send_t(torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)).to(dev), 0)
            send_t(torch.from_numpy(np.ascontiguousarray(I, dtype=np.int64)).to(dev), 0)
            torch.cuda.synchronize(dev)
            send_t(torch.tensor([t_local, time.perf_counter() - ts], dtype=torch.float64, device=dev), 0)
            return None, rec
        tw = time.perf_counter()
        Dall = np.empty((W, nq, k), np.float32); Iall = np.empty((W, nq, k), np.int64)
        Dall[0], Iall[0] = D, I
        tl = {0: t_local}
        for r in range(1, W):
            Dall[r] = recv_t((nq, k), torch.float32, r).cpu().numpy()
            Iall[r] = recv_t((nq, k), torch.int64, r).cpu().numpy()
            tl[r] = float(recv_t((2,), torch.float64, r)[0].item())
        t_wait = time.perf_counter() - tw
        tm = time.perf_counter()
        Dm, Im = faiss.merge_knn_results(Dall, Iall, keep_max=keep_max)
        t_merge = time.perf_counter() - tm
        t_total = time.perf_counter() - t0
        rec.update(t_wait=t_wait, t_merge=t_merge, t_total=t_total, t_local_rank=tl,
                   t_comm=t_total - max(tl.values()) - t_merge)
        return (Dm, Im, Dall, Iall), rec

    # ================================================================ single-GPU semantics: FAISS's per-tile lists
    def lists_faiss(qrows, k):
        """FAISS's BlockSelect lists of this rank's tiles for the query rows qrows (sorted global row ids, cuda
        long), TILE-MAJOR (nt, m, k): keys (IP: D; L2: -(D - |q|^2), exact for integer data) and tile-relative ids.
        Rows of full query tiles go in calls padded with zero rows to whole 512-row tiles; rows of the partial last
        query tile in one call with exactly that tile's rows (the SGEMM shapes of FAISS's own call). bfKnn runs on
        FAISS's stream: every tile writes its own buffer, one synchronisation before any read."""
        m = len(qrows)
        X32 = Xg if Xg is not None else sh.X32
        rs = res if Xg is not None else sh.res
        fsel = torch.nonzero(qrows < nq_full).flatten()
        psel = torch.nonzero(qrows >= nq_full).flatten()
        mf_ = len(fsel)
        mpad = -(-mf_ // TR) * TR
        direct = (len(psel) == 0 and mpad == m)          # write straight into the output
        KT = torch.empty((nt, m, k), dtype=torch.float32, device=dev)
        IT = torch.empty((nt, m, k), dtype=torch.int64, device=dev)

        def run(qq, D3, I3):
            torch.cuda.synchronize(dev)
            for j in range(nt):
                c0 = j * TC
                c1 = min(R1 - R0, (j + 1) * TC)
                bfknn(rs, LOCAL, X32[c0:c1], qq, k, D3[j], I3[j], l2)
            torch.cuda.synchronize(dev)
        if mf_:
            qq = torch.zeros((mpad, d), dtype=torch.float32, device=dev)
            qq[:mf_] = Qd[qrows[fsel]]
            if direct:
                run(qq, KT, IT)
            else:
                D3 = torch.empty((nt, mpad, k), dtype=torch.float32, device=dev)
                I3 = torch.empty((nt, mpad, k), dtype=torch.int64, device=dev)
                run(qq, D3, I3)
                KT[:, :mf_] = D3[:, :mf_]; IT[:, :mf_] = I3[:, :mf_]          # full-tile rows come first (sorted)
                del D3, I3
        if len(psel):
            qq = Qd[nq_full:nq].contiguous()
            D3 = torch.empty((nt, len(qq), k), dtype=torch.float32, device=dev)
            I3 = torch.empty((nt, len(qq), k), dtype=torch.int64, device=dev)
            run(qq, D3, I3)
            pick = qrows[psel] - nq_full
            KT[:, mf_:] = D3[:, pick]; IT[:, mf_:] = I3[:, pick]
            del D3, I3
        if l2:
            qv = qn[qrows].view(1, -1, 1)
            Kl = KT - qv
            assert bool(torch.equal(Kl + qv, KT)) and bool(torch.equal(KT, KT.round())), "L2 keys"
            KT = -Kl
            del Kl
        return KT, IT

    # ---- TieEmu-L2 lists: TieEmuL2.search's tile loop, stopped before its increment and pair pass (a copy here; the
    # library is unchanged). Keys and ids as lists_faiss returns them: tile-major, -g, tile-relative ids.
    def emu_l2_on(k):
        if not (a.l2_emu and l2 and a.role == "anchorkb" and sh.emu_usable()):
            return False
        key = tfmod._emu_bucket(k)
        if a.l2_emu == 2:                           # forced where the engine timed FAISS faster on a small sample
            return bool(sh.emu_verified.get(key))
        return sh.emu_choice.get(key) == "emu" and bool(sh.emu_verified.get(key))

    def lists_emu_l2(qrows, k):
        T = sys.modules[tfmod.__name__ + ".l2"]._TIEEMU_L2
        em = sh._emu()
        assert em.n_tiles == nt and em.tile_cols == TC and k > 1, (em.n_tiles, nt, em.tile_cols, TC, k)
        L = T.lib()
        q32 = Qd[qrows].contiguous()
        assert bool(torch.isfinite(q32).all()) and float(q32.abs().max()) <= 6.0e4, "row outside TieEmu-L2's envelope"
        m_all = len(q32)
        KT = torch.empty((nt, m_all, k), dtype=torch.float32, device=dev)
        IT = torch.empty((nt, m_all, k), dtype=torch.int64, device=dev)
        RB = min(m_all, tfmod.EMU_ROWS_PER_PASS)
        S = torch.empty((RB, TC), dtype=torch.float32, device=dev)
        CMN = torch.empty((RB, -(-TC // 32)), dtype=torch.float32, device=dev)
        FLX = torch.full((RB, -(-TC // 32)), -1, dtype=torch.int32, device=dev)
        cnt = torch.zeros((m_all, T.NCNT), dtype=torch.int32, device=dev)
        Xh = em.X16 if (em.exact16 and em.d % 8 == 0) else None
        OK = torch.empty((RB, nt * k), dtype=torch.float32, device=dev)
        OV = torch.empty((RB, nt * k), dtype=torch.int64, device=dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        P = T._p
        for r0 in range(0, m_all, RB):
            r1 = min(m_all, r0 + RB)
            mm = r1 - r0
            qb = q32[r0:r1]
            q16, E = em.bound(qb)
            for t in range(nt):
                c0, c1 = t * TC, min(em.N, (t + 1) * TC)
                nc = c1 - c0
                rag = em.ragged_faiss and t == nt - 1 and nc < TC
                rip = em.ragged_ip(qb, c0, c1) if rag else None
                T.keys16(q16, em.X16[c0:c1], em.xn[c0:c1], S[:mm], CMN[:mm])
                if rag:
                    S[:mm, :nc] = rip
                    S[:mm, :nc] = em.xn[c0:c1][None, :] + (-2.0 * S[:mm, :nc])
                ext = (P(qb), P(em.X32), P(E), P(CMN), CMN.stride(0), P(cnt[r0:r1]), em.d, em.tol_mult,
                       0 if rag else 1, P(Xh), em.DP, P(em.xn))
                F = (P(FLX), FLX.stride(0)) if rag else (None, 0)
                T._check(L.tie2_tile(1, P(S), S.stride(0), nc, c0, ctypes.c_void_p(OK.data_ptr() + t * k * 4),
                                     ctypes.c_void_p(OV.data_ptr() + t * k * 8), nt * k, k, mm, *ext, *F, stream), "tile")
            torch.cuda.synchronize(dev)
            KT[:, r0:r1] = -OK[:mm].view(mm, nt, k).permute(1, 0, 2)
            IT[:, r0:r1] = OV[:mm].view(mm, nt, k).permute(1, 0, 2)
        del S, CMN, FLX, OK, OV
        return KT, IT

    # ---- TDTR lists (IP): tdtr.search with its pair pass intercepted
    def lists_tdtr(qrows, k):
        T = tfmod._tdtr
        orig = T.pair_pass
        cap = []

        def grab(sh_, OK, OV, k_, TC_, nT_, qb):
            cap.append((OK, OV))
            m_ = len(OK)
            return (torch.empty((m_, k_), dtype=torch.float32, device=dev),
                    torch.empty((m_, k_), dtype=torch.int64, device=dev))
        T.pair_pass = grab
        try:
            _, _, ok, stt = T.search(sh, Qd[qrows].contiguous(), k)
        finally:
            T.pair_pass = orig
        if cap:
            KL = torch.cat([c[0] for c in cap]); IL = torch.cat([c[1] for c in cap])
        else:
            KL = torch.empty((0, nt * k), dtype=torch.float32, device=dev)
            IL = torch.empty((0, nt * k), dtype=torch.int64, device=dev)
        if KL.shape[0] != len(qrows):               # the library left rows to the caller (out of memory): FAISS lists for all
            print(f"[{RANK}] tdtr left rows to the caller: {KL.shape[0]} of {len(qrows)} lists, k={k}", flush=True)
            torch.cuda.empty_cache()
            KL = torch.zeros((len(qrows), nt * k), dtype=torch.float32, device=dev)
            IL = torch.zeros((len(qrows), nt * k), dtype=torch.int64, device=dev)
            ok = torch.zeros(len(qrows), dtype=torch.bool, device=dev)
        assert KL.shape == (len(qrows), nt * k), (KL.shape, len(qrows), nt, k)
        return KL, IL, ok, stt

    PAIR = None

    def pair_pass(OK, OV, k, qb):
        nonlocal PAIR
        if PAIR is None:
            if tfmod is not None:
                PAIR = tfmod._tdtr.pair_pass
            else:
                PAIR = util.load_anchork()._tdtr.pair_pass     # tieemu: FAISS 1.8.0's verbatim pair pass
        return PAIR(types.SimpleNamespace(X32=torch.zeros((1, d), dtype=torch.float32, device=dev)), OK, OV, k, TC,
                    nT, qb)

    def exchange_pair(KL, IL, qrows, k, tm, tile_major=False):
        """row-partitioned merge of the lists (m, nt k) of rows qrows: owner w gets rows [m w / W, m (w+1) / W);
        returns (D, I) of the owner's rows (cuda) and its row slice"""
        m = len(qrows)
        own = [(m * w // W, m * (w + 1) // W) for w in range(W)]
        tx = time.perf_counter()
        if tile_major:                              # (nt, m, k)
            L3, V3 = KL, IL
        else:                                       # (m, nt k)
            L3 = KL.view(m, nt, k).permute(1, 0, 2)
            V3 = IL.view(m, nt, k).permute(1, 0, 2)
        sendK = torch.cat([L3[:, a_:b_, :].reshape(-1) for a_, b_ in own])
        sendI = torch.cat([V3[:, a_:b_, :].reshape(-1) for a_, b_ in own])
        del L3, V3
        p0, p1 = own[RANK]
        mp = p1 - p0
        in_split = [nt * (b_ - a_) * k for a_, b_ in own]
        out_split = [(tiles[g][1] - tiles[g][0]) * mp * k for g in range(W)]
        recvK = torch.empty(nT * mp * k, dtype=torch.float32, device=dev)
        recvI = torch.empty(nT * mp * k, dtype=torch.int64, device=dev)
        torch.cuda.synchronize(dev)
        tm["pack"] = tm.get("pack", 0.0) + time.perf_counter() - tx
        prep_comm()
        tb_ = time.perf_counter()
        barrier()
        tm["wait"] = tm.get("wait", 0.0) + time.perf_counter() - tb_
        tw = time.perf_counter()
        if W > 1:
            dist.all_to_all_single(recvK, sendK, out_split, in_split)
            dist.all_to_all_single(recvI, sendI, out_split, in_split)
        else:
            recvK.copy_(sendK); recvI.copy_(sendI)
        torch.cuda.synchronize(dev)
        tm["wire"] = tm.get("wire", 0.0) + time.perf_counter() - tw
        del sendK, sendI
        tp = time.perf_counter()
        OK = recvK.view(nT, mp, k).permute(1, 0, 2).reshape(mp, nT * k)
        OV = recvI.view(nT, mp, k).permute(1, 0, 2).reshape(mp, nT * k)
        del recvK, recvI
        rows_p = qrows[p0:p1]
        if mp:
            Db, Ib = pair_pass(OK, OV, k, Qd[rows_p].contiguous())
        else:                                       # fewer rows than workers: this owner has none (empty CUDA grid)
            Db = torch.empty((0, k), dtype=torch.float32, device=dev)
            Ib = torch.empty((0, k), dtype=torch.int64, device=dev)
        if l2:
            Db = qn[rows_p].view(-1, 1) - Db
        torch.cuda.synchronize(dev)
        tm["pair"] = tm.get("pair", 0.0) + time.perf_counter() - tp
        sent_other = sum(nt * (b_ - a_) * k * 12 for w, (a_, b_) in enumerate(own) if other[w])
        sent_same = sum(nt * (b_ - a_) * k * 12 for w, (a_, b_) in enumerate(own) if w != RANK and not other[w])
        tm["bytes_cross_node"] = tm.get("bytes_cross_node", 0) + sent_other
        tm["bytes_same_node"] = tm.get("bytes_same_node", 0) + sent_same
        return Db, Ib, own

    def gather_rows(Db, Ib, own, qrows, Dout, Iout, k):
        """owners -> rank 0: rows qrows[own[w]] of (D, I) into the host arrays Dout / Iout (rank 0)"""
        prep_comm()
        if RANK == 0:
            Dout[qrows[own[0][0]:own[0][1]].cpu().numpy()] = Db.cpu().numpy()
            Iout[qrows[own[0][0]:own[0][1]].cpu().numpy()] = Ib.cpu().numpy()
            for g in range(1, W):
                mg = own[g][1] - own[g][0]
                if mg == 0:
                    continue
                Dg = recv_t((mg, k), torch.float32, g); Ig = recv_t((mg, k), torch.int64, g)
                rr = qrows[own[g][0]:own[g][1]].cpu().numpy()
                Dout[rr] = Dg.cpu().numpy(); Iout[rr] = Ig.cpu().numpy()
        elif own[RANK][1] > own[RANK][0]:
            send_t(Db, 0); send_t(Ib, 0)
            torch.cuda.synchronize(dev)

    def call_faissb(k):
        tm = {}
        barrier()
        tc = time.perf_counter()
        Dout = np.empty((nq, k), np.float32) if RANK == 0 else None
        Iout = np.empty((nq, k), np.int64) if RANK == 0 else None
        per_row = nt * k * 12 * 2 + nT * k * 12 * 2 // W + 1
        qc = a.qchunk or max(TR, int(0.25 * torch.cuda.mem_get_info(dev)[0]) // per_row // TR * TR)
        qc = rmin_int(qc)
        tm["qchunk"] = qc
        for q0 in range(0, nq, qc):
            q1 = min(nq, q0 + qc)
            rows = torch.arange(q0, q1, device=dev)
            tl = time.perf_counter()
            KL = torch.empty((nt, q1 - q0, k), dtype=torch.float32, device=dev)     # tile-major
            IL = torch.empty((nt, q1 - q0, k), dtype=torch.int64, device=dev)
            qq = Qd[q0:q1]
            torch.cuda.synchronize(dev)
            for j in range(nt):
                c0, c1 = j * TC, min(R1 - R0, (j + 1) * TC)
                bfknn(res, LOCAL, Xg[c0:c1], qq, k, KL[j], IL[j], l2)
            torch.cuda.synchronize(dev)
            if l2:
                qv = qn[q0:q1].view(1, -1, 1)
                Kl = KL - qv
                assert bool(torch.equal(Kl + qv, KL)) and bool(torch.equal(KL, KL.round())), "L2 keys"
                KL = -Kl
                del Kl
            tm["tile"] = tm.get("tile", 0.0) + time.perf_counter() - tl
            Db, Ib, own = exchange_pair(KL, IL, rows, k, tm, tile_major=True)
            del KL, IL
            tg = time.perf_counter()
            gather_rows(Db, Ib, own, rows, Dout, Iout, k)
            tm["gather"] = tm.get("gather", 0.0) + time.perf_counter() - tg
        tm["total"] = time.perf_counter() - tc
        return Dout, Iout, tm

    # ================================================================ single-GPU semantics: AnchorK's lists
    LAST_TIE = {}

    def call_anchorkb(k):
        tm = {}
        skip = bool(a.tie_skip > 0 and LAST_TIE.get(k, 0) >= a.tie_skip * nq)
        tm["first_pass_skipped"] = int(skip)
        if skip:                                    # nearly every row ties: its first-pass work would be thrown away
            fresh()
            barrier()
            tc = time.perf_counter()
            tm.update(phase1=0.0, gather1=0.0, merge=0.0, phase1_paths=None)
            prep_comm()
            Dout = np.empty((nq, k), np.float32) if RANK == 0 else None
            Iout = np.empty((nq, k), np.int64) if RANK == 0 else None
            tie_rows = torch.arange(nq, device=dev)
            n_tie = nq
            tb_ = time.perf_counter()
        else:
            k1 = k + 1
            fresh()
            barrier()
            tc = time.perf_counter()
            D1, I1 = ix.search(Q, k1)
            torch.cuda.synchronize(dev)
            tm["phase1"] = time.perf_counter() - tc
            ls = dict(getattr(ix, "last_stats", {}) or {})
            tm["phase1_paths"] = ls.get("rows_by_path")
            prep_comm()
            tg = time.perf_counter()
            Dl = torch.from_numpy(np.ascontiguousarray(D1)).to(dev)
            Il = torch.from_numpy(np.ascontiguousarray(I1)).to(dev)
            Il = torch.where(Il >= 0, Il + R0, Il)
            tie_rows = None
            Dout = Iout = None
            if RANK == 0:
                Ds, Is = [Dl], [Il]
                for r in range(1, W):
                    Ds.append(recv_t((nq, k1), torch.float32, r)); Is.append(recv_t((nq, k1), torch.int64, r))
                torch.cuda.synchronize(dev)
                tm["gather1"] = time.perf_counter() - tg
                tmg = time.perf_counter()
                Dc = torch.cat(Ds, 1); Ic = torch.cat(Is, 1)
                vals, pos = torch.sort(Dc, dim=1, descending=keep_max)
                top = vals[:, :k1]
                tie = (top[:, 1:] == top[:, :-1]).any(1)
                Dout = top[:, :k].cpu().numpy().copy()
                Iout = torch.gather(Ic, 1, pos[:, :k]).cpu().numpy().copy()
                tie_rows = torch.nonzero(tie).flatten()
                ntie = torch.tensor([len(tie_rows)], dtype=torch.int64, device=dev)
                torch.cuda.synchronize(dev)
                tm["merge"] = time.perf_counter() - tmg
            else:
                send_t(Dl, 0); send_t(Il, 0)
                torch.cuda.synchronize(dev)
                tm["gather1"] = time.perf_counter() - tg
                ntie = torch.zeros(1, dtype=torch.int64, device=dev)
            prep_comm()
            tb_ = time.perf_counter()
            if W > 1:
                dist.broadcast(ntie, 0)
            n_tie = int(ntie.item())
            if RANK != 0:
                tie_rows = torch.empty(n_tie, dtype=torch.int64, device=dev)
            if W > 1 and n_tie:
                dist.broadcast(tie_rows, 0)
            LAST_TIE[k] = n_tie
        torch.cuda.synchronize(dev)
        tm["bcast"] = time.perf_counter() - tb_
        tm["tie_rows"] = n_tie
        tm["rows_tdtr_ok"] = 0
        tm["rows_faiss_lists"] = 0
        tm["tdtr_stats"] = []
        if n_tie:
            per_row = nt * k * 12 * 4 + nT * k * 12 * 3 // W + 1
            free = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
            C = rmin_int(max(64, int(a.tie_budget * free) // per_row))
            if not use_tdtr and n_tie > C:     # FAISS lists: whole 512-row query tiles waste no padded rows
                C = (C // TR) * TR if C >= TR else (TR if C >= TR // 2 else C)
            if a.tie_chunk:
                C = a.tie_chunk
            tm["tie_chunk"] = C
            for c0 in range(0, n_tie, C):
                rows = tie_rows[c0:c0 + C]
                tl = time.perf_counter()
                tmaj = False
                if emu_l2_on(k):
                    tmaj = True
                    full = torch.nonzero(rows < nq_full if not part_ok else torch.ones(len(rows), dtype=torch.bool, device=dev)).flatten()
                    rest = torch.nonzero(rows >= nq_full).flatten() if not part_ok else full[:0]
                    KL = torch.empty((nt, len(rows), k), dtype=torch.float32, device=dev)
                    IL = torch.empty((nt, len(rows), k), dtype=torch.int64, device=dev)
                    if len(full):
                        Ke, Ie = lists_emu_l2(rows[full], k)
                        KL[:, full] = Ke; IL[:, full] = Ie
                        del Ke, Ie
                    if len(rest):
                        Ke, Ie = lists_faiss(rows[rest], k)
                        KL[:, rest] = Ke; IL[:, rest] = Ie
                        del Ke, Ie
                    tm["rows_emu_lists"] = tm.get("rows_emu_lists", 0) + len(full)
                    tm["rows_faiss_lists"] += len(rest)
                elif not use_tdtr:
                    KL, IL = lists_faiss(rows, k)
                    tmaj = True
                    tm["rows_faiss_lists"] += len(rows)
                else:
                    use_t = torch.ones(len(rows), dtype=torch.bool, device=dev) if part_ok else rows < nq_full
                    it = torch.nonzero(use_t).flatten()
                    KL = torch.empty((len(rows), nt * k), dtype=torch.float32, device=dev)
                    IL = torch.empty((len(rows), nt * k), dtype=torch.int64, device=dev)
                    okm = torch.zeros(len(rows), dtype=torch.bool, device=dev)
                    if len(it):
                        Kt, It_, okt, stt = lists_tdtr(rows[it], k)
                        KL[it], IL[it] = Kt, It_
                        okm[it] = okt
                        del Kt, It_
                        tm["tdtr_stats"].append({kk: v for kk, v in stt.items() if isinstance(v, (int, float))})
                    tm["rows_tdtr_ok"] += int(okm.sum())
                    fl = torch.nonzero(~okm).flatten()
                    if len(fl):
                        Kf, If_ = lists_faiss(rows[fl], k)
                        KL[fl] = Kf.permute(1, 0, 2).reshape(len(fl), nt * k)
                        IL[fl] = If_.permute(1, 0, 2).reshape(len(fl), nt * k)
                        tm["rows_faiss_lists"] += len(fl)
                        del Kf, If_
                torch.cuda.synchronize(dev)
                tm["lists"] = tm.get("lists", 0.0) + time.perf_counter() - tl
                Db, Ib, own = exchange_pair(KL, IL, rows, k, tm, tile_major=tmaj)
                del KL, IL
                tg2 = time.perf_counter()
                gather_rows(Db, Ib, own, rows, Dout, Iout, k)
                tm["gather2"] = tm.get("gather2", 0.0) + time.perf_counter() - tg2
        tm["total"] = time.perf_counter() - tc
        return Dout, Iout, tm

    # ================================================================ canonical arm
    def call_anchorkc(k):
        tm = {}
        fresh()
        barrier()
        tc = time.perf_counter()
        D1, I1 = ix.search(Q, k)
        torch.cuda.synchronize(dev)
        tm["phase1"] = time.perf_counter() - tc
        ls = dict(getattr(ix, "last_stats", {}) or {})
        tm["phase1_paths"] = ls.get("rows_by_path")
        tm["tie_rows"] = ls.get("tie_rows", 0)
        prep_comm()
        tg = time.perf_counter()
        Dl = torch.from_numpy(np.ascontiguousarray(D1)).to(dev)
        Il = torch.from_numpy(np.ascontiguousarray(I1)).to(dev)
        Il = torch.where(Il >= 0, Il + R0, Il)
        Dout = Iout = None
        if RANK == 0:
            Ds, Is = [Dl], [Il]
            for r in range(1, W):
                Ds.append(recv_t((nq, k), torch.float32, r)); Is.append(recv_t((nq, k), torch.int64, r))
            torch.cuda.synchronize(dev)
            tm["gather1"] = time.perf_counter() - tg
            tmg = time.perf_counter()
            # ranks hold ascending identifier ranges and every list is in (score, identifier) order, so a stable sort
            # on the score of the concatenation in rank order is the (score, identifier) order
            Dc = torch.cat(Ds, 1); Ic = torch.cat(Is, 1)
            vals, pos = torch.sort(Dc, dim=1, descending=keep_max, stable=True)
            Dout = vals[:, :k].cpu().numpy().copy()
            Iout = torch.gather(Ic, 1, pos[:, :k]).cpu().numpy().copy()
            torch.cuda.synchronize(dev)
            tm["merge"] = time.perf_counter() - tmg
        else:
            send_t(Dl, 0); send_t(Il, 0)
            torch.cuda.synchronize(dev)
            tm["gather1"] = time.perf_counter() - tg
        tm["total"] = time.perf_counter() - tc
        return Dout, Iout, tm

    # ================================================================ single-GPU FAISS (smoke)
    def call_single(k):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        D, I = ix.search(Q, k)
        return D, I, {"total": time.perf_counter() - t0}

    # ================================================================ timed loop
    warm = a.warm if a.warm >= 0 else (8 if a.role in ("anchork", "anchorkb", "anchorkc") else 1)
    if a.bdir:
        os.makedirs(a.bdir, exist_ok=True)
    if a.refdir and RANK == 0:
        os.makedirs(a.refdir, exist_ok=True)
    NUMK = ("t_local", "t_wait", "t_merge", "t_total", "t_comm", "phase1", "gather1", "merge", "bcast", "lists",
            "pack", "wait", "wire", "pair", "gather2", "gather", "tile", "total")
    for k in ks:
        tk0 = time.time()
        WARMPHASE[0] = True
        for _ in range(warm):
            if a.role in ("ref", "anchork"):
                call_a(k)
            elif a.role == "faissb":
                call_faissb(k)
            elif a.role == "anchorkb":
                call_anchorkb(k)
            elif a.role == "anchorkc":
                call_anchorkc(k)
            else:
                call_single(k)
        WARMPHASE[0] = False
        recs, ranks_t, first = [], [], None
        cmps = {"R": [], "oldR": [], "b1node": [], "single": [], "faissb": [], "shards": [], "repeat": [], "oldb": []}
        Rref = None
        if RANK == 0 and a.refdir and not (a.role == "ref" and a.save_ref):
            f = os.path.join(a.refdir, f"k{k}.npz")
            if os.path.exists(f):
                z = np.load(f); Rref = {kk: z[kk] for kk in z.files}
        for rep in range(a.reps):
            if a.role in ("ref", "anchork"):
                res_, rec = call_a(k)
                if RANK == 0:
                    Dm, Im, Dall, Iall = res_
            else:
                fn = {"faissb": call_faissb, "anchorkb": call_anchorkb, "anchorkc": call_anchorkc, "single": call_single}[a.role]
                Dm, Im, rec = fn(k)
            # per-rank timings of this call (every rank's numeric fields)
            mine = {kk: (float(v) if isinstance(v, (int, float)) else v) for kk, v in rec.items()
                    if kk in NUMK or kk in ("tie_rows", "rows_tdtr_ok", "rows_faiss_lists", "rows_emu_lists", "first_pass_skipped",
                                            "tie_chunk", "qchunk",
                                            "bytes_cross_node", "bytes_same_node", "phase1_paths", "tdtr_stats")}
            allr = gather_obj(mine)
            if RANK != 0:
                continue
            rec_all = {"rank0": rec if a.role in ("ref", "anchork") else None, "per_rank": allr}
            recs.append(rec_all)
            if first is None:
                first = (Dm.copy(), Im.copy())
            else:
                cmps["repeat"].append(int(same_rows(Dm, Im, first[0], first[1]).sum()))
            if Rref is not None:
                cmps["R"].append(int(same_rows(Dm, Im, Rref["D"], Rref["I"]).sum()))
                if a.role == "anchork":
                    cmps["shards"].append([int(same_rows(Dall[s], Iall[s], Rref["Dall"][s], Rref["Iall"][s]).sum())
                                           for s in range(W)])
            if a.oldref:
                c_ = cmp_file(Dm, Im, os.path.join(a.oldref, f"k{k}.npz"))
                cmps["oldR"].append(c_)
            if a.oldb and a.role in ("faissb", "anchorkb", "anchorkc"):       # stored bytes of an earlier run
                cmps["oldb"].append(cmp_file(Dm, Im, os.path.join(a.oldb, f"faissb_k{k}.npz")))
            if a.role in ("faissb", "anchorkb", "anchorkc", "single"):
                cmps["b1node"].append(cmp_file(Dm, Im, os.path.join(a.ref_b, f"tileb_k{k}.npz") if a.ref_b else ""))
                cmps["single"].append(cmp_file(Dm, Im, os.path.join(a.ref_single, f"single_um_k{k}_all.npz")
                                               if a.ref_single else ""))
                if a.role != "faissb" and a.bdir:
                    cmps["faissb"].append(cmp_file(Dm, Im, os.path.join(a.bdir, f"faissb_k{k}.npz")))
            log(f"k={k} rep {rep}: {_summ(a.role, rec_all, W)}; ==R {cmps['R'][-1] if cmps['R'] else None} "
                f"==b1 {_bi(cmps['b1node'])} ==single {_bi(cmps['single'])} ==faissb {_bi(cmps['faissb'])}")
        tstate = gather_obj(anchork_state()) if tfmod is not None else None
        if RANK != 0:
            continue
        D0, I0 = first
        if a.role == "ref" and a.save_ref:
            np.savez(os.path.join(a.refdir, f"k{k}.npz"), D=D0, I=I0, Dall=Dall, Iall=Iall)
        if a.role in ("faissb", "anchorkb", "anchorkc", "single") and a.bdir:
            np.savez(os.path.join(a.bdir, (f"single_um_k{k}_all" if a.role == "single" else f"{a.role}_k{k}") + ".npz"),
                     D=D0, I=I0)
        cell = {"k": k, "rows": nq, "reps": a.reps, "warm_calls": warm, "wall_s_cell": time.time() - tk0,
                "repeat_rows_identical_to_first": cmps["repeat"]}
        if a.role in ("ref", "anchork"):
            tot = [r["rank0"]["t_total"] for r in recs]
            loc = [max(r["rank0"]["t_local_rank"].values()) for r in recs]
            com = [r["rank0"]["t_comm"] for r in recs]
            cell.update(e2e=tstats(tot), local_compute_max_rank=tstats(loc), comm_critical=tstats(com),
                        merge=tstats([r["rank0"]["t_merge"] for r in recs]),
                        comm_share_of_e2e=float(np.median(com) / np.median(tot)),
                        per_rank_local_median_s={rr: float(np.median([r["rank0"]["t_local_rank"][rr] for r in recs]))
                                                 for rr in recs[0]["rank0"]["t_local_rank"]},
                        bytes_to_rank0_per_call=int((W - 1) * nq * k * 12),
                        bytes_cross_node_per_call=int(sum(1 for g in range(1, W) if hosts[g] != hosts[0]) * nq * k * 12))
            if a.role == "anchork":
                st = {kk: v for kk, v in (ix.last_stats or {}).items() if isinstance(v, (int, float, str, dict))
                      and (not isinstance(v, dict) or len(v) <= 16)}
                cell["anchork_last_stats_rank0"] = st
        else:
            def mx(key):
                return [max(float(pr.get(key, 0.0) or 0.0) for pr in r["per_rank"]) for r in recs]
            cell["e2e"] = tstats([r["per_rank"][0]["total"] for r in recs])
            for key in ("phase1", "gather1", "merge", "bcast", "lists", "pack", "wait", "wire", "pair", "gather2",
                        "gather", "tile"):
                if any(key in pr for r in recs for pr in r["per_rank"]):
                    cell[key + "_max_rank"] = tstats(mx(key))
            if a.role == "anchorkc":            # keys against faissb's bytes (identifiers may differ on ties)
                for nm_, fz in (("faissb", os.path.join(a.bdir, f"faissb_k{k}.npz") if a.bdir else ""),
                                ("oldb", os.path.join(a.oldb, f"faissb_k{k}.npz") if a.oldb else "")):
                    if fz and os.path.exists(fz):
                        zb = np.load(fz)
                        same = (D0 == zb["D"]).all(1)
                        cell[f"keys_equal_{nm_}_rows"] = int(same.sum())
                        cell[f"keys_equal_{nm_}_file"] = fz
                        cell[f"ids_equal_{nm_}_rows"] = int((I0 == zb["I"]).all(1).sum())
                eq_ = D0[:, 1:] == D0[:, :-1]
                asc_ = (~eq_) | (I0[:, 1:] > I0[:, :-1])
                cell["order_ok_rows"] = int((asc_.all(1) & ((D0[:, 1:] <= D0[:, :-1]) if keep_max else (D0[:, 1:] >= D0[:, :-1])).all(1)).sum())
            for key in ("tie_rows", "qchunk", "tie_chunk"):
                if key in recs[0]["per_rank"][0]:
                    cell[key] = [r["per_rank"][0].get(key) for r in recs]
            if a.role == "anchorkb":
                cell["rows_tdtr_ok_sum_over_ranks"] = [sum(pr.get("rows_tdtr_ok", 0) for pr in r["per_rank"]) for r in recs]
                cell["rows_faiss_lists_sum_over_ranks"] = [sum(pr.get("rows_faiss_lists", 0) for pr in r["per_rank"])
                                                           for r in recs]
                cell["phase1_paths_rank"] = [pr.get("phase1_paths") for pr in recs[-1]["per_rank"]]
                cell["fixed_rows"] = [nq - t for t in cell["tie_rows"]]
            if a.role in ("faissb", "anchorkb"):     # (not anchorkc: its wire is gather1 only)
                cell["bytes_cross_node_per_call"] = float(np.median([sum(pr.get("bytes_cross_node", 0) for pr in r["per_rank"])
                                                                     for r in recs]))
                cell["bytes_same_node_per_call"] = float(np.median([sum(pr.get("bytes_same_node", 0) for pr in r["per_rank"])
                                                                    for r in recs]))
                comm = [mx("wire")[i] + mx("gather1" if a.role == "anchorkb" else "gather")[i] + mx("gather2")[i] +
                        mx("bcast")[i] for i in range(len(recs))]
                cell["comm_wire_gather_bcast"] = tstats(comm)
                cell["comm_share_of_e2e"] = float(np.median(comm) / cell["e2e"]["median_s"])
        for key, v in cmps.items():
            if key == "repeat":
                continue
            if v and all(x is not None for x in v):
                if isinstance(v[0], dict):
                    cell[f"vs_{key}_min"] = min(x["byte_identical"] for x in v)
                    cell[f"vs_{key}_all"] = [x["byte_identical"] for x in v]          # every call
                    cell[f"vs_{key}_rows"] = v[0]["rows"]
                    cell[f"vs_{key}_file"] = v[0]["file"]
                elif isinstance(v[0], list):
                    cell["shard_rows_identical_to_R_min"] = [min(x[s] for x in v) for s in range(W)]
                else:
                    cell[f"vs_{key}_min"] = min(v)
                    cell[f"vs_{key}"] = v
        cell["rows_tied_in_topk"] = int((D0[:, 1:] == D0[:, :-1]).any(1).sum())
        if tstate is not None:
            cell["anchork_rank_state"] = tstate
        cell["calls"] = recs
        out["cells"].append(cell)
        out["mem_after_rank0"] = mem(dev)
        log(f"CELL k={k}: e2e median {cell['e2e']['median_s']:.3f} s; " +
            ", ".join(f"{kk}={cell[kk]}" for kk in cell if kk.startswith("vs_") and kk.endswith("_min")) +
            (f"; shards {cell.get('shard_rows_identical_to_R_min')}" if a.role == "anchork" else "") +
            (f"; tie rows {cell.get('tie_rows')}" if a.role == "anchorkb" else ""))
        util.jdump(OUT, out)
    if RANK == 0:
        out["smi_after_rank0"] = smi()
        util.jdump(OUT, out)
        print("wrote", OUT, flush=True)
    if W > 1:
        dist.barrier()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)   # FAISS + NCCL teardown segfaults at interpreter exit after all results are written


class TiledRef:
    """FAISS's answer for one shard computed by FAISS's own program run column tile by column tile: bfKnn with each
    column tile alone as the index (the call's 512-row query tiles, the last one partial as in FAISS's call of nq
    rows), then incrementIndex + BlockSelectPair from tieemu (verbatim FAISS 1.8.0 headers). The faissb construction
    applied to one shard; used where FAISS's own call needs more temporary memory than the GPU has left."""

    def __init__(self, X, res, devno, dev, l2, TR, TC):
        self.X, self.res, self.devno, self.dev, self.l2, self.TR, self.TC = X, res, devno, dev, l2, TR, TC
        self.pair = util.load_anchork()._tdtr.pair_pass
        self.stub = types.SimpleNamespace(X32=torch.zeros((1, X.shape[1]), dtype=torch.float32, device=dev))

    def search(self, Q, k):
        N, d = self.X.shape
        TR, TC = self.TR, self.TC
        nT = -(-N // TC)
        Qd = torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float32)).to(self.dev)
        nq = len(Qd)
        D = np.empty((nq, k), np.float32)
        I = np.empty((nq, k), np.int64)
        per_row = nT * k * 12 * 2 + k * 12
        for a0 in range(0, nq, TR):
            qt = Qd[a0:a0 + TR].contiguous()
            h = len(qt)
            free = torch.cuda.mem_get_info(self.dev)[0] + torch.cuda.memory_reserved(self.dev) \
                - torch.cuda.memory_allocated(self.dev)
            sub = max(1, min(h, int(0.5 * free - (3 << 29)) // per_row))
            Dt = torch.empty((h, k), dtype=torch.float32, device=self.dev)
            It = torch.empty((h, k), dtype=torch.int64, device=self.dev)
            for s0 in range(0, h, sub):
                s1 = min(h, s0 + sub)
                OK = torch.empty((s1 - s0, nT * k), dtype=torch.float32, device=self.dev)
                OV = torch.empty((s1 - s0, nT * k), dtype=torch.int64, device=self.dev)
                for t in range(nT):
                    c0, c1 = t * TC, min(N, (t + 1) * TC)
                    torch.cuda.synchronize(self.dev)
                    bfknn(self.res, self.devno, self.X[c0:c1], qt, k, Dt, It, self.l2)
                    torch.cuda.synchronize(self.dev)
                    OK[:, t * k:(t + 1) * k] = Dt[s0:s1]
                    OV[:, t * k:(t + 1) * k] = It[s0:s1]
                Db, Ib = self.pair(self.stub, OK, OV, k, TC, nT, qt[s0:s1].contiguous())
                torch.cuda.synchronize(self.dev)
                D[a0 + s0:a0 + s1] = Db.cpu().numpy()
                I[a0 + s0:a0 + s1] = Ib.cpu().numpy()
                del OK, OV, Db, Ib
            del Dt, It
        return D, I


def _bi(v):
    return v[-1]["byte_identical"] if v and v[-1] else None


def _summ(role, r, W):
    if role in ("ref", "anchork"):
        x = r["rank0"]
        return (f"{x['t_total']*1e3:.0f} ms (local max {max(x['t_local_rank'].values())*1e3:.0f}, comm "
                f"{x['t_comm']*1e3:.1f}, merge {x['t_merge']*1e3:.1f})")
    p0 = r["per_rank"][0]
    keys = ("phase1", "gather1", "merge", "bcast", "lists", "wire", "pair", "gather2", "tile", "gather")
    parts = ", ".join(f"{kk} {max(float(pr.get(kk, 0) or 0) for pr in r['per_rank'])*1e3:.0f}" for kk in keys
                      if any(kk in pr for pr in r["per_rank"]))
    extra = f"; tie rows {p0.get('tie_rows')}" if "tie_rows" in p0 else ""
    return f"{p0['total']*1e3:.0f} ms ({parts}){extra}"


if __name__ == "__main__":
    main()
