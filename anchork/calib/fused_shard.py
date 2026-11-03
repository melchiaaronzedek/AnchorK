"""Build-time probe of every fused-kernel configuration a shard can launch (fused_probe_b.probe_fused_b at the
shard's padded dimension, operand layout and block widths). The verdict is cached per (GPU, DP, layout, block
widths, kernel configuration set, library versions) within the process.
"""
import time

from . import fused_calib as FC
from . import fused_probe_b as FPB

_CACHE = {}


def probe_fused_shard(mod, shard):
    import torch
    import triton
    fk = mod._fk
    t0 = time.perf_counter()
    xsrc = getattr(shard, "xsrc", None)
    xf32 = bool(xsrc is not None and xsrc.dtype == torch.float32)
    bns = tuple(b for b in FC.block_widths(mod, shard.N) if b >= 16)
    key = (torch.cuda.get_device_name(shard.dev), shard.DP, xf32, bns, fk.NSUB, fk.SUB_MIN, len(fk.FA_TMA_CONFIGS),
           torch.__version__, triton.__version__)
    if key in _CACHE:
        return dict(_CACHE[key], cached=True, seconds=0.0)
    with torch.cuda.device(shard.dev):
        P = FPB.BProbe(str(shard.dev), fk=fk)
        r = FPB.probe_fused_b(DPS=(shard.DP,), BNS=bns, xf32=(xf32,), shapes=((256, 32768),), nsfn=fk.nsub_for, P=P,
                              log=lambda *a: None)
    out = {"PASS": r["PASS"], "DP": shard.DP, "xf32": xf32, "block_widths": list(bns),
           "sub_widths": sorted({b // fk.nsub_for(b) for b in bns}), "cells": r["summary"]["cells"],
           "pass": r["summary"]["pass"], "by_kernel": r["summary"]["by_kernel"],
           "skipped": r["summary"]["skipped_configs_out_of_resources"], "seconds": time.perf_counter() - t0,
           "cached": False}
    _CACHE[key] = out
    return out
