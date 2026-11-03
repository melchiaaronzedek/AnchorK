"""CPU checks that need no GPU and no data: the package imports, the probe add-on is installed into calibrate(),
the bound helpers evaluate, and the accumulation-probe verdict accepts an exact accumulator.

  python tests/test_cpu.py
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))


def main():
    import anchork
    assert anchork.calibrate.__module__.endswith("calib.addon"), anchork.calibrate.__module__
    assert anchork.SHAPE_PROBE.__module__.endswith("calib.shape_probe")
    from anchork.theory import bounds as tb
    b = tb.budget(96)
    assert 0 < tb.min_eps_topk(b, 1.0) < tb.EPS_TOPK
    from anchork.calib import a1probe
    T, ex = a1probe.build_tests(128, "fp16", 4)
    outs = np.array([float(e[0]) for e in ex])                 # an exact accumulator passes the verdict
    v = a1probe.verdict(T, outs, "fp32", ex)
    assert v["PASS"], v["fail_reasons"]
    print("CPU checks passed")


if __name__ == "__main__":
    main()
