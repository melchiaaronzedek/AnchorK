"""Multi-GPU table: per K, median seconds per call of AnchorK (single-GPU semantics, anchorkb), FAISS's per-tile
lists (faissb, the matched baseline), sharded FAISS (ref) and sharded AnchorK, with the byte checks of every timed call.

  python summarize.py TAG [TAG ...]        reads $ANCHORK_RESULTS/two_node/<TAG>_<role>[_k1000].json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import paths, util  # noqa: E402

for tag in sys.argv[1:]:
    R = {}
    for role in ("ref", "anchork", "faissb", "anchorkb"):
        for sfx in ("", "_k1000"):
            p = os.path.join(paths.RESULTS, "two_node", f"{tag}_{role}{sfx}.json")
            if os.path.exists(p):
                R.setdefault(role, {}).update({c["k"]: c for c in json.load(open(p))["cells"]})
    print(f"## {tag}")
    print("| K | AnchorK (1-GPU bytes) s | matched FAISS s | sharded FAISS s | sharded AnchorK s | speed-up vs matched [CI] | checks |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(set().union(*[set(v) for v in R.values()]) if R else []):
        def med(role):
            c = R.get(role, {}).get(k)
            return c["e2e"]["median_s"] if c else float("nan")
        sp = ""
        if k in R.get("anchorkb", {}) and k in R.get("faissb", {}):
            x, ci = util.ratio_ci(R["faissb"][k]["e2e"]["all_s"], R["anchorkb"][k]["e2e"]["all_s"])
            sp = f"{x:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
        chk = {r: {kk: v for kk, v in R[r][k].items() if kk.startswith("vs_") and kk.endswith("_min")}
               for r in ("anchork", "anchorkb") if k in R.get(r, {})}
        print(f"| {k} | {med('anchorkb'):.2f} | {med('faissb'):.2f} | {med('ref'):.2f} | {med('anchork'):.2f} | {sp} | {chk} |")
    for arm in ("anchorkb_u", "anchorkc"):
        p = os.path.join(paths.RESULTS, "two_node", f"{tag}_{arm}.json")
        if os.path.exists(p):
            print(f"{arm}:")
            for c in json.load(open(p))["cells"]:
                chk = {kk: v for kk, v in c.items() if kk in ("vs_oldb_min", "keys_equal_faissb_rows", "order_ok_rows")}
                print(f"  K = {c['k']}: {c['e2e']['median_s']:.2f} s {chk}")
