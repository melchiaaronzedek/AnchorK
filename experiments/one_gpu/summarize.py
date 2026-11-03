"""Tables of the one-GPU role runs: RUNS/*/<role>.json -> RESULTS/one_gpu/summary.json and tables.md.

  python summarize.py [--runs DIR]        (default RUNS = $ANCHORK_RESULTS/one_gpu/runs)

Ratio = FAISS median / method median of the same cell (same job, same GPU, fresh process per role); 95% interval by
bootstrap over the 7 timed calls of each side (10,000 resamples)."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import paths, util  # noqa: E402

ROLES = ["faiss", "anchork_s1", "anchork_s2", "anchork", "anchork_canon"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(paths.RESULTS, "one_gpu", "runs"))
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.runs, "*"))):
        recs = {r: json.load(open(os.path.join(d, f"{r}.json"))) for r in ROLES if os.path.exists(os.path.join(d, f"{r}.json"))}
        if "faiss" not in recs:
            continue
        a0 = recs["faiss"]["args"]
        for k in sorted({int(x) for x in recs["faiss"]["cells"]}):
            fc = recs["faiss"]["cells"].get(str(k), {})
            if fc.get("status") != "ok":
                continue
            row = {"run": os.path.basename(d), "data": a0["data"], "metric": a0["metric"], "n": a0["n"], "nq": a0["nq"],
                   "qoff": a0["qoff"], "k": k, "faiss_ms": fc["median_ms"]}
            for r in ROLES[1:]:
                c = (recs.get(r) or {}).get("cells", {}).get(str(k))
                if not c or c.get("status") != "ok":
                    row[r] = {"status": "missing" if not c else "error"}
                    continue
                x, ci = util.ratio_ci(fc["times_ms"], c["times_ms"])
                e = {"ms": c["median_ms"], "ci_ms": c["ci95_ms"], "x_faiss": x, "x_ci": ci,
                     "contract_ok": c.get("contract_ok"), "calls": len(c["times_ms"])}
                if c["checks"] and "vs_faiss" in c["checks"][0]:
                    e["faiss_byte_calls"] = sum(ch["vs_faiss"]["byte_exact"] for ch in c["checks"])
                if c["checks"] and "vs_canon" in c["checks"][0]:
                    e["canon_calls"] = sum(ch["vs_canon"]["byte_exact"] for ch in c["checks"])
                row[r] = e
            rows.append(row)
    util.jdump(paths.results("one_gpu", "summary.json"), {"rows": rows})
    L = ["| data | N | nq | K | FAISS ms | stage 1 | stage 2 | AnchorK | AnchorK canonical |", "|" + "---|" * 9]

    def f(e):
        if not isinstance(e, dict) or "ms" not in e:
            return (e or {}).get("status", "-") if isinstance(e, dict) else "-"
        tag = "" if e.get("contract_ok") in (True, None) else " FAIL"
        return f"{e['ms']:.2f} ({e['x_faiss']:.2f}x){tag}"
    for r in rows:
        L.append(f"| {r['data']} {r['metric']} | {r['n'] / 1e6:g}M | {r['nq']} (off {r['qoff']}) | {r['k']} | "
                 f"{r['faiss_ms']:.2f} | {f(r.get('anchork_s1'))} | {f(r.get('anchork_s2'))} | {f(r.get('anchork'))} | "
                 f"{f(r.get('anchork_canon'))} |")
    open(paths.results("one_gpu", "tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
