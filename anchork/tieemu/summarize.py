"""Tables for results/tie_emulation/SUMMARY.md from the JSON files there (validation, profiling, E1 integration)."""
import glob
import json
import os

R = os.path.join(os.getenv("ANCHORK_RESULTS", "results"), "tie_emulation")


def validation():
    rows = []
    for f in sorted(glob.glob(f"{R}/validate_*.json")):
        d = json.load(open(f))
        name = os.path.basename(f)[9:-5]
        if name in ("smoke", "deep_quick_v2", "deep_quick_v3"):
            continue
        cfgs = 0; bad_cfgs = 0; rows_checked = 0; rows_bad = 0; ns = set(); ks = set(); modes = set(); tiles = set()
        fma = []
        for r in d["runs"]:
            ns.add(r["n"]); ks.add(r["k"]); tiles.add(r["n_tiles"])
            for m in ("emu", "emu32", "ref", "lazy", "noskip", "sgemm_ragged", "chain_ragged", "faiss_ragged"):
                if m in r:
                    modes.add(m); cfgs += 1
                    rows_checked += r[m]["rows"]; rows_bad += r[m]["rows_mismatch"]
                    bad_cfgs += r[m]["rows_mismatch"] > 0
                    if "fma_per_row" in r[m]:
                        fma.append((r["n"], r["k"], r[m]["fma_per_row"]))
        rows.append((name, d.get("dataset"), sorted(ns), sorted(ks), sorted(modes), sorted(tiles), cfgs, bad_cfgs,
                     rows_checked, rows_bad))
    return rows


def integration():
    out = []
    for f in sorted(glob.glob(f"{R}/integration_*.json")):
        d = json.load(open(f))
        by = {}
        for r in d["runs"]:
            by[(r["k"], r["mode"])] = r
        for k in sorted({k for k, _ in by}):
            off, auto, on = by.get((k, "off")), by.get((k, "auto")), by.get((k, "on"))
            out.append((os.path.basename(f)[12:-5], d.get("dataset"), d["n"], d["nq"], k,
                        off and off["faiss_s"], off and off["twinflat_s"], auto and auto["twinflat_s"],
                        on and on["twinflat_s"], off and off["delegated_rows"],
                        auto and auto.get("emulated_rows"), all(x["identical"] for x in (off, auto, on) if x)))
    return out


def main():
    print("## Validation (every row, D bits and I vs FAISS GPU fp32)\n")
    print("| file | dataset | N | k | modes | column tiles | configs | configs with mismatches | rows checked | rows mismatched |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (name, ds, ns, ks, modes, tiles, cfgs, bad, rc, rb) in validation():
        print(f"| {name} | {ds} | {', '.join(f'{n:,}' for n in ns)} | {','.join(map(str, ks))} | {','.join(modes)} | "
              f"{','.join(map(str, tiles))} | {cfgs} | {bad} | {rc:,} | {rb:,} |")
    print("\n## TwinFlat byte-identical mode with TieEmu (E1 configs, 1 GPU)\n")
    print("| run | dataset | N | nq | k | FAISS ms | TwinFlat (FAISS for tie rows) ms | TwinFlat EMULATE=auto ms | "
          "TwinFlat EMULATE=on ms | tie rows | rows emulated (auto) | all bit-identical |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in integration():
        tag, ds, n, nq, k, tf, toff, tauto, ton, dele, emu, ok = r
        f = lambda t: f"{t*1e3:.0f} (x{tf/t:.2f})" if t else ""  # noqa: E731
        print(f"| {tag} | {ds} | {n:,} | {nq:,} | {k} | {tf*1e3:.0f} | {f(toff)} | {f(tauto)} | {f(ton)} | {dele} | "
              f"{emu} | {ok} |")


if __name__ == "__main__":
    main()
