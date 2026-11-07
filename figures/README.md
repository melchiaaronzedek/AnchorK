# Figures

Each script reads result files under `$ANCHORK_RESULTS` (default `../results`) and writes PDF/PNG to
`$ANCHORK_FIGURES` (default `figures/out/`). Run from this directory: `python make_<name>.py`.

| script | paper figure | inputs (produced by) |
|---|---|---|
| make_cases.py | Fig. 1, equal scores, different order | `results/cases/` (hand-picked case record, see REPRODUCE.md) |
| make_pipeline.py | Fig. 2, the pipeline | none |
| make_kernels.py | Fig. 3, fused scan, certified cut, tile lists (schematic) | none |
| make_ladder.py | Fig. 4, per-call time as each kernel is added | `results/one_gpu/summary.json` (experiments/one_gpu/run_ladder.sh) |
