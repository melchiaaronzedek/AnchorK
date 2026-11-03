# Figures

Each script reads result files under `$ANCHORK_RESULTS` (default `../results`) and writes PDF/PNG to
`$ANCHORK_FIGURES` (default `figures/out/`). Run from this directory: `python make_<name>.py`.

| script | paper figure | inputs (produced by) |
|---|---|---|
| make_cases.py | Fig. 1, two correct searches that disagree | `results/cases/` (hand-picked case record, see REPRODUCE.md) |
| make_pipeline.py | pipeline diagram | none |
| make_reproducibility.py | speed vs reproducibility (one GPU) | `results/native/` (experiments/one_gpu/native_grid.sh) |
| make_ladder.py | kernel ladder | `results/one_gpu/summary.json` (experiments/one_gpu/run_ladder.sh) |
| make_dedup.py | DataComp deduplication, 1-4 GPUs | `results/dedup/` (experiments/dedup) |
| make_food.py | Food-101 flips | `results/food101_selfjoin/` (experiments/food101/run.sh) |
| make_breakeven.py | break-even of start-up cost | `results/startup/` (experiments/startup/cold_grid.sh) |
| make_scaling.py | replica scaling in one node | `results/scaling/` (experiments/scaling/scale.sh) |
