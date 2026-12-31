# How rounding affects five table entries

The text logs round timings to milliseconds. The calculations below use the recorded values before that rounding step.

## Table VI

The job logs under results/anchork_v2/multinode/logs print e2e medians to three decimals. The adjacent role JSON files retain all seven timed calls in cells[].e2e.all_s. The extractor checks their median against median_s and verifies the original harness hash. For each role take the middle of the three job medians. Table III specifies ratios of unrounded medians.

| Layout and K | Role | Jobs in order | Text log medians (s) | Full precision middle (s) |
|---|---|---|---|---|
| Deep 3×4, 10 | ref | 306398, 306403, 306405 | 7.664, 7.651, 7.626 | 7.65112341940403 |
| Deep 3×4, 10 | twinb_v2 | same | 0.705, 0.619, 0.778 | 0.7048251181840897 |
| Deep canonical 1×8, 10 | faissb | 307329, 307330, 307331 | 12.236, 12.028, 12.125 | 12.124791097827256 |
| Deep canonical 1×8, 100 | faissb | same | 15.218, 15.442, 15.391 | 15.39072640798986 |
| Deep canonical 1×8, 100 | twinc_v2 | same | 0.724, 0.722, 0.758 | 0.7241608817130327 |

- Sharded FAISS divided by compatible AnchorK gives 10.8553501×, hence **10.86×**. The log ratio 7.651 / 0.705 gives 10.85×.
- Matched FAISS takes **12.12 s**. Half-up rounding of the intermediate 12.125 gives 12.13.
- Matched FAISS divided by canonical AnchorK gives 21.2531867×, hence **21.25×**. The log ratio 15.391 / 0.724 gives 21.26×.

The intermediate rounded examples illustrate why the replay uses full precision.

## Table VII

Job 304607 recorded the 2,048-row probe under results/anchork_v2/r4/runs/stale9_tierep_304607/datacomp_n12800000_q10000_k100/v2.json, call_stats[0].tdtr_probe[0], lines 452–453. The job summary gives the whole call time. Use the structured probe to isolate rebuilding. In twinflat/__init__.py each path retains its minimum over two synchronized trials.

- Batched time 0.11871562711894512 s rounds to **119 ms**.
- FAISS rebuilding time 0.7084797287825495 s rounds to **708 ms**.
- Dividing the recorded seconds gives 5.96787252×, hence **5.97×**.
