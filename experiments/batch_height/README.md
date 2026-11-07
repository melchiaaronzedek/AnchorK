# Batch height (premise H3)

Tests the premise (H3) of the selection proof on FAISS itself: a row's routing does not depend on the batch height or on
the row's position in the batch. Reported in the paper's decomposition-invariant selection section.

    bash run.sh       # one GPU, about 10 minutes, Deep 10M, DataComp 12.8M, BIGANN 10M

`recorded/` holds the runs behind the paper, with the files split as `<data>.large.json` and `<data>.small.json`.

What to check: every `large` count equals the row count, except `h1_rows_equal_of_64` on real-valued data. In `small`,
`bits_equal` and `ids_equal` equal `rows` for heights of 3 and up on every collection and for all heights on BIGANN. On
real-valued data, one-row calls (and two-row calls on DataComp) change score bits by under 6e-7; identifiers then change in
a few rows at K=100 only because keys did. That is why the reference call height is pinned to at least three rows and why
AnchorK pads its list calls to a verified height.

This is a test on sampled rows, not a proof of (H3). Only rows with equal keys can reveal a routing change, so
`rows_with_equal_keys` is printed for each K. Internally FAISS tiles queries at 512 rows, so calls above 512 rows also run
512-row batches.
