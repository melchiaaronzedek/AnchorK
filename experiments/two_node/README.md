# Across GPUs and nodes (Deep1B, BIGANN 1B, DataComp 12.8M)

Produces the search-time table: 10^4 queries, K = 10 / 100 / 1000, Deep1B on 1 x 8, 2 x 4 and 3 x 4, BIGANN 1B on 2 x 4,
and the DataComp 12.8M check on 1 x 8. Roles: `ref` (sharded FAISS), `anchork` (sharded AnchorK, compared with ref),
`faissb` (FAISS's per-tile lists merged as AnchorK merges them, the matched baseline), `anchorkb` (AnchorK with
single-GPU bytes, compared with faissb).

    LAUNCH="<launcher starting one process per GPU with RANK, WORLD_SIZE, LOCAL_RANK>"
    LAUNCH=... DS=deep N=1000000000 LAYOUT=2x4 bash run_two_node.sh       # likewise LAYOUT=1x8, LAYOUT=3x4
    LAUNCH=... DS=bigann N=1000000000 LAYOUT=2x4 bash run_two_node.sh
    LAUNCH=... DS=datacomp N=12800000 LAYOUT=1x8 ROLES="faissb anchorkb" bash run_two_node.sh
    python summarize.py deep_2x4 bigann_2x4 datacomp_1x8

The script applies the settings of the paper's numbers. faissb and anchorkb run K <= 100 and K = 1000 as two fresh sets
of processes:

| dataset | K | faissb | anchorkb | `BF_ROTATE_GPUS` |
|---|---|---|---|---|
| Deep1B | <= 100 | | | 0 |
| Deep1B | 1000 | `--qchunk 2048` | | 1 on 1 x 8, otherwise 0 |
| BIGANN 1B | <= 100 | | `--l2_emu 1 --tie_skip 0.9` | 1 |
| BIGANN 1B | 1000 | `--qchunk 2048` | `--l2_emu 2 --tie_skip 0.9 --tie_chunk 1024` | 1 |
| DataComp | <= 100 | | | 0 |
| DataComp | 1000 | | `--tie_skip 0.9` | 0 |

Deep1B K = 1000 uses the same settings on 1 x 8, 2 x 4 and 3 x 4: matched FAISS at 2,048 rows per call, AnchorK defaults.

- `--qchunk R`: faissb's query rows per call (a multiple of 512; default sized from the free memory).
- `--l2_emu`: tied rows' per-tile lists from the library's TieEmu-L2 where it verified the emulator for this K (1: and
  chose it; 2: also where it timed FAISS faster on a small sample), otherwise FAISS's lists.
- `--tie_chunk R`: anchorkb's rows per tie-list call (default sized from the free memory, `--tie_budget`).
- `--tie_skip F`: once a call at this K had at least the fraction F of tied rows, later calls skip the first pass and
  rebuild the lists of every row. Warm calls set it, so with warm calls the timed calls run this way.
- `BF_ROTATE_GPUS=1`: each process lists its own GPU first (`CUDA_VISIBLE_DEVICES` must list the node's GPUs and
  `LOCAL_RANK` selects the entry), so that no shard runs short of memory on the node's first listed GPU.

## Unequal shares and the canonical arm

`--tile_split W0,...,W_{N-1}` gives each rank a contiguous tile range in these proportions. Set `SPLIT` and add the role
`anchorkb_u`: it writes `<TAG>_anchorkb_u.json` and bytes to `bytes_u`, and `vs_oldb_min` compares every timed call with
the equal-share faissb bytes of the same TAG, so run faissb first. Role `anchorkc` is the canonical (score, identifier)
order (`canon_patch.py`): no tile lists, no pair pass, rank 0 sorts the gathered K-lists. Its check is
`keys_equal_faissb_rows` and `order_ok_rows`, not `vs_faissb_min`, because identifiers may differ on ties.

    LAUNCH=... DS=deep N=1000000000 LAYOUT=1x8 KS=10,100 SPLIT=0.18,0.07,0.14,0.11,0.18,0.07,0.14,0.11 ROLES="faissb anchorkb_u" bash run_two_node.sh
    LAUNCH=... DS=bigann N=1000000000 LAYOUT=1x8 KS=10,100 SPLIT=0.15,0.08,0.14,0.13,0.15,0.08,0.14,0.13 ROLES="faissb anchorkb_u" bash run_two_node.sh
    LAUNCH=... DS=datacomp N=12800000 LAYOUT=1x8 SPLIT=0.30,0.05,0.15,0.05,0.20,0.05,0.15,0.05 ROLES="faissb anchorkb_u anchorkc" bash run_two_node.sh
    LAUNCH=... DS=deep N=1000000000 LAYOUT=1x8 ROLES="faissb anchorkc" bash run_two_node.sh

The paper's one-GPU comparison with the canonical order (512 queries) is a different harness and is not included here.

## Running

`--rdv` (set by the script) must be on a file system shared by all nodes. Set `ANCHORK_IFACE` to the network
interface whose address rank 0 should publish when the host name does not resolve to it. Each node needs the base
file (Deep1B 384 GB, BIGANN 1B 128 GB as uint8, DataComp 26 GB) on local or shared storage. Every result JSON records
its byte checks (`vs_faissb_min` equals the 10^4 query rows when every timed call of anchorkb equals the matched
baseline). To check a machine without the billion-scale runs, BIGANN on 100M rows and 4 GPUs of one node:
`LAYOUT=1x4 N=100000000 WARM=2 REPS=2 ROLES="faissb anchorkb"`.
