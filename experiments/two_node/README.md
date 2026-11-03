# Two nodes (Deep1B, BIGANN 1B)

Produces the two-node table: 2 nodes x 4 GPUs, 10^4 queries, K = 10 / 100 / 1000. Roles: `ref` (sharded FAISS),
`anchork` (sharded AnchorK, compared with ref), `faissb` (FAISS's per-tile lists merged as AnchorK merges them, "RL"),
`anchorkb` (AnchorK with single-GPU bytes, compared with faissb).

    LAUNCH="<launcher starting 4 processes per node with RANK, WORLD_SIZE, LOCAL_RANK>" DS=deep N=1000000000 bash run_two_node.sh
    LAUNCH=... DS=bigann N=1000000000 bash run_two_node.sh
    python summarize.py deep_2x4 bigann_2x4

`--rdv` (set by the script) must be on a file system shared by both nodes. Set `ANCHORK_IFACE` to the network
interface whose address rank 0 should publish when the host name does not resolve to it. Each node needs the base
file (Deep1B 384 GB, BIGANN 1B 128 GB as uint8) on local or shared storage.
