"""Block widths a shard can dispatch (the set the fused-kernel probe must cover).
"""


def block_widths(mod, N):
    ks = sorted({1 << i for i in range(0, 11)} | {mod.MAX_K})
    return sorted({mod.effective_block(N, k, mod.FUSED_BN) for k in ks if k <= N}, reverse=True)
