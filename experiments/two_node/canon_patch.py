"""Canonical (score, identifier) policy on the library, in this process only (role anchorkc of dist.py).

install(tf) changes method bindings of the loaded package; no library file is edited. It keeps TIE_ORDER = "faiss", so
the fused fp16 scan, the certified filter, the CUDA graph (graphcanon.GraphRefIP) and the FAISS-bit FMA re-score all run
exactly as in AnchorK. What changes is the tie step:

  AnchorK    a row with equal keys among its first K + 1 positions goes to TDTR / TieEmu / FAISS (tile lists, pair pass).
  canonical  that row keeps what pass 1 already computed: all candidates, ordered by (score, identifier), first K.
             No tile lists, no pair pass, no merge.

Rows pass 1 could not finish still need work, and they are recomputed with the same policy:
  graph flags 1 (slot overflow), 2 (too few candidates), 16 (non-finite maximum), 512 (unverified ragged tile) and the
  fused pass's hit-block overflow rows -> the non-graph pass 1 on the torch top-K path (no slot cap);
  rows outside the fp16 range or still failing -> FAISS's own row, re-sorted by (score, identifier) and counted in
  COUNTS["faiss_rows"] (zero is expected on the public collections; a non-zero count is a caveat, not hidden).
The keys stay FAISS's bits (the re-score is the reference's), so they can be checked against FAISS directly.
"""
import importlib

import numpy as np
import torch

COUNTS = {"graph_tie_rows_kept": 0, "pass1_tie_rows_kept": 0, "recomputed_rows": 0, "faiss_rows": 0, "calls": 0}
_DONE = {}


def install(tf):
    """patch the loaded package tf. Returns a record of the settings for the result file."""
    if _DONE.get(tf.__name__):
        return _DONE[tf.__name__]
    l2m = importlib.import_module(tf.__name__ + ".l2")
    gc = importlib.import_module(tf.__name__ + ".graphcanon")
    tf.AUTO_DISPATCH = False           # never hand a call over to FAISS: every timed row is the canonical path's own
    tf.TDTR_ALL = False                # no whole-batch tile lists
    orig_run = gc.GraphRefIP.run
    orig_search = tf._Shard.search
    orig_search_l2 = l2m._ShardL2.search

    def run(self, q):
        D, I, rows = orig_run(self, q)
        if len(rows):
            fl = self.hF.numpy()[rows]
            pure_tie = fl == 256       # candidates complete, order (score desc, column asc) already in D, I
            COUNTS["graph_tie_rows_kept"] += int(pure_tie.sum())
            rows = rows[~pure_tie]
        return D, I, rows

    def _keep(self, B, rows, over):
        """of the rows pass 1 sent to the tie path, those that really need another computation"""
        need = np.zeros(B, dtype=bool)
        bn = getattr(self, "_bad_np", None)
        if bn is not None and len(bn):
            need[bn] = True
        if over is not None:
            need |= over[:B].cpu().numpy().astype(bool)
        COUNTS["pass1_tie_rows_kept"] += int((~need[rows]).sum()) if len(rows) else 0
        return rows[need[rows]] if len(rows) else rows

    def search(self, q, k, thr, st, **kw):
        out = orig_search(self, q, k, thr, st, **kw)
        if thr is not None or kw.get("want_pairs"):
            return out
        D, I, rows = out
        return D, I, _keep(self, len(q), rows, getattr(self, "_fused_over", None))

    def search_l2(self, q, k, thr, st, want_pairs=False):
        D, I, rows = orig_search_l2(self, q, k, thr, st, want_pairs)
        return D, I, _keep(self, len(q), rows, None)

    def fix_ties(self, q, rows, k, thr, D, I, pad=True, st=None):
        if not len(rows):
            return
        rows = np.asarray(rows, dtype=np.int64)
        COUNTS["recomputed_rows"] += len(rows)
        tk = tf.TOPK_KERNEL
        tf.TOPK_KERNEL = "torch"
        Dr, Ir, left = None, None, rows
        try:
            s2 = {}
            cls = l2m._ShardL2 if isinstance(self, l2m._ShardL2) else tf._Shard
            Dr, Ir, lf = (search_l2 if cls is l2m._ShardL2 else search)(self, np.ascontiguousarray(q[rows]), k, thr, s2)
            D[rows], I[rows] = Dr, Ir
            left = rows[lf] if len(lf) else rows[:0]
        except (tf.CandidateOverflow, torch.OutOfMemoryError):
            torch.cuda.empty_cache()
        finally:
            tf.TOPK_KERNEL = tk
        if len(left):
            COUNTS["faiss_rows"] += len(left)
            Df, If = self.faiss_rows(q[left], k, pad=pad)
            Df, If = Df.cpu().numpy(), If.cpu().numpy()
            sgn = 1.0 if isinstance(self, l2m._ShardL2) else -1.0
            for i, r in enumerate(left):       # the row's own K entries by (score, identifier)
                o = np.lexsort((If[i], sgn * Df[i].astype(np.float64)))
                D[r], I[r] = Df[i][o], If[i][o]

    gc.GraphRefIP.run = run
    tf._Shard.search = search
    l2m._ShardL2.search = search_l2
    tf._Shard.fix_ties = fix_ties
    rec = {"tie_order": tf.TIE_ORDER, "policy": "canonical (score, identifier) on the pass-1 candidates",
           "AUTO_DISPATCH": tf.AUTO_DISPATCH, "TDTR_ALL": tf.TDTR_ALL, "TOPK_KERNEL": tf.TOPK_KERNEL,
           "GRAPH_REF": tf.GRAPH_REF}
    _DONE[tf.__name__] = rec
    return rec
