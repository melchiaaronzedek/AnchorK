"""Apply the TieEmu integration to a twinflat/__init__.py (string-anchored edits; refuses if an anchor is missing).
usage: python apply_twinflat_patch.py SRC DST [default_emulate]"""
import sys

src, dst = sys.argv[1], sys.argv[2]
default = sys.argv[3] if len(sys.argv) > 3 else "off"
s = open(src).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, ("anchor", a[:80], s.count(a))
    s = s.replace(a, b)


rep('''AUTO_DISPATCH = False''', f'''EMULATE = os.environ.get("TWINFLAT_EMULATE", "{default}")
# rows whose answer depends on FAISS's tie order (TIE_ORDER = "faiss"): "off" -> FAISS's brute force (bfKnn);
# "on" -> TieEmu (code/tieemu: FAISS's own selection code on certified fp16 scores, exact scores where compared;
# checked by calibrate()); "auto" -> per k bucket, the first call with >= EMU_PROBE_ROWS such rows runs both (after
# an untimed warm-up of each), checks that they agree bit for bit and keeps the faster (results/tie_emulation)
EMU_PROBE_ROWS = 64
EMU_ROWS_PER_PASS = 1024
AUTO_DISPATCH = False''')
rep('''            self.fidx = None
            self.fma_ok = False
''', '''            self.fidx = None
            self.fma_ok = False
            self.emu = None                          # TieEmu on this shard (built on first use)
            self.emu_ok = False                      # set by calibrate()
            self.emu_choice = {}                     # k bucket -> "emu" | "faiss" (EMULATE = "auto")
''')
rep('''    def fix_ties(self, q, rows, k, thr, D, I, pad=True):
        """answer the delegated rows of a whole search call with one FAISS call"""
        if not len(rows):
            return
        Df, If = self.faiss_rows(q[rows], k, pad=pad)''', '''    # ── TieEmu: FAISS's tie order without FAISS's brute force ──
    def emu_usable(self):
        # the chain must give FAISS's bits on full tiles (fma_ok); a ragged last column tile either gives them too
        # (col_tail_ok) or is narrow enough for TieEmu to take FAISS's own scores there (RAGGED_FAISS_MAX columns)
        tail_ok = self.col_tail_ok or (_TIEEMU is not None and 0 < self.N - self.col_tail <= _TIEEMU.RAGGED_FAISS_MAX)
        return (_TIEEMU is not None and self.fma_ok and tail_ok and self.prec == "fp16"
                and getattr(self, "Xlp", None) is not None)

    def _emu(self):
        if self.emu is None:
            self.emu = _TIEEMU.TieEmu(self.X32, X16=self.Xlp, dxmax=self.dxmax, xmax=self.xmax, dev=self.dev)
        return self.emu

    def emu_rows(self, q32, k):
        """FAISS's (D, I) for these rows (full-tile score bits) by TieEmu; rows the emulator must not take
        (non-finite, out of the fp16 range) are answered by FAISS"""
        n = len(q32)
        qn = q32.norm(dim=1)
        bad = ~torch.isfinite(qn) | (qn * self.xmax > 3.0e4) | (q32.abs().amax(dim=1) > 6.0e4)
        good = torch.nonzero(~bad).flatten()
        D = torch.empty((n, k), dtype=torch.float32, device=self.dev)
        I = torch.empty((n, k), dtype=torch.int64, device=self.dev)
        if len(good):
            De, Ie, st = self._emu().search(q32[good].contiguous(), k, rows_per_pass=EMU_ROWS_PER_PASS)
            D[good], I[good] = De, Ie
        if len(good) < n:
            badr = torch.nonzero(bad).flatten()
            Df, If = self.faiss_rows(q32[badr], k)
            D[badr], I[badr] = Df, If
        return D, I

    def fix_ties(self, q, rows, k, thr, D, I, pad=True, st=None):
        """answer the delegated rows of a whole search call: one FAISS call, or TieEmu (pad=True only: rows that
        FAISS scores in full query tiles)"""
        if not len(rows):
            return
        if pad and TIE_ORDER == "faiss" and EMULATE != "off" and self.emu_ok and k <= 2048:
            key = _emu_bucket(k)
            choice = "emu" if EMULATE == "on" else self.emu_choice.get(key)
            if choice is None and len(rows) >= EMU_PROBE_ROWS:
                q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
                self.emu_rows(q32, k)                       # warm-up (Triton autotuning / compilation for this
                self.faiss_rows(q[rows], k, pad=True)       # shape), not timed
                torch.cuda.synchronize(self.dev); t0 = time.perf_counter()
                De, Ie = self.emu_rows(q32, k)
                torch.cuda.synchronize(self.dev); t_emu = time.perf_counter() - t0
                t0 = time.perf_counter()
                Df, If = self.faiss_rows(q[rows], k, pad=True)
                torch.cuda.synchronize(self.dev); t_faiss = time.perf_counter() - t0
                if not (torch.equal(De.view(torch.int32), Df.view(torch.int32)) and torch.equal(Ie, If)):
                    _log(f"TieEmu disagrees with FAISS (k={k}, {len(rows)} rows): emulator disabled on this GPU")
                    self.emu_ok = False
                    choice = "faiss"
                else:
                    choice = "emu" if t_emu < t_faiss else "faiss"
                self.emu_choice[key] = choice
                _log(f"delegated rows, k bucket {key}: TieEmu {t_emu*1e3:.1f} ms, FAISS {t_faiss*1e3:.1f} ms for "
                     f"{len(rows)} rows -> {choice}")
                Dt, It = Df, If
            elif choice == "emu":
                q32 = torch.from_numpy(np.ascontiguousarray(q[rows])).to(self.dev)
                Dt, It = self.emu_rows(q32, k)
                if st is not None:
                    st["emulated_rows"] = st.get("emulated_rows", 0) + len(rows)
            else:
                Dt, It = self.faiss_rows(q[rows], k, pad=pad)
            Df, If = Dt.cpu().numpy(), It.cpu().numpy()
            if thr is not None:
                Df, If = faiss_contract_threshold(Df, If, thr)
            D[rows], I[rows] = Df, If
            return
        Df, If = self.faiss_rows(q[rows], k, pad=pad)''')
rep('''        fp.update(tile_rows=shard.tile_rows, tile_cols=shard.tile_cols, tail_probes=probes, tail_min=shard.tail_min,
                  col_tail=ct)
        if kernels:''', '''        fp.update(tile_rows=shard.tile_rows, tile_cols=shard.tile_cols, tail_probes=probes, tail_min=shard.tail_min,
                  col_tail=ct)
        # TieEmu self-check: FAISS's own answer (D bits and I, tie order included) on the calibration rows, at k and
        # at k = 1 (the k == 1 path of BlockSelect differs), and on queries near a ragged last column tile
        shard.emu_ok = False
        emu_fp = {"available": _TIEEMU is not None, "usable": False}
        if EMULATE != "off" and shard.prec is not None and shard.emu_usable():
            emu_fp["usable"] = True
            try:
                checks = {}
                for kc in sorted({kk, 1}):
                    Dr, Ir = (Dt, It) if kc == kk else shard.faiss_rows(q, kc)
                    De, Ie = shard.emu_rows(q, kc)
                    checks[kc] = bool(torch.equal(De.view(torch.int32), Dr.view(torch.int32)) and torch.equal(Ie, Ir))
                if shard.col_tail < shard.N:
                    nt = min(shard.tile_rows, shard.N - shard.col_tail)
                    sel = shard.col_tail + torch.randperm(shard.N - shard.col_tail, generator=g)[:nt].to(dev)
                    qt2 = shard.X32[sel].clone()
                    Dr, Ir = shard.faiss_rows(qt2, kk)
                    De, Ie = shard.emu_rows(qt2, kk)
                    checks["tail"] = bool(torch.equal(De.view(torch.int32), Dr.view(torch.int32)) and
                                          torch.equal(Ie, Ir))
                emu_fp["checks"] = checks
                shard.emu_ok = all(checks.values())
            except Exception as e:  # noqa: BLE001
                emu_fp["error"] = repr(e)
        emu_fp["ok"] = shard.emu_ok
        fp["tieemu"] = emu_fp
        if kernels:''')
rep('''                sh.fix_ties(q, tr, k, thr, D, I)
                for tl_ in tails:''', '''                sh.fix_ties(q, tr, k, thr, D, I, st=sts[si])
                for tl_ in tails:''')
rep('''        for key in ("candidates", "delegated_rows", "tie_rows", "bad_rows", "tail_rows", "splits") + PHASES:
            st_all[key] = sum(s.get(key, 0) for s in sts)''', '''        for key in ("candidates", "delegated_rows", "tie_rows", "bad_rows", "tail_rows", "splits",
                    "emulated_rows") + PHASES:
            st_all[key] = sum(s.get(key, 0) for s in sts)''')
rep('''def _theory_eps(d, Q, X, thr, triton):''', '''def _load_tieemu():
    """code/tieemu (FAISS's selection on certified scores); None when its library cannot be loaded"""
    try:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tieemu", "tieemu.py")
        spec = importlib.util.spec_from_file_location("twinflat_tieemu_mod", path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        mod.lib()
        return mod
    except Exception as e:  # noqa: BLE001
        _log(f"TieEmu unavailable ({e}); delegated rows use FAISS")
        return None


def _emu_bucket(k):
    """FAISS's BlockSelect bucket of k (BlockSelectFloat.cu)"""
    return 1 if k == 1 else next(b for b in (32, 64, 128, 256, 512, 1024, 2048) if k <= b)


def _theory_eps(d, Q, X, thr, triton):''')
rep('''_THEORY = None
''', '''_THEORY = None
_TIEEMU = None                 # loaded on first use (_ready) when EMULATE != "off"
''')
rep('''            if CALIBRATE:
                self.calibration = [calibrate(s) for s in self._shards]''', '''            global _TIEEMU
            if EMULATE != "off" and _TIEEMU is None:
                _TIEEMU = _load_tieemu()
            if CALIBRATE:
                self.calibration = [calibrate(s) for s in self._shards]''')
open(dst, "w").write(s)
print("ok", dst)
