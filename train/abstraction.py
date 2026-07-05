"""Card abstraction for the MCCFR trainer (offline, NOT shipped).

Preflop uses the exact 169-class canonical_key (no buckets needed -- 169 is
small). The flop is abstracted to B equity-percentile buckets:

  - canon5(hole, flop): a suit-isomorphism canonical key for a (2 hole + 3 flop)
    configuration. Equity-vs-random is invariant under relabeling the 4 suits,
    so all 24 suit permutations of a layout share one bucket. Canonicalizing
    collapses ~24x the distinct (hole, flop) layouts, so each equity is Monte-
    Carlo'd at most once and reused -- the lever that makes fine flop buckets
    nearly free.
  - FlopBucketer: calibrate B-1 quantile cut points ONCE from a sample of random
    (hole, flop) equities, then bucket any (hole, flop) by where its (cached)
    equity falls. Lazy, cached by canon5.

Equity here is heads-up (vs 1 random hand) -- a standard, monotone hand-strength
proxy. The flop infoset already conditions on n_players via the public-state
summary, so the bucket measures *strength*, not multiway equity.
"""
import os
import sys
import random
from bisect import bisect_right
from itertools import permutations

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, ROOT)

from equity import ALL_CARDS, mc_equity            # noqa: E402

_SUITS = "shdc"
# 24 suit-relabeling translation tables (str.translate is fast on 2-char cards)
_TRANS = [str.maketrans(_SUITS, "".join(p)) for p in permutations(_SUITS)]


def canon5(hole, flop):
    """Suit-isomorphism canonical key for 2 hole + 3 flop eval7.Cards.

    Returns ((h1,h2),(b1,b2,b3)) of relabeled card strings -- the lexicographic
    minimum over all 24 suit permutations, with hole and board kept distinct.
    """
    hs = [str(c) for c in hole]
    bs = [str(c) for c in flop]
    best = None
    for t in _TRANS:
        h = tuple(sorted(c.translate(t) for c in hs))
        b = tuple(sorted(c.translate(t) for c in bs))
        key = (h, b)
        if best is None or key < best:
            best = key
    return best


class FlopBucketer:
    """Equity-percentile flop buckets, lazily computed and cached by canon5."""

    def __init__(self, n_buckets=50, n_opp=1, eq_samples=100,
                 calib_hands=20000, seed=0xF10B, bounds=None):
        self.B = n_buckets
        self.n_opp = n_opp
        self.eq_samples = eq_samples
        self._eq_rng = random.Random(seed ^ 0xACE)
        self._eq_cache = {}        # canon5 -> equity (float)
        self._bucket_cache = {}    # canon5 -> bucket (int)
        self.calib_hands = calib_hands
        # `bounds` may be supplied (e.g. broadcast to MP workers) to guarantee
        # IDENTICAL bucketing across processes -> infoset keys merge cleanly.
        if bounds is not None:
            assert len(bounds) == n_buckets - 1, "bounds must have B-1 cut points"
            self.bounds = list(bounds)
        else:
            self.bounds = self._calibrate(calib_hands, seed)

    def _calibrate(self, calib_hands, seed):
        """B-1 equal-frequency quantile cut points over random (hole, flop)."""
        rng = random.Random(seed)
        eqs = []
        for _ in range(calib_hands):
            d = rng.sample(ALL_CARDS, 5)
            eqs.append(mc_equity(d[:2], d[2:], self.n_opp, self.eq_samples, rng))
        eqs.sort()
        bounds = []
        m = len(eqs)
        for i in range(1, self.B):
            idx = min(max(int(round(i * m / self.B)), 0), m - 1)
            bounds.append(eqs[idx])
        return bounds

    def equity(self, hole, flop):
        """HU equity of (hole, flop), cached by suit-isomorphism class."""
        k = canon5(hole, flop)
        e = self._eq_cache.get(k)
        if e is None:
            e = mc_equity(hole, flop, self.n_opp, self.eq_samples, self._eq_rng)
            self._eq_cache[k] = e
        return e, k

    def bucket(self, hole, flop):
        """Bucket index in [0, B-1] for (hole, flop)."""
        k = canon5(hole, flop)
        b = self._bucket_cache.get(k)
        if b is not None:
            return b
        e = self._eq_cache.get(k)
        if e is None:
            e = mc_equity(hole, flop, self.n_opp, self.eq_samples, self._eq_rng)
            self._eq_cache[k] = e
        b = bisect_right(self.bounds, e)
        self._bucket_cache[k] = b
        return b

    def stats(self):
        return {"buckets": self.B, "n_opp": self.n_opp,
                "eq_samples": self.eq_samples, "calib_hands": self.calib_hands,
                "distinct_classes_cached": len(self._eq_cache),
                "bounds": [round(x, 4) for x in self.bounds]}


if __name__ == "__main__":
    import time
    # quick self-checks: canon5 is suit-iso invariant; buckets are ~uniform.
    import eval7
    h1 = [eval7.Card("As"), eval7.Card("Ks")]
    f1 = [eval7.Card("Qs"), eval7.Card("7s"), eval7.Card("2h")]
    # relabel s<->d, h<->c : same layout, must give same canon5
    h2 = [eval7.Card("Ad"), eval7.Card("Kd")]
    f2 = [eval7.Card("Qd"), eval7.Card("7d"), eval7.Card("2c")]
    assert canon5(h1, f1) == canon5(h2, f2), "canon5 not suit-iso invariant"
    # different layout (board flush vs not) must differ
    f3 = [eval7.Card("Qs"), eval7.Card("7h"), eval7.Card("2d")]
    assert canon5(h1, f1) != canon5(h1, f3), "canon5 collapsed distinct layouts"
    print("canon5 suit-isomorphism checks: OK")

    t0 = time.perf_counter()
    bk = FlopBucketer(n_buckets=50, eq_samples=80, calib_hands=4000)
    print("calibrated B=50 in %.1fs; bounds[0,12,25,37,48]=%s"
          % (time.perf_counter() - t0,
             [round(bk.bounds[i], 3) for i in (0, 12, 25, 37, 48)]))
    # bucket a few canonical hands
    rng = random.Random(7)
    hist = {}
    for _ in range(20000):
        d = rng.sample(ALL_CARDS, 5)
        b = bk.bucket(d[:2], d[2:])
        hist[b] = hist.get(b, 0) + 1
    lo = min(hist.values())
    hi = max(hist.values())
    print("bucket occupancy over 20k random flops: min=%d max=%d (want ~%d each)"
          % (lo, hi, 20000 // 50))
    print("distinct canon5 classes cached:", len(bk._eq_cache))
    # nut vs air sanity
    nut = bk.bucket([eval7.Card("As"), eval7.Card("Ah")],
                    [eval7.Card("Ad"), eval7.Card("Ac"), eval7.Card("Kd")])
    air = bk.bucket([eval7.Card("7d"), eval7.Card("2c")],
                    [eval7.Card("As"), eval7.Card("Ks"), eval7.Card("Qs")])
    print("quad-aces bucket=%d (want ~49)   72o-on-AKQss bucket=%d (want low)"
          % (nut, air))
