"""External-sampling MCCFR trainer for the 6-max preflop+flop blueprint.

Offline, NOT shipped. Mirrors the ES scheme validated on Kuhn poker
(exploitability -> 0) in feasibility_spike.py:
  - traverser node: traverse ALL actions, update regret by (action - node) value;
  - opponent node: accumulate the current strategy into strat_sum, sample ONE
    action and recurse;
  - terminal: sample one turn+river (unbiased chance sampling) and resolve the
    showdown -> traverser's net chip delta (in big blinds).
Blueprint = normalized average strategy (strat_sum). Regret/strategy are stored
as dict-by-label so the public-state flop abstraction can fold states whose
exact stacks differ (and thus whose raise legality differs) into one infoset.

Card abstraction (abstraction.py): preflop = exact 169 classes; flop = B equity
buckets. Turn/river are NOT trained -- the flop terminal samples them out; the
shipped bot plays turn/river with the existing heuristic.

Run a short timed train + diagnostics:
  .venv/bin/python train/mccfr.py [seconds] [n_buckets] [eq_samples]
"""
import os
import sys
import time
import random

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))

import abstract_game as ag                                       # noqa: E402
from abstract_game import (new_hand, legal_actions, apply,       # noqa: E402
                           terminal_utils, infoset_key, PF)
from abstraction import FlopBucketer                             # noqa: E402
from equity import ALL_CARDS, canonical_key                      # noqa: E402

BB = float(ag.BIG_BLIND)        # utilities reported in big blinds


class Trainer:
    def __init__(self, bucketer, seed=0):
        self.bucketer = bucketer
        self.regret = {}        # infoset_key -> {label: float}
        self.strat = {}         # infoset_key -> {label: float}  (strategy sum)
        self.rng = random.Random(seed)
        self.touches = 0
        self.iters = 0
        self._pf = None     # per-iterate: seat -> 169 preflop class
        self._fl = None     # per-iterate: seat -> flop equity bucket

    # --- abstraction -------------------------------------------------------- #
    def _node(self, key, labels):
        r = self.regret.get(key)
        if r is None:
            r = {a: 0.0 for a in labels}
            st = {a: 0.0 for a in labels}
            self.regret[key] = r
            self.strat[key] = st
            return r, st
        st = self.strat[key]
        for a in labels:               # public-state abstraction: a label may be
            if a not in r:             # legal in some folded-in states, not others
                r[a] = 0.0
                st[a] = 0.0
        return r, st

    @staticmethod
    def _match(r, labels):
        """Regret matching over the CURRENT legal labels."""
        pos = [r[a] if r[a] > 0.0 else 0.0 for a in labels]
        tot = 0.0
        for p in pos:
            tot += p
        if tot > 0.0:
            return [p / tot for p in pos]
        u = 1.0 / len(labels)
        return [u] * len(labels)

    # --- ES-MCCFR recursion ------------------------------------------------- #
    def cfr(self, s, holes, board5, traverser):
        if s.terminal:
            return terminal_utils(s, holes, None, None, self.rng,
                                  board5=board5)[traverser] / BB

        acts = legal_actions(s)
        if len(acts) == 1:                       # forced (e.g. check-only): no infoset
            label, target = acts[0]
            return self.cfr(apply(s, label, target), holes, board5, traverser)

        seat = s.to_act
        labels = [a for a, _ in acts]
        card = self._pf[seat] if s.street == PF else self._fl[seat]
        key = infoset_key(s, card)
        r, st = self._node(key, labels)
        strat = self._match(r, labels)
        self.touches += 1

        if seat == traverser:
            util = [0.0] * len(acts)
            node_util = 0.0
            for i in range(len(acts)):
                label, target = acts[i]
                u = self.cfr(apply(s, label, target), holes, board5, traverser)
                util[i] = u
                node_util += strat[i] * u
            for i in range(len(acts)):
                r[labels[i]] += util[i] - node_util
            return node_util

        # opponent node: accumulate avg strategy, sample one action
        for i in range(len(acts)):
            st[labels[i]] += strat[i]
        x = self.rng.random()
        cum = 0.0
        ci = len(acts) - 1
        for i in range(len(acts)):
            cum += strat[i]
            if x < cum:
                ci = i
                break
        label, target = acts[ci]
        return self.cfr(apply(s, label, target), holes, board5, traverser)

    def iterate(self):
        deck = ALL_CARDS[:]
        self.rng.shuffle(deck)
        holes = [[deck[2 * i], deck[2 * i + 1]] for i in range(6)]
        flop = deck[12:15]
        board5 = deck[12:17]                     # flop + ONE sampled turn+river
        # abstractions are constant for this chance event -> compute once, reuse
        self._pf = [canonical_key(str(holes[i][0]), str(holes[i][1])) for i in range(6)]
        self._fl = [self.bucketer.bucket(holes[i], flop) for i in range(6)]
        s = new_hand()
        for p in range(6):
            self.cfr(s, holes, board5, p)
        self.iters += 1

    # --- blueprint / diagnostics ------------------------------------------- #
    def avg_strategy(self, key):
        st = self.strat.get(key)
        if not st:
            return None
        tot = sum(st.values())
        if tot <= 0.0:
            u = 1.0 / len(st)
            return {a: u for a in st}
        return {a: v / tot for a, v in st.items()}

    def blueprint(self):
        bp = {}
        for k, st in self.strat.items():
            tot = sum(st.values())
            if tot > 0.0:
                bp[k] = {a: v / tot for a, v in st.items()}
        return bp


# --------------------------------------------------------------------------- #
# Diagnostics: preflop range sanity + average-strategy drift between checkpoints
# --------------------------------------------------------------------------- #

def _fmt_strat(d):
    if d is None:
        return "(unseen)"
    order = ["f", "x", "c", "rA", "rB"]
    parts = []
    for a in order:
        if a in d:
            parts.append("%s=%.2f" % (a, d[a]))
    return " ".join(parts)


_PF_SPOTS = [
    ("UTG RFI", "UTG", ()),
    ("BTN RFI", "BTN", ((3, "f"), (4, "f"), (5, "f"))),
    ("BB vs BTN-open", "BB", ((3, "f"), (4, "f"), (5, "f"), (0, "rB"), (1, "f"))),
]
_PF_HANDS = ["AA", "KK", "QQ", "AKs", "AKo", "AQs", "TT", "99",
             "A5s", "KQo", "JTs", "76s", "32o", "72o"]


def preflop_report(tr):
    print("\n  preflop range sanity (avg strategy; want AA/KK ~all-raise, "
          "trash folds):")
    for spotname, pos, hist in _PF_SPOTS:
        print("    [%s]" % spotname)
        for h in _PF_HANDS:
            key = ("pf", pos, h, hist)
            avg = tr.avg_strategy(key)
            if avg is not None:
                print("      %-4s %s" % (h, _fmt_strat(avg)))


def sample_keys(tr, n=4000):
    ks = list(tr.strat.keys())
    ks.sort(key=lambda k: (k[0], str(k)))
    return ks[:n]


def drift(tr, prev, keys):
    """Mean L1 distance of avg strategy across `keys` vs snapshot `prev`."""
    tot = 0.0
    cnt = 0
    for k in keys:
        a = prev.get(k)
        b = tr.avg_strategy(k)
        if a and b:
            labs = set(a) | set(b)
            tot += sum(abs(a.get(l, 0.0) - b.get(l, 0.0)) for l in labs)
            cnt += 1
    return (tot / cnt) if cnt else float("nan")


def snapshot(tr, keys):
    return {k: tr.avg_strategy(k) for k in keys}


def coverage_report(tr):
    """Histogram of per-infoset visit counts (strat_sum total). ES-MCCFR touches
    common infosets far more than rare ones, so this is the honest convergence
    picture: how much of the tree is actually trained vs near-uniform."""
    bins = [(0, 1), (1, 10), (10, 100), (100, 1000), (1000, 10000),
            (10000, float("inf"))]
    labels = ["<1", "1-10", "10-100", "100-1k", "1k-10k", ">10k"]
    pf_c = [0] * len(bins)
    fl_c = [0] * len(bins)
    for k, st in tr.strat.items():
        v = sum(st.values())
        for bi, (lo, hi) in enumerate(bins):
            if lo <= v < hi:
                (pf_c if k[0] == "pf" else fl_c)[bi] += 1
                break
    print("\n  per-infoset visit-count coverage (strat_sum mass):")
    print("    %-8s %10s %10s" % ("visits", "preflop", "flop"))
    for i, lab in enumerate(labels):
        print("    %-8s %10d %10d" % (lab, pf_c[i], fl_c[i]))
    tot = len(tr.strat)
    trained = sum(pf_c[i] + fl_c[i] for i in range(2, len(bins)))   # >=10 visits
    print("    -> %d/%d infosets (%.0f%%) have >=10 visits (rest near-uniform)"
          % (trained, tot, 100.0 * trained / max(tot, 1)))


def short_train(seconds, n_buckets, eq_samples, calib_hands, report_every, seed=0):
    print("=" * 80)
    print("STAGE-1 MCCFR SHORT TRAIN (preflop=169 exact, flop=%d eq-buckets)" % n_buckets)
    print("=" * 80)
    t0 = time.perf_counter()
    bk = FlopBucketer(n_buckets=n_buckets, n_opp=1, eq_samples=eq_samples,
                      calib_hands=calib_hands, seed=0xF10B)
    print("flop bucketer calibrated in %.1fs  %s"
          % (time.perf_counter() - t0, bk.stats()))

    tr = Trainer(bk, seed=seed)
    print("\ntraining for ~%.0fs (external-sampling, 6 traversals/iter)...\n" % seconds)
    keys_for_drift = None
    prev_snap = None
    last_report = time.perf_counter()
    start = time.perf_counter()
    next_chk = report_every
    while time.perf_counter() - start < seconds:
        for _ in range(200):
            tr.iterate()
        now = time.perf_counter()
        if now - start >= next_chk or now - start >= seconds:
            el = now - start
            tps = tr.touches / el
            ips = tr.iters / el
            line = ("  t=%5.1fs  iters=%8d (%6.0f/s)  touches=%10d (%7.0f/s)  "
                    "infosets=%8d" % (el, tr.iters, ips, tr.touches, tps,
                                      len(tr.strat)))
            if keys_for_drift is None and tr.iters > 0:
                keys_for_drift = sample_keys(tr, 4000)
                prev_snap = snapshot(tr, keys_for_drift)
            elif prev_snap is not None:
                d = drift(tr, prev_snap, keys_for_drift)
                line += "  drift(L1)=%.4f" % d
                prev_snap = snapshot(tr, keys_for_drift)
            print(line)
            next_chk += report_every

    el = time.perf_counter() - start
    print("\n  DONE: %d iters in %.1fs | %.0f iters/s | %.0f touches/s | %d infosets"
          % (tr.iters, el, tr.iters / el, tr.touches / el, len(tr.strat)))
    print("  flop equity classes Monte-Carlo'd: %d (cached)" % len(bk._eq_cache))

    # breakdown: preflop vs flop infosets
    pf = sum(1 for k in tr.strat if k[0] == "pf")
    fl = sum(1 for k in tr.strat if k[0] == "fl")
    print("  infoset breakdown: preflop=%d  flop=%d" % (pf, fl))

    coverage_report(tr)
    preflop_report(tr)
    return tr


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
    n_buckets = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    eq_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    calib_hands = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
    report_every = max(5.0, seconds / 8.0)
    short_train(seconds, n_buckets, eq_samples, calib_hands, report_every)


if __name__ == "__main__":
    main()
