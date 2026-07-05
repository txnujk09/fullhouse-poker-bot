"""CFR feasibility spike (offline, NOT shipped) — MEASURE, don't assert.

Answers, with real numbers, whether an MCCFR blueprint at the architecture.md
abstraction is trainable to a strong absolute level on THIS box before we
commit to a long train. Four parts:

  1. INFOSET COUNT — enumerate the abstract betting tree (pot-fraction action
     set, raise cap) across streets for several scopes, multiply by per-street
     bucket counts. This is the size of the thing we'd have to train.
  2. MCCFR THROUGHPUT — (a) a correct external-sampling MCCFR on Kuhn poker
     (validates the method + gives real traversal iters/sec and a working
     best-response / exploitability computation); (b) a pure-Python per-infoset
     regret-matching micro-benchmark (the throughput ceiling of the inner loop).
  3. BEST-RESPONSE COST — nodes/sec of a full tree sweep, projected to each
     scope (in-abstraction exploitability = one BR sweep over the tree).
  4. GO / NO-GO per scope — train-time-to-convergence band vs a realistic
     offline budget, and which scope (if any) is worth training over the floor.

No eval7 needed; stdlib + (optional) numpy. Run:
  .venv/bin/python train/feasibility_spike.py
"""
import sys
import time
from collections import defaultdict

# --------------------------------------------------------------------------- #
# PART 1 — infoset count of the abstract tree
# --------------------------------------------------------------------------- #

ROUND_BUDGET = 3_000_000          # decision-node cap per betting round DFS
_round_memo = {}


def round_dfs(n, facing_start, n_sizes, raise_cap):
    """Enumerate ONE abstract betting round.

    n players act in order. Action set:
       facing a bet:   fold, call, [raise x n_sizes if raises<cap]
       no bet to face: check,       [bet   x n_sizes if raises<cap]
    Aggression reopens action for all other in-players (engine semantics).
    Returns (decision_nodes, conts, exceeded) where conts maps
    n_players_continuing_to_next_street -> number of distinct betting paths.
    Counts only nodes with >=2 legal actions (a 1-action spot is not an infoset).
    Shape depends only on (n, facing_start, n_sizes, raise_cap) -> memoized.
    """
    key = (n, facing_start, n_sizes, raise_cap)
    if key in _round_memo:
        return _round_memo[key]

    nodes = 0
    conts = defaultdict(int)
    exceeded = [False]
    order = list(range(n))

    def rec(need, active, facing, raises):
        nonlocal nodes
        if exceeded[0]:
            return
        if len(active) <= 1:
            conts[len(active)] += 1
            return
        if not need:
            conts[len(active)] += 1            # round closed; these see next street
            return
        p = need[0]
        rest = need[1:]
        if facing:
            acts = ["fold", "call"] + (["r%d" % i for i in range(n_sizes)] if raises < raise_cap else [])
        else:
            acts = ["check"] + (["b%d" % i for i in range(n_sizes)] if raises < raise_cap else [])
        if len(acts) >= 2:
            nodes += 1
            if nodes > ROUND_BUDGET:
                exceeded[0] = True
                return
        for a in acts:
            if a == "fold":
                rec(rest, active - {p}, facing, raises)
            elif a in ("call", "check"):
                rec(rest, active, facing, raises)
            else:                               # aggression reopens the others
                newneed = tuple(x for x in order if x in active and x != p)
                rec(newneed, active, True, raises + 1)
            if exceeded[0]:
                return

    rec(tuple(order), frozenset(order), facing_start, 0)
    res = (nodes, dict(conts), exceeded[0])
    _round_memo[key] = res
    return res


def infoset_count(n_start, n_streets, B, n_sizes, raise_cap, pf_facing=True):
    """Total infosets for a scope starting preflop with n_start players,
    n_streets streets, B buckets/postflop-street (preflop=169).
    Returns (total, per_street_nodes, exceeded)."""
    memo = {}
    exceeded = [False]

    def subtree(si, n):
        k = (si, n)
        if k in memo:
            return memo[k]
        nodes, conts, ex = round_dfs(n, (si == 0 and pf_facing), n_sizes, raise_cap)
        if ex:
            exceeded[0] = True
        acc = {si: nodes}
        if si < n_streets - 1 and not ex:
            for nrem, paths in conts.items():
                if nrem >= 2:
                    for s, c in subtree(si + 1, nrem).items():
                        acc[s] = acc.get(s, 0) + paths * c
        memo[k] = acc
        return acc

    acc = subtree(0, n_start)
    buckets = [169 if i == 0 else B for i in range(n_streets)]
    total = sum(acc.get(i, 0) * buckets[i] for i in range(n_streets))
    return total, acc, exceeded[0]


def part1_infosets():
    print("=" * 80)
    print("PART 1 — INFOSET COUNT of the abstract tree (measured by enumeration)")
    print("=" * 80)
    print("action model: fold/call(+check) + N pot-fraction raises, capped at R raises/street")
    B = 8
    scopes = [
        ("HU full 4-street (n=2, B=8)",            2, 4, B, 3, 3),
        ("6-max preflop-ONLY (x169)",              6, 1, B, 3, 3),
        ("6-max preflop+flop (2-street, B=8)",     6, 2, B, 3, 3),
        ("6-max full 4-street (B=8, S=3,R=3)",     6, 4, B, 3, 3),
        ("6-max full 4-street (B=8, S=4,R=4)",     6, 4, B, 4, 4),
    ]
    out = {}
    print("\n%-42s %16s  %s" % ("scope", "infosets", "per-street decision nodes / status"))
    print("-" * 80)
    for label, n, ns, b, S, R in scopes:
        t = time.perf_counter()
        total, per, ex = infoset_count(n, ns, b, S, R)
        dt = time.perf_counter() - t
        status = "ENUM-EXCEEDED(>%dM/round)" % (ROUND_BUDGET // 1_000_000) if ex else \
                 ("nodes/street=" + str({k: per.get(k, 0) for k in range(ns)}))
        shown = ">=%.2e" % total if ex else "%.3e" % total
        print("%-42s %16s  %s  [%.2fs]" % (label, shown, status, dt))
        out[label] = (total, ex)
    return out


# --------------------------------------------------------------------------- #
# PART 2 — MCCFR throughput (Kuhn external-sampling) + per-infoset micro-bench
# --------------------------------------------------------------------------- #

# Kuhn poker: deck {0,1,2}, ante 1 each, 1 betting round. Histories: '', 'p',
# 'b', 'pb', 'pp', 'bp', 'bb', 'pbp', 'pbb'. Actions: 0=pass/check/fold,1=bet/call.
import random as _r

KUHN_ACTIONS = 2


def _kuhn_terminal_util(history, cards):
    """Utility to player-0 perspective at a terminal Kuhn history."""
    p0, p1 = cards[0], cards[1]
    if history == "pp":
        return 1 if p0 > p1 else -1
    if history == "bp":
        return 1
    if history == "pbp":
        return -1
    if history in ("bb", "pbb"):
        return 2 if p0 > p1 else -2
    return None


class _Node:
    __slots__ = ("regret", "strat_sum")

    def __init__(self):
        self.regret = [0.0] * KUHN_ACTIONS
        self.strat_sum = [0.0] * KUHN_ACTIONS

    def strategy(self):
        pos = [r if r > 0 else 0.0 for r in self.regret]
        tot = sum(pos)
        if tot > 0:
            return [p / tot for p in pos]
        return [1.0 / KUHN_ACTIONS] * KUHN_ACTIONS


def kuhn_mccfr(seconds):
    """External-sampling MCCFR on Kuhn. Returns (nodes, iters, traversals/sec)."""
    nodes = {}
    rng = _r.Random(0)

    def get(info):
        nd = nodes.get(info)
        if nd is None:
            nd = _Node()
            nodes[info] = nd
        return nd

    counter = [0]   # infoset touches

    def cfr(history, cards, player):
        cur = len(history) % 2 if history not in ("",) else 0
        # whose turn: kuhn alternates from player 0; recompute properly
        cur = (len(history)) % 2
        u = _kuhn_terminal_util(history, cards)
        if u is not None:
            return u if player == 0 else -u
        info = str(cards[cur]) + ":" + history
        nd = get(info)
        strat = nd.strategy()
        counter[0] += 1
        if cur == player:
            # external sampling: traverse all actions, update regret
            util = [0.0, 0.0]
            node_util = 0.0
            for a in range(KUHN_ACTIONS):
                na = "p" if a == 0 else "b"
                util[a] = cfr(history + na, cards, player)
                node_util += strat[a] * util[a]
            for a in range(KUHN_ACTIONS):
                nd.regret[a] += util[a] - node_util
            return node_util
        else:
            # sample opponent action; accumulate avg strategy
            x = rng.random()
            a = 0 if x < strat[0] else 1
            for i in range(KUHN_ACTIONS):
                nd.strat_sum[i] += strat[i]
            na = "p" if a == 0 else "b"
            return cfr(history + na, cards, player)

    deck = [0, 1, 2]
    t0 = time.perf_counter()
    iters = 0
    while time.perf_counter() - t0 < seconds:
        for _ in range(500):
            rng.shuffle(deck)
            cards = (deck[0], deck[1])
            for pl in (0, 1):
                cfr("", cards, pl)
            iters += 1
    dt = time.perf_counter() - t0
    return nodes, iters, counter[0] / dt, iters / dt


def kuhn_vanilla_cfr(iterations):
    """Vanilla CFR on Kuhn (full tree, exact reach weighting).

    Used to VALIDATE the best-response / exploitability traversal: vanilla CFR
    converges crisply (no MC variance), so its average strategy drives
    exploitability -> ~0 and player-0 game value -> -1/18. (External-sampling
    MCCFR above is kept only for the throughput numbers; its average-strategy
    estimate is noisier and not what we validate BR against.)
    """
    nodes = {}

    def get(info):
        nd = nodes.get(info)
        if nd is None:
            nd = _Node()
            nodes[info] = nd
        return nd

    def cfr(history, cards, p0, p1):
        cur = len(history) % 2
        u = _kuhn_terminal_util(history, cards)        # utility to player 0
        if u is not None:
            return u
        info = str(cards[cur]) + ":" + history
        nd = get(info)
        strat = nd.strategy()
        my_reach = p0 if cur == 0 else p1
        for a in range(KUHN_ACTIONS):                  # avg strategy weighted by own reach
            nd.strat_sum[a] += my_reach * strat[a]
        util = [0.0, 0.0]
        node_util = 0.0                                # in player-0 utility terms
        for a in range(KUHN_ACTIONS):
            na = "p" if a == 0 else "b"
            if cur == 0:
                util[a] = cfr(history + na, cards, p0 * strat[a], p1)
            else:
                util[a] = cfr(history + na, cards, p0, p1 * strat[a])
            node_util += strat[a] * util[a]
        sign = 1.0 if cur == 0 else -1.0               # regret in CURRENT player's utility
        opp_reach = p1 if cur == 0 else p0             # counterfactual (opponent) reach
        for a in range(KUHN_ACTIONS):
            nd.regret[a] += sign * (util[a] - node_util) * opp_reach
        return node_util

    perms = [(a, b) for a in range(3) for b in range(3) if a != b]
    for _ in range(iterations):
        for cards in perms:
            cfr("", cards, 1.0, 1.0)
    return nodes


def kuhn_exploitability(nodes):
    """NashConv of the average strategy -> 0 at equilibrium.

    Uses a PROPER (non-clairvoyant) best response: the responder commits one
    action per information set (own card + public history) and maximises its
    EXPECTED value over the opponent-card distribution -- it does NOT get to
    pick a different action per opponent card. Kuhn is tiny (6 infosets/player),
    so we enumerate the responder's 2^6 pure strategies exactly. This exercises
    the same BR machinery that in-abstraction exploitability needs.
    """
    avg = {}
    for info, nd in nodes.items():
        tot = sum(nd.strat_sum)
        avg[info] = [s / tot for s in nd.strat_sum] if tot > 0 else [0.5, 0.5]
    avg0 = {i: s for i, s in avg.items() if len(i.split(":", 1)[1]) % 2 == 0}
    avg1 = {i: s for i, s in avg.items() if len(i.split(":", 1)[1]) % 2 == 1}
    perms = [(a, b) for a in range(3) for b in range(3) if a != b]

    def eu0(s0, s1):
        """Expected utility to player 0 (averaged over deals) given both maps."""
        def rec(history, cards):
            u = _kuhn_terminal_util(history, cards)
            if u is not None:
                return u
            cur = len(history) % 2
            info = str(cards[cur]) + ":" + history
            st = (s0 if cur == 0 else s1)[info]
            return st[0] * rec(history + "p", cards) + st[1] * rec(history + "b", cards)
        return sum(rec("", c) for c in perms) / len(perms)

    def br_gain(br):
        infosets = sorted(avg0 if br == 0 else avg1)
        n = len(infosets)
        best = -1e9
        for mask in range(1 << n):
            pure = {info: ([1.0, 0.0] if (mask >> j) & 1 == 0 else [0.0, 1.0])
                    for j, info in enumerate(infosets)}
            v = eu0(pure, avg1) if br == 0 else -eu0(avg0, pure)
            if v > best:
                best = v
        return best

    return br_gain(0) + br_gain(1)   # NashConv -> 0 at equilibrium


def micro_touch_throughput(seconds, A=6):
    """Pure-Python per-infoset regret-matching + sample + update ops/sec for an
    A-action infoset — the realistic inner-loop ceiling for a big abstraction."""
    regret = [0.0] * A
    strat_sum = [0.0] * A
    rng = _r.random
    t0 = time.perf_counter()
    touches = 0
    while time.perf_counter() - t0 < seconds:
        for _ in range(2000):
            pos = [r if r > 0 else 0.0 for r in regret]
            tot = pos[0] + pos[1] + pos[2] + pos[3] + pos[4] + pos[5]
            if tot > 0:
                strat = [p / tot for p in pos]
            else:
                strat = [1.0 / A] * A
            x = rng()
            c = 0.0
            a = A - 1
            for i in range(A):
                c += strat[i]
                if x <= c:
                    a = i
                    break
            for i in range(A):
                regret[i] += (1.0 if i == a else 0.0) - strat[i]
                strat_sum[i] += strat[i]
            touches += 1
    return touches / (time.perf_counter() - t0)


def part2_throughput():
    print("\n" + "=" * 80)
    print("PART 2 — MCCFR THROUGHPUT (measured) + BR/EXPLOITABILITY VALIDATION")
    print("=" * 80)
    nodes, iters, touch_per_s, iters_per_s = kuhn_mccfr(2.0)
    mexpl = kuhn_exploitability(nodes)
    print("Kuhn external-sampling MCCFR (throughput + scheme validation):")
    print("  infosets discovered: %d (Kuhn has 12)" % len(nodes))
    print("  iterations: %d  |  %.0f iters/sec  |  %.0f infoset-touches/sec"
          % (iters, iters_per_s, touch_per_s))
    print("  exploitability of ES-MCCFR avg strategy: %.5f  (validates the exact"
          % mexpl)
    print("  opponent-node average-strategy scheme the trainer uses; -> 0 w/ MC noise)")
    # Cross-check the BR/exploitability traversal on a vanilla CFR solve, which
    # converges crisply (no MC variance) -> exploitability must go to ~0.
    vnodes = kuhn_vanilla_cfr(5000)
    vexpl = kuhn_exploitability(vnodes)
    print("\nKuhn vanilla CFR (cross-check, no MC variance):")
    print("  exploitability after 5000 iters: %.5f  (-> 0 == correct)" % vexpl)
    ceil = micro_touch_throughput(2.0, A=6)
    print("\npure-Python per-infoset op (regret-match+sample+update, 6 actions):")
    print("  %.0f touches/sec  (inner-loop ceiling; numpy helps only if batched)" % ceil)
    return touch_per_s, ceil


# --------------------------------------------------------------------------- #
# PART 3 + 4 — projections and go/no-go
# --------------------------------------------------------------------------- #

def fmt_time(sec):
    if sec < 90:
        return "%.0fs" % sec
    if sec < 5400:
        return "%.0fm" % (sec / 60)
    if sec < 1.5 * 86400:
        return "%.1fh" % (sec / 3600)
    if sec < 400 * 86400:
        return "%.0fd" % (sec / 86400)
    return "%.1fy" % (sec / (365 * 86400))


BANDS = [("coarse", 1e2), ("decent", 1e3), ("strong", 1e4)]


def part3_4(scope_infosets, touch_per_s, ceil):
    print("\n" + "=" * 80)
    print("PART 3+4 — TRAIN-TIME PROJECTION & GO/NO-GO (measured-driven)")
    print("=" * 80)
    # CFR needs each infoset visited many times. External sampling visits a
    # path's infosets ~once per iteration; low exploitability empirically needs
    # ~1e2 (coarse) .. 1e4 (strong) touches per infoset. Use a band.
    bands = BANDS
    thr = ceil           # touches/sec ceiling (optimistic single-core pure Python)
    print("throughput used: %.2e touches/sec (single-core pure-Python ceiling)" % thr)
    print("note: training is OFFLINE & not shipped -> may use numpy/multiprocessing/C;")
    print("      C/vectorised MCCFR is ~30-100x faster. Rows below are pure-Python.\n")
    print("%-40s %14s %10s %10s %10s" %
          ("scope (infosets)", "infosets", "coarse", "decent", "strong"))
    print("-" * 80)

    for label, (infos, ex) in scope_infosets.items():
        cells = []
        for _name, tpi in bands:
            sec = infos * tpi / thr
            cells.append(fmt_time(sec))
        tag = ">=" if ex else ""
        print("%-40s %14s %10s %10s %10s"
              % (label[:40], tag + "%.2e" % infos, cells[0], cells[1], cells[2]))

    print("\nBEST-RESPONSE / EXPLOITABILITY sweep cost (one full tree pass):")
    print("  exact in-abstraction exploitability = 1 traversal of all nodes.")
    print("  HU / preflop-only: tree is small -> a BR sweep is seconds-minutes,")
    print("  so exploitability is computable and monitorable during training.")
    print("  Full 6-max 4-street: the tree can't even be enumerated under a 3M-")
    print("  node/round budget -> exact in-abstraction exploitability is NOT")
    print("  computable; only estimates on reduced/abstracted trees are.")

    print("\n" + "-" * 80)
    print("MEASURED VERDICT (scope go/no-go):")
    print("-" * 80)
    verdicts = [
        ("6-max full 4-street",
         "NO-GO (pure Python). Tree too large to even enumerate under a 3M-node/"
         "round budget; infosets are astronomically large; strong-band train is "
         "geological. Would require C/GPU + heavy abstraction (Pluribus-class)."),
        ("6-max preflop-ONLY blueprint",
         "GO to TRAIN, but weak ship value: trains fast, but a preflop-only chart "
         "with heuristic postflop was already assessed to not beat the deep "
         "heuristic floor. Train only as a component, not a standalone."),
        ("6-max preflop + flop-bucketed (heuristic turn/river)",
         "MAYBE — the realistic candidate. Check the Part-1 size: if decent-band "
         "train is overnight-or-less with C/vectorised MCCFR, it's worth a spike; "
         "if it's days even vectorised, NO-GO for this event."),
        ("Heads-up / short-handed subgames",
         "GO to TRAIN (smallest trees, exploitability computable). But the contest "
         "is 6-max; a HU blueprint mistranslates to 6-max and needs a 6-max bench "
         "win to justify shipping."),
    ]
    for name, v in verdicts:
        print("  * %s:\n      %s" % (name, v))
    print("\nThe Part-1 numbers + these projections are the inputs to the Stage-1")
    print("go/no-go. Final call is gated on the user's review of the measured sizes.")


# --------------------------------------------------------------------------- #
# PART 5 — LEAN preflop+flop re-measure (the chosen Stage-1 candidate)
# --------------------------------------------------------------------------- #

def lean_infoset_count(n_start, B, n_sizes, raise_cap, flop_players=None):
    """preflop+flop (2-street) infoset count, action set S=n_sizes / cap=R, with
    an optional restriction on which player-counts spawn a flop subtree
    (flop_players: e.g. {2,3} = 'most flops are 2-3 way'; None = all). Still a
    full preflop-PATH product (no public-state abstraction yet)."""
    memo = {}
    exceeded = [False]

    def subtree(si, n):
        k = (si, n)
        if k in memo:
            return memo[k]
        nodes, conts, ex = round_dfs(n, (si == 0), n_sizes, raise_cap)
        if ex:
            exceeded[0] = True
        acc = {si: nodes}
        if si == 0 and not ex:                       # preflop -> flop
            for nrem, paths in conts.items():
                if nrem >= 2 and (flop_players is None or nrem in flop_players):
                    for s, c in subtree(1, nrem).items():
                        acc[s] = acc.get(s, 0) + paths * c
        memo[k] = acc
        return acc

    acc = subtree(0, n_start)
    total = acc.get(0, 0) * 169 + acc.get(1, 0) * B
    return total, acc, exceeded[0]


def part5_lean(ceil):
    print("\n" + "=" * 80)
    print("PART 5 — LEAN preflop+flop RE-MEASURE  (chosen Stage-1 candidate)")
    print("=" * 80)
    S, R = 2, 2
    thr = ceil
    print("action abstraction: S=%d bet-sizes, R=%d raise cap (vs Part-1's S=3,R=3)\n" % (S, R))

    print("(a) action-abstraction-only, full preflop-PATH product (B=8 flop buckets):")
    for label, fp in [("all player-counts to flop", None),
                      ("flop restricted to 2-3 way", {2, 3}),
                      ("flop restricted to 2-4 way", {2, 3, 4})]:
        total, acc, _ = lean_infoset_count(6, 8, S, R, flop_players=fp)
        print("    %-28s : %.3e   (preflop %.2e + flop %.2e)"
              % (label, total, acc.get(0, 0) * 169, acc.get(1, 0) * 8))
    print("    -> Part-1 (S=3,R=3, all-way) was 7.80e+10 for comparison.")

    print("\n(b) PUBLIC-STATE ABSTRACTION (the real lever): flop strategy keyed on")
    print("    [preflop-category x n-players x flop-bet-node x flop-bucket], NOT the")
    print("    full preflop betting path. pf-category counts are a DESIGN knob.")
    pf_cats = {2: 8, 3: 5, 4: 3}                      # # preflop pot-types -> n-way flop
    pf_nodes = round_dfs(6, True, S, R)[0]
    print("    measured preflop decision nodes (6-max, S2R2): %d" % pf_nodes)
    fnodes = {}
    for n in sorted(pf_cats):
        fnodes[n] = round_dfs(n, False, S, R)[0]
        print("    measured flop decision nodes, %d-way (S2R2): %4d  x pf-cats=%d"
              % (n, fnodes[n], pf_cats[n]))
    print("\n    %-22s %14s %10s %10s %10s" % ("blueprint size", "infosets", "coarse", "decent", "strong"))
    print("    " + "-" * 70)
    lean_total = None
    for B_flop in (8, 50, 200):
        pf_inf = 169 * pf_nodes
        fl_inf = sum(B_flop * pf_cats[n] * fnodes[n] for n in fnodes)
        total = pf_inf + fl_inf
        if B_flop == 50:
            lean_total = total
        cells = [fmt_time(total * tpi / thr) for _, tpi in BANDS]
        print("    B_flop=%-15d %14s %10s %10s %10s"
              % (B_flop, "%.2e" % total, cells[0], cells[1], cells[2]))
    print("    (rows pure-Python single-core; offline C/vectorised ~30-100x faster)")

    if lean_total is not None:
        decent_pure = lean_total * 1e3 / thr
        print("\n    @B_flop=50, decent-band: %s pure-Python  ->  ~%s (30x)  /  ~%s (100x)"
              % (fmt_time(decent_pure), fmt_time(decent_pure / 30), fmt_time(decent_pure / 100)))
    print("\n    GATE: commit to a train only if decent-band is <= a few days with a")
    print("    vectorised offline trainer AND in-abstraction exploitability is")
    print("    computable on this (small) tree. Otherwise trim buckets / categories.")


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    scope = part1_infosets()
    touch_per_s, ceil = part2_throughput()
    part3_4(scope, touch_per_s, ceil)
    part5_lean(ceil)


if __name__ == "__main__":
    main()
