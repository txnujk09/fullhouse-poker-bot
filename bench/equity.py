"""Shared equity engine for the Stage 0 strength bench (NOT shipped).

eval7 Monte-Carlo equity + a precomputed 169-class preflop equity table
(vs n_opp = 1..5), built once at import. Every bench opponent uses this same
engine so archetype differences come from *strategy* (ranges, aggression,
sizing, calling discipline) rather than from a different equity estimate.

Equity is computed vs *random* opposition — a deliberate, uniform
simplification applied identically to the whole bench. It is good enough to
make the opponents genuinely strong (they read board texture and pot odds);
it is NOT a claim of GTO-correct range-vs-range equity.

This file lives outside bots/ and is never part of any submission.
"""
import random
import eval7

RANKS = "23456789TJQKA"
SUITS = "shdc"
RANK_IDX = {r: i for i, r in enumerate(RANKS)}
ALL_CARDS = [eval7.Card(r + s) for r in RANKS for s in SUITS]
_STR = {c: str(c) for c in ALL_CARDS}

_TABLE_RNG = random.Random(0xBE0C)        # table build only
_DEFAULT_RNG = random.Random(0x5EED)      # default MC rng


def parse(cards):
    """['Ah','Kd'] -> [eval7.Card, ...]; tolerant of already-parsed input."""
    out = []
    for c in cards:
        out.append(c if isinstance(c, eval7.Card) else eval7.Card(c))
    return out


def canonical_key(c1, c2):
    """169-class key from two card strings, e.g. 'AKs', 'AKo', 'TT'."""
    r1, s1 = c1[0], c1[1]
    r2, s2 = c2[0], c2[1]
    if RANK_IDX[r1] < RANK_IDX[r2]:
        r1, r2, s1, s2 = r2, r1, s2, s1
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + ("s" if s1 == s2 else "o")


def _all_classes():
    rr = list(reversed(RANKS))            # 'A','K',...,'2'
    out = []
    for i in range(13):
        for j in range(i, 13):
            hi, lo = rr[i], rr[j]
            if i == j:
                out.append(hi + hi)
            else:
                out.append(hi + lo + "s")
                out.append(hi + lo + "o")
    return out                            # 13 + 78*2 = 169


def _representative(cls):
    if len(cls) == 2:                     # pair
        return [eval7.Card(cls[0] + "s"), eval7.Card(cls[0] + "h")]
    hi, lo, suited = cls[0], cls[1], cls[2]
    if suited == "s":
        return [eval7.Card(hi + "s"), eval7.Card(lo + "s")]
    return [eval7.Card(hi + "s"), eval7.Card(lo + "h")]


def _build_preflop_table(samples=420, max_opp=5):
    """{(class, n_opp): equity-vs-n_opp-random-hands} for all 169 classes."""
    rng = _TABLE_RNG
    evaluate = eval7.evaluate
    table = {}
    for cls in _all_classes():
        hole = _representative(cls)
        used = {str(hole[0]), str(hole[1])}
        deck = [c for c in ALL_CARDS if str(c) not in used]
        # accumulate wins per n_opp simultaneously off one board sample
        wins = {k: 0.0 for k in range(1, max_opp + 1)}
        for _ in range(samples):
            draw = rng.sample(deck, 2 * max_opp + 5)
            board = draw[2 * max_opp:]
            my = evaluate(hole + board)
            best = -1
            ties = 0
            for k in range(1, max_opp + 1):
                oc = draw[2 * (k - 1):2 * k]
                ev = evaluate(oc + board)
                if ev > best:
                    best = ev
                    ties = 1
                elif ev == best:
                    ties += 1
                if my > best:
                    wins[k] += 1.0
                elif my == best:
                    wins[k] += 1.0 / (ties + 1)
        for k in range(1, max_opp + 1):
            table[(cls, k)] = wins[k] / samples
    return table


PREFLOP_EQ = _build_preflop_table()


def preflop_equity(hole, n_opp):
    """O(1) lookup: equity of `hole` (2 card strings) vs n_opp random hands."""
    try:
        k = max(1, min(5, int(n_opp)))
        return PREFLOP_EQ.get((canonical_key(hole[0], hole[1]), k), 0.5)
    except Exception:
        return 0.5


def mc_equity(hole, board, n_opp, samples, rng=None):
    """Monte-Carlo equity of `hole` vs n_opp random hands given `board`.

    hole/board may be card strings or eval7.Card. Returns win+tie-split frac.
    """
    if n_opp <= 0:
        return 1.0
    rng = rng or _DEFAULT_RNG
    h = parse(hole)
    b = parse(board)
    used = set(str(c) for c in h) | set(str(c) for c in b)
    deck = [c for c in ALL_CARDS if str(c) not in used]
    need = 5 - len(b)
    draws = 2 * n_opp + need
    if draws > len(deck):
        return 0.5
    sample = rng.sample
    evaluate = eval7.evaluate
    wins = 0.0
    n = 0
    for _ in range(samples):
        d = sample(deck, draws)
        full = b + d[:need]
        my = evaluate(h + full)
        idx = need
        best = -1
        ties = 0
        for _o in range(n_opp):
            ev = evaluate(d[idx:idx + 2] + full)
            idx += 2
            if ev > best:
                best = ev
                ties = 1
            elif ev == best:
                ties += 1
        if my > best:
            wins += 1.0
        elif my == best:
            wins += 1.0 / (ties + 1)
        n += 1
    return wins / n if n else 0.5
