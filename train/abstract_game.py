"""Abstract 6-max NLHE game (preflop + flop) for MCCFR training. NOT shipped.

Mirrors engine/game.py betting mechanics EXACTLY for the subset we train:
  - blinds 50/100, button fixed at seat 0 (SB=1, BB=2, UTG=3, MP=4, CO=5).
  - min-raise flooring, short all-in does NOT reopen action, BB option preflop.
  - correct multi-level side pots at showdown.
Differences (the abstraction, by design):
  - action set = {fold, check/call, raise x 2 pot-fractions} capped at R raises
    per street; an aggressive size that meets/exceeds stack snaps to all-in.
  - only preflop + flop are *bet*; the flop terminal samples one turn+river and
    resolves showdown (unbiased MCCFR chance sampling -> O(contenders) per
    terminal, so terminal cost stays negligible vs the regret-matching loop).

A faithful-mechanics check vs engine/game.py lives in tests_abstract_game().
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))   # reuse equity helpers
sys.path.insert(0, ROOT)

import eval7                                          # noqa: E402
from equity import ALL_CARDS, canonical_key          # noqa: E402

SMALL_BLIND = 50
BIG_BLIND = 100
STARTING_STACK = 10_000
N = 6                                                 # 6-max
BET_FRACS = (0.5, 1.0)                                # S = 2 sizes
RAISE_CAP = 2                                         # R = 2 raises/street
AGG_LABELS = ("rA", "rB")

# button fixed at seat 0
POS_NAMES = {0: "BTN", 1: "SB", 2: "BB", 3: "UTG", 4: "MP", 5: "CO"}
SB_SEAT, BB_SEAT = 1, 2
PREFLOP_ORDER = [3, 4, 5, 0, 1, 2]                    # UTG first
POSTFLOP_ORDER = [1, 2, 3, 4, 5, 0]                   # SB first

PF, FLOP, TERMINAL = 0, 1, 2


class State:
    __slots__ = ("n", "stack", "invested", "street_bet", "folded", "allin",
                 "street", "current_bet", "min_raise", "last_agg", "num_raises",
                 "to_act", "needs", "pot", "street_hist",
                 "preflop_raises", "preflop_aggressor", "flop_nplayers",
                 "terminal", "uncontested")

    def clone(self):
        s = State.__new__(State)
        s.n = self.n
        s.stack = self.stack[:]
        s.invested = self.invested[:]
        s.street_bet = self.street_bet[:]
        s.folded = self.folded[:]
        s.allin = self.allin[:]
        s.street = self.street
        s.current_bet = self.current_bet
        s.min_raise = self.min_raise
        s.last_agg = self.last_agg
        s.num_raises = self.num_raises
        s.to_act = self.to_act
        s.needs = set(self.needs)
        s.pot = self.pot
        s.street_hist = self.street_hist
        s.preflop_raises = self.preflop_raises
        s.preflop_aggressor = self.preflop_aggressor
        s.flop_nplayers = self.flop_nplayers
        s.terminal = self.terminal
        s.uncontested = self.uncontested
        return s


def _active(s, seat):
    return (not s.folded[seat]) and (not s.allin[seat]) and s.stack[seat] > 0


def new_hand():
    """Initial preflop state, all stacks 100bb, blinds posted, UTG to act."""
    s = State.__new__(State)
    s.n = N
    s.stack = [STARTING_STACK] * N
    s.invested = [0] * N
    s.street_bet = [0] * N
    s.folded = [False] * N
    s.allin = [False] * N
    s.street = PF
    s.current_bet = 0
    s.min_raise = BIG_BLIND
    s.last_agg = BIG_BLIND
    s.num_raises = 0
    s.needs = set(range(N))
    s.pot = 0
    s.street_hist = ()
    s.preflop_raises = 0
    s.preflop_aggressor = -1
    s.flop_nplayers = 0
    s.terminal = False
    s.uncontested = -1
    _put_in(s, SB_SEAT, SMALL_BLIND)
    _put_in(s, BB_SEAT, BIG_BLIND)
    s.current_bet = BIG_BLIND
    s.to_act = 3                                       # UTG
    return s


def _put_in(s, seat, amount):
    amount = max(0, min(amount, s.stack[seat]))
    s.stack[seat] -= amount
    s.street_bet[seat] += amount
    s.invested[seat] += amount
    s.pot += amount
    if s.street_bet[seat] > s.current_bet:
        s.current_bet = s.street_bet[seat]
    return amount


def _bet_target(s, seat, frac):
    """Total street-bet target for a first-in bet (owed == 0)."""
    inc = max(s.min_raise, int(round(frac * s.pot)))
    target = s.street_bet[seat] + inc
    if target - s.street_bet[seat] >= s.stack[seat]:
        target = s.street_bet[seat] + s.stack[seat]    # all-in
    return target


def _raise_target(s, seat, frac):
    """Total street-bet target for a raise (facing a bet)."""
    call_amt = s.current_bet - s.street_bet[seat]
    pot_if_call = s.pot + call_amt
    inc = max(s.min_raise, int(round(frac * pot_if_call)))
    target = s.current_bet + inc
    if target - s.street_bet[seat] >= s.stack[seat]:
        target = s.street_bet[seat] + s.stack[seat]    # all-in
    return target


def legal_actions(s):
    """List of (label, total_street_bet_target) for s.to_act.

    label in {'f','x','c','rA','rB'}; aggressive totals that collapse to the
    same amount (e.g. both snap to all-in) are de-duplicated by lowest index.

    Abstraction note: OPEN-LIMP is removed. A first-in preflop player (no raise
    yet) may only fold or raise, never flat-call the blind. This is standard
    raise-or-fold RFI -- it kills the (dominated) open-limp branch, removes the
    AA-limp training artifact, and shrinks the tree (all flops are raised pots).
    Cold-calling a preflop RAISE stays legal; flop checks/calls are unaffected.
    """
    seat = s.to_act
    owed = s.current_bet - s.street_bet[seat]
    stack = s.stack[seat]
    acts = []
    if owed == 0:
        acts.append(("x", s.street_bet[seat]))
        if s.num_raises < RAISE_CAP and stack > 0:
            _add_aggr(s, seat, acts, _bet_target)
    else:
        acts.append(("f", 0))
        can_aggr = s.num_raises < RAISE_CAP and stack > min(owed, stack)
        open_spot = (s.street == PF and s.num_raises == 0)   # first-in preflop
        if not (open_spot and can_aggr):     # keep call unless it'd be an open-limp
            acts.append(("c", s.street_bet[seat] + min(owed, stack)))
        if can_aggr:
            _add_aggr(s, seat, acts, _raise_target)
    return acts


def _add_aggr(s, seat, acts, target_fn):
    seen = set()
    for i, frac in enumerate(BET_FRACS):
        tgt = target_fn(s, seat, frac)
        if tgt <= s.current_bet:               # not a legal raise (no increase)
            continue
        if tgt in seen:                        # dup (snapped to same all-in)
            continue
        seen.add(tgt)
        acts.append((AGG_LABELS[i], tgt))


def apply(s, label, target=None):
    """Return a NEW state after s.to_act plays `label`. Sets s.terminal."""
    s = s.clone()
    seat = s.to_act
    if label == "f":
        s.folded[seat] = True
    elif label == "x":
        pass
    elif label == "c":
        owed = s.current_bet - s.street_bet[seat]
        _put_in(s, seat, min(owed, s.stack[seat]))
        if s.stack[seat] == 0:
            s.allin[seat] = True
    else:                                              # rA / rB
        if target is None:
            target = dict(legal_actions(s))[label]
        prev = s.current_bet
        _put_in(s, seat, target - s.street_bet[seat])
        if s.stack[seat] == 0:
            s.allin[seat] = True
        _handle_aggression(s, seat, s.current_bet - prev)
        s.num_raises += 1
        s.preflop_aggressor = seat if s.street == PF else s.preflop_aggressor
        if s.street == PF:
            s.preflop_raises = s.num_raises

    s.street_hist = s.street_hist + ((seat, label),)
    s.needs.discard(seat)

    remaining = [i for i in range(s.n) if not s.folded[i]]
    if len(remaining) == 1:
        s.terminal = True
        s.uncontested = remaining[0]
        return s

    nxt = _next_actor(s, seat)
    if nxt is not None:
        s.to_act = nxt
        return s
    return _advance_street(s)


def _handle_aggression(s, seat, raise_size):
    if raise_size >= s.last_agg:                       # full raise -> reopen
        s.last_agg = raise_size
        s.min_raise = raise_size
        s.needs = {i for i in range(s.n) if _active(s, i) and i != seat}
    # else short all-in: do not reopen


def _next_actor(s, from_seat):
    if not s.needs:
        return None
    for off in range(1, s.n + 1):
        t = (from_seat + off) % s.n
        if t in s.needs and _active(s, t):
            return t
    return None


def _advance_street(s):
    for i in range(s.n):
        s.street_bet[i] = 0
    s.current_bet = 0
    s.min_raise = BIG_BLIND
    s.last_agg = BIG_BLIND
    s.num_raises = 0
    s.street_hist = ()
    if s.street == PF:
        s.street = FLOP
        s.flop_nplayers = sum(1 for i in range(s.n) if not s.folded[i])
        if sum(1 for i in range(s.n) if _active(s, i)) < 2:
            s.terminal = True                          # all-in run-out
            return s
        s.needs = {i for i in range(s.n) if _active(s, i)}
        s.to_act = _first_postflop(s)
        return s
    # flop betting closed -> terminal showdown
    s.terminal = True
    return s


def _first_postflop(s):
    for seat in POSTFLOP_ORDER:
        if _active(s, seat):
            return seat
    return None


def compute_side_pots(s):
    """[(amount, eligible_seats_set)] mirroring engine _compute_side_pots."""
    in_players = [i for i in range(s.n) if not s.folded[i]]
    levels = sorted(set(s.invested[i] for i in range(s.n) if s.invested[i] > 0))
    pots = []
    prev = 0
    for lvl in levels:
        per = lvl - prev
        contributors = [i for i in range(s.n) if s.invested[i] >= lvl]
        amount = per * len(contributors)
        elig = {i for i in in_players if s.invested[i] >= lvl}
        if amount > 0 and elig:
            pots.append([amount, elig])
        prev = lvl
    if not pots:
        return [[s.pot, set(in_players)]]
    tot = sum(p[0] for p in pots)
    if tot != s.pot:
        pots[-1][0] += s.pot - tot
    return pots


def terminal_utils(s, holes, flop, deck_rest, rng, board5=None):
    """Net chip delta per seat at a terminal state (sum == 0).

    If `board5` (the full 5-card board) is given, it is used directly -- the
    standard chance-sampling scheme draws ONE turn+river per deal, shared across
    every terminal in that traversal (cheaper + lower variance). Otherwise a
    fresh turn+river is sampled from `deck_rest`.
    """
    net = [-s.invested[i] for i in range(s.n)]
    contenders = [i for i in range(s.n) if not s.folded[i]]
    if len(contenders) == 1:
        net[contenders[0]] += s.pot
        return net
    if board5 is None:
        board5 = flop + rng.sample(deck_rest, 2)
    score = {i: eval7.evaluate(holes[i] + board5) for i in contenders}
    for amount, elig in compute_side_pots(s):
        elig_c = [i for i in elig if i in score]
        if not elig_c:
            continue
        best = max(score[i] for i in elig_c)
        winners = [i for i in elig_c if score[i] == best]
        share, rem = divmod(amount, len(winners))
        for j, w in enumerate(winners):
            net[w] += share + (rem if j == 0 else 0)
    return net


# --------------------------------------------------------------------------- #
# Infoset keys (preflop = full path; flop = PUBLIC-STATE ABSTRACTION)
# --------------------------------------------------------------------------- #

_POTTYPE = {0: "limp", 1: "sr", 2: "3b", 3: "4b"}


def infoset_key(s, hole_class_or_bucket):
    """Key for the acting player. Preflop carries the full betting path; flop is
    abstracted to (pot_type, n_players, aggressor_pos) + flop betting history."""
    seat = s.to_act
    pos = POS_NAMES[seat]
    if s.street == PF:
        return ("pf", pos, hole_class_or_bucket, s.street_hist)
    agg = POS_NAMES.get(s.preflop_aggressor, "na")
    summ = (_POTTYPE.get(s.preflop_raises, "4b"), s.flop_nplayers, agg)
    return ("fl", pos, hole_class_or_bucket, summ, s.street_hist)


# --------------------------------------------------------------------------- #
# Faithful-mechanics validation vs engine/game.py
# --------------------------------------------------------------------------- #

def _to_engine(label, target):
    if label == "f":
        return {"action": "fold"}
    if label == "x":
        return {"action": "check"}
    if label == "c":
        return {"action": "call"}
    return {"action": "raise", "amount": target}      # engine snaps to all-in itself


def tests_abstract_game(n_hands=6000, seed=12345):
    """Drive the abstract game with random legal actions through preflop+flop,
    replaying identical chip amounts through the real engine, and assert
    betting-state parity (acting seat, pot, current_bet, every stack/street-bet/
    folded flag) at every decision point. Betting mechanics are card-independent,
    so cards are irrelevant -- this isolates exactly what MCCFR relies on."""
    import random
    from engine.game import PokerEngine
    rng = random.Random(seed)
    mism = []
    checked = 0
    for h in range(n_hands):
        bot_ids = ["p%d" % i for i in range(N)]
        eng = PokerEngine("h%d" % h, bot_ids, dealer_seat=0,
                          starting_stacks={b: STARTING_STACK for b in bot_ids},
                          seed=h + 1)
        est = eng.start_hand()
        s = new_hand()
        steps = 0
        while not s.terminal and est.get("type") == "action_request":
            seat = s.to_act
            ep = est["players"]
            ok = (seat == est["seat_to_act"] and s.pot == est["pot"]
                  and s.current_bet == est["current_bet"]
                  and s.stack[seat] == est["your_stack"]
                  and all(s.stack[i] == ep[i]["stack"] for i in range(N))
                  and all(s.street_bet[i] == ep[i]["bet_this_street"] for i in range(N))
                  and all(s.folded[i] == ep[i]["is_folded"] for i in range(N)))
            if not ok:
                mism.append((h, steps, seat, "pot", s.pot, est["pot"],
                             "cb", s.current_bet, est["current_bet"]))
                break
            checked += 1
            label, target = rng.choice(legal_actions(s))
            est = eng.apply_action(seat, _to_engine(label, target))
            s = apply(s, label, target)
            steps += 1
            if steps > 200:
                break
    return checked, mism


def tests_side_pots(n=4000, seed=99):
    """Random multi-all-in invested/folded vectors: abstract compute_side_pots
    must match engine _compute_side_pots (amounts + eligible seats)."""
    import random
    from engine.game import PokerEngine
    rng = random.Random(seed)
    mism = 0
    for _ in range(n):
        s = new_hand()
        s.invested = [rng.choice([0, 50, 100, 300, 1000, 5000, 10000]) for _ in range(N)]
        s.folded = [rng.random() < 0.3 for _ in range(N)]
        if not any(not s.folded[i] for i in range(N)):
            s.folded[0] = False
        s.pot = sum(s.invested)
        mine = [(a, frozenset(e)) for a, e in compute_side_pots(s)]
        eng = PokerEngine("sp", ["p%d" % i for i in range(N)], 0,
                          {("p%d" % i): STARTING_STACK for i in range(N)}, 0)
        for i in range(N):
            eng.players[i].total_invested = s.invested[i]
            eng.players[i].is_folded = s.folded[i]
        eng.pot = s.pot
        theirs = [(p["amount"], frozenset(pl.seat for pl in p["eligible"]))
                  for p in eng._compute_side_pots()]
        if mine != theirs:
            mism += 1
    return n, mism


if __name__ == "__main__":
    chk, mm = tests_abstract_game()
    print("betting-parity vs engine: checked %d decision points, mismatches %d"
          % (chk, len(mm)))
    for r in mm[:5]:
        print("   mismatch:", r)
    spn, spm = tests_side_pots()
    print("side-pot parity vs engine: %d random scenarios, mismatches %d" % (spn, spm))
