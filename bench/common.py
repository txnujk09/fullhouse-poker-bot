"""Shared helpers for the Stage 0 bench opponents (NOT shipped).

Position inference (the engine state has no button field, so we read the
blinds out of action_log), made-hand classification, and legal-action
builders. Mirrors the conventions the engine and the floor bot use.
"""
import eval7
from equity import RANK_IDX

BIG_BLIND = 100

_HAND_ORDER = {"High Card": 0, "Pair": 1, "Two Pair": 2, "Trips": 3,
               "Straight": 4, "Flush": 5, "Full House": 6, "Quads": 7,
               "Straight Flush": 8}


# --------------------------------------------------------------------------- #
# Table / position
# --------------------------------------------------------------------------- #

def n_live(state):
    return sum(1 for p in (state.get("players") or []) if not p.get("is_folded"))


def lateness(state):
    """0.0 (acts first postflop, worst) .. 1.0 (button, acts last, best)."""
    players = state.get("players") or []
    n = len(players)
    if n <= 1:
        return 1.0
    sb = bb = None
    for a in (state.get("action_log") or []):
        act = a.get("action")
        if act == "small_blind" and sb is None:
            sb = a.get("seat")
        elif act == "big_blind" and bb is None:
            bb = a.get("seat")
    me = state.get("seat_to_act", 0)
    if sb is not None:
        button = sb if n == 2 else (sb - 1) % n
    elif bb is not None:
        button = (bb - 1) % n if n == 2 else (bb - 2) % n
    else:
        button = (me - 1) % n
    players_after = (button - me) % n        # 0 = button = acts last postflop
    return 1.0 - players_after / max(1, n - 1)


def preflop_action_counts(state):
    """(#raises beyond blinds, #limp-calls) so far this hand preflop."""
    raises = limps = 0
    for a in (state.get("action_log") or []):
        act = a.get("action")
        if act in ("raise", "all_in"):
            raises += 1
        elif act == "call":
            limps += 1
    return raises, limps


# --------------------------------------------------------------------------- #
# Made-hand features
# --------------------------------------------------------------------------- #

def draw_flags(hole, board):
    """(flush_draw, open-ended/double-gutter straight draw). hole/board=Card."""
    if len(board) >= 5:
        return False, False
    cards = hole + board
    suits = {}
    for c in cards:
        s = str(c)[1]
        suits[s] = suits.get(s, 0) + 1
    fd = any(v == 4 for v in suits.values())
    ranks = set(RANK_IDX[str(c)[0]] for c in cards)
    if RANK_IDX["A"] in ranks:
        ranks.add(-1)
    oesd = False
    for lo in range(-1, 9):
        if sum(1 for i in range(4) if (lo + i) in ranks) == 4:
            oesd = True
            break
    return fd, oesd


def hand_features(hole, board):
    """Classify our made hand.

    cat:    0 air/ace-high, 1 weak/middle pair, 2 top pair/overpair,
            3 two-pair..flush, 4 full house+.
    commit: 2 stack-off worthy (trips+), 1 value (two pair / top pair), 0 weak.
    """
    evaluate = eval7.evaluate
    score = evaluate(hole + board)
    mr = _HAND_ORDER.get(eval7.handtype(score), 0)
    fd, oesd = draw_flags(hole, board)
    hole_ranks = sorted((RANK_IDX[str(c)[0]] for c in hole), reverse=True)
    board_rlist = [RANK_IDX[str(c)[0]] for c in board]
    top_board = max(board_rlist) if board_rlist else -1
    paired_board = len(set(board_rlist)) < len(board_rlist)

    if mr >= 2:
        cat = 4 if mr >= 6 else 3
    elif mr == 1:
        if hole_ranks[0] == hole_ranks[1]:                 # pocket pair
            cat = 2 if hole_ranks[0] > top_board else 1
        else:
            paired = [r for r in hole_ranks if r in board_rlist]
            if not paired:
                cat = 0
            elif max(paired) == top_board:
                cat = 2
            else:
                cat = 1
    else:
        cat = 0

    if len(board) >= 5 and score == evaluate(list(board)):  # play the board
        cat, mr = 0, 0

    commit = 2 if mr >= 3 else (1 if (mr == 2 or cat == 2) else 0)
    outs = 15 if (fd and oesd) else (9 if fd else (8 if oesd else 0))
    return {"cat": cat, "mr": mr, "commit": commit, "draw": (fd or oesd),
            "fd": fd, "oesd": oesd, "outs": outs, "paired_board": paired_board}


# --------------------------------------------------------------------------- #
# Legal-action builders (amount = TOTAL bet-to, engine snaps/clamps)
# --------------------------------------------------------------------------- #

def make_raise(state, target_total):
    bet = state.get("your_bet_this_street", 0) or 0
    stack = state.get("your_stack", 0) or 0
    max_to = stack + bet
    min_to = state.get("min_raise_to", bet + BIG_BLIND) or (bet + BIG_BLIND)
    t = int(max(min_to, min(round(target_total), max_to)))
    if t >= max_to:
        return {"action": "all_in"}
    return {"action": "raise", "amount": t}


def bet_frac(state, frac):
    """First-in bet of frac*pot (we currently face no bet)."""
    return make_raise(state, round(frac * (state.get("pot", 0) or 0)))


def raise_frac(state, frac):
    """Raise to current_bet + frac*pot (we face a bet)."""
    cur = state.get("current_bet", 0) or 0
    pot = state.get("pot", 0) or 0
    return make_raise(state, cur + round(frac * pot))


def safe_check_fold(state):
    return {"action": "check"} if state.get("can_check") else {"action": "fold"}
