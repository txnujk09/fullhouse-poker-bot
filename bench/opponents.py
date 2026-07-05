"""Stage 0 bench opponents (NOT shipped).

Five genuinely strong, behaviourally distinct archetypes built on a shared
equity-driven engine (BaseBot). Each is a class with per-match state (its own
RNG + per-hand equity cache) so the arena gets clean isolation by creating a
fresh instance per match. Differences are pure strategy knobs (PF / POST):

  TAG     tight-aggressive near-GTO: narrow value-heavy ranges, balanced bluffs
  LAG     loose-aggressive maniac:   wide ranges, high barrel/bluff, light folds
  Station calling station:           calls far too wide, almost never bluffs
  Reg     balanced position reg:     solid disciplined all-rounder
  Merger  thin-value merger:         value-centric, bets thin, bluffs little

Equity vs random (from equity.py) is shared by all, so the gaps come from
ranges/aggression/discipline, which is exactly what we want to measure.
"""
import random

from equity import preflop_equity, mc_equity, parse
from common import (BIG_BLIND, n_live, lateness, preflop_action_counts,
                    hand_features, make_raise, bet_frac, raise_frac,
                    safe_check_fold)

_SAMPLES = {"flop": 180, "turn": 220, "river": 320}


class BaseBot:
    NAME = "Base"
    PF = {}
    POST = {}

    def __init__(self, seed=0):
        self.rng = random.Random(seed & 0x7FFFFFFF)
        self._eq = {}

    # -- equity (cached per street/opp count within a hand) ------------------
    def equity(self, state, hole, board, n_opp):
        key = (state.get("hand_id"), state.get("street"), len(board), n_opp)
        v = self._eq.get(key)
        if v is None:
            s = _SAMPLES.get(state.get("street"), 200)
            v = mc_equity(hole, board, max(1, n_opp), s, self.rng)
            self._eq[key] = v
        return v

    # -- entry ---------------------------------------------------------------
    def act(self, state):
        try:
            if state.get("type") == "warmup":
                return {"action": "check"}
            cards = state.get("your_cards") or []
            if len(cards) < 2:
                return safe_check_fold(state)
            board = state.get("community_cards") or []
            if state.get("street", "preflop") == "preflop" and not board:
                return self.preflop(state)
            return self.postflop(state, parse(cards), parse(board))
        except Exception:
            return safe_check_fold(state)

    # -- preflop -------------------------------------------------------------
    def preflop(self, state):
        P = self.PF
        cards = state["your_cards"]
        nl = n_live(state)
        n_opp = max(1, nl - 1)
        eq1 = preflop_equity(cards, 1)          # stable hand-strength rank
        eqm = preflop_equity(cards, n_opp)       # multiway equity for pot odds
        can_check = state.get("can_check", False)
        owed = state.get("amount_owed", 0) or 0
        pot = state.get("pot", 0) or 0
        stack = state.get("your_stack", 0) or 0
        mybet = state.get("your_bet_this_street", 0) or 0
        eff = stack + mybet
        late = lateness(state) >= 0.55
        n_raises, limps = preflop_action_counts(state)
        pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0
        commit_frac = owed / max(1, eff)

        if n_raises == 0:
            open_thr = P["open_eq"] + (0.0 if late else 0.035) + 0.02 * max(0, nl - 2) / 4.0
            if eq1 >= open_thr:
                return make_raise(state, (P["open_size_bb"] + limps) * BIG_BLIND)
            if P.get("limp_eq") is not None and eq1 >= P["limp_eq"]:
                if can_check:
                    return {"action": "check"}
                if owed <= BIG_BLIND:
                    return {"action": "call"}
            if can_check:
                return {"action": "check"}
            if owed <= BIG_BLIND and late and eq1 >= P.get("complete_eq", 1.1):
                return {"action": "call"}
            return {"action": "fold"}

        facing_3bet = n_raises >= 2
        if not facing_3bet and eq1 >= P["threebet_eq"]:
            return raise_frac(state, P.get("threebet_frac", 1.0))
        if facing_3bet and eq1 >= P["fourbet_eq"]:
            return raise_frac(state, 1.0)

        if P.get("station") and eqm >= P["station_call_eq"] and commit_frac <= P.get("station_max_commit", 0.5):
            return {"action": "call"}
        if not facing_3bet and eq1 >= P["flat_eq"] and pot_odds <= P.get("flat_max_potodds", 0.40):
            return {"action": "call"}
        if facing_3bet and eq1 >= P.get("flat_3bet_eq", 2.0) and pot_odds <= 0.35:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    # -- postflop ------------------------------------------------------------
    def postflop(self, state, hole, board):
        P = self.POST
        rng = self.rng
        n_opp = max(1, n_live(state) - 1)
        eq = self.equity(state, hole, board, n_opp)
        feat = hand_features(hole, board)
        cat, commit, draw, outs = feat["cat"], feat["commit"], feat["draw"], feat["outs"]
        can_check = state.get("can_check", False)
        owed = state.get("amount_owed", 0) or 0
        pot = state.get("pot", 0) or 0
        stack = state.get("your_stack", 0) or 0
        mybet = state.get("your_bet_this_street", 0) or 0
        eff = stack + mybet
        nboard = len(board)
        flop, turn = nboard == 3, nboard == 4
        river = nboard == 5
        cards_to_come = 5 - nboard
        de = min(0.9, outs * (0.04 if cards_to_come >= 2 else 0.02))
        late = lateness(state) >= 0.55

        if can_check:
            if commit >= 2 or cat >= 3:
                return bet_frac(state, P.get("value_size", 0.7))
            if cat >= 2:                                   # top pair / overpair
                if flop or P.get("barrel_made") or rng.random() < P.get("barrel_freq", 0.0):
                    return bet_frac(state, P.get("value_size", 0.6))
                return {"action": "check"}
            if P.get("thin_value") and cat >= 1 and eq >= P.get("thin_eq", 0.55) \
                    and not (river and n_opp >= 2):
                return bet_frac(state, P.get("thin_size", 0.45))
            if draw and eq >= 0.30 and (flop or turn) and n_opp <= 2 \
                    and rng.random() < P.get("semibluff_freq", 0.5):
                return bet_frac(state, P.get("semibluff_size", 0.55))
            if n_opp <= 2 and (late or flop) and rng.random() < P.get("bluff_freq", 0.0):
                return bet_frac(state, P.get("bluff_size", 0.5))
            return {"action": "check"}

        # facing a bet
        pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0
        commit_frac = owed / max(1, eff)
        stack_off = commit_frac >= 0.55
        big_bet = (not stack_off) and (commit_frac >= 0.28 or owed >= 0.70 * pot)
        disc = P.get("bet_discount_big", 0.12) if (big_bet or stack_off) else P.get("bet_discount", 0.05)
        eff_eq = eq - disc

        if commit >= 2 and not (big_bet or stack_off) and eff_eq >= P.get("raise_value_eq", 0.60):
            return raise_frac(state, P.get("raise_size", 0.8))

        if stack_off:
            if commit >= P.get("stackoff_commit", 2):
                return {"action": "call"}
            if draw and de >= pot_odds + 0.05 and P.get("stackoff_draw"):
                return {"action": "call"}
            return {"action": "fold"}

        if big_bet:
            if commit >= P.get("bigcall_commit", 2):
                return {"action": "call"}
            if eff_eq >= pot_odds + P.get("bigcall_margin", 0.04):
                return {"action": "call"}
            if draw and de >= pot_odds + 0.02:
                return {"action": "call"}
            return {"action": "fold"}

        # small / normal bet
        if eff_eq >= pot_odds + P.get("call_margin", 0.04):
            return {"action": "call"}
        if draw and de >= pot_odds and commit_frac <= 0.25:
            return {"action": "call"}
        if cat == 0 and not draw and n_opp == 1 and rng.random() < P.get("bluff_raise_freq", 0.0):
            return raise_frac(state, 0.8)
        return {"action": "fold"}


# --------------------------------------------------------------------------- #
# Archetypes
# --------------------------------------------------------------------------- #

class TAG(BaseBot):
    NAME = "TAG"
    PF = {"open_eq": 0.585, "open_size_bb": 2.7, "threebet_eq": 0.635,
          "threebet_frac": 1.0, "fourbet_eq": 0.70, "flat_eq": 0.56,
          "flat_max_potodds": 0.36, "flat_3bet_eq": 0.62}
    POST = {"value_size": 0.66, "barrel_freq": 0.55, "semibluff_freq": 0.60,
            "semibluff_size": 0.60, "bluff_freq": 0.18, "bluff_size": 0.60,
            "call_margin": 0.04, "bet_discount": 0.06, "bet_discount_big": 0.13,
            "raise_value_eq": 0.60, "raise_size": 0.85, "bigcall_margin": 0.05,
            "bluff_raise_freq": 0.06}


class LAG(BaseBot):
    NAME = "LAG"
    PF = {"open_eq": 0.520, "open_size_bb": 3.0, "threebet_eq": 0.560,
          "threebet_frac": 1.2, "fourbet_eq": 0.64, "flat_eq": 0.49,
          "flat_max_potodds": 0.45, "flat_3bet_eq": 0.58, "complete_eq": 0.50}
    POST = {"value_size": 0.80, "barrel_made": True, "barrel_freq": 0.70,
            "semibluff_freq": 0.85, "semibluff_size": 0.80, "bluff_freq": 0.45,
            "bluff_size": 0.80, "call_margin": 0.00, "bet_discount": 0.02,
            "bet_discount_big": 0.06, "raise_value_eq": 0.55, "raise_size": 1.0,
            "bigcall_margin": 0.00, "bluff_raise_freq": 0.20}


class Station(BaseBot):
    NAME = "Station"
    PF = {"open_eq": 0.660, "open_size_bb": 3.0, "threebet_eq": 0.720,
          "fourbet_eq": 0.80, "flat_eq": 0.47, "flat_max_potodds": 0.50,
          "station": True, "station_call_eq": 0.42, "station_max_commit": 0.50,
          "limp_eq": 0.50, "flat_3bet_eq": 0.66}
    POST = {"value_size": 0.55, "barrel_freq": 0.0, "semibluff_freq": 0.0,
            "bluff_freq": 0.0, "call_margin": -0.10, "bet_discount": 0.0,
            "bet_discount_big": 0.04, "raise_value_eq": 0.72, "raise_size": 0.7,
            "bigcall_margin": -0.05, "bigcall_commit": 1, "stackoff_commit": 1,
            "thin_value": False, "bluff_raise_freq": 0.0}


class Reg(BaseBot):
    NAME = "Reg"
    PF = {"open_eq": 0.565, "open_size_bb": 2.5, "threebet_eq": 0.615,
          "threebet_frac": 1.0, "fourbet_eq": 0.68, "flat_eq": 0.545,
          "flat_max_potodds": 0.38, "flat_3bet_eq": 0.60}
    POST = {"value_size": 0.62, "barrel_freq": 0.40, "semibluff_freq": 0.55,
            "semibluff_size": 0.55, "bluff_freq": 0.22, "bluff_size": 0.55,
            "call_margin": 0.03, "bet_discount": 0.06, "bet_discount_big": 0.12,
            "raise_value_eq": 0.60, "raise_size": 0.80, "bigcall_margin": 0.05,
            "bluff_raise_freq": 0.08}


class Merger(BaseBot):
    NAME = "Merger"
    PF = {"open_eq": 0.575, "open_size_bb": 2.7, "threebet_eq": 0.625,
          "threebet_frac": 1.0, "fourbet_eq": 0.70, "flat_eq": 0.55,
          "flat_max_potodds": 0.38, "flat_3bet_eq": 0.61}
    POST = {"value_size": 0.62, "thin_value": True, "thin_eq": 0.56,
            "thin_size": 0.45, "barrel_made": True, "barrel_freq": 0.50,
            "semibluff_freq": 0.45, "semibluff_size": 0.50, "bluff_freq": 0.08,
            "bluff_size": 0.50, "call_margin": 0.02, "bet_discount": 0.05,
            "bet_discount_big": 0.10, "raise_value_eq": 0.58, "raise_size": 0.70,
            "bigcall_margin": 0.04, "bluff_raise_freq": 0.03}


REGISTRY = {"tag": TAG, "lag": LAG, "station": Station, "reg": Reg, "merger": Merger}
