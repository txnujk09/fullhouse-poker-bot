"""Regression guard: with the blueprint disabled (CFRBOT_NO_BP), bots/cfrbot's
HEURISTIC must match the floor (bots/mybot) on every NON-PAIR hand, and may
differ ONLY when the hero holds a pocket pair -- the candidate-only pair-equity
bugfix (the floor drops all 13 pairs from PREFLOP_EQ and folds AA/KK/QQ UTG;
cfrbot fills them in). Drives random 6-handed hands through the real engine and
compares the two decisions at every action request.

Run:  .venv/bin/python train/test_equiv.py
"""
import os
import sys
import importlib.util
import random

# Disable the blueprint so we isolate the heuristic path (must be set before the
# cfrbot module is imported -- _load_blueprint() runs at import time).
os.environ["CFRBOT_NO_BP"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from engine.game import PokerEngine, STARTING_STACK          # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _is_pair(cards):
    """Hero holds a pocket pair (the only class where cfrbot may diverge)."""
    return len(cards) >= 2 and cards[0][0] == cards[1][0]


def main():
    floor = _load(os.path.join(ROOT, "bots", "mybot", "bot.py"), "floor_eq")
    cand = _load(os.path.join(ROOT, "bots", "cfrbot", "bot.py"), "cand_eq")
    assert not cand._BP_STRAT, "blueprint should be disabled via CFRBOT_NO_BP for this test"
    floor.decide({"type": "warmup"})
    cand.decide({"type": "warmup"})

    bids = ["p%d" % i for i in range(6)]
    mism = 0            # UNEXPECTED mismatches (non-pair hands) -> failures
    pair_diffs = 0      # expected divergences on pocket pairs (the bugfix)
    decisions = 0
    rng = random.Random(2024)
    for h in range(300):
        floor._RNG.seed(0xC0FFEE)
        cand._RNG.seed(0xC0FFEE)
        eng = PokerEngine("h%d" % h, bids, dealer_seat=h % 6,
                          starting_stacks={b: STARTING_STACK for b in bids},
                          seed=h + 1)
        st = eng.start_hand()
        steps = 0
        while st.get("type") == "action_request":
            a_floor = floor.decide(st)
            a_cand = cand.decide(st)
            decisions += 1
            if a_floor != a_cand:
                if _is_pair(st.get("your_cards") or []):
                    pair_diffs += 1            # expected: the pair-equity bugfix
                else:
                    mism += 1                  # UNEXPECTED: non-pair divergence
                    if mism <= 5:
                        print("  MISMATCH h%d step%d seat%d cards=%s: floor=%s cand=%s"
                              % (h, steps, st["seat_to_act"], st.get("your_cards"),
                                 a_floor, a_cand))
            # advance the engine using the floor's action (same for both)
            st = eng.apply_action(st["seat_to_act"], a_floor)
            steps += 1
            if steps > 200:
                break
    print("heuristic equivalence: %d decisions, %d non-pair mismatches, %d expected pair diffs"
          % (decisions, mism, pair_diffs))
    print("\n%s" % ("NON-PAIR EQUIVALENCE PASS (pairs diverge by design: pair-equity bugfix)"
                    if mism == 0 else "*** NON-PAIR EQUIVALENCE FAILED ***"))
    sys.exit(0 if mism == 0 else 1)


if __name__ == "__main__":
    main()
