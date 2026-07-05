"""Cross-validate the shipped bot's RFI infoset-key construction against the
trainer's ground truth (abstract_game.infoset_key -> export.key_to_str).

A translation bug here would make the bot look up the WRONG blueprint entry and
take a wrong action -- worse than falling back. So we drive the REAL engine to
every 6-handed raise-first-in spot (across button rotations), capture the exact
game_state the bot will see, and assert:
  bots/cfrbot/bot.py:_rfi_key(state)  ==  key_to_str(infoset_key(abstract_state))

Also smoke-tests the action mapping (rA/rB sizing + fold) for legality.

Run:  .venv/bin/python train/test_translation.py
"""
import os
import sys
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, ROOT)

from engine.game import PokerEngine                         # noqa: E402
from equity import canonical_key                            # noqa: E402
from abstract_game import (new_hand, apply, infoset_key,    # noqa: E402
                           PREFLOP_ORDER, STARTING_STACK)
from export_blueprint import key_to_str                     # noqa: E402


def _load_bot():
    path = os.path.join(ROOT, "bots", "cfrbot", "bot.py")
    spec = importlib.util.spec_from_file_location("cfrbot_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _abstract_rfi_key(abs_seat, hand_class):
    """Ground-truth key for an RFI by abstract seat `abs_seat` (everyone earlier
    in PREFLOP_ORDER has folded)."""
    s = new_hand()
    for ps in PREFLOP_ORDER:
        if ps == abs_seat:
            break
        s = apply(s, "f")                       # folds advance in PREFLOP_ORDER
    assert s.to_act == abs_seat, (s.to_act, abs_seat)
    return key_to_str(infoset_key(s, hand_class))


def test_keys():
    bot = _load_bot()
    bids = ["p%d" % i for i in range(6)]
    checked = 0
    mism = []
    # rotate the button through every seat so seat<->position mapping is exercised
    for dealer in range(6):
        eng = PokerEngine("t%d" % dealer, bids, dealer_seat=dealer,
                          starting_stacks={b: STARTING_STACK for b in bids},
                          seed=100 + dealer)
        st = eng.start_hand()
        steps = 0
        while st.get("type") == "action_request":
            seat = st["seat_to_act"]
            abs_seat = (seat - dealer) % 6      # engine seat -> abstract seat
            cards = st.get("your_cards") or []
            bot_key = bot._rfi_key(st)
            # every spot reached by all-folds IS an RFI spot; bot must build a key
            if bot_key is None:
                mism.append((dealer, seat, "bot returned None at RFI spot"))
            else:
                hand = canonical_key(cards[0], cards[1])
                truth = _abstract_rfi_key(abs_seat, hand)
                if bot_key != truth:
                    mism.append((dealer, seat, abs_seat, bot_key, truth))
                else:
                    checked += 1
            st = eng.apply_action(seat, {"action": "fold"})
            steps += 1
            if steps > 10:
                break
    return checked, mism


def test_action_mapping():
    """With a synthetic blueprint, _blueprint_preflop must return a legal action
    and size rA/rB sensibly (>= min raise, <= all-in)."""
    bot = _load_bot()
    bids = ["p%d" % i for i in range(6)]
    eng = PokerEngine("am", bids, dealer_seat=0,
                      starting_stacks={b: STARTING_STACK for b in bids}, seed=7)
    st = eng.start_hand()                       # UTG (seat 3) to act, RFI
    key = bot._rfi_key(st)
    assert key is not None, "expected an RFI key for UTG open"
    bad = []
    for lab in ("f", "rA", "rB"):
        bot._BP_STRAT = {key: {lab: 1.0}}       # force this label
        act = bot._blueprint_preflop(st, None)
        if act is None or act.get("action") not in ("fold", "raise", "all_in"):
            bad.append((lab, act))
            continue
        if lab in ("rA", "rB") and act["action"] == "raise":
            amt = act["amount"]
            min_to = st.get("min_raise_to")
            mx = st.get("your_stack") + st.get("your_bet_this_street", 0)
            if not (min_to <= amt <= mx):
                bad.append((lab, "amount %d out of [%s,%s]" % (amt, min_to, mx)))
    bot._BP_STRAT = {}                          # restore
    # rB should be a bigger (or equal, if all-in) raise than rA
    return bad


if __name__ == "__main__":
    chk, mism = test_keys()
    print("RFI key cross-check: %d spots matched, %d mismatches" % (chk, len(mism)))
    for r in mism[:10]:
        print("   MISMATCH:", r)
    bad = test_action_mapping()
    print("action-mapping legality: %s" % ("OK" if not bad else "FAIL %s" % bad))
    ok = (not mism) and (not bad)
    print("\n%s" % ("ALL TRANSLATION CHECKS PASS" if ok else "*** TRANSLATION CHECKS FAILED ***"))
    sys.exit(0 if ok else 1)
