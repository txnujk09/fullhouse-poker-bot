"""Faithful in-process match replay; verbose-dump one target hand with carried
stacks + accumulated match_action_log (mirrors sandbox/match.py loop)."""
import sys, importlib.util
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from engine.game import PokerEngine, STARTING_STACK

MATCH_LOG_MAX = 200

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

NAMES = ["mybot", "aggressor", "mathematician", "shark", "ref_bot_2", "template"]
bots = {n: load("bots/%s/bot.py" % n, "b_%s" % n) for n in NAMES}

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 99
target = int(sys.argv[2]) if len(sys.argv) > 2 else 7
n_hands = target + 1

stacks = {n: STARTING_STACK for n in NAMES}
match_log = []
dealer = 0

for hand_num in range(n_hands):
    alive = [b for b in NAMES if stacks[b] > 0]
    if len(alive) < 2:
        break
    hand_seed = seed * 1000003 + hand_num
    eng = PokerEngine(hand_id="h%d" % hand_num, bot_ids=alive,
                      dealer_seat=dealer % len(alive),
                      starting_stacks={b: stacks[b] for b in alive},
                      seed=hand_seed)
    state = eng.start_hand()
    if state.get("type") == "action_request":
        state["match_action_log"] = match_log[-MATCH_LOG_MAX:]
    show = (hand_num == target)
    if show:
        for p in eng.players:
            if p.bot_id == "mybot":
                print("\n### HAND %d | mybot hole %s seat %d | stacks=%s" %
                      (hand_num, [str(c) for c in p.hole_cards], p.seat,
                       {b: stacks[b] for b in alive}))
    while state.get("type") == "action_request":
        seat = state["seat_to_act"]
        bid = alive[seat]
        action = bots[bid].decide(state)
        if show:
            tag = ">> MYBOT" if bid == "mybot" else ("   " + bid)
            if bid == "mybot":
                print("  %s | st=%s board=%s pot=%d cur=%d owed=%d stk=%d mybet=%d -> %s"
                      % (tag, state["street"], state["community_cards"], state["pot"],
                         state["current_bet"], state["amount_owed"], state["your_stack"],
                         state["your_bet_this_street"], action))
            else:
                print("  %s -> %s" % (tag, action))
        match_log.append({"hand_num": hand_num, "seat": seat, "bot_id": bid,
                          "action": action.get("action"), "amount": action.get("amount")})
        state = eng.apply_action(seat, action)
        if state.get("type") == "action_request":
            state["match_action_log"] = match_log[-MATCH_LOG_MAX:]
    if show:
        print("  --- winners:", state.get("winners"))
        print("  --- revealed:", state.get("revealed_cards"))
        print("  --- board:", state.get("community_cards"))
        print("  --- final stacks:", state.get("final_stacks"))
    for b, s in state.get("final_stacks", {}).items():
        stacks[b] = s
    dealer += 1
