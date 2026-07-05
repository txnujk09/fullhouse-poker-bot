"""Trace a single hand in detail: mybot's cards, every decision, the showdown."""
import sys, importlib.util
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from engine.game import PokerEngine

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

NAMES = ["mybot", "aggressor", "mathematician", "shark", "ref_bot_2", "template"]
bots = {n: load("bots/%s/bot.py" % n, "b_%s" % n) for n in NAMES}

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 99
hand_num = int(sys.argv[2]) if len(sys.argv) > 2 else 1
hand_seed = seed * 1000003 + hand_num
dealer = hand_num % len(NAMES)

eng = PokerEngine(
    hand_id="trace",
    bot_ids=list(NAMES),
    dealer_seat=dealer,
    starting_stacks={n: 10000 for n in NAMES},
    seed=hand_seed,
)
state = eng.start_hand()
# reveal mybot's cards from engine internals
for p in eng.players:
    if p.bot_id == "mybot":
        print("mybot hole:", [str(c) for c in p.hole_cards], "seat", p.seat)

steps = 0
while state.get("type") == "action_request":
    seat = state["seat_to_act"]
    bid = NAMES[seat]
    action = bots[bid].decide(state)
    if bid == "mybot":
        print("  >> MYBOT acts | street=%s board=%s pot=%d cur_bet=%d owed=%d my_stack=%d my_bet=%d -> %s"
              % (state["street"], state["community_cards"], state["pot"],
                 state["current_bet"], state["amount_owed"], state["your_stack"],
                 state["your_bet_this_street"], action))
    else:
        print("     %s: %s" % (bid, action))
    state = eng.apply_action(seat, action)
    steps += 1
    if steps > 500:
        break

print("\n--- result ---")
print("winners:", state.get("winners"))
print("revealed:", state.get("revealed_cards"))
print("final board:", state.get("community_cards"))
print("final stacks:", state.get("final_stacks"))
