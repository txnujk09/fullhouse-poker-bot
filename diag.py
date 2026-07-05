"""Diagnostic: localize where mybot bleeds/busts on a given seed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "sandbox"))
from match import run_match

BOTS = {
    "mybot": "bots/mybot/bot.py",
    "aggressor": "bots/aggressor/bot.py",
    "mathematician": "bots/mathematician/bot.py",
    "shark": "bots/shark/bot.py",
    "ref_bot_2": "bots/ref_bot_2/bot.py",
    "template": "bots/template/bot.py",
}

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 99
res = run_match("diag", BOTS, n_hands=400, seed=seed)

print("final delta:", res["chip_delta"]["mybot"])
errs = res["bot_errors"].get("mybot", [])
print("mybot errors (%d):" % len(errs), errs[:10])

prev = 10000
rows = []
for h in res["hands"]:
    fs = h.get("final_stacks", {})
    if "mybot" not in fs:
        continue
    cur = fs["mybot"]
    d = cur - prev
    rows.append((h["hand_num"], d, cur))
    prev = cur

# biggest single-hand losses
big = sorted(rows, key=lambda r: r[1])[:8]
print("\nbiggest single-hand losses (hand_num, delta, stack_after):")
for hn, d, st in big:
    print("  hand %3d: %+6d -> %d" % (hn, d, st))

# dump the worst hand in full (mybot seat unknown; show all)
worst_hn = big[0][0]
for h in res["hands"]:
    if h["hand_num"] == worst_hn:
        print("\n=== WORST HAND %d detail ===" % worst_hn)
        print("board:", h.get("community_cards"))
        print("revealed:", h.get("revealed_cards"))
        print("winners:", h.get("winners"))
        print("action_log:")
        for a in h.get("action_log", []):
            print("   seat %s %-12s %s" % (a.get("seat"), a.get("action"), a.get("amount")))
        break

# show stack trajectory at coarse intervals
print("\nstack trajectory:")
for hn, d, st in rows:
    if hn % 25 == 0 or st == 0:
        print("  hand %3d: stack=%d" % (hn, st))
    if st == 0:
        print("  *** BUSTED at hand %d ***" % hn)
        break
