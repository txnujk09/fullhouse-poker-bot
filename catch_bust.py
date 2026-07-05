"""Loop a seed until mybot busts (or <=threshold), then dump the worst hand's
full action log + showdown so we can localize the leak. Non-deterministic refs."""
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
thresh = int(sys.argv[2]) if len(sys.argv) > 2 else -10000
max_tries = int(sys.argv[3]) if len(sys.argv) > 3 else 60

res = None
for t in range(max_tries):
    r = run_match("catch", BOTS, n_hands=400, seed=seed)
    if r["chip_delta"]["mybot"] <= thresh:
        res = r
        print("caught bad run on try %d, delta=%d" % (t + 1, r["chip_delta"]["mybot"]))
        break
if res is None:
    print("no run <= %d in %d tries" % (thresh, max_tries))
    sys.exit(0)

# reconstruct mybot per-hand deltas
prev = 10000
rows = []
for h in res["hands"]:
    fs = h.get("final_stacks", {})
    if "mybot" not in fs:
        continue
    cur = fs["mybot"]
    rows.append((h["hand_num"], cur - prev, cur))
    prev = cur

big = sorted(rows, key=lambda r: r[1])[:6]
print("\nbiggest single-hand losses (hand_num, delta, stack_after):")
for hn, d, st in big:
    print("  hand %3d: %+7d -> %d" % (hn, d, st))

worst_hn = big[0][0]
for h in res["hands"]:
    if h["hand_num"] == worst_hn:
        print("\n=== WORST HAND %d ===" % worst_hn)
        print("board:", h.get("community_cards"))
        print("revealed:", h.get("revealed_cards"))
        print("winners:", h.get("winners"))
        print("seats:", h.get("seats") or h.get("players"))
        print("action_log:")
        for a in h.get("action_log", []):
            print("   seat %s %-12s %s street=%s" %
                  (a.get("seat"), a.get("action"), a.get("amount"), a.get("street")))
        break
