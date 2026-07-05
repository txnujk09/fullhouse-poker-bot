"""Stress-test mybot: run many non-deterministic 400-hand matches per seed,
report bust rate and chip-delta distribution. ref bots use global random, so
each run differs even at a fixed engine seed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "sandbox"))
from match import run_match

seeds = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 7, 13, 42, 99, 256, 777]
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
mybot_path = sys.argv[3] if len(sys.argv) > 3 else "bots/mybot/bot.py"  # A/B: stress any bot.py vs the refs

BOTS = {
    "mybot": mybot_path,
    "aggressor": "bots/aggressor/bot.py",
    "mathematician": "bots/mathematician/bot.py",
    "shark": "bots/shark/bot.py",
    "ref_bot_2": "bots/ref_bot_2/bot.py",
    "template": "bots/template/bot.py",
}

grand = []
for seed in seeds:
    deltas = []
    busts = 0
    errs = 0
    for r in range(runs):
        res = run_match("stress", BOTS, n_hands=400, seed=seed)
        d = res["chip_delta"]["mybot"]
        deltas.append(d)
        if d <= -10000:
            busts += 1
        if res["bot_errors"].get("mybot"):
            errs += 1
    deltas.sort()
    n = len(deltas)
    mean = sum(deltas) / n
    median = deltas[n // 2]
    wins = sum(1 for d in deltas if d > 0)
    grand.extend(deltas)
    print("seed %4d | mean %+7.0f median %+7d min %+7d max %+7d | win %2d/%d bust %d/%d err %d"
          % (seed, mean, median, deltas[0], deltas[-1], wins, n, busts, n, errs))

if grand:
    grand.sort()
    n = len(grand)
    print("-" * 90)
    print("OVERALL  | mean %+7.0f median %+7d min %+7d max %+7d | win %3d/%d bust %d/%d"
          % (sum(grand) / n, grand[n // 2], grand[0], grand[-1],
             sum(1 for d in grand if d > 0), n, sum(1 for d in grand if d <= -10000), n))
