"""Test harness (architecture §8): the empirical gate for every bot change.

Two reports:
  A) MATCH STATS — many seeded, faithful (subprocess) 400-hand 6-bot matches.
     Per seed and overall: cumulative chip-delta mean ± stdev, median, min, max,
     bb/100, win rate, bust rate. Refs use unseeded global random, so repeated
     runs at one engine seed sample real variance.
  B) DECISION TIMING — in-process replay of real hands; times mybot.decide() on
     every state it faces -> p50/p95/p99/max + count. Catches the 2 s budget
     risk the runner enforces (a blown budget spawns a zombie on the 0.5 core).

Usage:
  python harness.py                       # default seeds, 10 runs, + timing
  python harness.py --seeds 1,7,99 --runs 20
  python harness.py --timing-only
  python harness.py --no-timing
"""
import argparse
import importlib.util
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sandbox"))

from match import run_match               # faithful subprocess match
from engine.game import PokerEngine, STARTING_STACK

NAMES = ["mybot", "aggressor", "mathematician", "shark", "ref_bot_2", "template"]
BOTS = {n: "bots/%s/bot.py" % n for n in NAMES}
BIG_BLIND = 100
N_HANDS = 400


def _stdev(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


def _pct(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    i = min(len(sorted_xs) - 1, int(q * (len(sorted_xs) - 1) + 0.5))
    return sorted_xs[i]


# --------------------------------------------------------------------------- #
# A) Match stats
# --------------------------------------------------------------------------- #
def match_stats(seeds, runs):
    print("=" * 92)
    print("MATCH STATS  —  %d seeds x %d runs = %d faithful 400-hand matches"
          % (len(seeds), runs, len(seeds) * runs))
    print("=" * 92)
    print("%-6s | %8s %7s | %8s %8s %8s | %7s | %5s %5s"
          % ("seed", "mean", "stdev", "median", "min", "max", "bb/100", "win", "bust"))
    print("-" * 92)
    grand = []
    for seed in seeds:
        ds = []
        for _ in range(runs):
            r = run_match("harness", BOTS, n_hands=N_HANDS, seed=seed)
            ds.append(r["chip_delta"]["mybot"])
        ds.sort()
        grand.extend(ds)
        n = len(ds)
        mean = sum(ds) / n
        print("%-6d | %+8.0f %7.0f | %+8d %+8d %+8d | %+7.1f | %2d/%-2d %2d/%-2d"
              % (seed, mean, _stdev(ds), ds[n // 2], ds[0], ds[-1],
                 mean / N_HANDS, sum(1 for d in ds if d > 0), n,
                 sum(1 for d in ds if d <= -STARTING_STACK), n))
    if grand:
        grand.sort()
        n = len(grand)
        mean = sum(grand) / n
        print("-" * 92)
        print("%-6s | %+8.0f %7.0f | %+8d %+8d %+8d | %+7.1f | %2d/%-2d %2d/%-2d"
              % ("ALL", mean, _stdev(grand), grand[n // 2], grand[0], grand[-1],
                 mean / N_HANDS, sum(1 for d in grand if d > 0), n,
                 sum(1 for d in grand if d <= -STARTING_STACK), n))
    return grand


# --------------------------------------------------------------------------- #
# B) Decision timing (in-process, real states)
# --------------------------------------------------------------------------- #
def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def decision_timing(seeds, hands_per_seed):
    print()
    print("=" * 92)
    print("DECISION TIMING  —  in-process mybot.decide() over real states")
    print("=" * 92)
    bots = {n: _load("bots/%s/bot.py" % n, "h_%s" % n) for n in NAMES}
    # warmup once (primes eval7/numpy, like the runner)
    bots["mybot"].decide({"type": "warmup"})

    times = []
    for seed in seeds:
        for hand_num in range(hands_per_seed):
            hand_seed = seed * 1000003 + hand_num
            eng = PokerEngine(hand_id="t", bot_ids=list(NAMES),
                              dealer_seat=hand_num % len(NAMES),
                              starting_stacks={n: STARTING_STACK for n in NAMES},
                              seed=hand_seed)
            state = eng.start_hand()
            steps = 0
            while state.get("type") == "action_request" and steps < 400:
                seat = state["seat_to_act"]
                bid = NAMES[seat]
                if bid == "mybot":
                    t0 = perf_counter()
                    action = bots["mybot"].decide(state)
                    times.append(perf_counter() - t0)
                else:
                    action = bots[bid].decide(state)
                state = eng.apply_action(seat, action)
                steps += 1
    times.sort()
    n = len(times)
    if n:
        print("decisions timed: %d" % n)
        print("  p50  = %6.1f ms" % (_pct(times, 0.50) * 1e3))
        print("  p95  = %6.1f ms" % (_pct(times, 0.95) * 1e3))
        print("  p99  = %6.1f ms" % (_pct(times, 0.99) * 1e3))
        print("  max  = %6.1f ms" % (times[-1] * 1e3))
        print("  mean = %6.1f ms" % (sum(times) / n * 1e3))
        over = sum(1 for t in times if t > 1.0)
        print("  > 1.0 s : %d   (2.0 s budget; runner kills nothing -> hard internal cap matters)" % over)
    return times


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,7,13,42,99,256,777")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--timing-only", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--timing-hands", type=int, default=120)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    if not a.timing_only:
        match_stats(seeds, a.runs)
    if not a.no_timing:
        decision_timing(seeds[:3], a.timing_hands)
