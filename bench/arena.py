"""Stage 0 in-process tournament harness for the strength bench (NOT shipped).

Mirrors sandbox/match.py orchestration exactly — alive-list seating, dealer
rotation each hand, stack carryover, bust removal, match_action_log injection
(last 200) — but runs every bot in-process (plain decide(state) calls) instead
of one subprocess per bot. That is ~100-1000x faster, which is what makes a
large-sample bench affordable. Subprocess run_match stays the source of truth
for *timing / timeout* faithfulness; this harness measures *relative strength*.

Per-match isolation:
  - bench archetypes: a fresh instance per match (own RNG + equity cache).
  - floor (bots/mybot/bot.py): single import, its only cross-match mutable
    state is _RNG, reset to its import seed (0xC0FFEE) at each match start —
    exactly what a fresh subprocess gives in production.

Usage:
  .venv/bin/python bench/arena.py --mode bench --matches 40 --hands 400
  .venv/bin/python bench/arena.py --mode refs  --matches 20   # sanity vs weak refs
"""
import argparse
import importlib.util
import os
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)   # equity / common / opponents
sys.path.insert(0, ROOT)   # engine

from engine.game import PokerEngine, STARTING_STACK   # noqa: E402
from opponents import REGISTRY                          # noqa: E402

BIG_BLIND = 100
VALID = {"fold", "check", "call", "raise", "all_in"}
FLOOR_PATH = os.path.join(ROOT, "bots", "mybot", "bot.py")
CFRBOT_PATH = os.path.join(ROOT, "bots", "cfrbot", "bot.py")
REF_PATHS = {n: os.path.join(ROOT, "bots", n, "bot.py")
             for n in ("shark", "aggressor", "mathematician", "ref_bot_2", "template")}


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_FLOOR = _load_module(FLOOR_PATH, "floor_mybot")
_CFRBOT = _load_module(CFRBOT_PATH, "cand_cfrbot")   # CFR candidate (blueprint overlay)
_REFS = {n: _load_module(p, "ref_" + n) for n, p in REF_PATHS.items()}
# warm up modules once (build their tables / prime eval7)
_FLOOR.decide({"type": "warmup"})
_CFRBOT.decide({"type": "warmup"})


def make_decider(name, seed):
    """Return a fresh decide(state)->dict for this match."""
    if name == "floor":
        _FLOOR._RNG.seed(0xC0FFEE)          # reset == fresh subprocess
        return _FLOOR.decide
    if name == "cfrbot":
        _CFRBOT._RNG.seed(0xC0FFEE)         # reset == fresh subprocess
        return _CFRBOT.decide
    if name in REGISTRY:
        return REGISTRY[name](seed).act
    if name in _REFS:
        return _REFS[name].decide
    raise KeyError(name)


# --------------------------------------------------------------------------- #
# Match driver (faithful to sandbox/match.py)
# --------------------------------------------------------------------------- #

def _inject(state, mlog):
    if state.get("type") == "action_request":
        state["match_action_log"] = mlog[-200:]
    return state


def _safe(fn, state):
    try:
        a = fn(state)
        if isinstance(a, dict) and a.get("action") in VALID:
            return a
    except Exception:
        pass
    return {"action": "check"} if state.get("can_check") else {"action": "fold"}


def play_match(decide_by_id, seat_order, base_seed, n_hands=400):
    stacks = {b: STARTING_STACK for b in seat_order}
    mlog = []
    dealer = 0
    hands_played = 0
    for hand_num in range(n_hands):
        alive = [b for b in seat_order if stacks[b] > 0]
        if len(alive) < 2:
            break
        hand_id = "m%d_h%04d" % (base_seed, hand_num)
        hand_seed = base_seed * 1000003 + hand_num
        eng = PokerEngine(hand_id, alive, dealer % len(alive),
                          {b: stacks[b] for b in alive}, hand_seed)
        state = _inject(eng.start_hand(), mlog)
        steps = 0
        while state.get("type") == "action_request":
            seat = state["seat_to_act"]
            bid = alive[seat]
            a = _safe(decide_by_id[bid], state)
            mlog.append({"hand_num": hand_num, "seat": seat, "bot_id": bid,
                         "action": a.get("action"), "amount": a.get("amount")})
            state = _inject(eng.apply_action(seat, a), mlog)
            steps += 1
            if steps > 1000:
                raise RuntimeError("hand exceeded 1000 steps: " + hand_id)
        for b, s in state["final_stacks"].items():
            stacks[b] = s
        dealer += 1
        hands_played += 1
    return {b: stacks[b] - STARTING_STACK for b in seat_order}, hands_played


def run_tournament(names, n_matches, n_hands, seed0=1000):
    deltas = {n: [] for n in names}
    hands_total = 0
    for m in range(n_matches):
        mseed = seed0 + m
        order = names[:]
        random.Random(mseed * 131 + 7).shuffle(order)     # vary seating
        dbi = {n: make_decider(n, mseed * 7919 + i * 101 + 1) for i, n in enumerate(names)}
        d, hp = play_match(dbi, order, mseed, n_hands)
        hands_total += hp
        for n in names:
            deltas[n].append(d[n])
    return deltas, hands_total


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

_BINS = [(-10**9, -9999, "bust"), (-9999, -3000, "-10k..-3k"),
         (-3000, 0, "-3k..0"), (0, 3000, "0..3k"), (3000, 10000, "3k..10k"),
         (10000, 25000, "10k..25k"), (25000, 49999, "25k..50k"),
         (49999, 10**9, "+50k cap")]


def report(deltas, hands_total, n_matches, title):
    print("\n" + "=" * 92)
    print(title + "  (%d matches x up to %d hands; avg %.0f hands/match)"
          % (n_matches, _HANDS, hands_total / max(1, n_matches)))
    print("=" * 92)
    avg_hands = hands_total / max(1, n_matches)
    rows = []
    for n, ds in deltas.items():
        k = len(ds)
        arr = sorted(ds)
        mean = sum(ds) / k
        sd = statistics.pstdev(ds) if k > 1 else 0.0
        med = arr[k // 2]
        wins = sum(1 for x in ds if x > 0)
        busts = sum(1 for x in ds if x <= -STARTING_STACK)
        bb100 = mean / max(1.0, avg_hands)            # 1 bb = 100 chips
        rows.append((mean, n, sd, med, arr[0], arr[-1], wins, busts, k, bb100))
    rows.sort(reverse=True)
    print("%-9s %9s %8s %9s %9s %9s %8s %7s %8s" %
          ("bot", "mean", "bb/100", "median", "min", "max", "win%", "bust%", "stdev"))
    print("-" * 92)
    for mean, n, sd, med, mn, mx, wins, busts, k, bb100 in rows:
        print("%-9s %+9.0f %8.2f %+9d %+9d %+9d %7.1f %7.1f %8.0f"
              % (n, mean, bb100, med, mn, mx, 100.0 * wins / k, 100.0 * busts / k, sd))
    tot = sum(r[0] for r in rows)
    print("-" * 92)
    print("zero-sum check: sum of mean deltas = %+.1f (should be ~0)" % tot)

    print("\nfull outcome distribution (count of matches per chip-delta bin):")
    print("%-9s %6s %9s %8s %7s %8s %9s %9s %8s" %
          ("bot", "bust", "-10k..-3k", "-3k..0", "0..3k", "3k..10k",
           "10k..25k", "25k..50k", "+50k"))
    for _, n, *_ in rows:
        ds = deltas[n]
        counts = []
        for lo, hi, lbl in _BINS:
            if lbl == "bust":
                counts.append(sum(1 for x in ds if x <= -STARTING_STACK))
            elif lbl == "+50k cap":
                counts.append(sum(1 for x in ds if x >= 49999))
            else:
                counts.append(sum(1 for x in ds if lo < x <= hi))
        print("%-9s %6d %9d %8d %7d %8d %9d %9d %8d" % (n, *counts))


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #

_HANDS = 400


def main():
    global _HANDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bench", choices=["bench", "refs", "smoke", "cand"])
    ap.add_argument("--matches", type=int, default=40)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    _HANDS = args.hands

    if args.mode == "smoke":
        names = ["floor", "tag", "lag", "station", "reg", "merger"]
        t = time.time()
        d, ht = run_tournament(names, max(2, args.matches), args.hands, args.seed)
        report(d, ht, max(2, args.matches), "SMOKE — strong bench (6-max)")
        print("\nelapsed: %.1fs" % (time.time() - t))
        return

    if args.mode == "bench":
        names = ["floor", "tag", "lag", "station", "reg", "merger"]
        t = time.time()
        d, ht = run_tournament(names, args.matches, args.hands, args.seed)
        report(d, ht, args.matches, "STAGE 0 BENCH — 6 strong bots, head-to-head")
        print("\nelapsed: %.1fs (%.2fs/match)"
              % (time.time() - t, (time.time() - t) / args.matches))
        return

    if args.mode == "cand":
        # SHIP GATE: cfrbot AND floor at the same 6-max table vs 4 strong bots,
        # facing the identical field hand-for-hand. Direct paired comparison of
        # mean chip delta + tail + bust rate. Gate: cfrbot must beat floor.
        names = ["cfrbot", "floor", "tag", "lag", "station", "reg"]
        t = time.time()
        d, ht = run_tournament(names, args.matches, args.hands, args.seed)
        report(d, ht, args.matches, "CANDIDATE SHIP GATE — cfrbot vs floor + 4 strong bots")
        print("\nelapsed: %.1fs (%.2fs/match)"
              % (time.time() - t, (time.time() - t) / max(1, args.matches)))
        return

    if args.mode == "refs":
        # sanity: confirm each strong bot crushes the 5 weak reference bots
        # (the floor historically won ~98.6% / +25.5k mean vs these).
        refs = ["shark", "aggressor", "mathematician", "ref_bot_2", "template"]
        for sub in ["floor", "tag", "lag", "station", "reg", "merger"]:
            names = [sub] + refs
            d, ht = run_tournament(names, args.matches, args.hands, args.seed)
            ds = d[sub]
            mean = sum(ds) / len(ds)
            wins = sum(1 for x in ds if x > 0)
            busts = sum(1 for x in ds if x <= -STARTING_STACK)
            print("%-9s vs 5 refs: mean %+8.0f | win %5.1f%% | bust %5.1f%% | min %+d max %+d"
                  % (sub, mean, 100.0 * wins / len(ds), 100.0 * busts / len(ds),
                     min(ds), max(ds)))


if __name__ == "__main__":
    main()
