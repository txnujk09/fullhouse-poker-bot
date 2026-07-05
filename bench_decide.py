"""Baseline CPU-cost benchmark for the bot (no throttle).

Times (a) module import / preflop-table build, and (b) decide() on
representative states incl. the worst-case 6-way multiway flop. Establishes
the pure-CPU cost so we can reason about wall-clock blow-up under a 0.5-CPU
container with scheduler starvation.
"""
import sys, time
from time import perf_counter

t_imp0 = perf_counter()
sys.path.insert(0, "bots/mybot")
import bot  # noqa: E402
t_imp1 = perf_counter()
print("IMPORT (incl. preflop table build): %.1f ms" % ((t_imp1 - t_imp0) * 1000))

# rebuild table alone to isolate its cost
t0 = perf_counter()
bot._build_preflop_table()
print("  _build_preflop_table() alone:    %.1f ms" % ((perf_counter() - t0) * 1000))


def players(n, folded=()):
    return [{"seat": i, "bot_id": "b%d" % i, "is_folded": i in folded,
             "stack": 10000} for i in range(n)]


# representative states: (label, state)
STATES = []
# preflop facing a raise, 6-handed
STATES.append(("preflop 6way facing raise", {
    "type": "action", "street": "preflop",
    "your_cards": ["Ah", "Kd"], "community_cards": [],
    "players": players(6), "seat_to_act": 3,
    "pot": 450, "current_bet": 300, "amount_owed": 300,
    "your_bet_this_street": 0, "your_stack": 10000, "min_raise_to": 600,
    "can_check": False,
    "action_log": [{"seat": 0, "action": "small_blind", "amount": 50},
                   {"seat": 1, "action": "big_blind", "amount": 100},
                   {"seat": 2, "action": "raise", "amount": 300}],
    "match_action_log": [],
}))
# WORST CASE: 6-way flop (n_opp=5), can check
STATES.append(("flop 6way (n_opp=5) check", {
    "type": "action", "street": "flop",
    "your_cards": ["Ah", "Kd"], "community_cards": ["Ac", "7d", "2s"],
    "players": players(6), "seat_to_act": 0,
    "pot": 1800, "current_bet": 0, "amount_owed": 0,
    "your_bet_this_street": 0, "your_stack": 9100, "min_raise_to": 100,
    "can_check": True,
    "action_log": [{"seat": 0, "action": "check", "amount": 0}],
    "match_action_log": [],
}))
# turn 6-way facing a bet
STATES.append(("turn 6way (n_opp=5) facing bet", {
    "type": "action", "street": "turn",
    "your_cards": ["Ah", "Kd"], "community_cards": ["Ac", "7d", "2s", "9h"],
    "players": players(6), "seat_to_act": 0,
    "pot": 3000, "current_bet": 1000, "amount_owed": 1000,
    "your_bet_this_street": 0, "your_stack": 8000, "min_raise_to": 2000,
    "can_check": False,
    "action_log": [{"seat": 1, "action": "raise", "amount": 1000}],
    "match_action_log": [],
}))
# heads-up river (max samples path, n_opp=1)
STATES.append(("river heads-up (n_opp=1) facing bet", {
    "type": "action", "street": "river",
    "your_cards": ["Ah", "Kd"], "community_cards": ["Ac", "7d", "2s", "9h", "Qc"],
    "players": players(6, folded=(1, 2, 3, 4)), "seat_to_act": 0,
    "pot": 6000, "current_bet": 2000, "amount_owed": 2000,
    "your_bet_this_street": 0, "your_stack": 7000, "min_raise_to": 4000,
    "can_check": False,
    "action_log": [{"seat": 5, "action": "raise", "amount": 2000}],
    "match_action_log": [],
}))

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
print("\nper-state decide() CPU cost over %d reps:" % REPS)
print("  %-38s %8s %8s %8s" % ("state", "mean ms", "p99 ms", "max ms"))
worst_overall = 0.0
for label, st in STATES:
    bot.decide({"type": "warmup"})  # prime
    times = []
    for _ in range(REPS):
        t = perf_counter()
        bot.decide(st)
        times.append((perf_counter() - t) * 1000)
    times.sort()
    mean = sum(times) / len(times)
    p99 = times[min(len(times) - 1, int(0.99 * len(times)))]
    mx = times[-1]
    worst_overall = max(worst_overall, mx)
    print("  %-38s %8.2f %8.2f %8.2f" % (label, mean, p99, mx))
print("\nworst single decide() CPU: %.2f ms" % worst_overall)
print("SOFT_BUDGET=%.2fs  HARD_BUDGET=%.2fs" % (bot.SOFT_BUDGET, bot.HARD_BUDGET))
