"""Deterministic checks of the nut/premium preflop split: confirm we 3-bet
QQ+, flat (not 4-bet) AK vs a maniac 3-bet, and FOLD AK to a deep 5-bet shove
(but jam it short). Builds minimal action_request states; no engine needed."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("mybot", "bots/mybot/bot.py")
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)


def mk(cards, log, your_stack, amount_owed, current_bet, my_bet, pot, can_check=False):
    """Minimal preflop action_request. seat_to_act=0 (mybot)."""
    players = [
        {"seat": 0, "is_folded": False, "stack": your_stack},
        {"seat": 1, "is_folded": False, "stack": 9000},
        {"seat": 2, "is_folded": False, "stack": 9950},
        {"seat": 3, "is_folded": True, "stack": 9900},
    ]
    return {
        "type": "action_request", "street": "preflop", "seat_to_act": 0,
        "your_cards": cards, "your_stack": your_stack,
        "your_bet_this_street": my_bet, "amount_owed": amount_owed,
        "current_bet": current_bet, "min_raise_to": current_bet + 100,
        "pot": pot, "community_cards": [], "players": players,
        "action_log": log, "can_check": can_check,
    }


# A maniac that has been very aggressive (so classify -> maniac and the +0.06
# bonus applies). Build a long action_log of raises by bot_id "M".
def maniac_log(extra):
    base = []
    for i in range(12):
        base.append({"seat": 1, "bot_id": "M", "action": "raise", "amount": 300})
    return base + extra


SB = {"seat": 2, "bot_id": "S", "action": "small_blind", "amount": 50}
BB = {"seat": 3, "bot_id": "B", "action": "big_blind", "amount": 100}

cases = []

# 1) AKo facing a DEEP 5-bet shove (we already put 2000 in; owe ~7800 more of a
#    ~9750 stack). Expect FOLD (was the bust).
log = maniac_log([SB, BB,
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 250},
                  {"seat": 1, "bot_id": "M", "action": "raise", "amount": 800},
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 2000},
                  {"seat": 1, "bot_id": "M", "action": "all_in", "amount": 12800}])
cases.append(("AKo vs deep 5-bet shove (~80bb)", "fold",
              mk(["Ac", "Kd"], log, your_stack=7750, amount_owed=10800,
                 current_bet=12800, my_bet=2000, pot=15650)))

# 2) AKo facing a maniac 3-bet (single 3-bet to 800, we owe 550). Expect CALL
#    (flat, realize equity) — NOT a 4-bet/raise.
log = maniac_log([SB, BB,
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 250},
                  {"seat": 1, "bot_id": "M", "action": "raise", "amount": 800}])
cases.append(("AKo vs maniac 3-bet to 800 (deep)", "call",
              mk(["Ac", "Kd"], log, your_stack=9750, amount_owed=550,
                 current_bet=800, my_bet=250, pot=1200)))

# 3) QQ facing the same deep 5-bet shove. Expect RAISE (jam/call off).
log = maniac_log([SB, BB,
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 250},
                  {"seat": 1, "bot_id": "M", "action": "raise", "amount": 800},
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 2000},
                  {"seat": 1, "bot_id": "M", "action": "all_in", "amount": 12800}])
# raise to a full shove legalizes to all_in
cases.append(("QQ vs deep 5-bet shove", "all_in",
              mk(["Qc", "Qd"], log, your_stack=7750, amount_owed=10800,
                 current_bet=12800, my_bet=2000, pot=15650)))

# 4) AKo SHORT (~25bb, eff stack 2500) facing a 5-bet shove. short and premium
#    -> must commit -> jam (all_in).
log = maniac_log([SB, BB,
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 250},
                  {"seat": 1, "bot_id": "M", "action": "raise", "amount": 800},
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 1500},
                  {"seat": 1, "bot_id": "M", "action": "all_in", "amount": 5000}])
cases.append(("AKo SHORT (~25bb) vs shove", "all_in",
              mk(["Ac", "Kd"], log, your_stack=1000, amount_owed=3500,
                 current_bet=5000, my_bet=1500, pot=6750)))

# 5) QQ facing a single open raise. Expect RAISE (3-bet for value).
log = maniac_log([SB, BB,
                  {"seat": 1, "bot_id": "M", "action": "raise", "amount": 300}])
cases.append(("QQ vs single open", "raise",
              mk(["Qc", "Qd"], log, your_stack=9900, amount_owed=300,
                 current_bet=300, my_bet=0, pot=450)))

# 6) KTs (the old false-premium) facing a deep 4-bet/shove. Expect FOLD.
log = maniac_log([SB, BB,
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 250},
                  {"seat": 1, "bot_id": "M", "action": "raise", "amount": 800},
                  {"seat": 0, "bot_id": "mybot", "action": "raise", "amount": 2000},
                  {"seat": 1, "bot_id": "M", "action": "all_in", "amount": 12800}])
cases.append(("KTs vs deep 5-bet shove", "fold",
              mk(["Ks", "Ts"], log, your_stack=7750, amount_owed=10800,
                 current_bet=12800, my_bet=2000, pot=15650)))

bot.decide({"type": "warmup"})
ok = 0
for name, want, st in cases:
    got = bot.decide(st).get("action")
    flag = "OK " if got == want else "!! "
    if got == want:
        ok += 1
    print("%s%-34s want=%-5s got=%s" % (flag, name, want, got))
print("\n%d/%d as expected" % (ok, len(cases)))
