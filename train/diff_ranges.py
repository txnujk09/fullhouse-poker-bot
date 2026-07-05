"""Compare the exported blueprint's RFI ranges vs the floor's opening decisions,
per position x 169 hand classes. Decides whether the RFI overlay is worth
benching: if the blueprint barely differs from the floor's opens, RFI-only won't
move the gate and we should invest scope elsewhere (facing-raise / flop).

Synthesizes a faithful 6-handed RFI game_state (dealer=0) for each (position,
hand), then reads the blueprint mix directly and calls the floor's decide() for
its open/fold. No deck control needed -- we build the exact state schema the
engine emits (validated: cand._rfi_key must be non-None for each spot).

Run:  .venv/bin/python train/diff_ranges.py
"""
import os
import sys
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, ROOT)

from equity import _all_classes, _representative           # noqa: E402

# abstract seat (offset from button) for each RFI position, with dealer=0
_POS_SEAT = {"UTG": 3, "MP": 4, "CO": 5, "BTN": 0, "SB": 1}
_PREFLOP_ORDER = [3, 4, 5, 0, 1, 2]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _synth_rfi_state(hero_seat, cards):
    """Build the game_state the engine would emit at an RFI spot, dealer=0."""
    folders = []
    for s in _PREFLOP_ORDER:
        if s == hero_seat:
            break
        folders.append(s)
    players = []
    for seat in range(6):
        bet = 50 if seat == 1 else (100 if seat == 2 else 0)
        players.append({"seat": seat, "bot_id": "p%d" % seat,
                        "stack": 10000 - bet, "bet_this_street": bet,
                        "is_folded": seat in folders})
    log = [{"seat": 1, "action": "small_blind", "amount": 50},
           {"seat": 2, "action": "big_blind", "amount": 100}]
    for s in folders:
        log.append({"seat": s, "action": "fold"})
    my_bet = 50 if hero_seat == 1 else 0
    return {
        "type": "action_request",
        "players": players,
        "seat_to_act": hero_seat,
        "your_cards": [str(c) for c in cards],
        "community_cards": [],
        "street": "preflop",
        "pot": 150,
        "current_bet": 100,
        "your_stack": 10000 - my_bet,
        "your_bet_this_street": my_bet,
        "amount_owed": 100 - my_bet,
        "can_check": False,
        "min_raise_to": 200,
        "action_log": log,
        "match_action_log": [],
    }


def main():
    floor = _load(os.path.join(ROOT, "bots", "mybot", "bot.py"), "floor_dr")
    cand = _load(os.path.join(ROOT, "bots", "cfrbot", "bot.py"), "cand_dr")
    floor.decide({"type": "warmup"})
    if not cand._BP_STRAT:
        print("!! no blueprint loaded -- export first")
        return
    print("blueprint: %d infosets (pf=%s fl=%s)"
          % (len(cand._BP_STRAT), cand._BP_META.get("n_pf"), cand._BP_META.get("n_fl")))

    classes = _all_classes()                          # 169 keys, A..2
    show = ["AA", "KK", "QQ", "JJ", "TT", "99", "55", "22", "AKs", "AKo",
            "AQs", "AJs", "ATs", "KQs", "KQo", "QJs", "JTs", "T9s", "98s",
            "76s", "54s", "A9o", "A5s", "K9o", "Q9o", "J9o", "T8s", "32o", "72o"]
    for pos, hero in _POS_SEAT.items():
        n_keyed = n_diff = 0
        big_diffs = []
        lines = []
        for cls in classes:
            cards = _representative(cls)
            st = _synth_rfi_state(hero, cards)
            key = cand._rfi_key(st)
            if key is None:
                continue
            probs = cand._BP_STRAT.get(key)
            if not probs:
                continue                              # untrained/pruned -> floor plays
            n_keyed += 1
            bp_raise = probs.get("rA", 0.0) + probs.get("rB", 0.0)
            # floor open decision on the same spot
            floor._RNG.seed(0xC0FFEE)
            fa = floor.decide(st)
            floor_raise = 1.0 if fa.get("action") in ("raise", "all_in") else 0.0
            d = abs(bp_raise - floor_raise)
            if d >= 0.5:
                n_diff += 1
                big_diffs.append((cls, bp_raise, fa.get("action")))
            if cls in show:
                lines.append("      %-4s bp_raise=%.2f (f=%.2f rA=%.2f rB=%.2f)  floor=%s"
                             % (cls, bp_raise, probs.get("f", 0.0), probs.get("rA", 0.0),
                                probs.get("rB", 0.0), fa.get("action")))
        print("\n[%s RFI]  trained hands=%d  big-diffs(|Δraise|>=0.5)=%d" % (pos, n_keyed, n_diff))
        for ln in lines:
            print(ln)
        if big_diffs:
            print("    notable disagreements:", ", ".join(
                "%s(bp%.2f/fl-%s)" % (c, r, a) for c, r, a in big_diffs[:18]))


if __name__ == "__main__":
    main()
