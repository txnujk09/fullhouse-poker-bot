"""Inspect a CFR blueprint JSON: print meta + RFI (raise-first-in) ranges for a
fixed hand list across positions, so soundness is auditable at a glance
(premiums raise everywhere, trash folds, BTN opens wider than UTG).

RFI keys are "pf:{pos}:{hand}:{hist}" where hist is all-folds (or empty for the
first-to-act). We filter to those, group by position, and show the f/c/rA/rB
mix. Labels: f=fold, c=cold-call, rA=0.5-pot raise, rB=1.0-pot raise.

Run:  .venv/bin/python train/_inspect_bp.py [path_to_blueprint.json]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT = os.path.join(ROOT, "bots", "cfrbot", "data", "cfr_blueprint.json")

HANDS = ["AA", "KK", "QQ", "JJ", "TT", "99", "55", "22",
         "AKs", "AKo", "AQo", "ATo", "KQs", "76s", "54s", "T9s",
         "A2o", "K2o", "72o", "32o", "J8o", "Q9o"]
# position print order (early -> late); only those present are shown
POS_ORDER = ["UTG", "MP", "HJ", "LJ", "CO", "BTN", "SB", "BB"]


def _is_rfi_hist(hist):
    """True if the betting history is all folds (or empty) -> a clean RFI node."""
    if not hist:
        return True
    return all(p.endswith("f") for p in hist.split(",") if p)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    d = json.load(open(path))
    meta = d.get("meta", {})
    strat = d.get("strategy", {})
    print("path: %s  (%.2f MB)" % (path, os.path.getsize(path) / 1e6))
    print("meta: %s" % json.dumps(meta))
    n_pf = sum(1 for k in strat if k.startswith("pf:"))
    n_fl = sum(1 for k in strat if k.startswith("fl:"))
    print("strategy: %d entries (pf=%d, fl=%d)" % (len(strat), n_pf, n_fl))

    # index RFI keys: hand -> pos -> probs
    idx = {}
    positions_seen = set()
    for k, probs in strat.items():
        if not k.startswith("pf:"):
            continue
        parts = k.split(":", 3)
        if len(parts) != 4:
            continue
        _, pos, hand, hist = parts
        if not _is_rfi_hist(hist):
            continue
        positions_seen.add(pos)
        idx.setdefault(hand, {})[pos] = probs

    order = [p for p in POS_ORDER if p in positions_seen]
    order += sorted(positions_seen - set(order))
    print("\nRFI ranges (raise%% = rA+rB; the rest is fold/call). positions: %s" % order)
    print("%-5s | %s" % ("hand", " | ".join("%-22s" % p for p in order)))
    print("-" * (8 + 25 * len(order)))
    for hand in HANDS:
        if hand not in idx:
            continue
        cells = []
        for pos in order:
            p = idx[hand].get(pos)
            if not p:
                cells.append("%-22s" % "-")
                continue
            raise_pct = p.get("rA", 0.0) + p.get("rB", 0.0)
            f = p.get("f", 0.0)
            c = p.get("c", 0.0)
            cells.append("%-22s" % ("R%.2f f%.2f c%.2f" % (raise_pct, f, c)))
        print("%-5s | %s" % (hand, " | ".join(cells)))


if __name__ == "__main__":
    main()
