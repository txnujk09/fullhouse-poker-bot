"""D1 qualifier hand-history analysis (read-only).

Loads every ~/Downloads/match-*.json, de-dups by match_id (keeping the
status==complete file that actually contains hands), verifies schema, maps
simplytk's seat per match, reconciles bot_ids, and confirms two findings:
  A) total 'timeout' auto-folds in simplytk's bot_errors (and which matches)
  B) for every hand where simplytk's NET <= -3000, whether its hole cards are
     present in revealed_cards (cooler-vs-leak is unknowable when blank)
"""
import glob, json, os
from collections import defaultdict

SIMPLYTK = "a9d53ccb-63fa-452d-809e-c05f9b415b12"
DL = os.path.expanduser("~/Downloads")
HAND_KEYS = {"hand_num", "street_ended", "pot", "community_cards",
             "action_log", "revealed_cards", "winners", "my_decisions"}

# ---- load every file, group by match_id ------------------------------------
files = sorted(glob.glob(os.path.join(DL, "match-*.json")))
by_id = defaultdict(list)
load_errs = []
for fp in files:
    try:
        with open(fp) as fh:
            data = json.load(fh)
    except Exception as e:
        load_errs.append((os.path.basename(fp), repr(e)))
        continue
    by_id[data.get("match_id")].append((fp, data))

print("=" * 78)
print("LOAD: %d files on disk, %d distinct match_ids, %d load errors"
      % (len(files), len(by_id), len(load_errs)))
for fn, e in load_errs:
    print("  LOAD-ERR", fn, e)

# ---- de-dup: keep one complete + non-empty file per match_id ---------------
canon = {}            # match_id -> (fp, data)
dropped = []          # (basename, reason)
for mid, items in by_id.items():
    complete = [(fp, d) for fp, d in items
                if d.get("status") == "complete" and len(d.get("hands", [])) > 0]
    chosen = None
    if complete:
        # prefer the one with the most hands (defensive; they should match)
        chosen = max(complete, key=lambda fd: len(fd[1]["hands"]))
    canon[mid] = chosen
    for fp, d in items:
        if chosen is None or fp != chosen[0]:
            reason = ("dup" if (chosen and fp != chosen[0])
                      else "status=%s/hands=%d" % (d.get("status"), len(d.get("hands", []))))
            dropped.append((os.path.basename(fp), reason))

usable = {mid: fd for mid, fd in canon.items() if fd is not None}
print("\nDE-DUP: %d usable matches (complete + hands>0); %d files dropped"
      % (len(usable), len(dropped)))
for fn, why in sorted(dropped):
    print("  drop  %-60s %s" % (fn, why))
no_hands = [mid for mid, fd in canon.items() if fd is None]
if no_hands:
    print("  match_ids with NO complete+non-empty file: %d" % len(no_hands))

# ---- schema verification ----------------------------------------------------
print("\n" + "=" * 78)
print("SCHEMA CHECK (over usable matches)")
schema_viol = 0
total_hands = 0
for mid, (fp, d) in usable.items():
    for h in d["hands"]:
        total_hands += 1
        missing = HAND_KEYS - set(h.keys())
        if missing:
            schema_viol += 1
            if schema_viol <= 5:
                print("  hand %s#%s missing keys %s" % (mid[:8], h.get("hand_num"), missing))
        for e in h.get("action_log", []):
            if not {"seat", "action", "amount"} <= set(e.keys()):
                schema_viol += 1
print("  %d hands checked; %d schema violations" % (total_hands, schema_viol))
print("  required hand keys present everywhere:", schema_viol == 0)

# ---- seat mapping + bot_id reconciliation ----------------------------------
print("\n" + "=" * 78)
print("SEAT MAP + ROSTER RECONCILIATION")
recon_bad = 0
simplytk_matches = 0
for mid, (fp, d) in usable.items():
    roster = {b["bot_id"] for b in d["bots"]}
    seat_of = {b["bot_id"]: b["seat"] for b in d["bots"]}
    stk_seat = seat_of.get(SIMPLYTK)
    if SIMPLYTK in roster:
        simplytk_matches += 1
    # every bot_id in revealed_cards / winners must be in the roster
    for h in d["hands"]:
        for bid in list(h.get("revealed_cards", {}).keys()):
            if bid not in roster:
                recon_bad += 1
        for w in h.get("winners", []):
            if w.get("bot_id") not in roster:
                recon_bad += 1
print("  simplytk present in %d/%d matches; seat varies per match (button rotation)"
      % (simplytk_matches, len(usable)))
print("  revealed_cards/winners bot_ids reconcile to roster:", recon_bad == 0,
      "(%d violations)" % recon_bad)

# ---- Finding A: timeouts ----------------------------------------------------
print("\n" + "=" * 78)
print("FINDING A — simplytk 'timeout' auto-folds")
def count_timeouts(errlist):
    n = 0
    for e in errlist or []:
        s = json.dumps(e).lower() if not isinstance(e, str) else e.lower()
        if "timeout" in s:
            n += 1
    return n

total_to = 0
to_by_match = []
raw_sample = None
for mid, (fp, d) in usable.items():
    for b in d["bots"]:
        if b["bot_id"] == SIMPLYTK:
            errs = b.get("bot_errors", [])
            n = count_timeouts(errs)
            if n:
                to_by_match.append((mid, n))
                total_to += n
                if mid.startswith("426589e6") and raw_sample is None:
                    raw_sample = errs
for mid, n in sorted(to_by_match, key=lambda x: -x[1]):
    print("  %s  timeouts=%d" % (mid, n))
print("  TOTAL simplytk timeouts across all matches: %d (in %d matches)"
      % (total_to, len(to_by_match)))
if raw_sample is not None:
    print("  raw bot_errors[426589e6] sample:", json.dumps(raw_sample)[:300])

# ---- per-hand net for simplytk + Finding B ---------------------------------
def simplytk_net(hand, seat):
    contrib = sum(e["amount"] for e in hand["action_log"] if e["seat"] == seat)
    won = sum(w["amount"] for w in hand["winners"] if w["bot_id"] == SIMPLYTK)
    return won - contrib

print("\n" + "=" * 78)
print("FINDING B — hands where simplytk NET <= -3000: hole cards present?")
big_losses = []
recon_rows = []
for mid, (fp, d) in usable.items():
    seat_of = {b["bot_id"]: b["seat"] for b in d["bots"]}
    seat = seat_of.get(SIMPLYTK)
    chip_delta = next((b["chip_delta"] for b in d["bots"] if b["bot_id"] == SIMPLYTK), None)
    if seat is None:
        continue
    net_sum = 0
    for h in d["hands"]:
        net = simplytk_net(h, seat)
        net_sum += net
        if net <= -3000:
            present = SIMPLYTK in h.get("revealed_cards", {})
            big_losses.append((mid, h["hand_num"], net, present,
                               h["street_ended"], len(h["winners"]) > 1))
    recon_rows.append((mid, net_sum, chip_delta, net_sum == chip_delta))

big_losses.sort(key=lambda x: x[2])  # most negative first
present_ct = sum(1 for r in big_losses if r[3])
blank_ct = len(big_losses) - present_ct
print("  %d hands with net <= -3000" % len(big_losses))
print("  hole cards PRESENT: %d   |   BLANK (unknowable): %d" % (present_ct, blank_ct))
print("  %-10s %-5s %9s  %-7s %-8s %s" % ("match", "hand", "net", "cards", "street", "sidepot"))
for mid, hn, net, present, street, sidepot in big_losses:
    print("  %-10s %-5d %9d  %-7s %-8s %s"
          % (mid[:8], hn, net, "PRESENT" if present else "blank", street, sidepot))

# ---- reconciliation: per-hand nets vs reported chip_delta ------------------
print("\n" + "=" * 78)
print("RECONCILIATION — sum(per-hand net) vs reported chip_delta")
all_ok = all(r[3] for r in recon_rows)
bad = [r for r in recon_rows if not r[3]]
print("  matches reconciling exactly: %d/%d" % (sum(1 for r in recon_rows if r[3]), len(recon_rows)))
for mid, ns, cd, ok in bad:
    print("  MISMATCH %s  sum_net=%+d reported_delta=%+s diff=%+d"
          % (mid[:8], ns, cd, (ns - cd) if cd is not None else 0))
if all_ok:
    print("  ALL matches reconcile exactly -> net computation verified.")

# ---- context: simplytk overall result in the real field --------------------
print("\n" + "=" * 78)
print("CONTEXT — simplytk result across the real qualifier field")
deltas = []
for mid, (fp, d) in usable.items():
    cd = next((b["chip_delta"] for b in d["bots"] if b["bot_id"] == SIMPLYTK), None)
    if cd is not None:
        deltas.append(cd)
if deltas:
    deltas_sorted = sorted(deltas)
    busts = sum(1 for x in deltas if x <= -10000)
    wins = sum(1 for x in deltas if x > 0)
    print("  matches: %d | cumulative %+d | mean %+.0f | median %+d | min %+d | max %+d"
          % (len(deltas), sum(deltas), sum(deltas)/len(deltas),
             deltas_sorted[len(deltas)//2], deltas_sorted[0], deltas_sorted[-1]))
    print("  win %d/%d | bust(<=-10000) %d/%d" % (wins, len(deltas), busts, len(deltas)))
