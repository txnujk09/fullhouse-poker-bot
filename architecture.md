# Fullhouse Bot — Architecture & Plan

6-max No-Limit Hold'em bot for the Fullhouse Hackathon. Goal: top-64 of the
1 June 400-hand Swiss qualifier (ranked by **cumulative chip delta**), then win
the 5 June single-elimination finals.

---

## 0. Governing priority order (risk-managed)

**Deadline: 31 May 2026, 23:59 UTC.** Do **not** advance to the next item until the
current one is *proven by measurement*:

1. **Environment proven.** Python 3.10 venv with the pinned sandbox deps; `eval7`
   imports; a 400-hand match runs end-to-end via `sandbox/match.py`.
2. **Heuristic baseline that qualifies.** `bots/mybot/bot.py` that (a) passes
   `make validate` and (b) **beats all five reference bots** over 400 hands. This
   is the *submittable artifact* — once it exists and validates, we have a
   qualifying entry in hand.
3. **CFR blueprint — only if it wins.** Build the abstracted-CFR blueprint only
   after (2). Keep it **only if the test harness shows it beats the heuristic
   baseline on cumulative chip delta** in 6-bot matches. If it doesn't measurably
   win, we submit the heuristic and use the **2 June patch window** to swap in a
   proven blueprint later.

**Hard rule:** blueprint work never blocks the qualifier submission. We always
have a validated, ref-beating bot uploaded well before the deadline.

---

## 1. Scoring model → what we optimize

- One match = **6 bots, 400 hands**, everyone starts **10,000** (blinds 50/100 =
  100 BB). `chip_delta = final_stack − 10,000`.
- Busted bots are removed; the table plays short down to heads-up. Per-match
  **floor = −10,000**, **ceiling = +50,000**.
- Rank = **cumulative chip delta across all matches** (production:
  `dense_rank() over cumulative_delta desc`). Top 64 advance.
- **Implication:** downside is floored, upside is large, scoring is additive →
  the dominant lever is **+EV chip extraction from weak opponents**, with only a
  *mild* variance tilt. 400 hands is chosen to punish pure-gamble lines, so we
  play skill/exploitation, not coinflips. (Finals are single-elim — different
  variance math, revisit Day 5.)

---

## 2. Engine contract — load-bearing facts

- `decide(state)->dict`, **2 s wall-clock**. Timeout = a daemon thread the runner
  *cannot actually kill* → blowing the budget spawns a zombie that starves the
  shared 0.5 core. **Hard internal time budget is mandatory.**
- **`raise.amount` = total bet-to** (not raise-by). Snapped **up** to
  `min_raise_to`; if it needs ≥ stack it silently becomes **all-in**. Postflop a
  `raise` with `current_bet==0` is how you **bet** (min 100).
- `check` while owing → engine treats as **call**; `call` with nothing owed →
  **check**; unknown/missing action → **fold**.
- **No button field in state.** Derive position from `action_log[0]/[1]`
  (`small_blind`/`big_blind` seats): `button = (SB_seat − 1) mod n`.
- **`match_action_log`** (rolling, last 200, keyed by `bot_id`) is injected by the
  reference runner → substrate for cross-hand opponent modeling. Production ships
  its own runner, so **treat it as optional**; the bot must work without it.
- **Warmup:** runner calls `decide({"type":"warmup"})` once with a 30 s budget and
  discards the result. Heavy loads go at **import time**; warmup primes
  eval7/numpy.
- Showdown uses **`eval7.evaluate`** → we evaluate with eval7 to match exactly.
- Validator bans: `pickle`, `threading`, `asyncio`, `multiprocessing`,
  `importlib`, `ctypes`, network modules; bans `eval/exec/compile/__import__`,
  dangerous `os.*`, `getattr(__builtins__…)`. `data/` ≤200 MB, **no `.py`**, **no
  pickle** → blueprint is `.npz/.npy/json`. `decide()` must use `state.get(...)`
  defaults for every field and survive the warmup state.

---

## 3. `decide()` pipeline (all layers bounded by the time guard)

```
decide(state):
  t0 = perf_counter()
  try:
    if warmup: prime eval7/numpy; return {"action":"check"}
    ctx   = parse(state)        # defensive .get; position, eff-stack(BB),
                                # n_active, pot_odds, street, to-call
    opp   = model(ctx)          # per-bot stats -> archetype
    hs    = strength(ctx)       # preflop chart / postflop MC equity (eval7)
    plan  = strategy(ctx,opp,hs)# equity+pot-odds+position+exploit (or blueprint)
    return legalize(plan, ctx)  # clamp to min_raise_to / all_in
  except: return safe_fallback(state)   # never raise
```

1. **Parse / normalize.** Defensive extraction; derive button & position bucket
   (early/mid/late/blinds), effective stack in BB, number of live players, amount
   to call, pot odds, SPR.
2. **Opponent model.** From `match_action_log` (+ a small in-process memory of
   the current match): per `bot_id` track VPIP, PF-raise%, postflop aggression
   factor, fold-to-cbet, fold-to-steal, showdown frequency. Classify →
   `maniac / station / nit / tag / lag / unknown`. Rebuilt/updated cheaply each
   call so zombie-thread races can't corrupt it.
3. **Hand strength.**
   - *Preflop:* precomputed 169-hand equity table (or a tuned chart) → range
     decisions by position and #players.
   - *Postflop:* bounded **Monte Carlo equity via eval7** vs random/estimated
     opponent ranges, plus made-hand / draw classification. Sample count adapts
     to the remaining time budget.
4. **Strategy.**
   - *Baseline:* equity vs pot-odds threshold + position + exploit overrides:
     size bets just past each opponent's fold threshold; **never bluff a
     non-folder**; value-bet stations thin; steal nits' blinds; barrel
     over-folders.
   - *Blueprint (later):* if the abstracted node exists, take/blend its action;
     otherwise fall back to the heuristic.
5. **Legalize & size.** Compute exact bet-to ≥ `min_raise_to`, cap at all-in,
   convert to the right action dict.

---

## 4. Time guard (anti-timeout)

- `perf_counter()` at entry; **soft cap ≈ 0.7 s, hard cap ≈ 1.2 s** (≪ 2 s; local
  is optimistic vs 0.5 CPU, so target ~0.3–0.5 s locally).
- MC loop checks elapsed every K iterations; returns best-estimate action if
  near the cap.
- Top-level `try/except` returns a safe legal action (cheap call / check / fold).
  **`decide()` must never raise and never exceed the budget.**

---

## 5. Abstractions (for the CFR blueprint)

- **Cards.** Preflop: 169 canonical hands. Postflop: equity-strength + potential
  buckets (e.g. E[HS] / E[HS²]) into ~8–10 buckets/street, computed offline;
  runtime maps hand+board → bucket via O(1) `.npz` lookup.
- **Actions.** Small discrete set as pot fractions:
  `{fold, check/call, 0.33p, 0.66p, 1.0p, 2.0p, all_in}` (street-dependent
  subset), tuned to observed fold thresholds.
- **Node index** = (street bucket, abstracted betting history, position,
  #players). Strategy stored as probabilities.

---

## 6. Blueprint format (`data/`, ≤200 MB, no pickle)

- `data/blueprint.npz`: arrays of action probabilities (`float16`/quantized
  `uint8`) indexed by node id, plus small bucket-boundary tables (`.npz`/`json`).
- Loaded **once at import** (`np.load`, `mmap_mode` if large), wrapped in
  try/except so a missing/corrupt file degrades to pure heuristic without failing
  import (validator requirement).

---

## 7. Offline training pipeline (NOT shipped)

Lives in a separate `train/` dir, outside `bots/mybot/` (training code can't be
in the submission):

- `compute_buckets.py` — eval7 Monte-Carlo equity tables → bucket boundaries.
- `mccfr.py` — external-sampling MCCFR over the abstracted 6-max game (or a
  reduced subgame set / preflop+flop-bucketed with turn/river heuristic for v1).
- `export_blueprint.py` — quantize & write `data/blueprint.npz`.
- README with exact run commands + rough compute cost. Full 6-max MCCFR is heavy;
  v1 abstraction may be reduced. **We keep the output only if it beats baseline.**

---

## 8. Test harness (gates the blueprint)

`harness.py`: run many **seeded** 400-hand 6-bot matches — our bot vs mixes of the
five refs, and version-vs-version (heuristic vs blueprint). Reports: cumulative
chip delta (mean ± stdev across seeds), per-hand bb/100, win rate, and
**decision-time percentiles** (p50/p95/p99/max) to catch budget risk. This is the
empirical gate for every change, especially "keep the blueprint or not".

---

## 9. Risks & mitigations

| Risk | Mitigation |
|---|---|
| `match_action_log` absent in prod | bot fully functional without it; treat as bonus |
| Timeout zombies on 0.5 CPU | hard internal budget; adaptive MC; never raise |
| Local/prod version skew | pin to sandbox versions (numpy 1.26.4, scipy 1.13.0, treys 0.1.8, sklearn 1.5.2, eval7 0.1.7) |
| Blueprint load/import failure | try/except at import → heuristic fallback |
| CFR doesn't beat baseline in time | ship heuristic now; swap via patch window |
| Local timing optimistic vs 0.5 CPU | budget with ~2× safety margin |
