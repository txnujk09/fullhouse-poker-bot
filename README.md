# Fullhouse Poker Bot — 6-Max No-Limit Hold'em

An autonomous poker agent for the **[Fullhouse Hackathon](https://github.com/uzlez/fullhouse-engine)** (6-max
No-Limit Texas Hold'em). The bot placed in the **top 64** of the Swiss online qualifier to advance to the live
single-elimination finals.

It pairs a hand-strength + Monte-Carlo-equity decision engine with per-opponent modelling, and is backed by a
from-scratch **MCCFR preflop solver** and a **deterministic 500-match benchmark harness** used to gate every change
on statistical significance.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Result](https://img.shields.io/badge/Qualifier-Top%2064%20%E2%86%92%20Finals-success)

---

## The game

| | |
|---|---|
| Format | 6-max No-Limit Hold'em, 400-hand matches, 6-bot tables |
| Stacks / blinds | 100 BB (10,000 chips), 50 / 100 |
| Qualifier | Swiss tournament, ranked by cumulative chip delta; **top 64 advance** |
| Finals | Single-elimination bracket |
| Hard constraints | 2 s / action; sandboxed (no network, threading, pickle, or `eval`) |

---

## Highlights

- **6-max NLHE agent in pure Python** that qualified for the live finals (top 64).
- **Hand-strength decision engine** driving pre- and post-flop play from precomputed Monte-Carlo equity tables,
  position, and pot odds — with **per-opponent modelling** to adapt to individual tendencies.
- **From-scratch MCCFR preflop solver** (external-sampling Monte-Carlo Counterfactual Regret Minimisation):
  multi-core, checkpointed training converged over 11M+ iterations, exported to a compact, timing-safe strategy
  blueprint. Built, trained, and **A/B-evaluated** — see [the honest result](#the-cfr-blueprint-built-evaluated--not-shipped).
- **Deterministic 500-match benchmark harness** with statistical-significance gating (standard-error / variance
  analysis) — the discipline that decided what actually shipped.
- **Production hardening** under a 2 s/action budget and a strict submission sandbox, including diagnosing and
  fixing a timeout that surfaced only under CPU throttling.

Against the engine's five reference bots, the heuristic baseline won **~98.6%** of matches at **+25.5k mean chip
delta** — its scoreboard against the public references, not the competition field.

---

## How it works

### 1. The decision engine (`bots/mybot`)

The core agent — the qualified submission's baseline, referred to internally as *the floor*. Each `decide()` call:

1. Estimates hand strength from a **precomputed preflop equity table** (169 canonical starting hands via
   Monte-Carlo rollout) preflop, and a live equity/made-hand evaluation postflop.
2. Combines that with **position**, **pot odds**, and **stack depth** to pick fold / call / raise and sizing.
3. Adjusts against a **per-opponent model** that tracks tendencies (aggression, fold-to-cbet, etc.) to exploit
   individual seats rather than playing one static strategy.

See [`architecture.md`](architecture.md) for the full design.

### 2. The CFR blueprint — built, evaluated, *not shipped* (`train/`, `bots/cfrbot`)

`train/` is a complete **external-sampling MCCFR** implementation: a public-state game abstraction
(`abstraction.py`, `abstract_game.py`), the regret-minimisation core (`mccfr.py`), a multi-core training driver
(`train_blueprint.py`), and a compact, pickle-free exporter (`export_blueprint.py`). It converges toward a
game-theory-optimal preflop opening strategy.

It works — and it still didn't ship. Over the 500-match benchmark it only **tied** the far simpler baseline-plus-a-
one-line-fix, while adding a ~38 MB data dependency and a heavier import path. The judgment call was to let the
measurement decide, not the effort: **ship the simplest change that the data can't distinguish from the
sophisticated one.** That's the point of the harness below.

> The trained blueprint (`bots/cfrbot/data/cfr_blueprint.json`, ~38 MB) is a generated artifact and is **not
> committed**. Regenerate it with `python train/train_blueprint.py` followed by `python train/export_blueprint.py`.

### 3. Benchmarking & the "lock the floor" discipline (`bench/`)

`bench/arena.py` runs **deterministic, seeded** paired matches (500+ per gate) between a candidate bot, the locked
baseline, and a panel of strong reference opponents, reporting mean chip delta, bb/100, win%, bust%, and the full
outcome distribution.

The rule the whole project ran on: **lock a validated baseline, and only replace it if a candidate *measurably*
beats it over a large sample.** With per-match standard deviation near 19,850 chips, the standard error over 500
matches is ≈ 890 — so differences of a few hundred chips are noise, not signal. Every change was held to that bar.
Measure; don't assert.

### 4. Engineering under competition constraints

- **Latency:** every decision stays inside the 2 s/action limit. `throttle_repro.py` reproduces a timeout that only
  appeared under CPU throttling; the slow path was found and fixed.
- **Sandbox:** no network, threading, `pickle`, or `eval` — the blueprint is exported as plain JSON and loaded
  read-only at import.
- **Tooling:** `harness.py`, `d1_analyze.py` (hand-history analysis), `stress.py`, and the `trace_*` scripts round
  out the measurement and debugging kit.

---

## Repository layout

```
bots/
  mybot/bot.py        # heuristic decision engine — the qualified submission baseline
  floorfix/bot.py     # baseline + a preflop pocket-pair equity fix (final submitted version)
  cfrbot/bot.py       # CFR-blueprint variant (evaluated, not shipped; needs the generated blueprint)
train/                # from-scratch external-sampling MCCFR: abstraction, solver, driver, exporter, tests
bench/                # deterministic benchmark harness + reference opponents + equity utilities
architecture.md       # full design writeup
*.py                  # analysis & tooling scripts (hand-history analysis, timeout repro, tracing, stress)
```

---

## Running it

These bots run on the Fullhouse engine, which is **not included** (it's the organizers', MIT-licensed). To play
matches:

```bash
# 1. clone the engine
git clone https://github.com/uzlez/fullhouse-engine && cd fullhouse-engine

# 2. drop this repo's bots/, bench/, and train/ into the engine tree

# 3. a single 400-hand match
python sandbox/match.py bots/mybot/bot.py bots/shark/bot.py --hands 400

# 4. the benchmark harness (paired, seeded)
python bench/arena.py --mode cand --matches 500 --hands 400 --seed 2000
```

Requires Python 3.10 and `eval7` for hand evaluation (`pip install eval7`).

---

## Results

- **Top 64** of the Swiss online qualifier → advanced to the live single-elimination finals.
- Baseline vs. the engine's five reference bots: **~98.6% win rate, +25.5k mean chip delta**.

---

## License & attribution

This repository (the bots, the CFR trainer, and the benchmark harness) is released under the [MIT License](LICENSE)
© 2026 Tanuj Kakumani.

It is **built for**, but does **not include**, the [Fullhouse Hackathon engine](https://github.com/uzlez/fullhouse-engine)
(© 2026 Fullhouse Hackathon, MIT). The engine, its reference bots, and any organizer-provided data are the
organizers' and are not redistributed here.
