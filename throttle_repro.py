"""Reproduce the 2s engine timeout under simulated 0.5-CPU starvation.

No docker/cpulimit/taskset on this box, so we mimic the production container's
scheduler starvation with a SIGSTOP/SIGCONT throttler that mirrors the engine's
own design: the WORKER (our bot) runs in a child process and is periodically
frozen; the CONTROLLER (parent) is never frozen and measures true wall-clock,
exactly like the engine's parent-side 2s timer over a bot subprocess.

Because perf_counter()/CLOCK_MONOTONIC keeps advancing while a process is
SIGSTOPped, the worker's own internal deadline sees the same wall-clock the
engine sees. That lets us answer precisely:
  - Can a ~2ms-of-CPU decide() blow past 2s of wall-clock when starved?  (yes)
  - Does the existing 0.45s MC guard cap the ACCUMULATED-small-freeze case
    below 2s?  (the interesting question)
  - What classes of stall are simply not catchable from inside decide()?

Usage:
  throttle_repro.py <mode> [iters]
    mode = burst   : many small freezes (accumulation test)
    mode = bigfreeze: one long (>2s) freeze mid-decision (uncatchable test)
    mode = ratio   : steady ~0.5-CPU duty cycle for a fixed window
"""
import os
import sys
import signal
import time
from time import perf_counter, process_time

sys.path.insert(0, "bots/mybot")


def worst_case_state():
    """6-way flop, n_opp=5 — the heaviest Monte Carlo path."""
    players = [{"seat": i, "bot_id": "b%d" % i, "is_folded": False,
                "stack": 9100} for i in range(6)]
    return {
        "type": "action", "street": "flop",
        "your_cards": ["Ah", "Kd"], "community_cards": ["Ac", "7d", "2s"],
        "players": players, "seat_to_act": 0,
        "pot": 1800, "current_bet": 0, "amount_owed": 0,
        "your_bet_this_street": 0, "your_stack": 9100, "min_raise_to": 100,
        "can_check": True,
        "action_log": [{"seat": 0, "action": "check", "amount": 0}],
        "match_action_log": [],
    }


def worker(write_fd, iters):
    """Child: import bot, run decide() repeatedly, stream per-call wall-clock."""
    import bot
    bot.decide({"type": "warmup"})
    st = worst_case_state()
    w = os.fdopen(write_fd, "w", buffering=1)
    for i in range(iters):
        w.write("S\n")           # marker: a decide is about to start
        w.flush()
        t = perf_counter()
        c = process_time()       # CPU time: does NOT advance while SIGSTOPped
        bot.decide(st)
        dt = (perf_counter() - t) * 1000.0  # ms wall-clock as the worker sees it
        dc = (process_time() - c) * 1000.0  # ms of actual CPU consumed
        w.write("%d %.3f %.3f\n" % (i, dt, dc))
        w.flush()
    w.write("DONE\n")
    w.flush()
    os._exit(0)


def run(mode, iters):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        worker(w, iters)
        return  # unreachable
    os.close(w)
    rf = os.fdopen(r, "r")

    # Controller (parent): never frozen; drives the freeze schedule and also
    # enforces the engine's 2s-per-decision rule by watching wall-clock.
    if mode == "middecide":
        # sync on the first "S" marker so the freeze is GUARANTEED to land
        # while a decide() is in flight, then freeze >2s.
        while True:
            line = rf.readline()
            if not line or line.strip() == "S":
                break
        os.kill(pid, signal.SIGSTOP)
        print("[ctrl] froze WHILE a decide() was running: SIGSTOP 2.6s")
        time.sleep(2.6)
        os.kill(pid, signal.SIGCONT)
    elif mode == "bigfreeze":
        # let it start, then freeze for >2s once
        time.sleep(0.05)
        os.kill(pid, signal.SIGSTOP)
        print("[ctrl] SIGSTOP for 2.6s (simulating one long deschedule)")
        time.sleep(2.6)
        os.kill(pid, signal.SIGCONT)
    elif mode == "burst":
        # many small freezes: 15ms run / 60ms freeze (~20% duty) for a while
        end = perf_counter() + 6.0
        while perf_counter() < end:
            os.kill(pid, signal.SIGCONT)
            time.sleep(0.015)
            os.kill(pid, signal.SIGSTOP)
            time.sleep(0.060)
        os.kill(pid, signal.SIGCONT)
    elif mode == "ratio":
        # steady ~50% duty (0.5 CPU) for a fixed window
        end = perf_counter() + 6.0
        while perf_counter() < end:
            os.kill(pid, signal.SIGCONT)
            time.sleep(0.030)
            os.kill(pid, signal.SIGSTOP)
            time.sleep(0.030)
        os.kill(pid, signal.SIGCONT)

    # collect
    rows = []        # wall-clock ms
    cpu = []         # cpu ms (paired with rows)
    done = False
    deadline = perf_counter() + 20.0
    while perf_counter() < deadline:
        line = rf.readline()
        if not line:
            break
        line = line.strip()
        if line == "DONE":
            done = True
            break
        try:
            parts = line.split()
            rows.append(float(parts[1]))
            cpu.append(float(parts[2]))
        except (ValueError, IndexError):
            pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass

    n = len(rows)
    if not n:
        print("[%s] no samples collected" % mode)
        return
    rows_sorted = sorted(rows)
    over2s = sum(1 for x in rows if x >= 2000.0)
    over450 = sum(1 for x in rows if x >= 450.0)
    p50 = rows_sorted[n // 2]
    p99 = rows_sorted[min(n - 1, int(0.99 * n))]
    mx = rows_sorted[-1]
    cpu_mx = max(cpu)
    # CPU consumed by the single slowest WALL-CLOCK decide (the frozen one)
    slow_idx = rows.index(mx)
    print("[%s] completed=%d done=%s  p50=%.1fms p99=%.1fms MAX(wall)=%.1fms"
          % (mode, n, done, p50, p99, mx))
    print("       slowest decide: wall=%.1fms but CPU=%.2fms (rest was frozen)"
          % (mx, cpu[slow_idx]))
    print("       max CPU across all decides: %.2fms" % cpu_mx)
    print("       decides >= 2000ms (would TIMEOUT/auto-fold): %d" % over2s)
    print("       decides >= 450ms  (past internal MC budget):  %d" % over450)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "burst"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    run(mode, iters)
