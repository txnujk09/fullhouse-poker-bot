"""Multi-core ES-MCCFR blueprint trainer (offline, NOT shipped).

Parallelization = N persistent independent workers, each a full-length ES-MCCFR
run with its OWN deep regret trajectory; the blueprint is the SUM of their
average-strategy tables (strat_sum), normalized. Summing strat_sums across
independent runs is a visit-count-weighted average of their policies -- common
nodes converge in every worker (clean average), and rare nodes benefit from the
UNION of exploration. No inter-process IPC during the run: each worker
atomically checkpoints its strat_sum shard to disk, so a `merge` can run at ANY
time (even mid-train) to produce a current blueprint + diagnostics.

All workers share ONE flop-bucket calibration (bounds broadcast at spawn) so
infoset keys (bucket indices) are identical and mergeable.

pickle is used ONLY for offline shards (train/, never shipped). The shipped
blueprint is exported separately to data/ as compact npz/json (no pickle).

Usage:
  train_blueprint.py train <seconds> <n_workers> <B> <eq_samples> <ckpt_sec> [outdir]
  train_blueprint.py merge <outdir> [out_blueprint.pkl]      # any-time snapshot
  train_blueprint.py status <outdir>                          # lightweight progress
"""
import os
import sys
import time
import pickle
import random
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))

import abstract_game as ag                                       # noqa: E402
from abstraction import FlopBucketer                             # noqa: E402
from mccfr import Trainer, coverage_report, preflop_report       # noqa: E402

DEFAULT_OUTDIR = "/tmp/cfr_shards"


# --------------------------------------------------------------------------- #
# Worker: one full-length ES-MCCFR run, periodic atomic shard checkpoints
# --------------------------------------------------------------------------- #

def _worker(wid, seconds, bucket_kw, bounds, ckpt_sec, outdir, seed):
    bk = FlopBucketer(bounds=bounds, **bucket_kw)
    tr = Trainer(bk, seed=seed)
    shard = os.path.join(outdir, "shard_%02d.pkl" % wid)
    prog = os.path.join(outdir, "prog_%02d.json" % wid)
    start = time.perf_counter()
    next_ckpt = ckpt_sec

    def write_shard():
        tmp = shard + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(tr.strat, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, shard)                       # atomic
        el = time.perf_counter() - start
        with open(prog + ".tmp", "w") as f:
            f.write('{"wid":%d,"iters":%d,"touches":%d,"infosets":%d,"sec":%.1f}'
                    % (wid, tr.iters, tr.touches, len(tr.strat), el))
        os.replace(prog + ".tmp", prog)

    while time.perf_counter() - start < seconds:
        for _ in range(500):
            tr.iterate()
        if time.perf_counter() - start >= next_ckpt:
            write_shard()
            next_ckpt += ckpt_sec
    write_shard()                                    # final


def train(seconds, n_workers, B, eq_samples, ckpt_sec, outdir):
    os.makedirs(outdir, exist_ok=True)
    # clear stale shards from a previous run
    for fn in os.listdir(outdir):
        if fn.startswith(("shard_", "prog_")):
            os.remove(os.path.join(outdir, fn))

    bucket_kw = dict(n_buckets=B, n_opp=1, eq_samples=eq_samples)
    print("calibrating shared flop buckets (B=%d)..." % B, flush=True)
    t0 = time.perf_counter()
    cal = FlopBucketer(calib_hands=20000, seed=0xF10B, **bucket_kw)
    bounds = cal.bounds
    print("  calibrated in %.1fs; bounds[::10]=%s"
          % (time.perf_counter() - t0, [round(bounds[i], 3) for i in range(0, B - 1, 10)]),
          flush=True)
    # persist run metadata so merge/export can reconstruct the bucketer
    with open(os.path.join(outdir, "meta.pkl"), "wb") as f:
        pickle.dump({"B": B, "eq_samples": eq_samples, "n_opp": 1, "bounds": bounds},
                    f)

    print("spawning %d workers for ~%.0fs (ckpt every %.0fs) -> %s"
          % (n_workers, seconds, ckpt_sec, outdir), flush=True)
    procs = []
    for wid in range(n_workers):
        p = mp.Process(target=_worker,
                       args=(wid, seconds, bucket_kw, bounds, ckpt_sec, outdir,
                             1000 + wid * 7919))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    print("all workers done.", flush=True)
    _status(outdir)


# --------------------------------------------------------------------------- #
# Merge shards -> blueprint (strat_sum summed across workers, normalized)
# --------------------------------------------------------------------------- #

def merge_strat(outdir):
    """Sum strat_sum across all worker shards. Returns dict[key]->{label:float}."""
    shards = sorted(fn for fn in os.listdir(outdir) if fn.startswith("shard_"))
    if not shards:
        raise SystemExit("no shards in %s" % outdir)
    merged = {}
    for fn in shards:
        with open(os.path.join(outdir, fn), "rb") as f:
            st = pickle.load(f)
        for k, d in st.items():
            m = merged.get(k)
            if m is None:
                merged[k] = dict(d)
            else:
                for a, v in d.items():
                    m[a] = m.get(a, 0.0) + v
        del st                                       # free shard before next
    return merged, shards


def _normalize(merged):
    bp = {}
    for k, st in merged.items():
        tot = 0.0
        for v in st.values():
            tot += v
        if tot > 0.0:
            bp[k] = {a: v / tot for a, v in st.items()}
    return bp


class _MergedView:
    """Adapts a merged strat_sum dict to the diagnostics in mccfr.py."""
    def __init__(self, merged):
        self.strat = merged

    def avg_strategy(self, key):
        st = self.strat.get(key)
        if not st:
            return None
        tot = sum(st.values())
        if tot <= 0.0:
            u = 1.0 / len(st)
            return {a: u for a in st}
        return {a: v / tot for a, v in st.items()}


def merge(outdir, out_path=None):
    t0 = time.perf_counter()
    merged, shards = merge_strat(outdir)
    print("merged %d shards in %.1fs -> %d infosets"
          % (len(shards), time.perf_counter() - t0, len(merged)))
    view = _MergedView(merged)
    pf = sum(1 for k in merged if k[0] == "pf")
    fl = sum(1 for k in merged if k[0] == "fl")
    print("  infoset breakdown: preflop=%d  flop=%d" % (pf, fl))
    coverage_report(view)
    preflop_report(view)
    if out_path:
        bp = _normalize(merged)
        with open(out_path, "wb") as f:
            pickle.dump(bp, f, protocol=pickle.HIGHEST_PROTOCOL)
        print("\n  wrote normalized blueprint (%d infosets) -> %s" % (len(bp), out_path))
    return merged


# --------------------------------------------------------------------------- #
# Lightweight progress (reads prog_*.json without loading shards)
# --------------------------------------------------------------------------- #

def _status(outdir):
    import json
    progs = sorted(fn for fn in os.listdir(outdir) if fn.startswith("prog_"))
    if not progs:
        print("(no progress files yet in %s)" % outdir)
        return
    tot_it = tot_to = 0
    maxsec = 0.0
    rows = []
    for fn in progs:
        try:
            with open(os.path.join(outdir, fn)) as f:
                d = json.load(f)
            rows.append(d)
            tot_it += d["iters"]
            tot_to += d["touches"]
            maxsec = max(maxsec, d["sec"])
        except Exception:
            pass
    print("workers=%d  elapsed~%.0fs  total_iters=%d  total_touches=%d  agg_iters/s=%.0f"
          % (len(rows), maxsec, tot_it, tot_to, tot_it / maxsec if maxsec else 0))
    for d in rows:
        print("  w%02d iters=%-9d touches=%-11d infosets=%-8d sec=%.0f"
              % (d["wid"], d["iters"], d["touches"], d["infosets"], d["sec"]))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "train":
        seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
        n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 2)
        B = int(sys.argv[4]) if len(sys.argv) > 4 else 50
        eq_samples = int(sys.argv[5]) if len(sys.argv) > 5 else 60
        ckpt_sec = float(sys.argv[6]) if len(sys.argv) > 6 else 600.0
        outdir = sys.argv[7] if len(sys.argv) > 7 else DEFAULT_OUTDIR
        train(seconds, n_workers, B, eq_samples, ckpt_sec, outdir)
    elif cmd == "merge":
        outdir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTDIR
        out_path = sys.argv[3] if len(sys.argv) > 3 else None
        merge(outdir, out_path)
    elif cmd == "status":
        outdir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTDIR
        _status(outdir)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
