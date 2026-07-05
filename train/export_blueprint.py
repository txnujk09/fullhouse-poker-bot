"""Export a trained shard set -> compact, NO-PICKLE blueprint for the shipped bot.

Reads the offline pickle shards (train/, never shipped), merges strat_sum across
workers, normalizes, PRUNES low-visit infosets (the rest fall back to the
heuristic at runtime anyway), encodes each infoset key as a flat string the bot
can rebuild WITHOUT eval, and writes one JSON to data/:

  data/cfr_blueprint.json
    {
      "meta":    {B, eq_samples, n_opp, prune_min, n_pf, n_fl, iters, touches, ...},
      "bounds":  [B-1 flop equity-percentile cut points],   # to bucket live flops
      "strategy": { "<key_str>": {label: prob, ...}, ... }   # probs rounded to 4dp
    }

Key string encoding (IDENTICAL function must be reproduced in the bot):
  preflop:  "pf:{pos}:{hand}:{hist}"
  flop:     "fl:{pos}:{bucket}:{pottype},{nplayers},{agg}:{hist}"
  hist:     ",".join("{abstract_seat}{label}")   e.g. "3f,4f,5rB"

JSON only -- no pickle in data/, satisfies the validator. Loadable at bot import.

Usage:
  export_blueprint.py <shard_outdir> [out.json] [prune_min] [--no-flop]
"""
import os
import sys
import json
import time
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from train_blueprint import merge_strat                         # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "data", "cfr_blueprint.json")


# --------------------------------------------------------------------------- #
# Key encoding -- MUST match the bot's _key_str() byte-for-byte.
# --------------------------------------------------------------------------- #

def _hist_str(hist):
    return ",".join("%d%s" % (seat, lab) for seat, lab in hist)


def key_to_str(k):
    if k[0] == "pf":
        _, pos, hand, hist = k
        return "pf:%s:%s:%s" % (pos, hand, _hist_str(hist))
    _, pos, bucket, summ, hist = k
    pt, npl, agg = summ
    return "fl:%s:%d:%s,%d,%s:%s" % (pos, bucket, pt, npl, agg, _hist_str(hist))


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #

def _read_meta(outdir):
    with open(os.path.join(outdir, "meta.pkl"), "rb") as f:
        return pickle.load(f)


def _read_prog(outdir):
    """Aggregate iters/touches from prog_*.json (best-effort provenance)."""
    its = tos = 0
    for fn in os.listdir(outdir):
        if fn.startswith("prog_"):
            try:
                with open(os.path.join(outdir, fn)) as f:
                    d = json.load(f)
                its += d.get("iters", 0)
                tos += d.get("touches", 0)
            except Exception:
                pass
    return its, tos


def export(outdir, out_path=DEFAULT_OUT, prune_min=20.0, include_flop=True):
    t0 = time.perf_counter()
    meta = _read_meta(outdir)
    merged, shards = merge_strat(outdir)
    print("merged %d shards in %.1fs -> %d raw infosets"
          % (len(shards), time.perf_counter() - t0, len(merged)))

    strategy = {}
    kept_pf = kept_fl = 0
    drop_lowvisit = drop_flop = 0
    for k, st in merged.items():
        is_pf = (k[0] == "pf")
        if not is_pf and not include_flop:
            drop_flop += 1
            continue
        tot = 0.0
        for v in st.values():
            tot += v
        if tot < prune_min:                  # near-uniform: runtime uses heuristic
            drop_lowvisit += 1
            continue
        probs = {a: round(v / tot, 4) for a, v in st.items() if v > 0.0}
        if not probs:
            continue
        # renormalize after rounding/zero-drop so probs sum ~1
        s = sum(probs.values())
        if s <= 0:
            continue
        probs = {a: round(v / s, 4) for a, v in probs.items()}
        strategy[key_to_str(k)] = probs
        if is_pf:
            kept_pf += 1
        else:
            kept_fl += 1

    its, tos = _read_prog(outdir)
    out = {
        "meta": {
            "B": meta["B"], "eq_samples": meta["eq_samples"],
            "n_opp": meta["n_opp"], "prune_min": prune_min,
            "include_flop": include_flop,
            "n_pf": kept_pf, "n_fl": kept_fl,
            "raw_infosets": len(merged), "shards": len(shards),
            "iters": its, "touches": tos,
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "bounds": [round(x, 6) for x in meta["bounds"]],
        "strategy": strategy,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    os.replace(tmp, out_path)
    sz = os.path.getsize(out_path) / 1e6

    print("kept %d infosets (pf=%d fl=%d); dropped %d low-visit (<%.0f), %d flop"
          % (len(strategy), kept_pf, kept_fl, drop_lowvisit, prune_min, drop_flop))
    print("provenance: %d iters, %d touches across %d shards" % (its, tos, len(shards)))
    print("wrote %s  (%.2f MB)" % (out_path, sz))
    if sz > 200:
        print("  !! WARNING: exceeds 200 MB data cap -- raise prune_min")
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    outdir = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else DEFAULT_OUT
    prune_min = 20.0
    include_flop = True
    for a in sys.argv[3:]:
        if a == "--no-flop":
            include_flop = False
        else:
            try:
                prune_min = float(a)
            except ValueError:
                pass
    export(outdir, out_path, prune_min, include_flop)


if __name__ == "__main__":
    main()
