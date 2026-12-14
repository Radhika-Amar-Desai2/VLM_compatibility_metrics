"""Compute image-text compatibility metrics for (vision encoder, LLM) pairs.

Each model (per resolution; all layers of a model share one pass) is run exactly once; embeddings stay on the
GPU and all metrics are computed from them. Results are written to CSV after every model.
Examples:
  python main.py --list
  python main.py --encoders clip_l14_336_L-2 pe_core_l14@336_L-1 --metrics gw cka --n 1000
  python main.py --encoders pe_lang_g14@336_L31
"""
import argparse
import csv
import time

import torch

from data import load_pairs
from extract import GROUPS, LLM_NAME, all_variants, extract_group, extract_text
from metrics import METRICS, Pair


def main():
    variants = all_variants()
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=list(variants), help="variant names (see --list); default all")
    ap.add_argument("--metrics", nargs="+", default=list(METRICS), choices=list(METRICS))
    ap.add_argument("--list", action="store_true", help="list encoder variants and exit")
    ap.add_argument("--n", type=int, default=1000, help="number of image-text pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gw-iters", type=int, default=1000)
    ap.add_argument("--text-pool", choices=["mean", "last"], default="mean")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()

    if a.list:
        print("\n".join(variants))
        return
    unknown = [e for e in a.encoders if e not in variants]
    if unknown:
        ap.error(f"unknown encoders {unknown}; use --list")

    images, captions = load_pairs(a.n, a.seed)
    print(f"loaded {len(images)} pairs")
    T = extract_text(captions, a.device, pool=a.text_pool)

    rows, failed = [], {}
    for g in GROUPS:
        wanted = [v for v in a.encoders if variants[v] is g]
        if not wanted:
            continue
        try:
            feats = extract_group(g, images, a.device)  # one pass for all layers of this group
        except Exception as e:  # e.g. model type unsupported by the installed transformers
            failed[g.gid] = f"{type(e).__name__}: {str(e)[:150]}"
            print(f"!! skipping {g.gid}: {failed[g.gid]}")
            continue
        for v in wanted:
            pair = Pair(feats[v], T, a.gw_iters)
            row = {"encoder": v, "model": g.ident, "res": g.res or "", "layer": v.rsplit("_L", 1)[1],
                   "pooling": "cls" if g.prefix >= 1 else "mean_patch", "llm": LLM_NAME, "n": a.n, "seed": a.seed}
            for m in a.metrics:
                t0 = time.time()
                row[m] = METRICS[m][0](pair)
                print(f"{v:28s} {m:11s} {row[m]:.5f}  ({time.time() - t0:.1f}s)")
            rows.append(row)
        del feats
        with open(a.out, "w", newline="") as f:  # incremental save
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"wrote {a.out} ({len(rows)} encoders); lower GW = more compatible, higher = more compatible for the rest")
    for k, v in failed.items():
        print(f"FAILED {k}: {v}")


if __name__ == "__main__":
    main()
