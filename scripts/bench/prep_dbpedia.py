#!/usr/bin/env python3
"""Turn KShivendu/dbpedia-entities-openai-1M parquet shards into flat files.

Outputs, in --out:
  base.f32     n_base x dim little-endian f32, row-major, unit-normalized
  queries.f32  n_queries x dim, held out from the same shards (not in base)
  gt100.u32    n_queries x 100 base row ids, exact inner-product top-100
  meta.json    counts, dim, source shards

Usage:
  python3 scripts/bench/prep_dbpedia.py --shards 6 --base 200000 \
      --queries 1000 --raw /data/raw --out /data/dbpedia-200k
  python3 scripts/bench/prep_dbpedia.py --shards 26 --base 990000 \
      --queries 10000 --raw /data/raw --out /data/dbpedia-1m

--download fetches missing shards with huggingface_hub first.
"""

import argparse
import glob
import json
import os

import numpy as np
import pyarrow.parquet as pq

REPO = "KShivendu/dbpedia-entities-openai-1M"
GT_K = 100


def download(raw, shards):
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(
        f.path
        for f in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True)
        if f.path.endswith(".parquet")
    )[:shards]
    for path in files:
        hf_hub_download(REPO, path, repo_type="dataset", local_dir=raw)


def iter_vectors(paths, column):
    for path in paths:
        table = pq.read_table(path, columns=[column])
        col = table.column(column).combine_chunks()
        dim = len(col[0])
        flat = col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        yield flat.reshape(-1, dim)


def ground_truth(base, queries, chunk):
    n_q = queries.shape[0]
    best_s = np.full((n_q, GT_K), -np.inf, dtype=np.float32)
    best_i = np.zeros((n_q, GT_K), dtype=np.int64)
    for start in range(0, base.shape[0], chunk):
        scores = queries @ base[start : start + chunk].T
        k = min(GT_K, scores.shape[1])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        all_s = np.concatenate([best_s, np.take_along_axis(scores, top, 1)], axis=1)
        all_i = np.concatenate([best_i, top + start], axis=1)
        keep = np.argpartition(-all_s, GT_K - 1, axis=1)[:, :GT_K]
        best_s = np.take_along_axis(all_s, keep, 1)
        best_i = np.take_along_axis(all_i, keep, 1)
    order = np.argsort(-best_s, axis=1, kind="stable")
    return np.take_along_axis(best_i, order, 1).astype(np.uint32)


def write_gt(out, chunk, queries):
    with open(os.path.join(out, "meta.json")) as f:
        dim = json.load(f)["dim"]
    if queries is None:
        queries = np.fromfile(os.path.join(out, "queries.f32"), dtype="<f4").reshape(-1, dim)
    base = np.memmap(os.path.join(out, "base.f32"), dtype="<f4", mode="r").reshape(-1, dim)
    gt = ground_truth(base, queries, chunk)
    gt.astype("<u4").tofile(os.path.join(out, "gt100.u32"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--base", type=int, default=200_000)
    ap.add_argument("--queries", type=int, default=1_000)
    ap.add_argument("--column", default="openai")
    ap.add_argument("--gt-chunk", type=int, default=20_000)
    ap.add_argument("--download", action="store_true")
    ap.add_argument(
        "--gt-only",
        action="store_true",
        help="reuse base.f32 and queries.f32 in --out; only compute gt100.u32",
    )
    args = ap.parse_args()

    if args.gt_only:
        write_gt(args.out, args.gt_chunk, None)
        return
    if args.download:
        download(args.raw, args.shards)
    paths = sorted(glob.glob(os.path.join(args.raw, "**", "*.parquet"), recursive=True))
    paths = paths[: args.shards]
    if len(paths) < args.shards:
        raise SystemExit(f"found {len(paths)} shards in {args.raw}, need {args.shards}")

    os.makedirs(args.out, exist_ok=True)
    need = args.base + args.queries
    queries = None
    written = 0
    dim = None
    # Queries come first so base rows keep stable ids regardless of --queries.
    with open(os.path.join(args.out, "base.f32"), "wb") as base_out:
        for block in iter_vectors(paths, args.column):
            dim = block.shape[1]
            block /= np.linalg.norm(block, axis=1, keepdims=True)
            if queries is None or queries.shape[0] < args.queries:
                take = args.queries - (0 if queries is None else queries.shape[0])
                q = block[:take]
                queries = q if queries is None else np.concatenate([queries, q])
                block = block[take:]
            take = min(args.base - written, block.shape[0])
            block[:take].astype("<f4").tofile(base_out)
            written += take
            if written >= args.base:
                break
    if written + queries.shape[0] < need:
        raise SystemExit(f"only {written} base rows available, wanted {args.base}")
    queries.astype("<f4").tofile(os.path.join(args.out, "queries.f32"))

    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(
            {
                "source": REPO,
                "shards": [os.path.basename(p) for p in paths],
                "base": written,
                "queries": int(queries.shape[0]),
                "dim": dim,
                "gt_k": GT_K,
                "metric": "inner product on unit vectors",
            },
            f,
            indent=2,
        )
    write_gt(args.out, args.gt_chunk, queries)
    print(f"base={written} queries={queries.shape[0]} dim={dim} -> {args.out}")


if __name__ == "__main__":
    main()
