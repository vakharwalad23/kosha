#!/usr/bin/env python3
"""Load a dbpedia set into a running kosha server, or fire kNN queries at it.

Used to compare cold kNN reads with and without the namespace vector tree
(KOSHA_VECTOR_TREE / KOSHA_KNN_TREE_ROUTING): load once, then restart the
server on an empty cache before each `query` run and read the server's
`search timing:` lines (s3_rounds, hydrate_files, vector_gets, knn_tree_*).

  load:  index 70% of --docs, flush, full compaction (bootstraps the tree
         when the server runs with KOSHA_VECTOR_TREE=1), then the rest in
         --flushes flushed batches.
  merge: one tiered compaction pass (merges the small flush segments).
  query: --queries kNN searches (timings on, result cache off); prints
         one JSON line per query with client latency and the timings.

Input is a prep_dbpedia.py directory (base.f32, queries.f32, meta.json).
Standard library only.
"""

import argparse
import json
import struct
import time
import urllib.request


def call(host, path, body, key, timeout=7200):
    req = urllib.request.Request(
        f"{host}{path}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


def rows(path, dim, start, count):
    with open(path, "rb") as f:
        f.seek(start * dim * 4)
        raw = f.read(count * dim * 4)
    return [list(struct.unpack_from(f"<{dim}f", raw, i * dim * 4)) for i in range(count)]


def index(args, dim, start, count):
    for at in range(start, start + count, args.batch):
        n = min(args.batch, start + count - at)
        docs = [
            {
                "id": f"doc-{at + i:07d}",
                "fields": [{"name": "emb", "field_type": "Vector", "value": json.dumps(v)}],
            }
            for i, v in enumerate(rows(f"{args.data}/base.f32", dim, at, n))
        ]
        call(args.host, f"/v1/namespaces/{args.namespace}/documents", {"documents": docs}, args.api_key)
    call(args.host, f"/v1/namespaces/{args.namespace}/flush", {}, args.api_key)


def load(args, dim):
    first = args.docs * 7 // 10
    index(args, dim, 0, first)
    t = time.time()
    out = call(
        args.host,
        "/v1/admin/compact-namespace",
        {"namespace": f"{args.tenant}/{args.namespace}", "mode": "full"},
        args.admin_key,
    )
    print(json.dumps({"compaction": out, "s": round(time.time() - t, 1)}))
    rest = args.docs - first
    per = rest // args.flushes
    for f in range(args.flushes):
        index(args, dim, first + f * per, per if f + 1 < args.flushes else rest - f * per)
    print(json.dumps({"loaded": args.docs, "flushes": args.flushes}))


def merge(args, _dim):
    t = time.time()
    out = call(
        args.host,
        "/v1/admin/compact-namespace",
        {"namespace": f"{args.tenant}/{args.namespace}", "mode": "tiered"},
        args.admin_key,
    )
    print(json.dumps({"compaction": out, "s": round(time.time() - t, 2)}))


def query(args, dim):
    for q, vector in enumerate(rows(f"{args.data}/queries.f32", dim, args.query_offset, args.queries)):
        body = {
            "namespace": args.namespace,
            "query_text": "",
            "max_results": 10,
            "knn": {"field": "emb", "vector": vector, "k": 10, "num_candidates": 10},
            "source_includes": [],
            "timings": True,
            "no_cache": True,
        }
        t = time.time()
        out = call(args.host, f"/v1/namespaces/{args.namespace}/search", body, args.api_key)
        print(
            json.dumps(
                {
                    "query": args.query_offset + q,
                    "client_ms": round((time.time() - t) * 1e3, 1),
                    "ids": [r["doc_id"] for r in out.get("results", [])],
                    "timings": out.get("timings"),
                }
            )
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["load", "merge", "query"])
    ap.add_argument("--host", default="http://server:8080")
    ap.add_argument("--data", required=True)
    ap.add_argument("--namespace", default="tree-cold")
    ap.add_argument("--tenant", default="default", help="tenant the API key maps to")
    ap.add_argument("--api-key", default="sk-kosha-dev")
    ap.add_argument("--admin-key", default="sk-kosha-admin-dev")
    ap.add_argument("--docs", type=int, default=20_000)
    ap.add_argument("--flushes", type=int, default=4)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--queries", type=int, default=1)
    ap.add_argument("--query-offset", type=int, default=0)
    args = ap.parse_args()
    with open(f"{args.data}/meta.json") as f:
        dim = json.load(f)["dim"]
    {"load": load, "merge": merge, "query": query}[args.phase](args, dim)


if __name__ == "__main__":
    main()
