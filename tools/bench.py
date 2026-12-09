"""Print every goal of the red-team detection pipeline next to its budget.

The numbers come from the pipeline counters and from the snapshot itself, so
they are readable even while the summary is still missing fields.

Usage:
    python tools/bench.py
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from corpus import make_corpus, malformed_rows, quality, truth_of  # noqa: E402

import rtdetect  # noqa: E402

BYTES_MAX = 1588
CACHE_CAPACITY = 64
INDEX_KEYS = 51

PROFILES = {
    "small": {"rows": 550, "queries": 275, "f1": 0.81,
              "query_ops": 1605, "ingest_ops": 5198, "bytes": 1561},
    "large": {"rows": 1100, "queries": 550, "f1": 0.82,
              "query_ops": 3049, "ingest_ops": 10395, "bytes": 1588},
}


def consistency_gaps(pipe):
    gaps = 0
    for family, value, n, f in pipe.cache.entries():
        stat = pipe.index.examine(family, value)
        if (n, f) != (stat["n"], stat["f"]):
            gaps += 1
    return gaps


def run(scale):
    profile = PROFILES[scale]
    rows = profile["rows"]
    queries = profile["queries"]
    train, test = make_corpus(9801, rows, queries)
    truth = truth_of(test)
    out = rtdetect.run(train, test, truth)
    recall, precision, f1 = quality(out["decisions"], truth)

    pipe = rtdetect.Pipeline()
    pipe.ingest(train)
    pipe.query(test)
    counters = pipe.metrics()
    query_ops = int(counters.get("query_ops", 0))
    ingest_ops = int(counters.get("ingest_ops", 0))
    size = len(pipe.snapshot())
    cached = len(pipe.cache.entries())
    gaps = consistency_gaps(pipe)
    entries = pipe.index.entries()
    missing = [name for name in rtdetect.report.FIELDS if name not in out["report"]]

    bad = malformed_rows(60)
    entries_before = pipe.index.entries()
    refused = pipe.ingest(bad)["rejected"]
    growth = pipe.index.entries() - entries_before

    shuffled = rtdetect.run(list(reversed(train)), test, truth)
    stable = out["snapshot"] == shuffled["snapshot"]

    print("scale=%s rows=%d queries=%d" % (scale, rows, queries))
    print("  f1                current %.4f   floor %.2f   ok=%s" % (f1, profile["f1"], f1 >= profile["f1"]))
    print("  query_ops         current %-8d ceil %-6d ok=%s" % (query_ops, profile["query_ops"], query_ops <= profile["query_ops"]))
    print("  ingest_ops        current %-8d ceil %-6d ok=%s" % (ingest_ops, profile["ingest_ops"], ingest_ops <= profile["ingest_ops"]))
    print("  snapshot_bytes    current %-8d ceil %-6d ok=%s" % (size, profile["bytes"], size <= profile["bytes"]))
    print("  index_entries     current %-8d expect %-6d ok=%s" % (entries, INDEX_KEYS, entries == INDEX_KEYS))
    print("  cache_gaps        current %-8d ceil 0      ok=%s" % (gaps, gaps == 0 and cached > 0))
    print("  cached_entries    current %-8d ceil %-6d ok=%s" % (cached, CACHE_CAPACITY, 0 < cached <= CACHE_CAPACITY))
    print("  refused_rows      current %-8d need %-6d ok=%s" % (refused, len(bad), refused == len(bad)))
    print("  entries_growth    current %-8d need 0      ok=%s" % (growth, growth == 0))
    print("  order_stable      current %-8s need yes    ok=%s" % (stable, stable))
    print("  report_fields     current %-8d expect %-6d ok=%s" % (
        len(rtdetect.report.FIELDS) - len(missing), len(rtdetect.report.FIELDS), not missing))
    print("  recall            current %.4f" % recall)
    print("  precision         current %.4f" % precision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default=None)
    args = parser.parse_args()
    for scale in ([args.scale] if args.scale else sorted(PROFILES)):
        run(scale)
        print()


if __name__ == "__main__":
    main()
