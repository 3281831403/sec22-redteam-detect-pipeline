"""Verdict scoring: decide which observations are worth a confirmed hit.

Contract
--------
``fit_model(records) -> model``
    Learn the per-value risk bits from the accepted training records.  The
    fit only combines integer counts over the record multiset, so it does
    not depend on the order the records arrived in.

``score_record(index, cache, model, record, meter=None) -> (float,
[[family, value], ...])``
    The score of one canonical record together with the keys it used, in
    :data:`rtdetect.index.FAMILIES` order.  Each key is read through the
    cache, falling back to the index on a miss.

``decide(index, cache, model, records, meter=None) -> [{"aid", "flag",
"score", "keys"}, ...]``
    One entry per input record.

Model
-----
Every attribute value carries a hidden risk bit; an observation is
confirmed when at least three of its five family values are risky.  A
first estimate comes from each value's confirmed rate against the prior.
The estimate is then sharpened iteratively: a record whose other four
families already sum to exactly two points reports its own family's bit
directly through its label, and those conditional observations are far
cleaner than the raw rates.
"""

from __future__ import annotations

from .index import FAMILIES, key_of
from .ingest import bump

POINTS_THRESHOLD = 3
FIT_ROUNDS = 6


def fit_model(records):
    """Learn the risk bit of every observed ``(family, value)`` key."""
    rows = []
    total = [0, 0]
    counts = {}
    for record in records:
        keys = tuple(key_of(family, record) for family in FAMILIES)
        label = 1 if record.get("label") == 1 else 0
        rows.append((keys, label))
        total[0] += 1
        total[1] += label
        for position, family in enumerate(FAMILIES):
            cell = counts.setdefault((family, keys[position]), [0, 0])
            cell[0] += 1
            cell[1] += label
    prior = (total[1] + 0.5) / (total[0] + 1.0)
    bits = {family: {} for family in FAMILIES}
    for (family, value), (n, f) in counts.items():
        bits[family][value] = 1 if (f + prior) / (n + 1.0) > prior else 0
    span = len(FAMILIES)
    for _round in range(FIT_ROUNDS):
        for position, family in enumerate(FAMILIES):
            observed = {}
            for keys, label in rows:
                rest = 0
                for other in range(span):
                    if other != position:
                        rest += bits[FAMILIES[other]].get(keys[other], 0)
                if rest == POINTS_THRESHOLD - 1:
                    cell = observed.setdefault(keys[position], [0, 0])
                    cell[0] += label
                    cell[1] += 1
            for value, (ones, n) in observed.items():
                bits[family][value] = 1 if ones * 2 > n else 0
    return {"bits": bits, "prior": prior}


def score_record(index, cache, model, record, meter=None):
    """Score one record through the cache, key by key."""
    bits = model["bits"]
    prior = model["prior"]
    keys = []
    points = 0
    for family in FAMILIES:
        value = key_of(family, record)
        keys.append([family, value])
        stat = cache.lookup(family, value, meter)
        if stat is None:
            stat = index.examine(family, value, meter)
            cache.store(family, value, stat)
        bit = bits.get(family, {}).get(value)
        if bit is None:
            bit = 1 if (stat["f"] + prior) / (stat["n"] + 1.0) > prior else 0
        points += bit
    return float(points), keys


def decide(index, cache, model, records, meter=None):
    """Flag every record whose attributes carry enough risk bits."""
    hits = []
    for record in records:
        score, keys = score_record(index, cache, model, record, meter)
        hits.append({"aid": record.get("aid"),
                     "flag": score >= POINTS_THRESHOLD,
                     "score": score,
                     "keys": keys})
    return hits
