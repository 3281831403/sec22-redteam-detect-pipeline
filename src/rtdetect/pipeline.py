"""Pipeline: the entry point that wires intake, index, cache, query, report.

Contract
--------
``Pipeline()``
    Empty model.

``Pipeline.ingest(rows) -> {"accepted": int, "rejected": int}``
    Normalises a batch and folds the observations into the index.  Rows
    that fail validation are refused and leave no state behind.

``Pipeline.query(rows) -> [hit, ...]``
    Returns one decision per well-formed query row; malformed query rows
    are skipped and counted under ``queries_rejected``.

``Pipeline.snapshot() -> bytes``
    One byte string for the whole model state, independent of row order.

``Pipeline.metrics() -> dict``
    Counter mapping.

``Pipeline.report(truth=None) -> dict``
    :func:`rtdetect.report.build` over the last decisions, plus the
    snapshot size under ``bytes``.

``run(rows, queries, truth=None) -> {"decisions", "report", "snapshot"}``
    One-shot helper used by the checks and by ``tools/bench.py``.
"""

from __future__ import annotations

from . import cache as cache_module
from . import index as index_module
from . import ingest
from . import query as query_module
from . import report as report_module


class Pipeline:
    """Model state for one red-team detection corpus."""

    def __init__(self):
        self._index = index_module.Index()
        self._cache = cache_module.Cache(self._index)
        self._meter = {}
        self._hits = []
        self._records = []
        self._model = None

    @property
    def index(self):
        return self._index

    @property
    def cache(self):
        return self._cache

    def ingest(self, rows):
        rows = list(rows)
        batch = ingest.ingest_batch(rows, self._meter)
        accepted = batch["accepted"]
        for record in accepted:
            self._index.add(record, self._meter)
        if accepted:
            self._records.extend(accepted)
            self._model = None
        ingest.bump(self._meter, "rows_seen", len(rows))
        ingest.bump(self._meter, "accepted", len(accepted))
        ingest.bump(self._meter, "rejected", len(batch["rejected"]))
        return {"accepted": len(accepted), "rejected": len(batch["rejected"])}

    def query(self, rows):
        rows = list(rows)
        if self._model is None:
            self._model = query_module.fit_model(self._records)
        good = []
        rejected = 0
        for raw in rows:
            try:
                good.append(ingest.normalize_record(raw))
            except ingest.Rejected:
                rejected += 1
        if rejected:
            ingest.bump(self._meter, "queries_rejected", rejected)
        self._hits = query_module.decide(self._index, self._cache,
                                         self._model, good, self._meter)
        ingest.bump(self._meter, "queries_seen", len(rows))
        ingest.bump(self._meter, "queries_answered", len(self._hits))
        return self._hits

    def metrics(self):
        return dict(self._meter)

    def snapshot(self):
        return self._index.dump()

    def report(self, truth=None):
        meter = self.metrics()
        meter["entries"] = self._index.entries()
        summary = report_module.build(self._hits, truth, meter)
        summary["bytes"] = len(self.snapshot())
        return summary


def run(rows, queries, truth=None):
    """Ingest a batch, answer the queries and summarise one run."""
    pipe = Pipeline()
    pipe.ingest(rows)
    hits = pipe.query(queries)
    snapshot = pipe.snapshot()
    meter = pipe.metrics()
    meter["entries"] = pipe.index.entries()
    summary = report_module.build(hits, truth, meter)
    summary["bytes"] = len(snapshot)
    return {"decisions": hits, "report": summary, "snapshot": snapshot}
