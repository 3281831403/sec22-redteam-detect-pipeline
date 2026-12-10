"""Red-team detection index: per-key sighting and confirmed-hit counters.

Contract
--------
``FAMILIES``
    Ordered tuple of attribute families: the four observed attributes
    followed by ``band``, a bucket derived from ``score``.

``band_of(score) -> str`` and ``key_of(family, record) -> str``
    Map a canonical observation to the value used for one family.

``Index.add(record, meter=None) -> None``
    Fold one canonical record into the counters, one sighting per family.

``Index.examine(family, value, meter=None) -> {"n": int, "f": int}``
    Sighting and confirmed counts for that key, ``{"n": 0, "f": 0}`` when the
    key was never seen.

``Index.prior() -> float``
    Baseline confirmed rate for the scoring model.

``Index.entries() -> int`` and ``Index.keys() -> [(family, value), ...]``
    Current footprint of the counters.

``Index.version -> int``
    Bumped on every fold; readers use it to spot a grown index.

``Index.dump() -> bytes`` / ``Index.load(data) -> Index``
    Encoding of the counters.  The byte string is sorted, so it does not
    depend on the order the sightings arrived in, and a load round-trips to
    the same counters.
"""

from __future__ import annotations

import json

from .ingest import F1, F2, F3, F4, bump

FAMILIES = (F1, F2, F3, F4, "band")
FIELD = {F1: F1, F2: F2, F3: F3, F4: F4}
SCORE_BANDS = (40, 70, 90)
HEADER = b"RDX3"


def band_of(score):
    """Bucket a score into one of ``g0``..``g3``."""
    for position, edge in enumerate(SCORE_BANDS):
        if score < edge:
            return "g" + str(position)
    return "g3"


def key_of(family, record):
    """Value of ``family`` for a canonical record."""
    if family == "band":
        return band_of(record["score"])
    return record[FIELD[family]]


class Index:
    """Counters keyed by ``(family, value)``."""

    def __init__(self):
        self._stats = {}
        self._total = [0, 0]
        self.version = 0

    def add(self, record, meter=None):
        label = record.get("label", 0)
        if not isinstance(label, int) or isinstance(label, bool) or label not in (0, 1):
            label = 0
        for family in FAMILIES:
            bump(meter, "index_ops")
            value = key_of(family, record)
            cell = self._stats.get((family, value))
            if cell is None:
                cell = [0, 0]
                self._stats[(family, value)] = cell
            cell[0] += 1
            cell[1] += label
        self._total[0] += 1
        self._total[1] += label
        self.version += 1

    def examine(self, family, value, meter=None):
        bump(meter, "index_probes")
        cell = self._stats.get((family, value))
        if cell is None:
            return {"n": 0, "f": 0}
        return {"n": int(cell[0]), "f": int(cell[1])}

    def prior(self):
        n, f = self._total
        return (f + 0.5) / (n + 1.0)

    def entries(self):
        return len(self._stats)

    def keys(self):
        return sorted(self._stats)

    def dump(self, meter=None):
        cells = {}
        for (family, value), cell in self._stats.items():
            cells.setdefault(family, {})[value] = [int(cell[0]), int(cell[1])]
        payload = {"cells": cells, "total": [int(self._total[0]), int(self._total[1])]}
        return HEADER + json.dumps(payload, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data):
        if not data.startswith(HEADER):
            raise ValueError("bad index header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls()
        for family, values in payload.get("cells", {}).items():
            for value, cell in values.items():
                instance._stats[(family, value)] = [int(cell[0]), int(cell[1])]
        total = payload.get("total", [0, 0])
        instance._total = [int(total[0]), int(total[1])]
        return instance
