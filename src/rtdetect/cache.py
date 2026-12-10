"""Read-through store for index counters.

Contract
--------
``Cache(index, capacity=64)``
    Bounded front store of per-key counters, keyed by the full
    ``(family, value)`` pair so the same value in two families never shares a
    slot.  The capacity is clamped to at least one, so a zero or one capacity
    still holds a single resident.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` when the entry is absent or stale.  One
    ``query_ops`` unit per call plus ``cache_hits`` / ``cache_misses``.

``store(family, value, stat, meter=None) -> None``
    Puts a private copy of ``stat`` under the key, evicting the least recently
    used resident once the store is over capacity.

``peek(family, value) -> dict | None``
    Reads without touching counters, recency or metrics.

``entries() -> [(family, value, n, f), ...]``
    Current, non-stale residents, sorted by key, so the listing never depends
    on the order the keys were read in.

``dump() -> bytes``
    Encoding of the residents in that same order; byte-identical for the same
    resident set regardless of insertion order.

The cache tracks the index version: once the index grows, every resident is
stale and is dropped before it can be served again.
"""

from __future__ import annotations

import json
from collections import OrderedDict

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"RDC3"


class Cache:
    """Bounded least-recently-used front store of per-key counters."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        self._items = OrderedDict()
        self._version = self._index_version()

    # -- internals -------------------------------------------------------
    def _index_version(self):
        return getattr(self._index, "version", 0)

    def _refresh(self):
        """Drop every resident once the index has grown since they were filled."""
        version = self._index_version()
        if version != self._version:
            self._items.clear()
            self._version = version

    @staticmethod
    def _copy(stat):
        return {"n": int(stat["n"]), "f": int(stat["f"])}

    # -- public API ------------------------------------------------------
    def lookup(self, family, value, meter=None):
        bump(meter, "query_ops")
        self._refresh()
        key = (family, value)
        slot = self._items.get(key)
        if slot is None:
            bump(meter, "cache_misses")
            return None
        bump(meter, "cache_hits")
        self._items.move_to_end(key)
        return self._copy(slot)

    def store(self, family, value, stat, meter=None):
        self._refresh()
        key = (family, value)
        self._items[key] = self._copy(stat)
        self._items.move_to_end(key)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)

    def peek(self, family, value):
        self._refresh()
        slot = self._items.get((family, value))
        return None if slot is None else self._copy(slot)

    def clear(self):
        self._items.clear()
        self._version = self._index_version()

    def entries(self):
        self._refresh()
        return [(family, value, slot["n"], slot["f"])
                for (family, value), slot in sorted(self._items.items())]

    def dump(self, meter=None):
        payload = [list(row) for row in self.entries()]
        return HEADER + json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data, index):
        if not data.startswith(HEADER):
            raise ValueError("bad cache header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls(index)
        for family, value, n, f in payload:
            instance.store(family, value, {"n": int(n), "f": int(f)})
        return instance
