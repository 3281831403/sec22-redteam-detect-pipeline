"""Read-through store for index counters.

Contract
--------
``Cache(index, capacity=64)``
    Front store of per-key counters.  The capacity is clamped to at least
    one, so a zero or one capacity still holds a single entry.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` when the entry is absent.  One
    ``query_ops`` unit per call plus ``cache_hits`` / ``cache_misses``.

``store(family, value, stat, meter=None) -> None``
    Puts ``stat`` under the key, evicting the least recently used resident
    when the capacity is exceeded.

``peek(family, value) -> dict | None``
    Reads without touching counters, recency or metrics.

``entries() -> [(family, value, n, f), ...]``
    Current residents, sorted by key.

``dump() -> bytes``
    Encoding of the residents.

The cache tracks the index version: once the index grows, every resident
goes stale and is dropped before the next read, so old entries never
reappear.
"""

from __future__ import annotations

import json
from collections import OrderedDict

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"RDC3"
FAMILIES = ("host", "technique", "phase", "actor", "band")


class Cache:
    """Front store of per-key counters."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        self._items = OrderedDict()
        self._version = self._index_version()

    def _index_version(self):
        return getattr(self._index, "version", 0)

    def _refresh(self):
        """Drop every resident when the index has grown since."""
        version = self._index_version()
        if version != self._version:
            self._items.clear()
            self._version = version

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
        return dict(slot)

    def store(self, family, value, stat, meter=None):
        self._refresh()
        key = (family, value)
        self._items[key] = {"n": int(stat["n"]), "f": int(stat["f"])}
        self._items.move_to_end(key)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)

    def peek(self, family, value):
        self._refresh()
        slot = self._items.get((family, value))
        return None if slot is None else dict(slot)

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
