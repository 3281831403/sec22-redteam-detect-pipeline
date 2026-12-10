"""Intake: turn raw rows into canonical red-team detection observations.

Contract
--------
``SCHEMA``
    The canonical key tuple, in order: ``aid`` (str), ``seen`` (int
    seconds), ``host`` (str), ``technique`` (str), ``phase`` (str),
    ``actor`` (str), ``score`` (int 0..100), ``label`` (int 0/1).
    ``CODES2``, ``CODES3`` and ``CODES4`` are the accepted code sets for the
    three coded fields.

``normalize_record(raw, meter=None) -> dict``
    Validate one raw row and return its canonical form: text fields are
    stripped and case-folded to the canonical casing, coded fields must
    belong to their code set, integers must be real ints (bools refused)
    inside their ranges.  Anything else raises :class:`Rejected`.  One
    ``ingest_ops`` unit is charged per field examined, so a malformed row
    only pays for the fields up to and including the one that fails.

``ingest_batch(rows, meter=None) -> {"accepted": [record, ...],
"rejected": [{"index": int, "reason": str}, ...]}``
    Normalises every row exactly once and keeps the ones that parse.
"""

from __future__ import annotations

SCHEMA = ("aid", "seen", "host", "technique", "phase", "actor", "score", "label")
ID_FIELD = "aid"
F1, F2, F3, F4 = "host", "technique", "phase", "actor"
CODES2 = frozenset({"T1059", "T1071", "T1110", "T1486", "T1566", "T1021"})
CODES3 = frozenset({"RECON", "ACCESS", "LATERAL", "IMPACT"})
CODES4 = frozenset({"apt-a", "apt-b", "insider", "unknown"})
MAX_SCORE = 100
MAX_SEEN = 4_102_444_800
MAX_TEXT = 64


class Rejected(ValueError):
    """Raised when a raw row cannot be turned into a canonical observation."""


def bump(meter, key, n=1):
    """Add ``n`` to ``meter[key]`` when a meter is supplied."""
    if meter is not None:
        meter[key] = meter.get(key, 0) + n


def _is_int(value):
    """True for genuine integers; booleans are not accepted."""
    return isinstance(value, int) and not isinstance(value, bool)


def _text(value, name):
    """Canonical text: stripped, non-empty and within the length limit."""
    if not isinstance(value, str):
        raise Rejected("bad:" + name)
    value = value.strip()
    if not value or len(value) > MAX_TEXT:
        raise Rejected("bad:" + name)
    return value


def normalize_record(raw, meter=None):
    """Check one raw row and return its canonical observation."""
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops")
        raise Rejected("not-a-mapping")
    out = {}
    for name in SCHEMA:
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing:" + name)
        value = raw[name]
        if name == "aid":
            value = _text(value, name)
        elif name == "seen":
            if not _is_int(value) or not 0 < value <= MAX_SEEN:
                raise Rejected("bad:" + name)
        elif name == F1:
            value = _text(value, name).lower()
        elif name == F2:
            value = _text(value, name).upper()
            if value not in CODES2:
                raise Rejected("bad:" + name)
        elif name == F3:
            value = _text(value, name).upper()
            if value not in CODES3:
                raise Rejected("bad:" + name)
        elif name == F4:
            value = _text(value, name).lower()
            if value not in CODES4:
                raise Rejected("bad:" + name)
        elif name == "score":
            if not _is_int(value) or not 0 <= value <= MAX_SCORE:
                raise Rejected("bad:" + name)
        elif name == "label":
            if not _is_int(value) or value not in (0, 1):
                raise Rejected("bad:" + name)
        out[name] = value
    return out


def ingest_batch(rows, meter=None):
    """Normalise a batch of raw rows, keeping the ones that parse."""
    accepted = []
    rejected = []
    for position, raw in enumerate(rows):
        try:
            accepted.append(normalize_record(raw, meter))
        except Rejected as exc:
            rejected.append({"index": position, "reason": str(exc)})
    return {"accepted": accepted, "rejected": rejected}
