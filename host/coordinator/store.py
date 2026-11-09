"""Bulk objects served at GET /obj/<sha256> (spec/protocol.md): content-addressed and immutable.
Round-tagged objects are kept for the current and previous round only; untagged ones (the graph) for the whole run."""
from host.encoding import content_id


class ObjectStore:
    def __init__(self):
        self._data: dict[str, bytes] = {}
        self._round: dict[str, int | None] = {}  # None = keep for the whole run
        self._pruned_at: int | None = None  # the round the last prune ran for: once per round, not on every put

    def put(self, data: bytes, rnd: int | None = None) -> str:
        cid = content_id(data)
        old = self._round.get(cid, rnd) if cid in self._data else rnd
        self._data[cid] = data
        self._round[cid] = None if old is None or rnd is None else max(old, rnd)
        if rnd is not None and (self._pruned_at is None or rnd > self._pruned_at):
            self._pruned_at = rnd
            for k in [k for k, r in self._round.items() if r is not None and r < rnd - 1]:
                del self._data[k], self._round[k]
        return cid

    def get(self, cid: str) -> bytes | None:
        return self._data.get(cid)
