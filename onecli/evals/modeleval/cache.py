"""Content-hash result cache for generations.

The key is the sha256 of the exact request body plus the arm fingerprint
(weights sha256, template sha256, build, flags, ctx, slots, host). Change any of
those and the key changes; repeat the same request on the same arm and the
stored generation comes back. Raw generations are stored, never verdicts, so a
checker fix rescores old answers without a single new request.

Only seeded or greedy requests are cacheable: an unseeded sampled request is
not a reproducible unit and always goes to the server.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any


def cache_key(body: dict[str, Any], fingerprint: dict[str, Any]) -> str:
    blob = json.dumps({"body": body, "arm": fingerprint}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def cacheable(body: dict[str, Any]) -> bool:
    return body.get("temperature") == 0 or "seed" in body


class ResultCache:
    def __init__(self, root: str | Path, enabled: bool = True):
        self.root = Path(root)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        self._count = threading.Lock()  # phases share one cache across threads

    def _path(self, key: str) -> Path:
        return self.root / "rows" / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        p = self._path(key)
        try:
            row = dict(json.loads(p.read_text()))
        except (OSError, ValueError):
            row = None
        with self._count:
            if row is None:
                self.misses += 1
            else:
                self.hits += 1
        return row

    def put(self, key: str, result: dict[str, Any]) -> None:
        """Store a completed generation. Transport errors are never stored."""
        if not self.enabled or result.get("http") != 200:
            return
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(result))
        os.replace(tmp, p)
