"""SQLite cache of VLM replies.

One row per (image content, task, model, request settings). The reply is stored as JSON, so any
task's fields fit the same table. The key is a hash of the image bytes: a file that changes never
gets the cached reply of the old file.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3


class Cache:
    """SQLite-backed cache of VLM responses keyed by content, task, model and prompt."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        if os.path.dirname(db_path):
            os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._conn = sqlite3.connect(db_path, timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS vlm_response ("
            "cache_key TEXT NOT NULL, task_id TEXT NOT NULL, model TEXT NOT NULL, "
            "prompt_hash TEXT NOT NULL, response_json TEXT NOT NULL, raw_text TEXT NOT NULL, "
            "created_at TEXT NOT NULL, "
            "PRIMARY KEY (cache_key, task_id, model, prompt_hash))"
        )
        self._conn.commit()

    def get(self, cache_key: str, task_id: str, model: str, prompt_hash: str) -> dict | None:
        """Return the cached response dict for this exact key combination, or None."""
        cursor = self._conn.execute(
            "SELECT response_json FROM vlm_response "
            "WHERE cache_key=? AND task_id=? AND model=? AND prompt_hash=?",
            (cache_key, task_id, model, prompt_hash),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def put(
        self,
        cache_key: str,
        task_id: str,
        model: str,
        prompt_hash: str,
        response: dict,
        raw: str,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO vlm_response "
            "(cache_key, task_id, model, prompt_hash, response_json, raw_text, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, datetime('now'))",
            (cache_key, task_id, model, prompt_hash, json.dumps(response), raw),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Cache:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def scene_cache_key(
    image_paths: list[str], *, content_addressed: bool = True, label: str | None = None
) -> str:
    """Return a cache key built from the bytes of every image passed in.

    The key is a digest of the per-file digests, so a change to any image changes the key.
    """
    paths = [str(p) for p in image_paths]
    if not paths:
        raise ValueError("scene_cache_key requires at least one image path")
    label = label or os.path.basename(paths[0])
    if not content_addressed:
        return label
    combined = hashlib.sha256()
    for path in paths:
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        combined.update(digest.digest())
    return f"{label}:{combined.hexdigest()[:16]}"
