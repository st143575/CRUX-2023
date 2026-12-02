"""
Call cache: every successful model call is stored in SQLite, keyed by model and request.

With the same config and the same cache, a rerun gives byte-for-byte the same output without
depending on whether the backend itself is deterministic (design doc, Sec. 5.3).

What is cached and what is not:
- Cached: every response the server returned, including invalid JSON and truncated output.
  It is the outcome of that request; a repair request is a different request with its own key.
- Not cached: failures (LLMUnavailable, LLMRequestRejected). They raise and leave no entry.

The cache holds document text and model output: it has the same classification as the LDC data.
The file is created with mode 0600 and lives under cache/ (gitignored).
"""

from __future__ import annotations

import os
import sqlite3
import threading
import zlib
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from pydantic import Field
from .base import (
    CacheMiss,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    Frozen,
    canonical_json,
    sha256_hex,
)


# Bump when the key derivation or the stored format changes: old entries then simply stop matching.
CACHE_FORMAT_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    key        TEXT PRIMARY KEY,
    model      TEXT NOT NULL,
    label      TEXT NOT NULL,
    request    BLOB NOT NULL,
    response   BLOB NOT NULL,
    created_at TEXT NOT NULL
)
"""


def cache_key(model: ModelSpec, request: LLMRequest) -> str:
    """
    SHA-256 over (format version, model fingerprint, request fingerprint).
    No URL, no API key, no label.
    """
    return sha256_hex(canonical_json({
        "v": CACHE_FORMAT_VERSION,
        "model": model.fingerprint(),
        "request": request.fingerprint(),
    }))


class CacheMode(StrEnum):
    READ_WRITE = "read_write"   # default: use a hit, otherwise call the model and store
    READ_ONLY = "read_only"     # replay: use a hit, raise CacheMiss otherwise; never calls the model
    REFRESH = "refresh"         # always call the model and overwrite the entry
    OFF = "off"                 # bypass the cache entirely


class CacheStats(Frozen):
    hits: int = Field(ge=0)
    misses: int = Field(ge=0)
    writes: int = Field(ge=0)
    entries: int = Field(ge=0)


###############################################################################
#                                    Store                                    #
###############################################################################

class CallCache:
    """
    SQLite store of (request, response) pairs. Thread-safe: one connection guarded by a lock.

    Values are zlib-compressed JSON. The request is stored with its label for audit and for
    finding out why a lookup missed; it is never used for lookup.
    """
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.path.exists():
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, CACHE_FORMAT_VERSION):
            self._conn.close()
            raise LLMError(f"{self.path}: cache format {version}, expected {CACHE_FORMAT_VERSION}")
        self._conn.execute(_SCHEMA)
        self._conn.execute(f"PRAGMA user_version={CACHE_FORMAT_VERSION}")
        self._hits = 0
        self._misses = 0
        self._writes = 0

    def get(self, key: str) -> LLMResponse | None:
        """
        Get a response from the cache by key.
        
        Args:
            key: The cache key to look up.
            
        Returns:
            The cached response, or None if the key is not found.
        """
        with self._lock:
            row = self._conn.execute("SELECT response FROM calls WHERE key = ?", (key,)).fetchone()
            if row is None:
                self._misses += 1
                return None
            self._hits += 1
        return LLMResponse.model_validate_json(zlib.decompress(row[0]).decode("utf-8"))

    def put(
        self,
        key: str,
        model: ModelSpec,
        request: LLMRequest,
        response: LLMResponse,
        *,
        overwrite: bool = False,
    ) -> bool:
        """
        Store a response in the cache.
        
        Args:
            key: The cache key to store the response under.
            model: The model specification.
            request: The request that was made.
            response: The response to cache.
            overwrite: Whether to overwrite an existing entry.
            
        Returns:
            True if the response was stored, False if it was not stored (e.g., due to overwrite=False and the key already exists).
        """
        stored = response.model_copy(update={"from_cache": False})
        row = (
            key,
            model.fingerprint(),
            request.label,
            zlib.compress(request.model_dump_json().encode("utf-8")),
            zlib.compress(stored.model_dump_json().encode("utf-8")),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        verb = "INSERT OR REPLACE" if overwrite else "INSERT OR IGNORE"
        with self._lock:
            cursor = self._conn.execute(
                f"{verb} INTO calls (key, model, label, request, response, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                row,
            )
            written = cursor.rowcount == 1
            if written:
                self._writes += 1
            return written

    def get_request(self, key: str) -> LLMRequest | None:
        """
        Get the stored request of an entry, for audit and debugging.
        
        Args:
            key: The cache key to retrieve the request for.
            
        Returns:
            The stored request, or None if the key is not found.
        """
        with self._lock:
            row = self._conn.execute("SELECT request FROM calls WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            return LLMRequest.model_validate_json(zlib.decompress(row[0]).decode("utf-8"))

    def stats(self) -> CacheStats:
        return CacheStats(hits=self._hits, misses=self._misses, writes=self._writes, entries=len(self))

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]

    def __enter__(self) -> CallCache:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


###############################################################################
#                                  Decorator                                  #
###############################################################################

class CachedLLMClient:
    """
    An LLMClient that wraps another LLMClient with a CallCache.
    The cfe layer only sees LLMClient and does not know whether a cache is in between.
    """
    def __init__(
        self, 
        inner: LLMClient, 
        store: CallCache, 
        mode: CacheMode = CacheMode.READ_WRITE
    ):
        self.inner = inner
        self.store = store
        self.mode = CacheMode(mode)

    @property
    def model(self) -> ModelSpec:
        return self.inner.model

    def stats(self) -> CacheStats:
        return self.store.stats()

    def generate(self, request: LLMRequest) -> LLMResponse:
        if self.mode is CacheMode.OFF:
            return self.inner.generate(request)
        
        key = cache_key(self.model, request)
        if self.mode in (CacheMode.READ_WRITE, CacheMode.READ_ONLY):
            cached = self.store.get(key)
            if cached is not None:
                return cached.model_copy(update={"from_cache": True})
            if self.mode is CacheMode.READ_ONLY:
                raise CacheMiss(f"no cached response for key {key[:12]} (label={request.label!r})")
        
        # Generate response
        response = self.inner.generate(request)
        
        # Store if in write mode
        if self.mode in (CacheMode.READ_WRITE, CacheMode.REFRESH):
            written = self.store.put(key, self.model, request, response, overwrite=self.mode is CacheMode.REFRESH)
            if not written:
                # If another thread stored this request concurrently, then return the cached response, 
                # so that each caller of the same request gets the same result.
                cached = self.store.get(key)
                if cached is not None:
                    return cached.model_copy(update={"from_cache": True})
        
        return response
