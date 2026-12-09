"""
Outcomes of LMCache batch operations, observed where LMCache decides them.

A store, retrieve or lookup span records which chunks it asked for and
which of them it got. A retrieve's outcome is the engine's own return value;
the other two are decided inside LMCache, so two recorders observe them
there. Each is active only inside its ``with`` block, through a ContextVar,
so concurrent requests on other threads record into their own:

- store admissions (`recording_store_admissions`): right after a backend's
  ``submit_put_task`` for one chunk, whether that backend now holds the
  chunk (it already did, or admitted it) or is writing it. A chunk is
  satisfied when every backend the store wrote it through says so. A chunk
  the engine never handed to a backend (it stops storing when chunk
  allocation fails) has no verdict and is not satisfied. A backend that
  holds nothing (a CPU allocator with its cache off) never sees the put and
  gives no verdict. The check runs per chunk, so a chunk that a later chunk
  of the same batch evicts still counts as admitted; the asynchronous disk
  write can still fail afterwards, which shows only as its own failed call.
- lookup tiers (`recording_lookup_tiers`): the block mapping
  ``StorageManager.batched_contains`` returns, as (position in the keys
  asked, backend name) per hit.

Coupled to lmcache.v1 internals, like `kvbench.trace.lmcache_hooks`, which
installs these hooks.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any


class StoreAdmissions:
    """The verdicts of one rank's store, per chunk hash."""

    def __init__(self) -> None:
        self.hash_to_verdicts: dict[int, list[bool]] = defaultdict(list)

    def satisfied(self, chunk_hash: int) -> bool:
        """Whether every backend the chunk was written through holds it or is writing it."""
        verdicts = self.hash_to_verdicts.get(chunk_hash, [])
        return bool(verdicts) and all(verdicts)


class LookupTiers:
    """The serving backend of each hit of one rank's lookup.

    Attributes:
        hits: (position in the keys asked, backend name) per hit, or None
            when the lookup never reached the storage manager.
    """

    def __init__(self) -> None:
        self.hits: list[tuple[int, str]] | None = None


_store_admissions: ContextVar[StoreAdmissions | None] = ContextVar(
    "kvbench_store_admissions", default=None
)
_lookup_tiers: ContextVar[LookupTiers | None] = ContextVar("kvbench_lookup_tiers", default=None)


@contextmanager
def recording_store_admissions() -> Iterator[StoreAdmissions]:
    """Collect the store admissions the calling thread makes inside the block."""
    admissions = StoreAdmissions()
    token = _store_admissions.set(admissions)
    try:
        yield admissions
    finally:
        _store_admissions.reset(token)


@contextmanager
def recording_lookup_tiers() -> Iterator[LookupTiers]:
    """Collect the serving tiers of the lookup the calling thread makes inside the block."""
    tiers = LookupTiers()
    token = _lookup_tiers.set(tiers)
    try:
        yield tiers
    finally:
        _lookup_tiers.reset(token)


def install(storage_manager: Any) -> None:
    """Hook every backend's per-chunk put and the manager's batched_contains.

    Must run before `kvbench.trace.lmcache_hooks` wraps ``contains``, so the
    admission check does not record a probe of its own.

    Raises:
        RuntimeError: If a backend has no per-chunk ``submit_put_task`` or
            the manager no ``batched_contains`` (lmcache internals changed?).
    """
    for name, backend in storage_manager.storage_backends.items():
        if not hasattr(backend, "submit_put_task"):
            raise RuntimeError(
                f"Cannot record store outcomes of backend {name}: it has no per-chunk "
                "submit_put_task (lmcache internals changed, or an unsupported backend?)"
            )
        _wrap_submit_put_task(backend)
    if not hasattr(storage_manager, "batched_contains"):
        raise RuntimeError(
            "Cannot record lookup tiers: the storage manager has no batched_contains "
            "(lmcache internals changed?)"
        )
    _wrap_batched_contains(storage_manager)


def _wrap_submit_put_task(backend: Any) -> None:
    orig_submit_put_task = backend.submit_put_task
    orig_contains = backend.contains

    def recorded_submit_put_task(key, memory_obj, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = orig_submit_put_task(key, memory_obj, *args, **kwargs)
        admissions = _store_admissions.get()
        if admissions is not None:
            # The pending write first: a finishing write publishes the key
            # before it drops its pending entry, so in this order a write that
            # finishes between the two checks is seen by one of them.
            held = backend.exists_in_put_tasks(key) or orig_contains(key)
            admissions.hash_to_verdicts[int(key.chunk_hash)].append(bool(held))
        return result

    backend.submit_put_task = recorded_submit_put_task


def _wrap_batched_contains(storage_manager: Any) -> None:
    orig_batched_contains = storage_manager.batched_contains

    def recorded_batched_contains(keys, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = orig_batched_contains(keys, *args, **kwargs)
        tiers = _lookup_tiers.get()
        if tiers is not None:
            if tiers.hits is not None:
                raise RuntimeError(
                    "A lookup probed the storage manager more than once (a layerwise "
                    "lookup?); recording its tiers is not supported"
                )
            # The mapping's keys are the objects asked for: match by identity.
            key_id_to_position = {id(key): position for position, key in enumerate(keys)}
            _, block_mapping = result
            tiers.hits = sorted(
                (key_id_to_position[id(key)], backend_name)
                for backend_name, hit_keys in block_mapping.items()
                for key in hit_keys
            )
        return result

    storage_manager.batched_contains = recorded_batched_contains
