"""
LMCache storage hooks: record what the KV stack does to storage as spans.

Wraps, per storage backend instance of a started lmcache.v1 engine, the
same seam LMCache's own AuditBackend uses:

- batched_submit_put_task  -> ``lmcache.put`` per chunk (submission time)
- get_blocking / batched_get_blocking / batched_get_non_blocking
                           -> ``lmcache.get`` / ``lmcache.batched_get``
- contains -> ``lmcache.contains`` (one per chunk probed, with ``hit``);
  batched_contains -> ``lmcache.batched_contains`` (the prefix-match verdict:
  ``n`` chunks asked, ``hit_chunks`` leading chunks present). The default
  batched_contains probes chunk by chunk and stops at the first miss, so the
  per-chunk marks precede their summary.
- remove                   -> ``lmcache.evict`` (the eviction path). On a
  disk tier, the deletion of the chunk file it makes nests under it as
  ``fs.unlink`` (path, duration); a deletion that raises keeps the span's
  ``error``.
- LocalDiskBackend.write_file / read_file -> ``lmcache.write_file`` /
  ``lmcache.read_file``: one chunk file written or read (path, bytes,
  duration, ``pool_id``, ``chunk_hash``: a write's from the put that
  scheduled it). The Python filesystem calls they make nest under them as
  ``fs.*`` spans.

Each of these spans names its backend by ``tier`` (class name),
``backend_name`` and ``rank``, the same three its ``lmcache.backend_info``
carries, so an operation identifies its tier wherever it nests.

The outcomes of a store and of a lookup are observed by
`kvbench.trace.lmcache_outcomes`, whose hooks this module installs too.

Every backend of the engine, wrapped or not, is declared once by a root
``lmcache.backend_info`` mark: ``tier`` (class name), ``backend_name``,
``instance_id``, ``rank``, ``capacity_bytes`` (the CPU tier's allocator
size, the disk tier's max_cache_size; absent for other backends), and
``pools`` / ``read_pool_ids`` / ``write_pool_ids`` (empty for a backend
without pools). A disk backend also records ``use_odirect`` and
``os_disk_bs``.

Pools: a disk backend runs its chunk file I/O in three pools, each with a
fixed capacity (how many files it reads or writes at once), recorded in its
``lmcache.backend_info`` as ``pools`` [{pool_id, role, capacity}], whether
or not the run uses them. A pool id is ``<engine instance>/<backend
name>/<role>``. Roles:

- ``disk_worker``: the backend's priority-queue worker (capacity = its
  worker count); runs every write and the non-blocking (prefetch) reads,
  so it is in both ``read_pool_ids`` and ``write_pool_ids``.
- ``disk_read``: the thread pool of a blocking batched get of 2+ chunks.
- ``inline``: capacity 1, a read the requesting thread performs itself (a
  single-chunk blocking get).

A read's pool follows from the get that requested it (``_read_pool_role``);
a read no get requested has no ``pool_id``.

and the engine's StorageManager.get_block_mapping -> ``lmcache.block_map``
per tier: the point where LMCache assigns each chunk of a retrieve to the
tier that serves it.

The CPU tier (LocalCPUBackend) is RAM, not storage I/O, and its operations
are left unwrapped unless ``trace_cpu_tier`` is set. When it is, the same logical
hooks apply with ``tier=LocalCPUBackend`` (never ``io.*``: nothing is
copied, a CPU put is a dict insert and a CPU get hands back the resident
object). Reading those spans:

- the CPU tier is probed first in a lookup, so the disk tier's
  ``batched_contains.n`` is the total minus the CPU hits;
- stores are write-through: every chunk gets one ``lmcache.put`` per tier,
  so put counts must not be summed across tiers;
- a CPU ``lmcache.put`` under a retrieve (not a store) is a promotion:
  LMCache copies chunks served from disk into the CPU tier right after
  reading them;
- a CPU ``lmcache.evict`` is a demotion (the disk copy stays); a disk
  evict is a loss. CPU evictions fire inside memory allocation, on the
  request thread that is storing or retrieving, so they nest there;
- at shutdown LocalCPUBackend.close() clears the resident set through
  remove(): those evicts sit under a root ``lmcache.clear`` span, outside
  any request, and are not pressure evictions.

Spans nest under whatever request step is current on the calling thread
(contains under rank.lookup, block_map/get under rank.retrieve, put and
evict under rank.store). The file I/O itself runs on LMCache's own pools,
whose threads carry no request context: the jobs a disk backend hands its
read pool and its disk worker run in a copy of the submitter's context, so
``lmcache.write_file`` lands under the ``lmcache.put`` that scheduled it and
``lmcache.read_file`` under the get that requested it.
Evictions record the trace that stored the victim (``owner_trace_id``):
the last put of that chunk on the same backend and rank.

Coupled to lmcache.v1 internals (version pinned in pyproject);
install_lmcache_trace() fails loudly if the expected surface is missing.
"""

from __future__ import annotations

import contextvars
import logging
from typing import Any

from kvbench.trace import fs_hooks, lmcache_outcomes, spans
from kvbench.trace.spans import Tracer

logger = logging.getLogger(__name__)


def install_lmcache_trace(
    engine: Any, tracer: Tracer, *, instance_id: str, rank: int, trace_cpu_tier: bool = False
) -> list[str]:
    """Install span hooks on a started LMCache engine.

    Args:
        engine: A started lmcache.v1 cache engine.
        tracer: The active span tracer (owns bindings and counters).
        instance_id: The id the engine was created under; unique among the
            engines writing to one trace.
        rank: The rank the engine serves (its LMCache worker_id).
        trace_cpu_tier: Also wrap the LocalCPUBackend (RAM) tier; off by
            default so traces contain storage operations only. Its
            ``lmcache.backend_info`` is recorded either way.

    Returns:
        Names of the storage backends that were wrapped.

    Raises:
        RuntimeError: If the engine does not expose the expected
            storage_manager/storage_backends surface, a CPU or disk
            backend does not expose its capacity or pools, or the surface
            store and lookup outcomes are observed on is missing, or the
            engine is layerwise.
    """
    use_layerwise = getattr(engine, "use_layerwise", None)
    if use_layerwise is None:
        raise RuntimeError(
            "Cannot install KV trace hooks: LMCache engine has no use_layerwise "
            "(lmcache internals changed?)"
        )
    if use_layerwise:
        # A layerwise engine probes and stores each layer of a chunk on its
        # own: outcomes recorded per chunk would be wrong.
        raise RuntimeError(
            "Cannot trace a layerwise LMCache engine (use_layerwise): "
            "outcomes are recorded per chunk"
        )
    storage_manager = getattr(engine, "storage_manager", None)
    backends = getattr(storage_manager, "storage_backends", None)
    if not backends:
        raise RuntimeError(
            "Cannot install KV trace hooks: LMCache engine has no "
            "storage_manager.storage_backends (lmcache internals changed?)"
        )
    lmcache_outcomes.install(storage_manager)

    wrapped: list[str] = []
    for name, backend in backends.items():
        tier = type(backend).__name__
        info: dict[str, Any] = {}
        pools: list[dict[str, Any]] = []
        if tier == "LocalCPUBackend":
            info["capacity_bytes"] = _cpu_capacity_bytes(backend, name)
        elif hasattr(backend, "write_file") and hasattr(backend, "read_file"):
            pools = _disk_pools(backend, instance_id, name)
            info.update(
                capacity_bytes=_disk_capacity_bytes(backend, name),
                use_odirect=bool(getattr(backend, "use_odirect", False)),
                os_disk_bs=getattr(backend, "os_disk_bs", None),
            )
        # Every backend is declared, wrapped or not: it is part of the
        # configuration whether or not its operations are recorded.
        tracer.mark(
            "lmcache.backend_info",
            parent=None,
            tier=tier,
            backend_name=name,
            instance_id=instance_id,
            rank=rank,
            **info,
            pools=pools,
            read_pool_ids=[p["pool_id"] for p in pools if p["role"] in _READ_POOL_ROLES],
            write_pool_ids=[p["pool_id"] for p in pools if p["role"] in _WRITE_POOL_ROLES],
        )
        if tier == "LocalCPUBackend" and not trace_cpu_tier:
            continue
        tier_attrs = {"tier": tier, "backend_name": name, "rank": rank}
        _wrap_logical(backend, tier_attrs, tracer)
        if pools:
            _wrap_disk_io(backend, tier_attrs, tracer, {p["role"]: p["pool_id"] for p in pools})
            fs_hooks.install(_fs_traced, _unlink_traced)
        wrapped.append(name)
        logger.info(f"KV trace hooks installed on backend {name} ({tier})")

    _wrap_block_mapping(storage_manager, tracer, rank)
    return wrapped


def _chunk_hash(key: Any) -> int | str | None:
    value = getattr(key, "chunk_hash", None)
    if value is None or isinstance(value, (int, str)):
        return value
    return str(value)


def _obj_size(memory_obj: Any) -> int | None:
    try:
        return int(len(memory_obj.byte_array))
    except Exception:
        return None


def _owner_key(tier_attrs: dict[str, Any], chunk_hash: Any) -> tuple[Any, ...]:
    """The binding of the put that stored a chunk on one backend of one rank.

    The rank is part of it because a chunk hash is the same on every rank.
    """
    return ("owner", tier_attrs["backend_name"], tier_attrs["rank"], chunk_hash)


# The lmcache.put marks of the batched put in progress in this context, by
# id() of their key, so the submission of each chunk can make its put current.
_put_by_key_id: contextvars.ContextVar[dict[int, Any] | None] = contextvars.ContextVar(
    "kvbench_put_by_key_id", default=None
)


def _wrap_logical(backend: Any, tier_attrs: dict[str, Any], tracer: Tracer) -> None:
    """Wrap key-level operations on a backend instance."""
    tier = tier_attrs["tier"]
    orig_put = backend.batched_submit_put_task
    orig_get = backend.get_blocking
    orig_contains = backend.contains
    orig_remove = backend.remove

    def traced_batched_submit_put_task(keys, memory_objs, *args, **kwargs):  # type: ignore[no-untyped-def]
        key_id_to_put = {}
        for key, obj in zip(keys, memory_objs, strict=False):
            size = _obj_size(obj)
            chunk_hash = _chunk_hash(key)
            put = tracer.mark("lmcache.put", **tier_attrs, chunk_hash=chunk_hash, bytes=size)
            tracer.count("logical", "put", tier, size)
            key_id_to_put[id(key)] = put
            # let a future eviction find who stored the chunk
            tracer.bind(_owner_key(tier_attrs, chunk_hash), put)
        token = _put_by_key_id.set(key_id_to_put)
        try:
            return orig_put(keys, memory_objs, *args, **kwargs)
        finally:
            _put_by_key_id.reset(token)

    def traced_get_blocking(key, *args, **kwargs):  # type: ignore[no-untyped-def]
        with spans.span("lmcache.get", **tier_attrs, chunk_hash=_chunk_hash(key)) as sp:
            result = orig_get(key, *args, **kwargs)
            size = _obj_size(result) if result is not None else 0
            sp.set(hit=result is not None, bytes=size)
            tracer.count("logical", "get", tier, size)
        return result

    def traced_contains(key, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = orig_contains(key, *args, **kwargs)
        tracer.mark("lmcache.contains", **tier_attrs, chunk_hash=_chunk_hash(key), hit=bool(result))
        tracer.count("logical", "contains", tier)
        return result

    def traced_remove(key, *args, **kwargs):  # type: ignore[no-untyped-def]
        chunk_hash = _chunk_hash(key)
        owner = tracer.unbind(_owner_key(tier_attrs, chunk_hash))
        with spans.span("lmcache.evict", **tier_attrs, chunk_hash=chunk_hash) as sp:
            result = orig_remove(key, *args, **kwargs)
            sp.set(removed=bool(result))
            if owner is not None:
                sp.set(owner_trace_id=owner.trace_id)
            tracer.count("logical", "remove", tier)
        return result

    backend.batched_submit_put_task = traced_batched_submit_put_task
    backend.get_blocking = traced_get_blocking
    backend.contains = traced_contains
    backend.remove = traced_remove

    orig_batched_contains = getattr(backend, "batched_contains", None)
    if orig_batched_contains is not None:

        def traced_batched_contains(keys, *args, **kwargs):  # type: ignore[no-untyped-def]
            result = orig_batched_contains(keys, *args, **kwargs)
            tracer.mark(
                "lmcache.batched_contains",
                **tier_attrs,
                n=len(keys) if hasattr(keys, "__len__") else None,
                hit_chunks=int(result) if isinstance(result, int) else bool(result),
            )
            tracer.count("logical", "batched_contains", tier)
            return result

        backend.batched_contains = traced_batched_contains

    # Shutdown flush: clear() removes every resident chunk through remove();
    # one enclosing span keeps those apart from pressure evictions.
    orig_clear = getattr(backend, "clear", None)
    if orig_clear is not None:

        def traced_clear(*args, **kwargs):  # type: ignore[no-untyped-def]
            with spans.span("lmcache.clear", **tier_attrs) as sp:
                result = orig_clear(*args, **kwargs)
                if isinstance(result, int):
                    sp.set(tokens=result)
            return result

        backend.clear = traced_clear

    # Batched blocking read path (used by the retrieve block-mapping path)
    orig_batched_get_blocking = getattr(backend, "batched_get_blocking", None)
    if orig_batched_get_blocking is not None:

        def traced_batched_get_blocking(keys, *args, **kwargs):  # type: ignore[no-untyped-def]
            n = len(keys) if hasattr(keys, "__len__") else None
            with spans.span("lmcache.batched_get", **tier_attrs, n=n, blocking=True) as sp:
                result = orig_batched_get_blocking(keys, *args, **kwargs)
                objs = [o for o in (result or []) if o is not None]
                size = sum(filter(None, (_obj_size(o) for o in objs)))
                sp.set(n_hit=len(objs), bytes=size)
                tracer.count("logical", "get", tier, size)
            return result

        backend.batched_get_blocking = traced_batched_get_blocking

    # Async batched read path (used by the storage manager's prefetcher)
    orig_batched_get = getattr(backend, "batched_get_non_blocking", None)
    if orig_batched_get is not None:

        async def traced_batched_get_non_blocking(*args, **kwargs):  # type: ignore[no-untyped-def]
            with spans.span("lmcache.batched_get", **tier_attrs, blocking=False) as sp:
                result = await orig_batched_get(*args, **kwargs)
                objs = [o for o in (result or []) if o is not None]
                size = sum(filter(None, (_obj_size(o) for o in objs)))
                sp.set(n_hit=len(objs), bytes=size)
                tracer.count("logical", "get", tier, size)
            return result

        backend.batched_get_non_blocking = traced_batched_get_non_blocking


# The directions each disk pool role serves: the disk worker runs every write
# and the prefetch reads, the other two roles only read.
_READ_POOL_ROLES = frozenset({"disk_worker", "disk_read", "inline"})
_WRITE_POOL_ROLES = frozenset({"disk_worker"})


def _cpu_capacity_bytes(backend: Any, backend_name: str) -> int:
    """The size of the buffer a LocalCPUBackend allocates chunks from.

    The allocator's own size, not the configured GB: LMCache resizes it for
    some setups (a larger first rank, a cap by available memory).
    """
    size = getattr(getattr(backend, "memory_allocator", None), "size", None)
    if not isinstance(size, int):
        raise RuntimeError(
            f"Cannot record the capacity of CPU backend {backend_name}: its memory allocator "
            "has no integer size (lmcache internals changed, or an unsupported allocator?)"
        )
    return size


def _disk_capacity_bytes(backend: Any, backend_name: str) -> int:
    size = getattr(backend, "max_cache_size", None)
    if not isinstance(size, int):
        raise RuntimeError(
            f"Cannot record the capacity of disk backend {backend_name}: no integer "
            "max_cache_size (lmcache internals changed?)"
        )
    return size


def _disk_pools(backend: Any, instance_id: str, backend_name: str) -> list[dict[str, Any]]:
    """The pools a LocalDiskBackend runs chunk file I/O in, with their capacities.

    Capacities come from the executors themselves, not from the threads seen
    running: the worker's default-executor threads outnumber its workers.
    """
    try:
        role_to_capacity = {
            "disk_worker": backend.disk_worker.executor.max_workers,
            "disk_read": backend._read_thread_pool._max_workers,
            "inline": 1,
        }
    except AttributeError as e:
        raise RuntimeError(
            f"Cannot record the I/O pools of disk backend {backend_name}: {e} (lmcache internals changed?)"
        ) from e
    return [
        {"pool_id": f"{instance_id}/{backend_name}/{role}", "role": role, "capacity": int(capacity)}
        for role, capacity in role_to_capacity.items()
    ]


def _read_pool_role(get_span: Any) -> str | None:
    """The pool role of a chunk read, from the get span that requested it.

    LocalDiskBackend.get_blocking reads on the calling thread; a blocking
    batched get of 2+ chunks maps the reads onto its read thread pool, and
    of 0-1 chunks goes through get_blocking, whose span is then the current
    one; the non-blocking batched get submits one job to the disk
    worker. None when no get requested the read.
    """
    if get_span is None:
        return None
    if get_span.name == "lmcache.get":
        return "inline"
    if get_span.name == "lmcache.batched_get":
        return "disk_read" if get_span.attrs["blocking"] else "disk_worker"
    return None


def _wrap_disk_io(
    backend: Any, tier_attrs: dict[str, Any], tracer: Tracer, role_to_pool_id: dict[str, str]
) -> None:
    """Wrap physical file I/O on a LocalDiskBackend-shaped instance."""
    tier = tier_attrs["tier"]
    orig_write_file = backend.write_file
    orig_read_file = backend.read_file
    _UNLINK_TIERS.add(tier)

    def traced_write_file(buffer, path, *args, **kwargs):  # type: ignore[no-untyped-def]
        # The put that scheduled the write is the current span
        # (_run_jobs_in_submitter_context); it knows the chunk, the call does not.
        parent = spans.current()
        put = parent if parent is not None and parent.name == "lmcache.put" else None
        chunk = {"chunk_hash": put.attrs["chunk_hash"]} if put is not None else {}
        with spans.span(
            "lmcache.write_file",
            parent=parent,
            **tier_attrs,
            **chunk,
            path=str(path),
            bytes=len(buffer),
            pool_id=role_to_pool_id["disk_worker"],  # its only caller is a disk worker put job
        ):
            result = orig_write_file(buffer, path, *args, **kwargs)
            tracer.count("io", "write", tier, len(buffer))
        return result

    def traced_read_file(key, buffer, path, *args, **kwargs):  # type: ignore[no-untyped-def]
        # The get that requested the read is the current span, on whichever thread the read runs
        # (_run_jobs_in_submitter_context).
        parent = spans.current()
        role = _read_pool_role(parent)
        pool = {"pool_id": role_to_pool_id[role]} if role is not None else {}
        with spans.span(
            "lmcache.read_file",
            parent=parent,
            **tier_attrs,
            chunk_hash=_chunk_hash(key),
            path=str(path),
            bytes=len(buffer),
            **pool,
        ):
            result = orig_read_file(key, buffer, path, *args, **kwargs)
            tracer.count("io", "read", tier, len(buffer))
        return result

    backend.write_file = traced_write_file
    backend.read_file = traced_read_file
    _run_jobs_in_submitter_context(backend, tier_attrs["backend_name"])


def _run_jobs_in_submitter_context(backend: Any, backend_name: str) -> None:
    """Run every job of the disk backend's two pools in a copy of the submitting thread's context.

    So the span current where LMCache hands a read or a write to a pool is
    current again where the job runs: a read nests under the get that waited
    for it and a write under its put, even when two requests read or write
    one chunk file at the same time. The read thread pool's map() calls
    submit() per item. The disk worker's submit_task() is captured when
    called, not when its coroutine runs: a put calls it on the request thread
    and runs the coroutine on LMCache's event loop thread, whose context is
    not the request's. Each chunk's put is current while it is submitted.
    """
    try:
        read_pool = backend._read_thread_pool
        disk_worker = backend.disk_worker
        orig_submit = read_pool.submit
        orig_submit_task = disk_worker.submit_task
        orig_submit_put_task = backend.submit_put_task
    except AttributeError as e:
        raise RuntimeError(
            f"Cannot carry request context into the pools of disk backend {backend_name}: {e} "
            "(lmcache internals changed?)"
        ) from e

    def submit_in_context(fn, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        return orig_submit(contextvars.copy_context().run, fn, *args, **kwargs)

    def submit_task_in_context(task_type, task, *args, **kwargs):  # type: ignore[no-untyped-def]
        return orig_submit_task(task_type, contextvars.copy_context().run, task, *args, **kwargs)

    def submit_put_task_under_its_put(key, *args, **kwargs):  # type: ignore[no-untyped-def]
        key_id_to_put = _put_by_key_id.get()
        put = key_id_to_put.get(id(key)) if key_id_to_put is not None else None
        if put is None:  # not from a traced batched put
            return orig_submit_put_task(key, *args, **kwargs)
        with spans.current_as(put):
            return orig_submit_put_task(key, *args, **kwargs)

    read_pool.submit = submit_in_context
    disk_worker.submit_task = submit_task_in_context
    backend.submit_put_task = submit_put_task_under_its_put


# --- Filesystem calls under write_file / read_file / evict ------------------
#
# fs_hooks records the filesystem calls; these checks pick which ones. File
# I/O is recorded only directly inside a lmcache.write_file /
# lmcache.read_file span, and deletions only directly inside the
# lmcache.evict of a tier whose file I/O is wrapped. Everything else in the
# process passes straight through.

_FS_PARENTS = frozenset({"lmcache.write_file", "lmcache.read_file"})
_UNLINK_TIERS: set[str] = set()  # tiers wrapped by _wrap_disk_io


def _fs_traced() -> bool:
    cur = spans.current()
    return cur is not None and cur.name in _FS_PARENTS


def _unlink_traced() -> bool:
    cur = spans.current()
    return cur is not None and cur.name == "lmcache.evict" and cur.attrs.get("tier") in _UNLINK_TIERS


def _wrap_block_mapping(storage_manager: Any, tracer: Tracer, rank: int) -> None:
    """Wrap StorageManager.get_block_mapping to record per-tier chunk serving.

    get_block_mapping is called once per retrieve and assigns a contiguous
    prefix of the requested chunks to each tier in lookup order; the marks
    it produces are the authoritative "which chunk was served from which
    tier" record for a request.
    """
    orig_get_block_mapping = storage_manager.get_block_mapping

    def traced_get_block_mapping(chunk_infos, *args, **kwargs):  # type: ignore[no-untyped-def]
        mapping = orig_get_block_mapping(chunk_infos, *args, **kwargs)
        for tier_name, blocks in mapping.items():
            if not blocks:
                continue
            tracer.mark(
                "lmcache.block_map",
                tier=tier_name,
                rank=rank,
                n=len(blocks),
                token_start=blocks[0][1],
                token_end=blocks[-1][2],
                n_requested=len(chunk_infos),
                chunk_hashes=[_chunk_hash(key) for key, _, _ in blocks],
            )
        return mapping

    storage_manager.get_block_mapping = traced_get_block_mapping
