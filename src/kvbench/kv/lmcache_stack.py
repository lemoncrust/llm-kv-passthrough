"""
Real LMCache integration for KV-Bench.

This stack drives the actual LMCache engine (lmcache.v1). LMCache owns the
entire storage control plane: token chunking, prefix hashing, CPU/disk/
remote tiering, eviction, serialization, and every byte of storage I/O.
KV-Bench only supplies token sequences and mock GPU-side KV tensors sized
authentically for the emulated model.

Storage is configured through LMCache's own application configuration:

1. ``lmcache_config_file`` in the KV-Bench config — passed verbatim to
   ``LMCacheEngineConfig.from_file()``. This is the canonical way to
   select and tune backends (local CPU, local disk, remote URL, ...).
2. Otherwise LMCache's ``LMCACHE_*`` environment variables via
   ``LMCacheEngineConfig.from_env()``.

KV-Bench deliberately has no storage settings of its own.

When tracing, the stack records its setup once as a root ``kv.stack_info``
mark: ``rank_count`` (the TP size, one engine per rank), ``tokens_per_chunk``
and ``kv_bytes_per_token_per_rank``. Each engine's backends are declared by
the hooks (`kvbench.trace.lmcache_hooks`).

Each operation opens one span per rank it runs on: ``rank.lookup`` (rank 0
only: the lookup asks rank 0's engine, and its answer is the one every rank
acts on), ``rank.retrieve`` and ``rank.store`` (every rank). When the caller
passes its own span as ``trace_span``, the stack records on it the
``requested_chunks`` ([{chunk_index, chunk_hash, token_count}], full chunks
only) and the positions in that list the operation achieved: a lookup's
``hit_entry_indices`` (the prefix the engine reports), a retrieve's
``retrieved_entry_indices`` and a store's ``stored_entry_indices``, each
the chunks EVERY rank retrieved or stored, since a chunk is usable only
with all its shards. Each rank span records its own result as positions in
the same list: ``retrieved_entry_indices`` (from the engine's returned
mask), ``stored_entry_indices`` (satisfied chunks, already resident ones
included; see `kvbench.trace.lmcache_outcomes`), and on ``rank.lookup``
``hits`` [{entry_index, backend_name}], the backend that serves each hit.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from kvbench.core.models import get_model_profile
from kvbench.kv.base import ChunkIdentity, KVStack, KVStackStats
from kvbench.trace import lmcache_outcomes, spans
from kvbench.trace.lmcache_hooks import install_lmcache_trace

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

_LMCACHE_INSTALL_HINT = (
    "The 'lmcache' package is required to run KV-Bench servers. "
    "Install it with: pip install 'kvbench[lmcache]' (or: pip install lmcache). "
    "LMCache runs CPU-only; no GPU is required."
)


class LMCacheStack(KVStack):
    """KV stack backed by the real LMCache engine.

    Attributes:
        instance_id: LMCache engine instance ID.
        model_profile: Name of the KV-Bench model profile used to size
            KV tensors (layers, KV heads, head dim, dtype).
        stats: Operation statistics.
    """

    def __init__(
        self,
        model_profile: str,
        instance_id: str = "kvbench",
        config_file: Path | str | None = None,
        trace_file: Path | str | None = None,
        trace_cpu_tier: bool = False,
        random_fill: bool = True,
        random_pool_mb: int = 256,
        tp_size: int = 1,
    ) -> None:
        self.instance_id = instance_id
        self.model_profile = model_profile
        self.config_file = config_file
        self.trace_file = trace_file
        self.trace_cpu_tier = trace_cpu_tier
        self.random_fill = random_fill
        self.random_pool_mb = random_pool_mb
        # Tensor parallelism: emulate one LMCache engine per TP rank, exactly
        # as real vLLM runs one worker-side engine per rank. Each rank stores
        # its own KV shard (kv_heads/tp heads, or 1 replicated head when
        # tp > kv_heads — vLLM replicates KV heads in that regime), keyed
        # with its worker_id, so a logical chunk becomes tp_size files.
        self.tp_size = max(1, int(tp_size))
        self.stats = KVStackStats()
        self._engines: list[Any] = []
        self._engine_instance_ids: list[str] = []
        self._connectors: list[Any] = []
        self._engine: Any = None
        self._connector: Any = None
        self._chunk_size: int | None = None
        self._lmcache_config: Any = None
        self._tracer: spans.Tracer | None = None
        self._owns_tracer = False

    @property
    def chunk_size(self) -> int:
        if self._chunk_size is None:
            raise RuntimeError("LMCacheStack not started; call start() first")
        return self._chunk_size

    async def start(self) -> None:
        if self._engine is not None:
            return
        # The engine builder spins up worker threads and allocates the CPU
        # buffer pool; keep it off the event loop.
        await asyncio.to_thread(self._start_engine_or_undo)

    def _start_engine_or_undo(self) -> None:
        """Start the engines; if any step fails, destroy those already
        created and drop an owned tracer, so a later start() begins afresh
        (get_or_create would hand back an engine already hooked)."""
        try:
            self._start_engine()
        except BaseException:
            self._destroy_engines()
            self._release_tracer()
            raise

    def _start_engine(self) -> None:
        try:
            import torch
            from lmcache.v1.cache_engine import LMCacheEngineBuilder
            from lmcache.v1.config import LMCacheEngineConfig
            from lmcache.v1.metadata import LMCacheMetadata
        except ImportError as e:
            raise RuntimeError(_LMCACHE_INSTALL_HINT) from e

        from kvbench.kv.mock_gpu import MockGPUConnector

        if self.config_file is not None:
            lmcache_config = LMCacheEngineConfig.from_file(str(self.config_file))
            logger.info(f"LMCache configured from file: {self.config_file}")
        else:
            lmcache_config = LMCacheEngineConfig.from_env()
            logger.info("LMCache configured from LMCACHE_* environment / defaults")

        profile = get_model_profile(self.model_profile)
        dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp8": torch.float8_e4m3fn,
        }
        kv_dtype = dtype_map[profile.dtype]
        chunk_size = lmcache_config.chunk_size

        tp = self.tp_size
        # vLLM shards KV heads across ranks; when tp > kv_heads each rank
        # holds one replicated head (total stored bytes exceed logical KV).
        heads_per_rank = max(1, profile.kv_heads // tp)
        kv_layers = profile.effective_kv_layers

        if self.trace_file is not None:
            # One process-wide span tracer; the server layer opens request
            # spans on it and this stack's operations nest underneath.
            self._tracer = spans.get_tracer()
            if self._tracer is None:
                self._tracer = spans.install(self.trace_file)
                self._owns_tracer = True

        for rank in range(tp):
            metadata = LMCacheMetadata(
                model_name=self.model_profile,
                world_size=tp,
                local_world_size=tp,
                worker_id=rank,
                local_worker_id=rank,
                kv_dtype=kv_dtype,
                kv_shape=(kv_layers, 2, chunk_size, heads_per_rank, profile.head_dim),
                chunk_size=chunk_size,
            )
            connector = MockGPUConnector(
                num_layers=kv_layers,
                hidden_dim=heads_per_rank * profile.head_dim,
                dtype=kv_dtype,
                random_fill=self.random_fill,
                random_pool_mb=self.random_pool_mb,
            )
            rank_instance = (
                self.instance_id if tp == 1 else f"{self.instance_id}-r{rank}"
            )
            engine = LMCacheEngineBuilder.get_or_create(
                rank_instance,
                lmcache_config,
                metadata,
                connector,
                broadcast_fn=lambda _tensor, _src: None,
                broadcast_object_fn=lambda obj, _src: obj,
            )
            # recorded before post_init, so a failure from here on destroys it
            self._engine_instance_ids.append(rank_instance)
            engine.post_init()
            self._engines.append(engine)
            self._connectors.append(connector)

            if self._tracer is not None:
                wrapped = install_lmcache_trace(
                    engine,
                    self._tracer,
                    instance_id=rank_instance,
                    rank=rank,
                    trace_cpu_tier=self.trace_cpu_tier,
                )
                logger.info(
                    f"KV trace enabled for rank {rank} -> {self.trace_file} "
                    f"(backends: {wrapped})"
                )

        if self._tracer is not None:
            # The bytes of one token's KV shard on one rank, as each engine's
            # kv_shape lays it out: K and V, per layer, per head on the rank.
            kv_bytes_per_token_per_rank = (
                2 * kv_layers * heads_per_rank * profile.head_dim * profile.bytes_per_element
            )
            self._tracer.mark(
                "kv.stack_info",
                parent=None,
                instance_id=self.instance_id,
                rank_count=tp,
                tokens_per_chunk=chunk_size,
                kv_bytes_per_token_per_rank=kv_bytes_per_token_per_rank,
            )

        self._engine = self._engines[0]
        self._connector = self._connectors[0]
        self._chunk_size = chunk_size
        self._lmcache_config = lmcache_config
        logger.info(
            f"LMCache engine(s) started (instance={self.instance_id}, tp={tp}, "
            f"model={self.model_profile}, chunk_size={chunk_size}, "
            f"heads_per_rank={heads_per_rank}, kv_layers={kv_layers}, "
            f"local_cpu={lmcache_config.local_cpu}, "
            f"local_disk={lmcache_config.local_disk}, "
            f"remote={lmcache_config.remote_url})"
        )

    def _require_engine(self) -> Any:
        if self._engine is None:
            raise RuntimeError("LMCacheStack not started; call start() first")
        return self._engine

    def _requested(self, tokens: list[int], first_token: int = 0) -> list[ChunkIdentity] | None:
        """The chunks an operation on ``tokens`` asks for, from ``first_token`` on.

        None when not tracing: nothing records them.
        """
        if self._tracer is None:
            return None
        chunk_size = self.chunk_size
        return [
            c for c in self.chunk_identities(tokens) if c.chunk_index * chunk_size >= first_token
        ]

    async def lookup(self, tokens: list[int], trace_span: spans.Span | None = None) -> int:
        engine = self._require_engine()
        try:
            hit = await asyncio.to_thread(self._lookup_sync, engine, tokens)
        except Exception:
            self.stats.errors += 1
            raise
        self.stats.lookups += 1
        self.stats.lookup_tokens += len(tokens)
        self.stats.hit_tokens += hit
        requested = self._requested(tokens)
        if trace_span is not None and requested is not None:
            chunk_size = self.chunk_size
            trace_span.set(
                requested_chunks=[c._asdict() for c in requested],
                # The engine reports the end of the cached prefix.
                hit_entry_indices=[
                    position
                    for position, c in enumerate(requested)
                    if c.chunk_index * chunk_size + c.token_count <= hit
                ],
            )
        return hit

    def _lookup_sync(self, engine: Any, tokens: list[int]) -> int:
        with (
            spans.span("rank.lookup", rank=0, tokens=len(tokens)) as sp,
            lmcache_outcomes.recording_lookup_tiers() as tiers,
        ):
            hit = int(engine.lookup(tokens))
            if tiers.hits is not None:
                sp.set(
                    hits=[
                        {"entry_index": position, "backend_name": backend_name}
                        for position, backend_name in tiers.hits
                    ]
                )
        return hit

    def chunk_identities(self, tokens: list[int]) -> list[ChunkIdentity]:
        # Every rank's engine hashes the same prefix to the same value (the
        # rank is a separate key field), so rank 0's token database speaks
        # for all of them.
        token_database = self._require_engine().token_database
        chunk_size = self.chunk_size
        return [
            ChunkIdentity(
                chunk_index=start // chunk_size, chunk_hash=int(chunk_hash), token_count=end - start
            )
            for start, end, chunk_hash in token_database.process_tokens(tokens, make_key=False)
        ]

    async def store(
        self, tokens: list[int], skip_leading: int = 0, trace_span: spans.Span | None = None
    ) -> None:
        self._require_engine()
        requested = self._requested(tokens, first_token=skip_leading)
        try:
            # All TP ranks store their shard concurrently, as real vLLM
            # workers do.
            rank_stored = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        self._store_sync, rank, engine, connector, tokens, skip_leading, requested
                    )
                    for rank, (engine, connector) in enumerate(
                        zip(self._engines, self._connectors, strict=True)
                    )
                )
            )
        except Exception:
            self.stats.errors += 1
            raise
        self.stats.stores += 1
        self.stats.stored_tokens += len(tokens) - skip_leading
        if trace_span is not None and requested is not None:
            trace_span.set(
                requested_chunks=[c._asdict() for c in requested],
                stored_entry_indices=_on_every_rank(rank_stored),
            )

    def _store_sync(
        self,
        rank: int,
        engine: Any,
        connector: Any,
        tokens: list[int],
        skip_leading: int,
        requested: list[ChunkIdentity] | None,
    ) -> list[int] | None:
        import torch

        with (
            spans.span(
                "rank.store", rank=rank, tokens=len(tokens), skip_leading=skip_leading
            ) as sp,
            lmcache_outcomes.recording_store_admissions() as admissions,
        ):
            mask = None
            if skip_leading > 0:
                mask = torch.ones(len(tokens), dtype=torch.bool)
                mask[:skip_leading] = False
            kv_source = connector.new_kv_tensor(len(tokens))
            engine.store(
                torch.tensor(tokens, dtype=torch.int64), mask=mask, kv_source=kv_source
            )
            if requested is None:
                return None
            stored = [
                position
                for position, c in enumerate(requested)
                if admissions.satisfied(c.chunk_hash)
            ]
            sp.set(stored_entry_indices=stored)
        return stored

    async def retrieve(self, tokens: list[int], trace_span: spans.Span | None = None) -> int:
        self._require_engine()
        requested = self._requested(tokens)
        try:
            results = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        self._retrieve_sync, rank, engine, connector, tokens, requested
                    )
                    for rank, (engine, connector) in enumerate(
                        zip(self._engines, self._connectors, strict=True)
                    )
                )
            )
            retrieved = results[0][0] if results else 0
        except Exception:
            self.stats.errors += 1
            raise
        self.stats.retrieves += 1
        self.stats.retrieved_tokens += retrieved
        if trace_span is not None and requested is not None:
            trace_span.set(
                requested_chunks=[c._asdict() for c in requested],
                retrieved_entry_indices=_on_every_rank([positions for _, positions in results]),
            )
        return retrieved

    def _retrieve_sync(
        self,
        rank: int,
        engine: Any,
        connector: Any,
        tokens: list[int],
        requested: list[ChunkIdentity] | None,
    ) -> tuple[int, list[int] | None]:
        import torch

        with spans.span("rank.retrieve", rank=rank, tokens=len(tokens)) as sp:
            kv_dest = connector.new_kv_tensor(len(tokens))
            ret_mask = engine.retrieve(torch.tensor(tokens, dtype=torch.int64), kv_dest=kv_dest)
            retrieved = int(ret_mask.sum())
            sp.set(retrieved_tokens=retrieved)
            if requested is None:
                return retrieved, None
            chunk_size = self.chunk_size
            # The mask marks each token retrieved; a chunk counts when all of its tokens are.
            positions = []
            for position, c in enumerate(requested):
                start = c.chunk_index * chunk_size
                if bool(ret_mask[start : start + c.token_count].all()):
                    positions.append(position)
            sp.set(retrieved_entry_indices=positions)
        return retrieved, positions

    def capacity_info(self) -> dict[str, Any]:
        """Report configured tier capacities and KV sizing for this stack.

        Returns:
            Dict with chunk_size, bytes_per_token, chunk_bytes, per-tier
            capacity in bytes, and total_capacity_bytes (0 when the tier is
            disabled). Requires a started stack.
        """
        cfg = self._lmcache_config
        if cfg is None:
            raise RuntimeError("LMCacheStack not started; call start() first")
        profile = get_model_profile(self.model_profile)
        bytes_per_token = profile.total_kv_cache_bytes_per_token
        gb = 1024**3
        local_cpu_bytes = int(cfg.max_local_cpu_size * gb) if cfg.local_cpu else 0
        local_disk_bytes = (
            int(cfg.max_local_disk_size * gb) if getattr(cfg, "local_disk", None) else 0
        )
        # Stored bytes may exceed logical KV when tp > kv_heads (vLLM
        # replicates KV heads across ranks in that regime).
        heads_per_rank = max(1, profile.kv_heads // self.tp_size)
        stored_bytes_per_token = (
            2
            * profile.effective_kv_layers
            * heads_per_rank
            * profile.head_dim
            * profile.bytes_per_element
            * self.tp_size
        )
        return {
            "chunk_size": self.chunk_size,
            "bytes_per_token": bytes_per_token,
            "chunk_bytes": bytes_per_token * self.chunk_size,
            "tp_size": self.tp_size,
            "stored_bytes_per_token": stored_bytes_per_token,
            "files_per_chunk": self.tp_size,
            "vocab_size": profile.vocab_size,
            "local_cpu_enabled": bool(cfg.local_cpu),
            "local_cpu_capacity_bytes": local_cpu_bytes,
            "local_disk_path": str(cfg.local_disk) if getattr(cfg, "local_disk", None) else None,
            "local_disk_capacity_bytes": local_disk_bytes,
            "remote_url": cfg.remote_url,
            "total_capacity_bytes": local_cpu_bytes + local_disk_bytes,
        }

    def usage_info(self) -> dict[str, dict[str, Any]]:
        """Report per-backend live usage from the running LMCache engine.

        Returns:
            {backend_class_name: {usage_bytes, keys}} for backends that
            expose them (best-effort; LMCache internals).
        """
        engine = self._require_engine()
        result: dict[str, dict[str, Any]] = {}
        storage_manager = getattr(engine, "storage_manager", None)
        backends = getattr(storage_manager, "storage_backends", None) or {}
        for _name, backend in backends.items():
            info: dict[str, Any] = {}
            usage = getattr(backend, "usage", None)
            if isinstance(usage, (int, float)):
                info["usage_bytes"] = int(usage)
            keys_dict = getattr(backend, "dict", None)
            if keys_dict is not None:
                try:
                    info["keys"] = len(keys_dict)
                except TypeError:
                    pass
            if info:
                result[type(backend).__name__] = info
        return result

    @property
    def trace_recorder(self) -> Any:
        """The active span tracer (exposes op/byte counters), or None."""
        return self._tracer

    async def close(self) -> None:
        if self._engine is None:
            return
        await asyncio.to_thread(self._close_sync)
        self._release_tracer()

    def _release_tracer(self) -> None:
        if self._tracer is not None:
            if self._owns_tracer:
                spans.uninstall()
                self._owns_tracer = False
            self._tracer = None

    def _destroy_engines(self) -> None:
        if self._engine_instance_ids:  # none when start failed to import lmcache
            from lmcache.v1.cache_engine import LMCacheEngineBuilder

            for engine_instance_id in self._engine_instance_ids:
                try:
                    LMCacheEngineBuilder.destroy(engine_instance_id)
                except Exception as e:
                    logger.warning(f"Error destroying LMCache engine {engine_instance_id}: {e}")
        self._engines = []
        self._engine_instance_ids = []
        self._connectors = []

    def _close_sync(self) -> None:
        self._destroy_engines()
        self._engine = None
        self._connector = None
        self._chunk_size = None
        logger.info(
            f"LMCache engine stopped (instance={self.instance_id}, "
            f"lookups={self.stats.lookups}, stores={self.stats.stores}, "
            f"retrieves={self.stats.retrieves}, "
            f"token_hit_rate={self.stats.token_hit_rate:.1%})"
        )

    def __repr__(self) -> str:
        return (
            f"LMCacheStack(instance_id={self.instance_id!r}, "
            f"model={self.model_profile!r}, "
            f"config_file={str(self.config_file) if self.config_file else None!r})"
        )


def _on_every_rank(rank_positions: list[list[int] | None]) -> list[int]:
    """The requested positions every rank achieved: a chunk is usable only with all its shards."""
    position_sets = []
    for positions in rank_positions:
        if positions is None:
            raise RuntimeError("A rank recorded no outcome while tracing")
        position_sets.append(set(positions))
    return sorted(set.intersection(*position_sets))
