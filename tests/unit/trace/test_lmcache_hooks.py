"""Tests for the LMCache storage hooks (span-emitting)."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from kvbench.trace import spans
from kvbench.trace.lmcache_hooks import install_lmcache_trace

INSTANCE = "kvbench-r0"


class FakeMemoryObj:
    def __init__(self, size: int) -> None:
        self.byte_array = bytearray(size)


class FakeKey:
    """Duck-typed stand-in for LMCache's CacheEngineKey."""

    def __init__(self, chunk_hash: int) -> None:
        self.chunk_hash = chunk_hash

    def to_string(self) -> str:
        return f"model@1@0@{self.chunk_hash:x}"

    def __str__(self) -> str:
        return f"key-{self.chunk_hash}"


class FakeWorkerExecutor:
    """LMCache's AsyncPQThreadPoolExecutor in the one way the hooks care about: a job runs on a thread
    of its own pool, not in the submitter's context."""

    max_workers = 3

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="lmcache-worker")

    async def submit_job(self, fn, *args, priority=0, **kwargs):  # noqa: ARG002
        # run_in_executor, unlike asyncio.to_thread, does not copy the caller's context
        return await asyncio.get_running_loop().run_in_executor(self._pool, functools.partial(fn, *args, **kwargs))


class FakeDiskWorker:
    """LMCache's LocalDiskWorker: submit_task hands a job to its executor. A put runs that coroutine on the
    backend's own event loop thread (asyncio.run_coroutine_threadsafe), whose context is not the request's."""

    def __init__(self) -> None:
        self.executor = FakeWorkerExecutor()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, name="lmcache-loop", daemon=True).start()

    async def submit_task(self, task_type, task, *args, **kwargs):  # noqa: ARG002
        return await self.executor.submit_job(task, *args, priority=0, **kwargs)


class FakeDiskBackend:
    """Duck-typed LocalDiskBackend: puts write files on a worker thread."""

    use_odirect = True
    os_disk_bs = 4096
    max_cache_size = 3 * 2**29  # LocalDiskBackend's capacity in bytes

    def __init__(self) -> None:
        self.store: dict[str, FakeMemoryObj] = {}
        self.write_futures: list = []
        self.hold_writes: threading.Event | None = None  # set: writes wait for it before writing
        # the pool capacities LocalDiskBackend exposes (3 and 5); distinct so a swap shows
        self.disk_worker = FakeDiskWorker()
        self._read_thread_pool = ThreadPoolExecutor(max_workers=5, thread_name_prefix="disk-read")

    def _key_to_path(self, key) -> str:
        return f"/fake/{key.to_string()}.pt"

    def batched_submit_put_task(self, keys, memory_objs, transfer_spec=None):  # noqa: ARG002
        # like LocalDiskBackend: one per-chunk put each
        for key, obj in zip(keys, memory_objs, strict=True):
            self.submit_put_task(key, obj)

    def submit_put_task(self, key, obj):
        self.store[str(key)] = obj
        # like LocalDiskBackend: the write job is submitted from the loop thread
        put = self.disk_worker.submit_task("put", self._write, key=key, obj=obj)
        self.write_futures.append(asyncio.run_coroutine_threadsafe(put, self.disk_worker.loop))

    def _write(self, key, obj):
        if self.hold_writes is not None:
            assert self.hold_writes.wait(timeout=5)
        self.write_file(obj.byte_array, self._key_to_path(key))

    def exists_in_put_tasks(self, key):  # noqa: ARG002
        return False

    def join_writers(self) -> None:
        for future in self.write_futures:
            future.result(timeout=5)

    def get_blocking(self, key):
        obj = self.store.get(str(key))
        if obj is not None:  # like LocalDiskBackend, read on the calling thread
            self.read_file(key, obj.byte_array, self._key_to_path(key))
        return obj

    def batched_get_blocking(self, keys):
        return [self.get_blocking(key) for key in keys]

    def contains(self, key, pin=False):  # noqa: ARG002
        return str(key) in self.store

    def batched_contains(self, keys):
        n = 0
        for key in keys:
            if str(key) not in self.store:
                break
            n += 1
        return n

    def remove(self, key, force=True):  # noqa: ARG002
        return self.store.pop(str(key), None) is not None

    def write_file(self, buffer, path):  # noqa: ARG002
        pass

    def read_file(self, key, buffer, path):  # noqa: ARG002
        pass


class FakeCPUBackend:
    """Duck-typed LocalCPUBackend: resident objects in a dict, no file I/O."""

    def __init__(self) -> None:
        self.hot: dict[str, FakeMemoryObj] = {}
        self.keys: dict[str, FakeKey] = {}
        # the allocator size, not the configured GB, is the capacity
        self.config = SimpleNamespace(max_local_cpu_size=0.25)
        self.memory_allocator = SimpleNamespace(size=2**27)

    def contains(self, key, pin=False):  # noqa: ARG002
        return str(key) in self.hot

    def batched_submit_put_task(self, keys, memory_objs, transfer_spec=None):  # noqa: ARG002
        for key, obj in zip(keys, memory_objs, strict=True):
            self.submit_put_task(key, obj)

    def submit_put_task(self, key, obj):
        self.hot.setdefault(str(key), obj)
        self.keys.setdefault(str(key), key)

    def exists_in_put_tasks(self, key):  # noqa: ARG002
        return False

    def get_blocking(self, key):
        return self.hot.get(str(key))

    def remove(self, key, force=True):  # noqa: ARG002
        self.keys.pop(str(key), None)
        return self.hot.pop(str(key), None) is not None

    def clear(self) -> int:
        # like LocalCPUBackend.close(): drop every resident chunk via remove()
        keys = list(self.keys.values())
        for key in keys:
            self.remove(key, force=True)
        return 256 * len(keys)


FakeCPUBackend.__name__ = "LocalCPUBackend"


class PooledDiskBackend(FakeDiskBackend):
    """Reads dispatched like LocalDiskBackend's: on the calling thread, on the
    read thread pool (blocking batch of 2+), or on the disk worker (non-blocking)."""

    def __init__(self) -> None:
        super().__init__()
        # (entered, release): the next blocking batch's reads set entered, then wait for release before reading
        self.hold_next_batch: tuple[threading.Event, threading.Event] | None = None

    def _read(self, key, hold=None):
        if hold is not None:
            entered, release = hold
            entered.set()
            assert release.wait(timeout=5)
        obj = self.store.get(str(key))
        if obj is not None:
            self.read_file(key, obj.byte_array, self._key_to_path(key))
        return obj

    def get_blocking(self, key):
        return self._read(key)

    def batched_get_blocking(self, keys):
        if len(keys) <= 1:
            return [self.get_blocking(key) for key in keys]
        hold, self.hold_next_batch = self.hold_next_batch, None
        return list(self._read_thread_pool.map(functools.partial(self._read, hold=hold), keys))

    async def batched_get_non_blocking(self, lookup_id, keys, transfer_spec=None):  # noqa: ARG002
        return await self.disk_worker.submit_task("prefetch", lambda: [self._read(key) for key in keys])


class FakeStorageManager:
    def __init__(self, backends, block_mapping=None):
        self.storage_backends = backends
        self._block_mapping = block_mapping or {}

    def get_block_mapping(self, chunk_infos):  # noqa: ARG002
        return self._block_mapping

    def batched_contains(self, keys, search_range=None, pin=False):  # noqa: ARG002
        # like StorageManager: each backend in order serves the next run of the prefix
        block_mapping = {}
        for name, backend in self.storage_backends.items():
            hit_chunks = backend.batched_contains(keys)
            if hit_chunks:
                block_mapping[name] = keys[:hit_chunks]
                keys = keys[hit_chunks:]
        return sum(len(hit_keys) for hit_keys in block_mapping.values()), block_mapping


class FakeEngine:
    def __init__(self, backends, block_mapping=None, use_layerwise=False):
        self.storage_manager = FakeStorageManager(backends, block_mapping)
        self.use_layerwise = use_layerwise


@pytest.fixture
def tracer(tmp_path):
    t = spans.install(tmp_path / "spans.jsonl")
    yield t
    spans.uninstall()


def read(tracer):
    tracer.flush()
    return [json.loads(line) for line in tracer.path.read_text().splitlines()]


class TestInstall:
    def test_wraps_disk_backend_and_reports_it(self, tracer):
        disk = FakeDiskBackend()
        wrapped = install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        assert wrapped == ["LocalDiskBackend"]
        info = next(r for r in read(tracer) if r["name"] == "lmcache.backend_info")
        assert info["parent_id"] is None
        pool = "kvbench-r0/LocalDiskBackend/"
        assert info["attrs"] == {
            "tier": "FakeDiskBackend",
            "backend_name": "LocalDiskBackend",
            "instance_id": INSTANCE,
            "rank": 0,
            "capacity_bytes": 3 * 2**29,
            "use_odirect": True,
            "os_disk_bs": 4096,
            "pools": [
                {"pool_id": pool + "disk_worker", "role": "disk_worker", "capacity": 3},
                {"pool_id": pool + "disk_read", "role": "disk_read", "capacity": 5},
                {"pool_id": pool + "inline", "role": "inline", "capacity": 1},
            ],
            # the worker runs writes and prefetch reads; the other two pools only read
            "read_pool_ids": [pool + "disk_worker", pool + "disk_read", pool + "inline"],
            "write_pool_ids": [pool + "disk_worker"],
        }

    def test_unwrapped_cpu_backend_is_still_declared(self, tracer):
        engine = FakeEngine({"LocalCPUBackend": FakeCPUBackend()})
        wrapped = install_lmcache_trace(engine, tracer, instance_id="kvbench-r1", rank=1)
        assert wrapped == []
        (info,) = [r for r in read(tracer) if r["name"] == "lmcache.backend_info"]
        assert info["parent_id"] is None
        assert info["attrs"] == {
            "tier": "LocalCPUBackend",
            "backend_name": "LocalCPUBackend",
            "instance_id": "kvbench-r1",
            "rank": 1,
            "capacity_bytes": 2**27,
            "pools": [],
            "read_pool_ids": [],
            "write_pool_ids": [],
        }
        # declared, not wrapped: its operations record nothing
        cpu = engine.storage_manager.storage_backends["LocalCPUBackend"]
        with spans.root("request", trace_id="t"), spans.span("rank.store"):
            cpu.batched_submit_put_task([FakeKey(1)], [FakeMemoryObj(8)])
        assert [r["name"] for r in read(tracer)] == ["lmcache.backend_info", "rank.store", "request"]

    def test_capacity_surface_missing_raises(self, tracer):
        cpu = FakeCPUBackend()
        cpu.memory_allocator = SimpleNamespace()  # an allocator with no size
        with pytest.raises(RuntimeError, match="capacity of CPU backend LocalCPUBackend"):
            install_lmcache_trace(FakeEngine({"LocalCPUBackend": cpu}), tracer, instance_id=INSTANCE, rank=0)
        disk = FakeDiskBackend()
        disk.max_cache_size = None
        with pytest.raises(RuntimeError, match="capacity of disk backend LocalDiskBackend"):
            install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)

    def test_cpu_backend_wrapped_when_enabled(self, tracer):
        cpu, disk = FakeCPUBackend(), FakeDiskBackend()
        engine = FakeEngine({"LocalCPUBackend": cpu, "LocalDiskBackend": disk})
        wrapped = install_lmcache_trace(engine, tracer, instance_id=INSTANCE, rank=0, trace_cpu_tier=True)
        assert wrapped == ["LocalCPUBackend", "LocalDiskBackend"]
        infos = {
            r["attrs"]["tier"]: r["attrs"]
            for r in read(tracer)
            if r["name"] == "lmcache.backend_info"
        }
        assert infos["LocalCPUBackend"]["capacity_bytes"] == 2**27
        assert infos["FakeDiskBackend"]["capacity_bytes"] == 3 * 2**29

        # write-through store: one put per tier for the same chunk, lmcache.write_file only for disk
        with spans.root("request", trace_id="owner"), spans.span("rank.store") as store:
            for backend in (cpu, disk):
                backend.batched_submit_put_task([FakeKey(7)], [FakeMemoryObj(16)])
        disk.join_writers()
        # lookup probes the CPU tier; a CPU-served retrieve is a get with no lmcache.read_file;
        # then a CPU eviction (demotion) records the owner and leaves the disk copy alone
        with spans.root("request", trace_id="reader"), spans.span("kv.lookup"):
            assert cpu.contains(FakeKey(7)) is True
        with spans.root("request", trace_id="reader"), spans.span("rank.retrieve"):
            assert cpu.get_blocking(FakeKey(7)) is not None
        with spans.root("request", trace_id="evictor"), spans.span("rank.store"):
            assert cpu.remove(FakeKey(7)) is True
        assert disk.contains(FakeKey(7)) is True

        recs = read(tracer)

        def by(name, tier):
            return [r for r in recs if r["name"] == name and r["attrs"].get("tier") == tier]

        (cpu_put,) = by("lmcache.put", "LocalCPUBackend")
        (disk_put,) = by("lmcache.put", "FakeDiskBackend")
        assert cpu_put["parent_id"] == disk_put["parent_id"] == store.span_id
        assert cpu_put["attrs"]["chunk_hash"] == disk_put["attrs"]["chunk_hash"] == 7
        assert len(by("lmcache.write_file", "FakeDiskBackend")) == 1 and not by("lmcache.write_file", "LocalCPUBackend")
        (probe,) = by("lmcache.contains", "LocalCPUBackend")
        assert probe["attrs"]["hit"] is True
        (get,) = by("lmcache.get", "LocalCPUBackend")
        assert get["attrs"]["hit"] is True and get["attrs"]["bytes"] == 16
        assert not [r for r in recs if r["name"] == "lmcache.read_file"]
        (evict,) = by("lmcache.evict", "LocalCPUBackend")
        assert evict["trace_id"] == "evictor"
        assert evict["attrs"] == {
            "tier": "LocalCPUBackend",
            "backend_name": "LocalCPUBackend",
            "rank": 0,
            "chunk_hash": 7,
            "removed": True,
            "owner_trace_id": "owner",
        }
        assert not by("lmcache.evict", "FakeDiskBackend")
        assert tracer.counters[("logical", "put", "LocalCPUBackend")] == [1, 16]
        assert tracer.counters[("logical", "remove", "LocalCPUBackend")] == [1, 0]

    def test_cpu_clear_at_shutdown_nests_its_removes(self, tracer):
        cpu = FakeCPUBackend()
        install_lmcache_trace(
            FakeEngine({"LocalCPUBackend": cpu}), tracer, instance_id=INSTANCE, rank=0, trace_cpu_tier=True
        )
        with spans.root("request", trace_id="owner"):
            cpu.batched_submit_put_task([FakeKey(1), FakeKey(2)], [FakeMemoryObj(8)] * 2)
        assert cpu.clear() == 512  # outside any request, as close() runs at shutdown

        recs = read(tracer)
        (clear,) = (r for r in recs if r["name"] == "lmcache.clear")
        assert clear["parent_id"] is None
        assert clear["attrs"] == {"tier": "LocalCPUBackend", "backend_name": "LocalCPUBackend", "rank": 0, "tokens": 512}
        evicts = [r for r in recs if r["name"] == "lmcache.evict"]
        assert len(evicts) == 2 and all(e["parent_id"] == clear["span_id"] for e in evicts)
        assert {e["attrs"]["owner_trace_id"] for e in evicts} == {"owner"}

    def test_missing_surface_raises(self, tracer):
        with pytest.raises(RuntimeError, match="storage_backends"):
            install_lmcache_trace(SimpleNamespace(use_layerwise=False), tracer, instance_id=INSTANCE, rank=0)
        with pytest.raises(RuntimeError, match="no use_layerwise"):
            install_lmcache_trace(object(), tracer, instance_id=INSTANCE, rank=0)

    def test_a_layerwise_engine_is_refused(self, tracer):
        engine = FakeEngine({"LocalDiskBackend": FakeDiskBackend()}, use_layerwise=True)
        with pytest.raises(RuntimeError, match="layerwise"):
            install_lmcache_trace(engine, tracer, instance_id=INSTANCE, rank=0)
        assert not read(tracer)  # refused before any backend is declared or hooked


class TestStorePath:
    def test_put_and_worker_thread_write_nest_under_the_store(self, tracer):
        disk = FakeDiskBackend()
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)

        with spans.root("request", trace_id="t"), spans.span("rank.store") as store:
            disk.batched_submit_put_task([FakeKey(1), FakeKey(2)], [FakeMemoryObj(1024)] * 2)
        disk.join_writers()

        recs = read(tracer)
        puts = [r for r in recs if r["name"] == "lmcache.put"]
        writes = [r for r in recs if r["name"] == "lmcache.write_file"]
        assert len(puts) == 2 and len(writes) == 2
        assert all(p["parent_id"] == store.span_id for p in puts)
        assert [p["attrs"]["chunk_hash"] for p in puts] == [1, 2]
        disk_tier = {"tier": "FakeDiskBackend", "backend_name": "LocalDiskBackend", "rank": 0}
        assert all(p["attrs"] == {**disk_tier, "chunk_hash": p["attrs"]["chunk_hash"], "bytes": 1024} for p in puts)
        # the write ran on a foreign thread yet attaches to its put, inside trace "t"
        put_ids = {p["attrs"]["chunk_hash"]: p["span_id"] for p in puts}
        for w in writes:
            assert w["trace_id"] == "t"
            assert w["thread"].startswith("lmcache-worker")
            assert w["attrs"]["bytes"] == 1024
            hash_in_path = int(w["attrs"]["path"].split("@")[-1].split(".")[0], 16)
            assert w["parent_id"] == put_ids[hash_in_path]
            # the write names its chunk, which only the put that scheduled it knew
            assert w["attrs"]["chunk_hash"] == hash_in_path
            assert {k: w["attrs"][k] for k in disk_tier} == disk_tier
        assert tracer.counters[("logical", "put", "FakeDiskBackend")] == [2, 2048]
        assert tracer.counters[("io", "write", "FakeDiskBackend")] == [2, 2048]

    def test_concurrent_requests_writing_one_chunk_each_keep_their_own_write(self, tracer):
        # Both requests put chunk 1 before either write runs, so the file path names neither write's put.
        disk = FakeDiskBackend()
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        disk.hold_writes = threading.Event()
        for trace_id in ("a", "b"):
            with spans.root("request", trace_id=trace_id), spans.span("rank.store"):
                disk.batched_submit_put_task([FakeKey(1)], [FakeMemoryObj(8)])
        disk.hold_writes.set()
        disk.join_writers()

        recs = read(tracer)
        put_id_by_trace = {r["trace_id"]: r["span_id"] for r in recs if r["name"] == "lmcache.put"}
        writes = [r for r in recs if r["name"] == "lmcache.write_file"]
        assert sorted(w["trace_id"] for w in writes) == ["a", "b"]
        assert all(w["parent_id"] == put_id_by_trace[w["trace_id"]] for w in writes)
        assert all(w["attrs"]["chunk_hash"] == 1 for w in writes)

    def test_a_write_not_from_a_traced_put_names_no_chunk(self, tracer):
        disk = FakeDiskBackend()
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        with spans.root("request", trace_id="t") as request:
            disk.write_file(bytearray(8), "/fake/x.pt")
        (write,) = [r for r in read(tracer) if r["name"] == "lmcache.write_file"]
        assert write["parent_id"] == request.span_id and "chunk_hash" not in write["attrs"]

    def test_each_rank_eviction_names_the_request_that_stored_it_on_that_rank(self, tracer):
        # one chunk hash on every rank: each rank's owner is its own
        disks = [FakeDiskBackend() for _ in range(2)]
        for rank, disk in enumerate(disks):
            engine = FakeEngine({"LocalDiskBackend": disk})
            install_lmcache_trace(engine, tracer, instance_id=f"kvbench-r{rank}", rank=rank)
        for rank, disk in enumerate(disks):
            with spans.root("request", trace_id=f"owner-r{rank}"):
                disk.batched_submit_put_task([FakeKey(7)], [FakeMemoryObj(16)])
            disk.join_writers()
        with spans.root("request", trace_id="evictor"):
            for disk in disks:
                assert disk.remove(FakeKey(7)) is True

        evicts = [r["attrs"] for r in read(tracer) if r["name"] == "lmcache.evict"]
        assert sorted((e["rank"], e["owner_trace_id"]) for e in evicts) == [(0, "owner-r0"), (1, "owner-r1")]

    def test_eviction_records_victim_owner(self, tracer):
        disk = FakeDiskBackend()
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        with spans.root("request", trace_id="owner"):
            disk.batched_submit_put_task([FakeKey(7)], [FakeMemoryObj(16)])
        disk.join_writers()
        with spans.root("request", trace_id="evictor"), spans.span("rank.store") as store:
            assert disk.remove(FakeKey(7)) is True

        evict = next(r for r in read(tracer) if r["name"] == "lmcache.evict")
        assert evict["trace_id"] == "evictor" and evict["parent_id"] == store.span_id
        assert evict["attrs"] == {
            "tier": "FakeDiskBackend",
            "backend_name": "LocalDiskBackend",
            "rank": 0,
            "chunk_hash": 7,
            "removed": True,
            "owner_trace_id": "owner",
        }
        assert tracer.counters[("logical", "remove", "FakeDiskBackend")] == [1, 0]


class TestReadPath:
    def test_lookup_contains_marks(self, tracer):
        disk = FakeDiskBackend()
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        disk.batched_submit_put_task([FakeKey(1)], [FakeMemoryObj(8)])
        disk.join_writers()
        with spans.root("request", trace_id="t"), spans.span("kv.lookup") as lookup:
            assert disk.contains(FakeKey(1)) is True
            assert disk.contains(FakeKey(2)) is False
            assert disk.batched_contains([FakeKey(1), FakeKey(2)]) == 1

        recs = read(tracer)
        marks = [r for r in recs if r["name"] == "lmcache.contains"]
        assert len(marks) == 2 and all(m["parent_id"] == lookup.span_id for m in marks)
        assert [m["attrs"]["hit"] for m in marks] == [True, False]
        (batched,) = [r for r in recs if r["name"] == "lmcache.batched_contains"]
        assert batched["parent_id"] == lookup.span_id
        assert batched["attrs"] == {
            "tier": "FakeDiskBackend",
            "backend_name": "LocalDiskBackend",
            "rank": 0,
            "n": 2,
            "hit_chunks": 1,
        }

    def test_batched_get_nests_reads_and_block_map(self, tracer):
        mapping = {
            "LocalCPUBackend": [(FakeKey(1), 0, 256), (FakeKey(2), 256, 512)],
            "LocalDiskBackend": [(FakeKey(3), 512, 768)],
        }
        disk = FakeDiskBackend()
        engine = FakeEngine({"LocalDiskBackend": disk}, block_mapping=mapping)
        install_lmcache_trace(engine, tracer, instance_id=INSTANCE, rank=0)
        disk.batched_submit_put_task([FakeKey(3)], [FakeMemoryObj(32)])
        disk.join_writers()

        with spans.root("request", trace_id="t"), spans.span("rank.retrieve") as retrieve:
            engine.storage_manager.get_block_mapping([(k, s, e) for v in mapping.values() for k, s, e in v])
            result = disk.batched_get_blocking([FakeKey(3), FakeKey(9)])
        assert result[0] is not None and result[1] is None

        recs = read(tracer)
        by_name = {}
        for r in recs:
            by_name.setdefault(r["name"], []).append(r)
        block_maps = {m["attrs"]["tier"]: m for m in by_name["lmcache.block_map"]}
        assert set(block_maps) == {"LocalCPUBackend", "LocalDiskBackend"}
        cpu = block_maps["LocalCPUBackend"]["attrs"]
        assert (cpu["n"], cpu["token_start"], cpu["token_end"], cpu["n_requested"]) == (2, 0, 512, 3)
        assert cpu["chunk_hashes"] == [1, 2]
        assert {m["attrs"]["rank"] for m in by_name["lmcache.block_map"]} == {0}
        assert all(m["parent_id"] == retrieve.span_id for m in by_name["lmcache.block_map"])

        (bget,) = by_name["lmcache.batched_get"]
        assert bget["parent_id"] == retrieve.span_id
        assert bget["attrs"] == {
            "tier": "FakeDiskBackend",
            "backend_name": "LocalDiskBackend",
            "rank": 0,
            "n": 2,
            "blocking": True,
            "n_hit": 1,
            "bytes": 32,
        }
        # the fake's batched_get calls get_blocking per key (one hit, one miss),
        # and the hit's disk read nests under its get
        gets = by_name["lmcache.get"]
        assert len(gets) == 2 and all(g["parent_id"] == bget["span_id"] for g in gets)
        assert sorted(g["attrs"]["hit"] for g in gets) == [False, True]
        hit = next(g for g in gets if g["attrs"]["hit"])
        (read_span,) = by_name["lmcache.read_file"]
        assert read_span["parent_id"] == hit["span_id"]
        assert read_span["thread"] == threading.current_thread().name and read_span["trace_id"] == "t"
        assert read_span["attrs"]["bytes"] == 32 and read_span["attrs"]["path"].endswith("@3.pt")
        assert read_span["attrs"]["chunk_hash"] == 3 and read_span["attrs"]["rank"] == 0
        assert tracer.counters[("io", "read", "FakeDiskBackend")] == [1, 32]


class TestPools:
    POOL = "kvbench-r0/LocalDiskBackend/"

    def _stored(self, tracer, hashes, instance_id=INSTANCE, rank=0):
        disk = PooledDiskBackend()
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=instance_id, rank=rank)
        disk.batched_submit_put_task([FakeKey(h) for h in hashes], [FakeMemoryObj(8)] * len(hashes))
        disk.join_writers()
        return disk

    def test_each_read_and_write_names_the_pool_that_ran_it(self, tracer):
        disk = self._stored(tracer, [1, 2, 3, 4, 5])
        with spans.root("request", trace_id="single"), spans.span("rank.retrieve"):
            disk.get_blocking(FakeKey(1))
        with spans.root("request", trace_id="batch-of-one"), spans.span("rank.retrieve"):
            disk.batched_get_blocking([FakeKey(2)])
        with spans.root("request", trace_id="batch"), spans.span("rank.retrieve"):
            disk.batched_get_blocking([FakeKey(3), FakeKey(4)])
        with spans.root("request", trace_id="prefetch"):
            asyncio.run(disk.batched_get_non_blocking("lookup", [FakeKey(5)]))

        recs = read(tracer)
        writes = [r for r in recs if r["name"] == "lmcache.write_file"]
        assert len(writes) == 5 and {w["attrs"]["pool_id"] for w in writes} == {self.POOL + "disk_worker"}
        reads = [r for r in recs if r["name"] == "lmcache.read_file"]
        trace_to_pools = {}
        for r in reads:
            trace_to_pools.setdefault(r["trace_id"], []).append(r["attrs"]["pool_id"])
        assert trace_to_pools == {
            "single": [self.POOL + "inline"],
            "batch-of-one": [self.POOL + "inline"],
            "batch": [self.POOL + "disk_read"] * 2,
            "prefetch": [self.POOL + "disk_worker"],
        }
        # the fake really dispatched: the batch read on the read pool, the single get on the caller
        assert all(r["thread"].startswith("disk-read") for r in reads if r["trace_id"] == "batch")
        assert next(r for r in reads if r["trace_id"] == "single")["thread"] == threading.current_thread().name

    def test_engines_whose_threads_share_names_get_distinct_pools(self, tracer):
        disks = [self._stored(tracer, [1, 2], instance_id=f"kvbench-r{rank}", rank=rank) for rank in (0, 1)]
        for disk in disks:
            with spans.root("request", trace_id="t"), spans.span("rank.retrieve"):
                disk.batched_get_blocking([FakeKey(1), FakeKey(2)])

        recs = read(tracer)
        infos = [r["attrs"] for r in recs if r["name"] == "lmcache.backend_info"]
        assert [i["instance_id"] for i in infos] == ["kvbench-r0", "kvbench-r1"]
        pool_ids = [p["pool_id"] for i in infos for p in i["pools"]]
        assert len(pool_ids) == len(set(pool_ids)) == 6
        reads = [r for r in recs if r["name"] == "lmcache.read_file"]
        assert {r["thread"] for r in reads[:2]} & {r["thread"] for r in reads[2:]}  # same thread names
        assert [r["attrs"]["pool_id"] for r in reads] == [
            "kvbench-r0/LocalDiskBackend/disk_read"
        ] * 2 + ["kvbench-r1/LocalDiskBackend/disk_read"] * 2

    def test_concurrent_requests_reading_one_chunk_each_keep_their_own_reads(self, tracer):
        # Request a hands its reads to the pool first, but they run only after request b's read the same files.
        disk = self._stored(tracer, [1, 2])
        entered, release = threading.Event(), threading.Event()
        disk.hold_next_batch = (entered, release)

        def request_a():
            with spans.root("request", trace_id="a"), spans.span("rank.retrieve"):
                disk.batched_get_blocking([FakeKey(1), FakeKey(2)])

        thread_a = threading.Thread(target=request_a)
        thread_a.start()
        assert entered.wait(timeout=5)
        with spans.root("request", trace_id="b"), spans.span("rank.retrieve"):
            disk.batched_get_blocking([FakeKey(1), FakeKey(2)])
        release.set()
        thread_a.join()

        recs = read(tracer)
        get_id_by_trace = {r["trace_id"]: r["span_id"] for r in recs if r["name"] == "lmcache.batched_get"}
        reads = [r for r in recs if r["name"] == "lmcache.read_file"]
        assert sorted((r["trace_id"], r["attrs"]["chunk_hash"]) for r in reads) == [
            ("a", 1),
            ("a", 2),
            ("b", 1),
            ("b", 2),
        ]
        assert all(r["parent_id"] == get_id_by_trace[r["trace_id"]] for r in reads)
        # a's reads ran after b's get had returned, so each read is under the get that waited for it
        get_end_b = next(r for r in recs if r["name"] == "lmcache.batched_get" and r["trace_id"] == "b")
        assert all(r["start_ms"] >= get_end_b["start_ms"] + get_end_b["dur_ms"] for r in reads if r["trace_id"] == "a")

    def test_missing_job_surface_raises(self, tracer):
        disk = FakeDiskBackend()
        disk.disk_worker = SimpleNamespace(executor=SimpleNamespace(max_workers=3))  # no submit_task
        with pytest.raises(RuntimeError, match="request context into the pools of disk backend LocalDiskBackend"):
            install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)

    def test_read_no_get_requested_has_no_pool(self, tracer):
        disk = self._stored(tracer, [1])
        disk.read_file(FakeKey(1), bytearray(8), disk._key_to_path(FakeKey(1)))
        (rf,) = [r for r in read(tracer) if r["name"] == "lmcache.read_file"]
        assert "pool_id" not in rf["attrs"]

    def test_missing_pool_surface_raises(self, tracer):
        disk = FakeDiskBackend()
        del disk._read_thread_pool
        with pytest.raises(RuntimeError, match="I/O pools of disk backend LocalDiskBackend"):
            install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)


class RealFileDiskBackend(FakeDiskBackend):
    """write_file / read_file shaped like LocalDiskBackend's, on real files.

    ``use_odirect`` picks the fd path (os.open / os.write / os.fdopen); the
    O_DIRECT flag itself is left out since tmpfs rejects it.
    """

    def __init__(self, root, *, use_odirect: bool) -> None:
        super().__init__()
        self.root = root
        self.use_odirect = use_odirect

    def _key_to_path(self, key) -> str:
        return str(self.root / f"{key.to_string()}.pt")

    def write_file(self, buffer, path):
        if not self.use_odirect:
            with open(path, "wb") as f:
                f.write(buffer)
        else:
            fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o644)
            os.write(fd, buffer)
            os.close(fd)

    def read_file(self, key, buffer, path):  # noqa: ARG002
        if not self.use_odirect:
            with open(path, "rb") as f:
                f.readinto(buffer)
        else:
            fd = os.open(path, os.O_RDONLY)
            with os.fdopen(fd, "rb", buffering=0) as fdo:
                fdo.readinto(buffer)

    delete_func = "remove"  # the os function that deletes a chunk file, looked up at call time

    def remove(self, key, force=True):  # noqa: ARG002
        # like LocalDiskBackend.remove: drop the entry, then delete the file inline
        if self.store.pop(str(key), None) is None:
            return False
        getattr(os, self.delete_func)(self._key_to_path(key))
        return True


class TestFsCalls:
    def _store_and_read(self, tracer, tmp_path, *, use_odirect):
        disk = RealFileDiskBackend(tmp_path, use_odirect=use_odirect)
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        with spans.root("request", trace_id="t"), spans.span("rank.store"):
            disk.batched_submit_put_task([FakeKey(1)], [FakeMemoryObj(64)])
        disk.join_writers()
        with spans.root("request", trace_id="t"), spans.span("rank.retrieve"):
            assert disk.get_blocking(FakeKey(1)) is not None
        recs = read(tracer)
        (wf,) = [r for r in recs if r["name"] == "lmcache.write_file"]
        (rf,) = [r for r in recs if r["name"] == "lmcache.read_file"]

        def children(parent):
            kids = sorted((r for r in recs if r["parent_id"] == parent["span_id"]), key=lambda r: r["start_ms"])
            return [(r["name"], r["attrs"]) for r in kids]

        return children(wf), children(rf), recs

    def test_buffered_path(self, tracer, tmp_path):
        writes, reads, _ = self._store_and_read(tracer, tmp_path, use_odirect=False)
        path = str(tmp_path / "model@1@0@1.pt")
        wfd, rfd = writes[0][1]["fd"], reads[0][1]["fd"]
        assert isinstance(wfd, int) and isinstance(rfd, int)
        assert writes == [
            ("fs.open", {"func": "open", "mode": "wb", "path": path, "fd": wfd}),
            ("fs.write", {"func": "file.write", "fd": wfd, "bytes": 64}),
            ("fs.close", {"func": "file.close", "fd": wfd}),
        ]
        assert reads == [
            ("fs.open", {"func": "open", "mode": "rb", "path": path, "fd": rfd}),
            ("fs.readinto", {"func": "file.readinto", "fd": rfd, "bytes": 64}),
            ("fs.close", {"func": "file.close", "fd": rfd}),
        ]

    def test_fd_path(self, tracer, tmp_path):
        writes, reads, _ = self._store_and_read(tracer, tmp_path, use_odirect=True)
        assert [n for n, _ in writes] == ["fs.open", "fs.write", "fs.close"]
        open_attrs, write_attrs, close_attrs = (a for _, a in writes)
        assert open_attrs["func"] == "os.open" and open_attrs["flags"] == os.O_CREAT | os.O_WRONLY
        assert write_attrs == {"func": "os.write", "fd": open_attrs["fd"], "bytes": 64}
        assert close_attrs == {"func": "os.close", "fd": open_attrs["fd"]}
        # os.fdopen wraps the fd through io.open, recorded as a second fs.open
        assert [(n, a["func"]) for n, a in reads] == [
            ("fs.open", "os.open"), ("fs.open", "os.fdopen"), ("fs.readinto", "file.readinto"), ("fs.close", "file.close"),
        ]
        fd = reads[0][1]["fd"]
        assert all(a["fd"] == fd for _, a in reads) and reads[2][1]["bytes"] == 64

    def test_close_after_explicit_close_records_no_fd(self, tracer, tmp_path):
        disk = RealFileDiskBackend(tmp_path, use_odirect=False)

        def write_file(buffer, path):
            with open(path, "wb") as f:
                f.write(buffer)
                f.close()  # the `with` exit then closes an already-closed file

        disk.write_file = write_file
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        with spans.root("request", trace_id="t"), spans.span("rank.store"):
            disk.batched_submit_put_task([FakeKey(1)], [FakeMemoryObj(64)])
        disk.join_writers()
        closes = [r["attrs"] for r in read(tracer) if r["name"] == "fs.close"]
        assert len(closes) == 2 and "fd" in closes[0] and "fd" not in closes[1]

    @pytest.mark.parametrize("delete_func", ["remove", "unlink"])
    def test_disk_eviction_records_one_unlink_of_the_written_file(self, tracer, tmp_path, delete_func):
        disk = RealFileDiskBackend(tmp_path, use_odirect=True)
        disk.delete_func = delete_func
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        with spans.root("request", trace_id="owner"), spans.span("rank.store"):
            disk.batched_submit_put_task([FakeKey(1)], [FakeMemoryObj(64)])
        disk.join_writers()
        path = tmp_path / "model@1@0@1.pt"
        assert path.exists()
        with spans.root("request", trace_id="evictor"), spans.span("rank.store"):
            assert disk.remove(FakeKey(1)) is True
        assert not path.exists()

        recs = read(tracer)
        (wf,) = [r for r in recs if r["name"] == "lmcache.write_file"]
        (evict,) = [r for r in recs if r["name"] == "lmcache.evict"]
        (unlink,) = [r for r in recs if r["name"] == "fs.unlink"]
        assert unlink["attrs"] == {"func": f"os.{delete_func}", "path": str(path)}
        assert unlink["attrs"]["path"] == wf["attrs"]["path"]
        assert unlink["parent_id"] == evict["span_id"] and unlink["trace_id"] == "evictor"
        assert unlink["thread"] == evict["thread"]
        assert evict["start_ms"] <= unlink["start_ms"]
        assert unlink["start_ms"] + unlink["dur_ms"] <= evict["start_ms"] + evict["dur_ms"]
        assert evict["attrs"] == {
            "tier": "RealFileDiskBackend",
            "backend_name": "LocalDiskBackend",
            "rank": 0,
            "chunk_hash": 1,
            "removed": True,
            "owner_trace_id": "owner",
        }

    def test_failed_deletion_keeps_its_error(self, tracer, tmp_path):
        disk = RealFileDiskBackend(tmp_path, use_odirect=True)
        install_lmcache_trace(FakeEngine({"LocalDiskBackend": disk}), tracer, instance_id=INSTANCE, rank=0)
        disk.batched_submit_put_task([FakeKey(1)], [FakeMemoryObj(64)])
        disk.join_writers()
        path = tmp_path / "model@1@0@1.pt"
        os.remove(path)  # the file is gone before LMCache deletes it
        with spans.root("request", trace_id="t"), spans.span("rank.store"), pytest.raises(FileNotFoundError):
            disk.remove(FakeKey(1))

        recs = read(tracer)
        (unlink,) = [r for r in recs if r["name"] == "fs.unlink"]
        assert unlink["attrs"]["path"] == str(path) and unlink["attrs"]["error"] == "FileNotFoundError"
        (evict,) = [r for r in recs if r["name"] == "lmcache.evict"]
        assert evict["attrs"]["error"] == "FileNotFoundError" and "removed" not in evict["attrs"]

    def test_deletes_outside_a_disk_evict_are_not_recorded(self, tracer, tmp_path):
        cpu = FakeCPUBackend()
        doomed = tmp_path / "cpu-tier-file"

        def cpu_remove(key, force=True):  # noqa: ARG001
            # a CPU-tier evict holds no file; one that deleted a file is still not a disk deletion
            doomed.write_bytes(b"x")
            os.remove(doomed)
            return True

        cpu.remove = cpu_remove
        disk = RealFileDiskBackend(tmp_path, use_odirect=False)
        install_lmcache_trace(
            FakeEngine({"LocalCPUBackend": cpu, "LocalDiskBackend": disk}),
            tracer,
            instance_id=INSTANCE,
            rank=0,
            trace_cpu_tier=True,
        )
        with spans.root("request", trace_id="t"), spans.span("rank.store"):
            for func in (os.remove, os.unlink):
                (tmp_path / "x").write_bytes(b"x")
                func(tmp_path / "x")
            assert cpu.remove(FakeKey(1)) is True
        recs = read(tracer)
        assert [r["attrs"]["tier"] for r in recs if r["name"] == "lmcache.evict"] == ["LocalCPUBackend"]
        assert not [r for r in recs if r["name"] == "fs.unlink"]

    def test_calls_outside_file_spans_are_not_recorded(self, tracer, tmp_path):
        install_lmcache_trace(
            FakeEngine({"LocalDiskBackend": FakeDiskBackend()}), tracer, instance_id=INSTANCE, rank=0
        )
        with spans.root("request", trace_id="t"), spans.span("rank.store"):
            with open(tmp_path / "x", "wb") as f:
                f.write(b"abc")
            fd = os.open(tmp_path / "x", os.O_RDONLY)
            os.close(fd)
        assert type(f).__name__ != "_TracedFile"
        assert not [r for r in read(tracer) if r["name"].startswith("fs.")]
