"""Tests for the store-admission and lookup-tier recorders."""

from __future__ import annotations

import threading

import pytest

from kvbench.trace import lmcache_outcomes
from kvbench.trace.lmcache_outcomes import recording_lookup_tiers, recording_store_admissions


class Key:
    def __init__(self, chunk_hash: int) -> None:
        self.chunk_hash = chunk_hash


class Backend:
    """A backend shaped like LMCache's: a batch put is one per-chunk put each.

    ``refuse`` holds hashes it rejects; ``in_flight`` hashes it reports as
    being written (not yet held); ``capacity`` evicts the oldest chunk when
    a put would exceed it.
    """

    def __init__(self, refuse=(), in_flight=(), capacity=None) -> None:
        self.held: list[int] = []
        self.refuse = set(refuse)
        self.in_flight = set(in_flight)
        self.capacity = capacity

    def batched_submit_put_task(self, keys, memory_objs):
        for key, obj in zip(keys, memory_objs, strict=True):
            self.submit_put_task(key, obj)

    def submit_put_task(self, key, memory_obj):  # noqa: ARG002
        if key.chunk_hash in self.refuse or key.chunk_hash in self.in_flight or key.chunk_hash in self.held:
            return
        if self.capacity is not None and len(self.held) == self.capacity:
            self.held.pop(0)
        self.held.append(key.chunk_hash)

    def contains(self, key, pin=False):  # noqa: ARG002
        return key.chunk_hash in self.held

    def exists_in_put_tasks(self, key):
        return key.chunk_hash in self.in_flight

    def batched_contains(self, keys):
        n = 0
        for key in keys:
            if key.chunk_hash not in self.held:
                break
            n += 1
        return n


class Manager:
    """Writes through every backend; batched_contains like StorageManager's."""

    def __init__(self, backends) -> None:
        self.storage_backends = backends

    def batched_put(self, keys):
        for backend in self.storage_backends.values():
            backend.batched_submit_put_task(keys, [None] * len(keys))

    def batched_contains(self, keys, search_range=None, pin=False):  # noqa: ARG002
        block_mapping = {}
        for name, backend in self.storage_backends.items():
            hit_chunks = backend.batched_contains(keys)
            if hit_chunks:
                block_mapping[name] = keys[:hit_chunks]
                keys = keys[hit_chunks:]
        return sum(len(hit_keys) for hit_keys in block_mapping.values()), block_mapping


def installed(**backends) -> Manager:
    manager = Manager(backends)
    lmcache_outcomes.install(manager)
    return manager


class TestStoreAdmissions:
    def test_a_chunk_is_satisfied_only_when_every_backend_holds_or_writes_it(self):
        cpu = Backend()
        disk = Backend(refuse={2}, in_flight={3})
        disk.held.append(4)  # resident before the store
        manager = installed(cpu=cpu, disk=disk)

        with recording_store_admissions() as admissions:
            manager.batched_put([Key(1), Key(2), Key(3), Key(4)])

        assert admissions.satisfied(1)  # admitted by both
        assert not admissions.satisfied(2)  # the disk refused it, though the CPU took it
        assert admissions.satisfied(3)  # already being written to disk
        assert admissions.satisfied(4)  # already resident counts
        assert not admissions.satisfied(5)  # never handed to a backend
        assert len(admissions.hash_to_verdicts[1]) == 2  # one verdict per backend

    def test_a_chunk_a_later_chunk_of_the_batch_evicts_still_counts_as_admitted(self):
        manager = installed(disk=Backend(capacity=1))
        with recording_store_admissions() as admissions:
            manager.batched_put([Key(1), Key(2)])
        assert manager.storage_backends["disk"].held == [2]
        assert admissions.satisfied(1) and admissions.satisfied(2)

    def test_a_write_that_finishes_during_the_check_still_counts_as_admitted(self):
        class FinishingBackend(Backend):
            """Its write of each put finishes right after any one check, as LMCache's does: the key is
            published first, then its pending entry is dropped."""

            def submit_put_task(self, key, memory_obj):  # noqa: ARG002
                self.in_flight.add(key.chunk_hash)

            def _finish(self, chunk_hash):
                if chunk_hash in self.in_flight:
                    self.held.append(chunk_hash)
                    self.in_flight.discard(chunk_hash)

            def contains(self, key, pin=False):
                answer = super().contains(key, pin)
                self._finish(key.chunk_hash)
                return answer

            def exists_in_put_tasks(self, key):
                answer = super().exists_in_put_tasks(key)
                self._finish(key.chunk_hash)
                return answer

        manager = installed(disk=FinishingBackend())
        with recording_store_admissions() as admissions:
            manager.batched_put([Key(1)])
        assert manager.storage_backends["disk"].held == [1]
        assert admissions.satisfied(1)

    def test_puts_outside_a_recording_record_nothing(self):
        manager = installed(disk=Backend())
        manager.batched_put([Key(1)])  # e.g. a promotion during a retrieve
        with recording_store_admissions() as admissions:
            pass
        assert not admissions.hash_to_verdicts

    def test_concurrent_recordings_stay_apart(self):
        manager = installed(disk=Backend())
        thread_to_hashes: dict[str, set[int]] = {}
        barrier = threading.Barrier(2)

        def store(name: str, hashes: list[int]) -> None:
            with recording_store_admissions() as admissions:
                barrier.wait()
                manager.batched_put([Key(h) for h in hashes])
                barrier.wait()
            thread_to_hashes[name] = set(admissions.hash_to_verdicts)

        threads = [
            threading.Thread(target=store, args=("a", [1, 2])),
            threading.Thread(target=store, args=("b", [3])),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert thread_to_hashes == {"a": {1, 2}, "b": {3}}

    def test_a_backend_without_a_per_chunk_put_is_refused(self):
        class BatchOnly:
            def batched_submit_put_task(self, keys, memory_objs):
                pass

        with pytest.raises(RuntimeError, match="submit_put_task"):
            lmcache_outcomes.install(Manager({"remote": BatchOnly()}))


class TestLookupTiers:
    def test_each_hit_names_its_position_and_serving_backend(self):
        cpu, disk = Backend(), Backend()
        cpu.held.append(10)
        disk.held.extend([10, 11])
        manager = installed(cpu=cpu, disk=disk)
        keys = [Key(10), Key(11), Key(12)]

        with recording_lookup_tiers() as tiers:
            assert manager.batched_contains(keys)[0] == 2

        # the CPU is probed first and serves the first chunk, the disk the next
        assert tiers.hits == [(0, "cpu"), (1, "disk")]

    def test_no_probe_leaves_the_hits_unknown(self):
        installed(disk=Backend())
        with recording_lookup_tiers() as tiers:
            pass
        assert tiers.hits is None

    def test_a_miss_is_an_observed_empty_result(self):
        manager = installed(disk=Backend())
        with recording_lookup_tiers() as tiers:
            manager.batched_contains([Key(1)])
        assert tiers.hits == []

    def test_a_second_probe_in_one_lookup_is_refused(self):
        manager = installed(disk=Backend())
        with recording_lookup_tiers(), pytest.raises(RuntimeError, match="more than once"):
            manager.batched_contains([Key(1)])
            manager.batched_contains([Key(1)])
