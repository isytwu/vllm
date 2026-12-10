# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UMBP L1 without GPUs or MoRI: keys, owner publication, resolve, reader plans."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from uuid import uuid4

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1 import (
    index,
    owner,
    reader,
    transfer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1.config import L1Config
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1.keys import L1KeyCodec
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1.messages import (
    L1Job,
    OwnerInfo,
    ResolveRequest,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1.tags import TagTable
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1.transfer import plan_ranges
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

CODEC = L1KeyCodec("ns")


class FakePublisher:
    def __init__(self, *args, **kwargs):
        self.held: set[str] = set()

    def publish(self, keys):
        self.held.update(keys)

    def revoke(self, keys):
        self.held.difference_update(keys)

    def close(self):
        pass


@dataclass
class Block:
    block_id: int
    ref_cnt: int = 0


class FakeBlockPool:
    def __init__(self):
        self.returned: list[Block] = []

    def return_withheld(self, blocks):
        self.returned.extend(blocks)


@dataclass
class Request:
    request_id: str
    num_tokens: int
    block_hashes: list[bytes] = field(default_factory=list)


def config(**kw) -> L1Config:
    raw = {"role": "both", "master_address": "127.0.0.1:1", "rdma_host": "127.0.0.1"}
    raw.update(kw)
    parsed = L1Config.from_extra({"l1": raw})
    assert parsed is not None
    return parsed


def hashed(i: int) -> bytes:
    return i.to_bytes(32, "big")


@pytest.fixture
def lender(monkeypatch):
    monkeypatch.setattr(owner, "MasterPublisher", FakePublisher)
    lender = owner.L1Owner(config(), engine_id=uuid4().hex, num_blocks=16)
    lender.bind(CODEC, [])
    yield lender
    lender.close()


def test_owner_without_a_pool_finishes_steps(lender):
    # Workers report finished steps whether or not the owner has a pool.
    lender.copied(0)
    lender.copied(3)
    assert "written_back" not in lender.stats


def cache(lender, row: int, i: int) -> str:
    lender.on_cached(
        Block(row), make_block_hash_with_group_id(hashed(i), 0), num_tokens=None
    )
    return CODEC.key(hashed(i), 0)


def test_key_and_config():
    assert CODEC.key(b"\x01\x02", 3) == "umbp:vllm:l1:v1:ns:pcp0:dcp0:pp0:g3:0102"
    assert L1Config.from_extra({}) is None
    with pytest.raises(ValueError):
        config(role="lender")
    with pytest.raises(ValueError):
        config(colour="blue")
    node = index.owner_node_id("decode-0", "abc", "10.0.0.1:5555")
    assert index.node_endpoint(node) == "10.0.0.1:5555"
    assert index.node_endpoint("someone-else@10.0.0.1:1") is None


def test_owner_publishes_only_after_its_step(lender):
    key = cache(lender, row=3, i=7)
    lender.end_schedule(step=5)
    # Step 5's forward may still be writing the row.
    assert lender.resolve(ResolveRequest([key])).rows == []
    assert lender._tags.array[3] == 0
    lender.step_done(4)
    assert lender.resolve(ResolveRequest([key])).rows == []
    lender.step_done(5)
    reply = lender.resolve(ResolveRequest([key]))
    assert reply.rows == [3]
    assert lender._tags.array[3] == reply.versions[0] != 0
    assert key in lender._publisher.held


def test_eviction_zeroes_the_tag_before_reuse(lender):
    key = cache(lender, row=2, i=1)
    lender.end_schedule(0)
    lender.step_done(0)
    version = lender.resolve(ResolveRequest([key])).versions[0]
    assert lender.on_uncached(Block(2), popped=False) is False
    # A reader that resolved `version` before the eviction now sees 0.
    assert lender._tags.array[2] == 0 != version
    assert lender.resolve(ResolveRequest([key])).rows == []
    assert key not in lender._publisher.held
    # The row returns with new content and a version never used before.
    other = cache(lender, row=2, i=9)
    lender.end_schedule(1)
    lender.step_done(1)
    assert lender.resolve(ResolveRequest([other])).versions[0] not in (0, version)


def test_eviction_before_publication_cancels_it(lender):
    key = cache(lender, row=4, i=2)
    lender.end_schedule(0)
    lender.on_uncached(Block(4), popped=True)
    lender.step_done(0)
    assert lender.resolve(ResolveRequest([key])).rows == []
    assert lender._tags.array[4] == 0


def test_resolve_stops_at_first_miss_and_alias_keeps_version(lender):
    keys = [cache(lender, row=r, i=r) for r in (1, 2, 3)]
    lender.end_schedule(0)
    lender.step_done(0)
    lender.on_uncached(Block(2), popped=False)
    assert lender.resolve(ResolveRequest(keys)).rows == [1]
    first = lender.resolve(ResolveRequest(keys[:1])).versions[0]
    alias = cache(lender, row=1, i=100)
    lender.end_schedule(1)
    lender.step_done(1)
    assert lender.resolve(ResolveRequest([alias])).versions == [first]


def test_resolve_server_round_trip(lender):
    adverts = [b"rank0-registration", b"rank1-registration"]
    lender.bind(CODEC, adverts)
    key = cache(lender, row=5, i=11)
    lender.end_schedule(0)
    lender.step_done(0)
    client = reader._ResolveClient(timeout_s=2)
    reply = client.call(f"127.0.0.1:{lender._server.port}", ResolveRequest([key], True))
    assert reply is not None and reply.rows == [5]
    assert reply.owner is not None and reply.owner.node_id == lender.node_id
    assert reply.owner.adverts == adverts


def test_reader_plans_the_longest_owner_run(monkeypatch):
    keys = [CODEC.key(hashed(i), 0) for i in range(6)]
    node_a = index.owner_node_id("a", "inc-a", "127.0.0.1:1")
    node_b = index.owner_node_id("b", "inc-b", "127.0.0.1:2")

    class Lookup:
        def __init__(self, address):
            pass

        def match(self, wanted):
            # a holds a longer set, but b holds the longer leading run.
            return {node_a: set(keys[2:]) | {keys[0]}, node_b: set(keys[:4])}

    class Client:
        def __init__(self, timeout_s):
            pass

        def call(self, endpoint, request):
            from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1.messages import (
                OwnerInfo,
                ResolveReply,
            )

            assert endpoint == "127.0.0.1:2" and request.keys == keys[:4]
            # The owner evicted the fourth block meanwhile.
            return ResolveReply(
                "inc-b", [10, 11, 12], [7, 8, 9], OwnerInfo(node_b, "inc-b", [])
            )

    monkeypatch.setattr(reader, "MasterLookup", Lookup)
    monkeypatch.setattr(reader, "_ResolveClient", Client)
    plan = reader.L1Reader(config(), block_size=4, group_id=0)
    plan.bind(CODEC)
    request = Request(
        "r", num_tokens=6 * 4 + 1, block_hashes=[hashed(i) for i in range(6)]
    )
    assert plan.lookup(request, 0) is None
    deadline = time.monotonic() + 5
    while (tokens := plan.lookup(request, 0)) is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert tokens == 3 * 4
    assert plan.allocated(request, [20, 21, 22, 23, 24, 25, 26], 12)
    jobs, owners = plan.take()
    assert jobs[0].blocks == ((0, 10, 20), (0, 11, 21), (0, 12, 22))
    assert jobs[0].versions == (7, 8, 9) and node_b in owners
    plan.close()


def test_reader_leaves_the_last_prompt_token_to_compute():
    plan = reader.L1Reader(config(min_blocks=1), block_size=4, group_id=0)
    plan.bind(CODEC)
    # 8 tokens = 2 full blocks, but at most 7 may be loaded: only block 0 counts,
    # and it is already local.
    request = Request("r", num_tokens=8, block_hashes=[hashed(0), hashed(1)])
    assert plan.lookup(request, 4) == 0
    plan.close()


def test_plan_ranges_merges_adjacent_rows_per_layer():
    # Two layers; layer-major: each layer's rows are contiguous pages of 16 bytes.
    remote = (((0, 16, 16), (1000, 16, 16)),)
    local = (((0, 16, 16), (2000, 16, 16)),)
    ranges = plan_ranges(((0, 4, 8), (0, 5, 9), (0, 9, 10)), remote, local)
    assert ranges == [
        (128, 64, 32),
        (160, 144, 16),
        (2128, 1064, 32),
        (2160, 1144, 16),
    ]


def session(tag_table=None, segments=(), pool_segments=(), num_rows=8, pool=None):
    return transfer._Session(
        kv="kv",
        pool=pool,
        tag_table=tag_table,
        tags=None,
        segments=segments,
        pool_segments=pool_segments,
        num_rows=num_rows,
    )


def test_same_host_reader_loads_tags_from_the_owner_table():
    name = f"vllm-umbp-l1-test-{uuid4().hex[:12]}"
    table = TagTable(name, 8)
    try:
        table.set(3, 77)
        table.set(5, 99)
        owner_table = session(TagTable(name, 8, readonly=True))
        job = L1Job("r", "n", "i", ((0, 3, 0), (0, 5, 1), (0, 6, 2)), (77, 99, 55))
        io = transfer.L1Transfer.__new__(transfer.L1Transfer)
        assert io._read_tags(job.blocks, owner_table) == [77, 99, 0]
        # Rows already reused are not read at all.
        assert io._still_tagged(job, owner_table) == job.blocks[:2]
        # The owner's eviction is visible to the next load.
        table.clear(3)
        assert io._read_tags(job.blocks, owner_table)[0] == 0
        assert io._still_tagged(job, owner_table) == ()
    finally:
        table.unlink()


def test_pool_reads_use_the_pool_layout():
    # Two layers of 16-byte pages; the owner has 8 rows and a 4-slot pool.
    hbm = (((0, 16, 16), (1000, 16, 16)),)
    pool = transfer.pool_segments(hbm, num_slots=4)
    assert pool == (((0, 16, 16), (64, 16, 16)),)
    io = transfer.L1Transfer.__new__(transfer.L1Transfer)
    io._segments = (((0, 16, 16), (2000, 16, 16)),)
    owner_session = session(segments=hbm, pool_segments=pool, pool="pool")
    # Row 2 is in HBM; rows 9 and 10 are slots 1 and 2, read into blocks 4 and 5.
    reads = io._reads(((0, 2, 3), (0, 9, 4), (0, 10, 5)), owner_session)
    assert reads == [
        ("kv", [(48, 32, 16), (2048, 1032, 16)]),
        ("pool", [(64, 16, 32), (2064, 80, 32)]),
    ]
    # An owner without a pool cannot serve slots.
    assert io._reads(((0, 9, 4),), session(segments=hbm)) is None
    assert transfer.copy_runs(hbm, pool) == [(0, 0, 16, 16), (1000, 64, 16, 16)]


def test_pool_keeps_a_block_outermost_layout_packed():
    # Two layers packed in a 48-byte block (16 + 24, then padding).
    hbm = (((0, 48, 16), (16, 48, 24)),)
    pool = transfer.pool_segments(hbm, num_slots=4)
    assert pool == hbm
    # One copy per block, padding included.
    assert transfer.copy_runs(hbm, pool) == [(0, 0, 48, 48)]


def test_read_resolves_its_keys_again(monkeypatch):
    node = index.owner_node_id("a", "inc", "127.0.0.1:1")
    job = L1Job("r", node, "inc", ((0, 3, 10), (0, 4, 11), (0, 5, 12)), (7, 8, 9),
                ("k3", "k4", "k5"))

    class Resolver:
        def __init__(self, reply):
            self.reply, self.asked = reply, []

        def call(self, endpoint, request):
            self.asked.append((endpoint, request.keys))
            return self.reply

    io = transfer.L1Transfer.__new__(transfer.L1Transfer)
    io._timing = transfer._Timing()
    # The first row moved to pool slot 2 (row 18 of 16 + 2); the third is gone.
    io._resolver = Resolver(reader.ResolveReply("inc", [18, 4], [70, 8]))
    current = io._current(job)
    assert io._resolver.asked == [("127.0.0.1:1", ["k3", "k4", "k5"])]
    assert current.blocks == ((0, 18, 10), (0, 4, 11))
    assert current.versions == (70, 8)
    # An owner that restarted or does not answer leaves the job as planned.
    io._resolver = Resolver(reader.ResolveReply("other", [3], [7]))
    assert io._current(job) is job
    io._resolver = Resolver(None)
    assert io._current(job) is job
    assert io._timing.unresolved == 2


def test_l1_targets_are_not_zeroed_and_reads_wait_only_for_block_copies():
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.connector import (
        UMBPStoreConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.l1.messages import (
        L1StepMetadata,
    )

    l1 = L1StepMetadata(
        0, jobs=[L1Job("r", "n", "i", ((0, 9, 2), (0, 8, 3)), (1, 1), ("a", "b"))]
    )
    output = SimpleNamespace(
        new_block_ids_to_zero=[1, 2, 3, 4],
        kv_cache_block_copies=[SimpleNamespace(dst_block_id=7)],
    )
    assert UMBPStoreConnector._keep_stream_off_l1_targets(output, l1) is False
    assert output.new_block_ids_to_zero == [1, 4]
    output.kv_cache_block_copies = [SimpleNamespace(dst_block_id=3)]
    assert UMBPStoreConnector._keep_stream_off_l1_targets(output, l1) is True


def test_copied_step_waits_for_every_earlier_copy():
    class Event:
        def __init__(self, done):
            self.done = done

        def query(self):
            return self.done

    io = transfer.L1Transfer.__new__(transfer.L1Transfer)
    io._sdma = None
    first, second = Event(False), Event(True)
    io._copies = transfer.deque([(3, first), (5, second)])
    io.last_step = 6
    assert io.copied_step() == 2
    first.done = True
    assert io.copied_step() == 6


@pytest.fixture
def pooled(monkeypatch):
    monkeypatch.setattr(owner, "MasterPublisher", FakePublisher)
    monkeypatch.setattr(owner, "ROW_GRACE_S", 0.0)
    lender = owner.L1Owner(config(), engine_id=uuid4().hex, num_blocks=16, num_slots=2)
    lender.bind(CODEC, [])
    lender.bind_block_pool(FakeBlockPool())
    yield lender
    lender.close()


def publish(lender, step: int, rows: dict[int, int]) -> dict[int, str]:
    keys = {row: cache(lender, row, i) for row, i in rows.items()}
    assert lender.end_schedule(step) == []
    lender.step_done(step)
    return keys


def write_back(lender, step: int, *rows: int) -> list[tuple[int, int]]:
    for row in rows:
        assert lender.on_uncached(Block(row), popped=True) is True
    writebacks = lender.end_schedule(step)
    assert [row for row, _ in writebacks] == list(rows)
    return writebacks


def test_pool_withholds_an_evicted_row_until_its_copy_is_done(pooled):
    key = publish(pooled, 0, {3: 7})[3]
    reserve = pooled.admission_reserve()
    [(row, slot)] = write_back(pooled, 1, 3)
    assert pooled.admission_reserve() == reserve - 1
    # Until the copy is done the row stays readable and is not returned.
    assert pooled.resolve(ResolveRequest([key])).rows == [3]
    pooled.copied(0)
    assert pooled._block_pool.returned == []
    assert pooled._tags.array[3] != 0
    pooled.copied(1)
    reply = pooled.resolve(ResolveRequest([key]))
    assert reply.rows == [16 + slot]
    assert pooled._tags.array[16 + slot] == reply.versions[0] != 0
    # The row was zeroed before it went back to the block pool.
    assert pooled._tags.array[3] == 0
    assert [b.block_id for b in pooled._block_pool.returned] == [3]
    assert pooled.admission_reserve() == reserve
    assert key in pooled._publisher.held
    assert pooled.stats["written_back"] == 1


def test_row_moved_to_the_pool_stays_readable_for_a_while(pooled, monkeypatch):
    monkeypatch.setattr(owner, "ROW_GRACE_S", 60.0)
    key = publish(pooled, 0, {3: 7})[3]
    old = pooled.resolve(ResolveRequest([key])).versions[0]
    write_back(pooled, 1, 3)
    reserve = pooled.admission_reserve()
    pooled.copied(1)
    # New reads go to the slot; one resolved through the row still validates.
    assert pooled.resolve(ResolveRequest([key])).rows[0] >= 16
    assert pooled._tags.array[3] == old
    assert pooled._block_pool.returned == []
    assert pooled.admission_reserve() == reserve
    pooled._return_cooled(None)
    assert pooled._tags.array[3] == 0
    assert [b.block_id for b in pooled._block_pool.returned] == [3]


def test_pool_evicts_its_least_recently_resolved_slot(pooled):
    keys = publish(pooled, 0, {1: 1, 2: 2, 3: 3})
    write_back(pooled, 1, 1, 2)
    pooled.copied(1)
    # Reading block 1 makes block 2 the least recently used.
    pooled.resolve(ResolveRequest([keys[1]]))
    [(_, slot)] = write_back(pooled, 2, 3)
    assert pooled.resolve(ResolveRequest([keys[2]])).rows == []
    assert keys[2] not in pooled._publisher.held
    # A reader of block 2's old copy now sees the slot zeroed.
    assert pooled._tags.array[16 + slot] == 0
    pooled.copied(2)
    assert pooled.resolve(ResolveRequest([keys[1]])).rows[0] >= 16
    assert pooled.resolve(ResolveRequest([keys[3]])).rows == [16 + slot]
    assert pooled.stats["pool_evicted"] == 1


def test_block_the_pool_holds_is_served_from_hbm_and_not_copied_again(pooled):
    key = publish(pooled, 0, {4: 9})[4]
    write_back(pooled, 1, 4)
    pooled.copied(1)
    pool_row = pooled.resolve(ResolveRequest([key])).rows[0]
    # The block comes back into HBM, e.g. handed over again by the prefill.
    publish(pooled, 2, {6: 9})
    assert pooled.resolve(ResolveRequest([key])).rows == [6]
    assert pooled.on_uncached(Block(6), popped=True) is False
    assert pooled.end_schedule(3) == []
    assert pooled.resolve(ResolveRequest([key])).rows == [pool_row]
    assert key in pooled._publisher.held


def test_withholding_stops_at_the_reserve(pooled):
    publish(pooled, 0, {1: 1, 2: 2})
    pooled._max_withheld = 1
    assert pooled.on_uncached(Block(1), popped=True) is True
    assert pooled.admission_reserve() == 0
    # Beyond the reserve an evicted row is dropped, as without a pool.
    assert pooled.on_uncached(Block(2), popped=True) is False
    assert pooled.stats["not_written_back"] == 1
    assert [row for row, _ in pooled.end_schedule(1)] == [1]
    # A row still referenced is never withheld.
    publish(pooled, 2, {5: 5})
    pooled._max_withheld = 8
    assert pooled.on_uncached(Block(5, ref_cnt=1), popped=False) is False


def test_reset_waits_for_withheld_rows(pooled):
    publish(pooled, 0, {1: 1})
    write_back(pooled, 1, 1)
    with pooled.reset_scope() as ready:
        assert ready is False
    pooled.copied(1)
    with pooled.reset_scope() as ready:
        assert ready is True
    assert pooled._pool == {} and pooled._slots == {}
    assert sorted(pooled._free_slots) == [0, 1]


def test_reader_does_not_retry_l1_after_a_failed_read(monkeypatch):
    node = index.owner_node_id("a", "inc", "127.0.0.1:1")
    info = OwnerInfo(node, "inc", [])
    found = reader._Found(node, "inc", [7, 8, 9], [1, 2, 3], ["a", "b", "c"])
    plan = reader.L1Reader(config(min_blocks=1), block_size=4, group_id=0)
    plan.bind(CODEC)
    monkeypatch.setattr(plan, "_find", lambda wanted: found)
    plan._owners[node] = info
    request = Request("r", num_tokens=16, block_hashes=[hashed(i) for i in range(4)])
    assert plan.lookup(request, 0) is None
    deadline = time.monotonic() + 5
    while (tokens := plan.lookup(request, 0)) is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert tokens == 12
    # Asked again before allocation: the same plan, no new lookup.
    assert plan.lookup(request, 0) == 12
    assert plan.allocated(request, [0, 1, 2, 3], 12)
    # The read failed and vLLM rescheduled the request: no second L1 read.
    assert plan.lookup(request, 0) == 0
    plan.finished("r")
    assert plan.lookup(request, 0) is None
    plan.close()


def test_reader_keeps_a_miss_until_allocation(monkeypatch):
    plan = reader.L1Reader(config(min_blocks=1), block_size=4, group_id=0)
    plan.bind(CODEC)
    calls = []
    monkeypatch.setattr(plan, "_find", lambda wanted: calls.append(wanted))
    request = Request("r", num_tokens=16, block_hashes=[hashed(i) for i in range(4)])
    assert plan.lookup(request, 0) is None
    deadline = time.monotonic() + 5
    while (tokens := plan.lookup(request, 0)) is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert tokens == 0
    # Asked again (e.g. while L2 still looks up): the answer stands.
    assert plan.lookup(request, 0) == 0
    assert len(calls) == 1
    plan.close()
