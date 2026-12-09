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


def test_same_host_reader_loads_tags_from_the_owner_table():
    name = f"vllm-umbp-l1-test-{uuid4().hex[:12]}"
    table = TagTable(name, 8)
    try:
        table.set(3, 77)
        table.set(5, 99)
        session = transfer._Session(
            kv=None, tag_table=TagTable(name, 8, readonly=True), tags=None, segments=()
        )
        job = L1Job("r", "n", "i", ((0, 3, 0), (0, 5, 1), (0, 6, 2)), (77, 99, 0))
        io = transfer.L1Transfer.__new__(transfer.L1Transfer)
        assert io._read_tags(job, session) == [77, 99, 0]
        # The owner's eviction is visible to the next load.
        table.clear(3)
        assert io._read_tags(job, session)[0] == 0
    finally:
        table.unlink()


def test_reader_does_not_retry_l1_after_a_failed_read(monkeypatch):
    node = index.owner_node_id("a", "inc", "127.0.0.1:1")
    info = OwnerInfo(node, "inc", [])
    found = reader._Found(node, "inc", [7, 8, 9], [1, 2, 3])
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
