# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport plugins preserve ownership independently of failure reporting."""

import os
import threading
from dataclasses import replace

import pytest
import torch

from tests.v1.kv_connector.unit.peer_l1_utils import (
    clock as clock,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    mori_sdk as mori_sdk,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    tcp_members as tcp_members,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    wait_until,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import (
    async_load,
    rdma,
    transport,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import CopyJob
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
    Domain,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
    peer_key,
    release_grant,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.stats import PeerL1Stats
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transport import (
    PeerReadTransport,
    ReadState,
)

pytestmark = pytest.mark.cpu_test
PLUGIN = __name__ + ":FakeTransport"


class Batch:
    def __init__(self):
        self.result = ReadState.PENDING
        self.drained = threading.Event()
        self.lock = threading.Lock()

    def state(self):
        return self.result

    def quiesced(self):
        if not self.lock.acquire(blocking=False):
            return False
        try:
            return self.drained.is_set()
        finally:
            self.lock.release()


class FakeTransport(PeerReadTransport):
    name = "fake"
    max_ranges_per_post = 1
    max_range_bytes = 1
    enabled = True
    mode = ""

    @classmethod
    def available(cls):
        return cls.enabled

    def __init__(self, storage, host, mode=None):
        self.storage = storage
        if mode is not None:
            self.mode = mode
        self.batch = Batch()
        self.posted = threading.Event()
        self.closed = threading.Event()

    def advertisement(self):
        return b"fake registered memory"

    def open(self, advertisement):
        return self

    def prepare(self, ranges):
        assert ranges == [(17, 1, 1)]
        return self.batch

    def post(self, batch):
        self.posted.set()
        if self.mode == "raise_post":
            raise RuntimeError("partial post")
        if self.mode == "success":
            batch.result = ReadState.SUCCEEDED
            batch.drained.set()
        elif self.mode == "failed":
            batch.result = ReadState.FAILED

    def close(self):
        self.closed.set()


def test_transport_selection_rejects_unknown_unavailable_or_ambiguous_plugins(
    monkeypatch,
):
    monkeypatch.setattr(transport, "TRANSPORTS", {"alias": lambda: FakeTransport})
    with pytest.raises(ValueError, match="Unknown RDMA transport"):
        transport.get_transport(PLUGIN)
    monkeypatch.setattr(FakeTransport, "enabled", False)
    with pytest.raises(RuntimeError, match="unavailable"):
        transport.get_transport("alias")
    with pytest.raises(RuntimeError, match="available=\\[\\]"):
        transport.get_transport()
    monkeypatch.setattr(FakeTransport, "enabled", True)
    monkeypatch.setitem(transport.TRANSPORTS, "another", lambda: OtherTransport)
    with pytest.raises(RuntimeError, match="Set rdma_transport"):
        transport.get_transport()
    with pytest.raises(ValueError, match="Unknown RDMA transport"):
        transport.get_transport("missing")


def test_mori_transport_registers_whole_storage_and_reuses_owned_reads(
    monkeypatch, mori_sdk
):
    import msgspec

    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
        MoRIIOWrapper,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.transports.mori import (
        Advertisement,
        MoRITransport,
    )

    monkeypatch.delenv("MORI_DISABLE_AUTO_XGMI", raising=False)
    backend = MoRITransport(torch.UntypedStorage(128), "127.0.0.1")
    assert isinstance(backend.wrapper, MoRIIOWrapper)
    assert backend.engine.registered == [backend.tensor]
    assert backend.tensor.numel() == 128
    assert os.environ["MORI_DISABLE_AUTO_XGMI"] == "1"
    advertised = msgspec.json.decode(backend.advertisement(), type=Advertisement)
    assert advertised.version == 1
    session = backend.open(backend.advertisement())
    backend.tensor.copy_(torch.arange(128, dtype=torch.uint8))
    expected = backend.tensor[8:24].clone()
    batch = session.prepare([(4, 8, 16)])
    assert batch.state() is ReadState.PENDING
    assert not backend.engine.posted.is_set()
    session.post(batch)
    assert torch.equal(backend.tensor[4:20], expected)
    assert batch.state() is ReadState.SUCCEEDED and batch.quiesced()
    backend.engine.statuses[0].result = "failed"
    assert batch.state() is ReadState.FAILED and not batch.quiesced()
    backend.close()
    assert backend.tensor.numel() == 128
    with pytest.raises(ValueError, match="version"):
        backend.open(msgspec.json.encode(replace(advertised, version=2)))
    monkeypatch.setenv("MORI_DISABLE_AUTO_XGMI", "0")
    with pytest.raises(ValueError, match="MORI_DISABLE_AUTO_XGMI=1"):
        MoRITransport(torch.UntypedStorage(128), "127.0.0.1")


class OtherTransport(FakeTransport):
    name = "other"


@pytest.fixture
def receive(tcp_members, monkeypatch, request):
    owner, member = tcp_members[0](lease_ms=30000)
    if getattr(request, "param", None) == "fake":
        member = replace(member, rdma_transport="fake")
        tcp_members[1]([(owner, member)])
    channel = NativeOwnerChannel(
        member.endpoint, member.epoch, 88, tcp_members[2], lease_s=30
    )
    key = peer_key(b"transport")
    owner.publish([key], [1])
    grant = channel.acquire_exact([key])
    assert grant is not None
    now = [grant.acquired_before]
    monkeypatch.setattr(async_load, "monotonic", lambda: now[0])
    monkeypatch.setattr(rdma, "monotonic", lambda: now[0])
    receives = async_load.AsyncReceives(
        lambda grant: release_grant(channel.cleanup, grant)
    )
    read = receives.add(CopyJob("source", grant, ((0, 1, 17),), "read", member), 1)
    return owner, member, tcp_members[3], receives, read, now


@pytest.mark.parametrize("mode", ["success", "failed", "late", "raise_post", "before"])
def test_generic_executor_keeps_failure_separate_from_quiescence(receive, mode):
    owner, member, credential, receives, read, now = receive
    backend = FakeTransport(torch.UntypedStorage(128), "host", mode)
    session = rdma.RdmaReadSession(
        backend,
        128,
        member.segments,
        member,
        credential,
        max_ranges_per_post=1,
        max_range_bytes=1,
    )
    if mode == "before":
        now[0] += 16
    thread = threading.Thread(
        target=session.run, args=(read, lambda: True, threading.Event())
    )
    thread.start()
    if mode == "late":
        assert backend.posted.wait(5)
        now[0] += 2
    thread.join(timeout=5)
    assert not thread.is_alive()
    output = receives.poll()
    assert output.finished_recving == {"read"}
    assert output.failed_recving == (set() if mode == "success" else {"read"})
    unsafe = mode in ("failed", "late", "raise_post")
    assert bool(receives.metadata(0).quarantined) == unsafe
    if unsafe:
        assert owner.refs == 1
        backend.batch.result = ReadState.SUCCEEDED
        backend.batch.drained.set()
        output = receives.poll()
        assert not output.finished_recving
        assert bool(receives.metadata(0).drained) == (mode != "raise_post")
    if mode != "raise_post":
        wait_until(lambda: owner.refs == 0)
    else:
        assert owner.refs == 1


def test_worker_drain_query_does_not_wait_for_a_transport_lock(receive):
    _, _, _, receives, read, _ = receive
    batch = Batch()
    assert read.begin(1)
    read.complete(False, drained=False, drain_query=batch.quiesced)
    held, release, queried = threading.Event(), threading.Event(), threading.Event()

    def post():
        with batch.lock:
            held.set()
            assert release.wait(10)
            batch.drained.set()

    def poll():
        receives.poll()
        queried.set()

    io = threading.Thread(target=post)
    io.start()
    assert held.wait(5)
    worker = threading.Thread(target=poll)
    worker.start()
    try:
        assert queried.wait(5)
        assert receives.metadata(0).quarantined == {read.identity: (17,)}
    finally:
        release.set()
        io.join(timeout=5)
        worker.join(timeout=5)
    receives.poll()
    assert receives.metadata(0).drained == {read.identity}


@pytest.mark.parametrize("receive", ["fake"], indirect=True)
def test_close_retains_published_storage_and_unknown_batches(receive, monkeypatch):
    _, member, _, receives, read, _ = receive
    monkeypatch.setattr(transport, "TRANSPORTS", {"fake": lambda: FakeTransport})
    monkeypatch.setattr(FakeTransport, "mode", "raise_post")
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda device: None)
    monkeypatch.setenv("PEER_L1_TEST_SECRET", "transport test secret")
    domain = replace(
        Domain.from_options(
            {
                "instance_id": "local",
                "shared_secret_env": "PEER_L1_TEST_SECRET",
                "kv_compatibility_id": "weights",
                "control_host": "127.0.0.1",
                "control_port": 29000,
            }
        ),
        credential=receive[2],
    )
    storage = torch.UntypedStorage(128)
    mover = rdma.RdmaReadMover(
        replace(domain, rdma_transport="fake"),
        storage,
        128,
        member.segments,
        PeerL1Stats(),
    )
    mover.submit(read, lambda: True)
    assert isinstance(mover.transport, FakeTransport)
    assert mover.transport.posted.wait(5)
    wait_until(lambda: read.snapshot()[0])
    receives.poll()
    mover.close()
    assert mover in rdma._PROCESS_LIFETIME
    assert mover.storage is storage
    assert mover.transport.closed.is_set()
    assert read.resources and not read.snapshot()[2]
    # A published registration stays retained even with no reader-side jobs.
    empty = rdma.RdmaReadMover(
        replace(domain, rdma_transport="fake"),
        storage,
        128,
        member.segments,
        PeerL1Stats(),
    )
    empty.close()
    assert empty in rdma._PROCESS_LIFETIME and empty.storage is storage


def test_receive_merges_adjacent_rows_of_each_layer():
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import PeerMemory
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import Grant

    # Two layers whose pages tile their regions; rows 3-5 land on 7-9 and row 9 on 20.
    remote_segments = (((0, 100, 100), (10000, 50, 50)),)
    local_segments = (((0, 100, 100), (20000, 50, 50)),)
    remote = PeerMemory(0, "tcp://127.0.0.1:1", 1, "h", 0, "g", 64, remote_segments, {})
    session = rdma.RdmaReadSession(
        None,
        64,
        local_segments,
        remote,
        b"c" * 32,
        max_ranges_per_post=8,
        max_range_bytes=250,
    )
    grant = Grant("tcp://127.0.0.1:1", 1, 1, 1, (), 0.0, 30.0)
    blocks = ((0, 3, 7), (0, 4, 8), (0, 5, 9), (0, 9, 20))
    read = async_load.AsyncRead(CopyJob("peer", grant, blocks, "req", remote), 15.0, 1.0)
    assert session._segments(read) == [
        (700, 300, 250),
        (950, 550, 50),
        (2000, 900, 100),
        (20350, 10150, 150),
        (21000, 10450, 50),
    ]


@pytest.mark.parametrize("receive", ["fake"], indirect=True)
def test_receive_keeps_several_posts_in_flight(receive):
    _, member, credential, receives, first, _ = receive

    class Pipelined:
        def __init__(self):
            self.batches: list[Batch] = []

        def prepare(self, ranges):
            return Batch()

        def post(self, batch):
            self.batches.append(batch)

    provider = Pipelined()
    session = rdma.RdmaReadSession(
        provider,
        128,
        member.segments,
        member,
        credential,
        max_ranges_per_post=1,
        max_range_bytes=1,
    )
    # Every other row, so no two pages merge and each range is its own post.
    blocks = tuple((0, source, source + 1) for source in range(1, 41, 2))
    grant = replace(first.job.grant, sequence=first.job.grant.sequence + 1)
    read = receives.add(CopyJob("source", grant, blocks, "many", member), 1)
    thread = threading.Thread(
        target=session.run, args=(read, lambda: True, threading.Event())
    )
    thread.start()
    wait_until(lambda: len(provider.batches) == rdma.MAX_POSTS_IN_FLIGHT)
    thread.join(timeout=0.2)
    assert len(provider.batches) == rdma.MAX_POSTS_IN_FLIGHT
    while thread.is_alive():
        for batch in list(provider.batches):
            batch.result = ReadState.SUCCEEDED
            batch.drained.set()
        thread.join(timeout=0.01)
    assert len(provider.batches) == len(blocks)
    output = receives.poll()
    assert "many" in output.finished_recving and "many" not in output.failed_recving
