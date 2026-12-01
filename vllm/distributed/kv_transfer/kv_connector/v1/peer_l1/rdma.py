# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport-independent registered reads with explicit DMA ownership."""

import queue
import threading
from collections.abc import Callable
from contextlib import suppress
from time import monotonic

import msgspec
import torch

from vllm.logger import init_logger

from .async_load import AsyncRead
from .data import PeerMemory
from .native import description
from .registry import Domain
from .stats import PeerL1Stats
from .transport import ReadBatch, ReadState, RemoteSession, get_transport

logger = init_logger(__name__)
# Remote readers and unquiesced batches may outlive connector shutdown.
_PROCESS_LIFETIME: list[object] = []
# A receive keeps several posts in flight and polls them at this interval;
# waiting for each post in turn caps a large receive at one post per poll.
MAX_POSTS_IN_FLIGHT = 8
POLL_S = 1e-4


class RdmaReadSession:
    """Execute one owner's reads on the worker process's RDMA I/O thread.

    Revalidate the owner epoch, wait for target writes, then post within the
    grant budget. Completion and DMA drain are reported separately.
    """

    def __init__(
        self,
        session: RemoteSession,
        local_rows: int,
        local_segments: tuple[tuple[tuple[int, int, int], ...], ...],
        remote: PeerMemory,
        credential: bytes,
        *,
        max_ranges_per_post: int,
        max_range_bytes: int,
    ):
        self.session = session
        self.local_rows, self.local_segments = local_rows, local_segments
        self.remote, self.credential = remote, credential
        self.max_ranges_per_post = max_ranges_per_post
        self.max_range_bytes = max_range_bytes

    def _segments(self, read: AsyncRead) -> list[tuple[int, int, int]]:
        pages: list[tuple[int, int, int]] = []
        for group, source, target in read.job.blocks:
            if not (
                0 < source < self.remote.num_blocks and 0 < target < self.local_rows
            ):
                raise ValueError("RDMA peer row outside registered geometry")
            for src, dst in zip(
                self.remote.segments[group], self.local_segments[group], strict=True
            ):
                offset, stride, size = src
                local_offset, local_stride, local_size = dst
                if size != local_size:
                    raise ValueError("RDMA peer pages differ")
                pages.append(
                    (local_offset + target * local_stride, offset + source * stride, size)
                )
        # A row holds one page per layer, so row order alternates layers; local
        # address order keeps each layer's rows together to merge adjacent rows.
        pages.sort()
        merged: list[tuple[int, int, int]] = []
        for local, remote, size in pages:
            if (
                merged
                and merged[-1][0] + merged[-1][2] == local
                and merged[-1][1] + merged[-1][2] == remote
            ):
                start, peer, length = merged.pop()
                merged.append((start, peer, length + size))
            else:
                merged.append((local, remote, size))
        segments: list[tuple[int, int, int]] = []
        for local, remote, size in merged:
            for copied in range(0, size, self.max_range_bytes):
                width = min(size - copied, self.max_range_bytes)
                segments.append((local + copied, remote + copied, width))
        if not segments:
            raise ValueError("RDMA receive has no byte regions")
        return segments

    @staticmethod
    def _wait(
        pending: list[ReadBatch], read: AsyncRead, stop: threading.Event, keep: int
    ) -> str | None:
        """Wait until at most `keep` posts are pending; return why it failed, if it did."""
        while True:
            for batch in list(pending):
                state = batch.state()
                if state is ReadState.FAILED:
                    return "status_failed"
                if state is ReadState.SUCCEEDED:
                    pending.remove(batch)
            if len(pending) <= keep:
                return None
            if stop.is_set():
                return "cancelled"
            if monotonic() >= read.deadline:
                return "deadline_after_post"
            stop.wait(POLL_S)

    def run(
        self, read: AsyncRead, ready: Callable[[], bool], stop: threading.Event
    ) -> None:
        """Run a receive to success or failure; may block in setup or provider calls.

        `ready` must query the last target-write fence without blocking. A
        partial post or timeout retains resources until DMA drain is proven.
        """
        batches: list[ReadBatch] = []
        unknown = False
        success = False
        reason = "exception"
        try:
            segments = self._segments(read)
            # Queueing can span an owner restart. Revalidate its epoch before
            # posting through a cached memory registration into our targets.
            try:
                hello = description(
                    self.remote.endpoint, self.remote.epoch, credential=self.credential
                )
            except ConnectionError:
                reason = "owner_changed"
                raise
            if msgspec.json.decode(hello, type=PeerMemory) != self.remote:
                reason = "owner_changed"
                raise ValueError("RDMA owner epoch or description changed")
            while not ready():
                if stop.is_set() or monotonic() >= read.deadline:
                    reason = "cancelled" if stop.is_set() else "deadline_before_post"
                    return
                stop.wait(0.001)
            pending: list[ReadBatch] = []
            for begin in range(0, len(segments), self.max_ranges_per_post):
                ranges = segments[begin : begin + self.max_ranges_per_post]
                batch = self.session.prepare(ranges)
                # Keep-alives only: the provider can retain descriptor/status
                # pointers after post() returns or raises.
                read.resources.append((self, batch))
                if stop.is_set():
                    reason = "cancelled"
                    return
                if not read.begin(sum(size for _, _, size in ranges)):
                    return
                batches.append(batch)
                # An exception may follow partial posting without returning a status.
                unknown = True
                self.session.post(batch)
                unknown = False
                pending.append(batch)
                failure = self._wait(pending, read, stop, MAX_POSTS_IN_FLIGHT - 1)
                if failure is not None:
                    reason = failure
                    return
            failure = self._wait(pending, read, stop, 0)
            if failure is not None:
                reason = failure
                return
            success = monotonic() < read.deadline
        except Exception:
            logger.debug(
                "Peer RDMA receive failed request=%s",
                read.job.request_id,
                exc_info=True,
            )
        finally:
            query = (
                None if unknown else lambda: all(batch.quiesced() for batch in batches)
            )
            drained = not read.submitted or (query is not None and query())
            read.complete(success, drained=drained, drain_query=query, reason=reason)


class RdmaReadMover:
    """Register worker KV storage and serialize reads on a dedicated I/O thread.

    Model-thread submit/retire hooks manage keep-alives; published registrations
    and backing storage remain owned until process exit for unilateral reads.
    """

    def __init__(
        self,
        domain: Domain,
        storage: torch.UntypedStorage,
        rows: int,
        segments: tuple[tuple[tuple[int, int, int], ...], ...],
        stats: PeerL1Stats,
        tp_rank: int = 0,
    ):
        self.domain, self.rows, self.segments = domain, rows, segments
        self.storage, self.stats, self.tp_rank = storage, stats, tp_rank
        transport = get_transport(domain.rdma_transport)
        self.transport = transport(storage, domain.host)
        # Keep published registrations even if initialization or shutdown fails.
        _PROCESS_LIFETIME.append(self)
        self.advertisement = self.transport.advertisement()
        self._sessions: dict[tuple[str, int], RdmaReadSession] = {}
        self._reads: dict[str, AsyncRead] = {}
        self._stop = threading.Event()
        self._work: queue.Queue[tuple[AsyncRead, Callable[[], bool]] | None] = (
            queue.Queue(maxsize=128)
        )
        self._thread = threading.Thread(target=self._run, daemon=True, name="peer-rdma")
        self._thread.start()

    def _session(self, remote: PeerMemory) -> RdmaReadSession:
        key = remote.endpoint, remote.epoch
        if key not in self._sessions:
            if remote.rdma_transport != self.transport.name:
                raise ValueError("RDMA transport differs from the peer advertisement")
            # Each TP rank reads its own KV shard from the same rank of the owner.
            advertisement = remote.tp_rdma[self.tp_rank] if remote.tp_rdma else remote.rdma
            self._sessions[key] = RdmaReadSession(
                self.transport.open(advertisement),
                self.rows,
                self.segments,
                remote,
                self.domain.credential,
                max_ranges_per_post=self.transport.max_ranges_per_post,
                max_range_bytes=self.transport.max_range_bytes,
            )
        return self._sessions[key]

    def submit(self, read: AsyncRead, ready: Callable[[], bool]) -> None:
        """Queue without waiting; retain read resources until receive retirement."""
        self._reads[read.identity] = read
        try:
            self._work.put_nowait((read, ready))
        except queue.Full:
            read.cancel_unsubmitted("queue_full")

    def retire(self, identity: str) -> None:
        """Drop a read keep-alive only after the caller has proved DMA is drained."""
        self._reads.pop(identity, None)

    def _run(self) -> None:
        torch.accelerator.set_device_index(self.storage.device)
        while True:
            if self._stop.is_set() and self._work.empty():
                return
            item = self._work.get()
            if item is None:
                return
            read, ready = item
            if self._stop.is_set():
                read.cancel_unsubmitted()
                continue
            if read.snapshot()[0]:
                continue
            try:
                if read.job.memory is None:
                    raise ValueError("RDMA receive lacks its owner descriptor")
                session = self._session(read.job.memory)
                session.run(read, ready, self._stop)
            except Exception:
                read.complete(False, drained=not read.submitted)
                logger.debug(
                    "Peer RDMA setup failed request=%s",
                    read.job.request_id,
                    exc_info=True,
                )

    def close(self) -> None:
        """Bound the join; retain published memory and possibly active reads."""
        self._stop.set()
        with suppress(queue.Full):
            self._work.put_nowait(None)
        # Posting to a failed queue pair can block inside the provider forever.
        # Bound the join; process-lifetime ownership keeps DMA memory valid.
        self._thread.join(timeout=0.1)
        self.transport.close()
