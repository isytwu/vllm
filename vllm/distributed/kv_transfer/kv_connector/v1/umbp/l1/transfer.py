# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker side of L1: MoRI-IO registration, peer reads and their validation."""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import msgspec
import torch

from vllm.logger import init_logger

from ..stats import UMBPStoreConnectorStats
from .config import L1Config
from .messages import Advertisement, L1Job, L1StepMetadata, OwnerInfo, Segments
from .tags import TAG_BYTES, TagTable, tag_table_name

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Ranges per BatchRead call, calls in flight, bytes per range.
MAX_RANGES_PER_POST = 256
MAX_POSTS_IN_FLIGHT = 8
MAX_RANGE_BYTES = 16 << 20
# Tags one landing buffer holds: the longest prefix a single job can read.
MAX_ROWS_PER_JOB = 1 << 15
POLL_S = 1e-4


def cache_segments(cache: KVCacheConfig) -> Segments:
    """Byte regions per group, in layer order, excluding padding."""
    result: list[list[tuple[int, int, int]]] = [[] for _ in cache.kv_cache_groups]
    for group_id, group in enumerate(cache.kv_cache_groups):
        for tensor in cache.kv_cache_tensors:
            for index, name in enumerate(tensor.layers):
                spec = group.kv_cache_specs.get(name)
                if spec is not None:
                    result[group_id].append(
                        (
                            tensor.offset + index * tensor.layer_stride,
                            tensor.block_stride,
                            spec.page_size_bytes,
                        )
                    )
    return tuple(tuple(regions) for regions in result)


def plan_ranges(
    blocks: tuple[tuple[int, int, int], ...],
    remote: Segments,
    local: Segments,
) -> list[tuple[int, int, int]]:
    """(local offset, remote offset, bytes) per page, merged where contiguous."""
    pages: list[tuple[int, int, int]] = []
    for group, row, target in blocks:
        for (offset, stride, size), (l_offset, l_stride, l_size) in zip(
            remote[group], local[group], strict=True
        ):
            if size != l_size:
                raise ValueError("L1 peer pages differ from local pages")
            pages.append((l_offset + target * l_stride, offset + row * stride, size))
    # A row holds one page per layer; local address order keeps each layer's
    # rows together so adjacent rows merge into one range.
    pages.sort()
    merged: list[list[int]] = []
    for local_offset, remote_offset, size in pages:
        last = merged[-1] if merged else None
        if (
            last is not None
            and last[0] + last[2] == local_offset
            and last[1] + last[2] == remote_offset
        ):
            last[2] += size
        else:
            merged.append([local_offset, remote_offset, size])
    ranges: list[tuple[int, int, int]] = []
    for local_offset, remote_offset, size in merged:
        for done in range(0, size, MAX_RANGE_BYTES):
            width = min(size - done, MAX_RANGE_BYTES)
            ranges.append((local_offset + done, remote_offset + done, width))
    return ranges


class _Endpoint:
    """One MoRI-IO engine and the memory it registered: device memory of a
    peer on the same host is read over XGMI, everything else over RDMA."""

    def __init__(self, host: str) -> None:
        # MoRI does not add XGMI by itself for a peer in another process. XGMI
        # between processes needs every GPU visible with the same numbering and
        # a shared PID namespace.
        from mori import cpp
        from mori.io import (
            BackendType,
            IOEngine,
            IOEngineConfig,
            PollCqMode,
            RdmaBackendConfig,
            XgmiBackendConfig,
        )

        self._cpp = cpp
        self.engine = IOEngine(
            f"umbp-l1-{uuid4().hex}", IOEngineConfig(host=host, port=0)
        )
        try:
            self.engine.create_backend(BackendType.XGMI, XgmiBackendConfig())
        except Exception:
            logger.warning("UMBP L1: no XGMI backend, peers are read over RDMA")
        self.engine.create_backend(
            BackendType.RDMA,
            RdmaBackendConfig(1, -1, 1, PollCqMode.POLLING, enable_notification=False),
        )
        self._remotes: set[bytes] = set()

    def describe(self) -> bytes:
        return self.engine.get_engine_desc().pack()

    def register(self, tensor: torch.Tensor) -> tuple[Any, bytes]:
        memory = self.engine.register_torch_tensor(tensor)
        if memory is None:
            raise RuntimeError("MoRI-IO could not register L1 memory")
        return memory, memory.pack()

    def remote_memory(self, engine: bytes, memory: bytes) -> Any:
        from mori.io import EngineDesc, MemoryDesc

        if engine not in self._remotes:
            self.engine.register_remote_engine(EngineDesc.unpack(engine))
            self._remotes.add(engine)
        return MemoryDesc.unpack(memory)

    def status(self) -> Any:
        return self._cpp.TransferStatus()

    def post(
        self,
        status: Any,
        local: Any,
        remote: Any,
        ranges: list[tuple[int, int, int]],
    ) -> None:
        """Post one BatchRead reporting into the caller's `status`, which must
        outlive it even if this raises after a partial submission."""
        local_offsets, remote_offsets, sizes = (list(c) for c in zip(*ranges))
        self.engine._engine.BatchRead(
            [local],
            [local_offsets],
            [remote],
            [remote_offsets],
            [sizes],
            [status],
            [self.engine.allocate_transfer_uid()],
        )


@dataclass
class _Session:
    kv: Any
    # The owner's tag table mapped read-only when it is on this host,
    # otherwise its registered memory, read over RDMA.
    tag_table: TagTable | None
    tags: Any
    segments: Segments


class L1Transfer:
    """Register this rank's KV storage; owners also register the tag table,
    readers run peer reads on a dedicated I/O thread."""

    def __init__(
        self,
        config: L1Config,
        kv_cache_config: KVCacheConfig,
        engine_id: str,
        tp_rank: int,
    ) -> None:
        self._config = config
        self._cache = kv_cache_config
        self._engine_id = engine_id
        self._tp_rank = tp_rank
        self.advertisement: bytes = b""
        self._endpoint: _Endpoint | None = None
        self._tag_table: TagTable | None = None
        self._segments: Segments = ()
        self._kv_memory: Any = None
        self._landing: torch.Tensor | None = None
        self._landing_memory: Any = None
        self._sessions: dict[tuple[str, str], _Session] = {}
        self._owners: dict[str, OwnerInfo] = {}
        self._queue: queue.SimpleQueue[tuple[L1Job, OwnerInfo, Any] | None] = (
            queue.SimpleQueue()
        )
        self._lock = threading.Lock()
        self._finished: set[str] = set()
        self._invalid: set[int] = set()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.last_step = -1
        self._stats = UMBPStoreConnectorStats()
        self._block_bytes: list[int] = []
        self._warned_at = 0.0

    def register(self, kv_caches: dict[str, torch.Tensor]) -> None:
        storages = {
            t.untyped_storage().data_ptr(): t.untyped_storage()
            for t in kv_caches.values()
        }
        if len(storages) != 1:
            raise ValueError("UMBP L1 requires one shared device KV allocation")
        storage = next(iter(storages.values()))
        kv = torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
            storage, 0, (storage.nbytes(),), (1,)
        )
        self._segments = cache_segments(self._cache)
        self._block_bytes = [sum(r[2] for r in group) for group in self._segments]
        self._endpoint = _Endpoint(self._config.rdma_host)
        self._kv_memory, kv_packed = self._endpoint.register(kv)
        tag_packed = b""
        if self._config.owns:
            self._tag_table = TagTable(
                tag_table_name(self._engine_id), self._cache.num_blocks
            )
            _, tag_packed = self._endpoint.register(self._tag_table.tensor())
        if self._config.reads:
            self._landing = torch.zeros(
                MAX_ROWS_PER_JOB, dtype=torch.int64, pin_memory=True
            )
            self._landing_memory, _ = self._endpoint.register(self._landing)
            self._device = storage.device
            self._thread = threading.Thread(
                target=self._run, daemon=True, name="umbp-l1-read"
            )
            self._thread.start()
        self.advertisement = msgspec.msgpack.encode(
            Advertisement(
                self._endpoint.describe(),
                kv_packed,
                tag_packed,
                self._cache.num_blocks,
                self._segments,
                host=self._config.rdma_host,
                tag_table=self._tag_table.name if self._tag_table is not None else "",
            )
        )

    # Model thread
    def submit(self, metadata: L1StepMetadata) -> None:
        self.last_step = metadata.step
        self._owners.update(metadata.owners)
        if not metadata.jobs:
            return
        # Targets may still be written by an earlier step still in flight.
        fence = torch.cuda.Event()
        fence.record()
        for job in metadata.jobs:
            owner = self._owners.get(job.node_id)
            if owner is None or owner.incarnation != job.incarnation:
                self._report(job, valid=0)
                continue
            self._queue.put((job, owner, fence))

    def take_results(self) -> tuple[set[str], set[int]]:
        with self._lock:
            finished, invalid = self._finished, self._invalid
            self._finished, self._invalid = set(), set()
        return finished, invalid

    def take_stats(self) -> UMBPStoreConnectorStats | None:
        with self._lock:
            if self._stats.is_empty():
                return None
            stats, self._stats = self._stats, UMBPStoreConnectorStats()
        return stats

    def _report(self, job: L1Job, valid: int) -> None:
        count = len(job.blocks)
        with self._lock:
            self._finished.add(job.request_id)
            self._invalid.update(target for _, _, target in job.blocks[valid:])
            self._stats.record(
                "l1_read",
                submitted=count,
                completed=valid,
                failed=count - valid,
                num_bytes=sum(self._block_bytes[g] for g, _, _ in job.blocks[:valid]),
            )

    # I/O thread
    def _session(self, job: L1Job, owner: OwnerInfo) -> _Session:
        key = job.node_id, job.incarnation
        session = self._sessions.get(key)
        if session is None:
            advert = msgspec.msgpack.decode(
                owner.adverts[self._tp_rank], type=Advertisement
            )
            if len(advert.segments) != len(self._segments) or any(
                len(theirs) != len(ours)
                for theirs, ours in zip(advert.segments, self._segments)
            ):
                raise ValueError(f"L1 owner {job.node_id} has a different KV layout")
            assert self._endpoint is not None
            tag_table = None
            if advert.tag_table and advert.host == self._config.rdma_host:
                with contextlib.suppress(FileNotFoundError):
                    tag_table = TagTable(
                        advert.tag_table, advert.num_blocks, readonly=True
                    )
            session = _Session(
                self._endpoint.remote_memory(advert.engine, advert.kv_memory),
                tag_table,
                None
                if tag_table is not None
                else self._endpoint.remote_memory(advert.engine, advert.tag_memory),
                advert.segments,
            )
            self._sessions[key] = session
        return session

    @staticmethod
    def _wait(
        statuses: list[Any], keep: int, timeout_s: float | None = None
    ) -> bool | None:
        """Wait until at most `keep` posts are pending (True), one failed (False)
        or `timeout_s` passed (None)."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while True:
            for status in list(statuses):
                if status.Failed():
                    statuses.remove(status)
                    return False
                if status.Succeeded():
                    statuses.remove(status)
            if len(statuses) <= keep:
                return True
            if deadline is not None and time.monotonic() > deadline:
                return None
            time.sleep(POLL_S)

    def _read(
        self, local: Any, remote: Any, ranges: list[tuple[int, int, int]]
    ) -> bool:
        assert self._endpoint is not None
        pending: list[Any] = []
        ok = True
        for begin in range(0, len(ranges), MAX_RANGES_PER_POST):
            status = self._endpoint.status()
            pending.append(status)
            try:
                self._endpoint.post(
                    status, local, remote, ranges[begin : begin + MAX_RANGES_PER_POST]
                )
            except Exception:
                logger.warning("UMBP L1 BatchRead post failed", exc_info=True)
                ok = False
                break
            if self._wait(pending, MAX_POSTS_IN_FLIGHT - 1) is False:
                ok = False
                break
        # Every read that may have been posted must be over before the targets
        # can be handed back: until then DMA may still land in them.
        while pending:
            result = self._wait(pending, 0, timeout_s=60)
            if result is False:
                ok = False
            elif result is None:
                logger.warning(
                    "UMBP L1 read still pending after 60 s; keeping its targets"
                )
        return ok

    def _warn(self, message: str, *args: Any) -> None:
        now = time.monotonic()
        if now - self._warned_at >= 60:
            self._warned_at = now
            logger.warning(message, *args)

    def _read_tags(self, job: L1Job, session: _Session) -> list[int]:
        """The rows' tags, read after their data; empty if the read failed."""
        rows = [row for _, row, _ in job.blocks]
        if session.tag_table is not None:
            array = session.tag_table.array
            return [int(array[row]) for row in rows]
        assert self._landing is not None
        self._landing[: len(rows)].zero_()
        tag_ranges = [
            (index * TAG_BYTES, row * TAG_BYTES, TAG_BYTES)
            for index, row in enumerate(rows)
        ]
        if not self._read(self._landing_memory, session.tags, tag_ranges):
            return []
        return self._landing[: len(rows)].tolist()

    def _run(self) -> None:
        torch.accelerator.set_device_index(self._device)
        while True:
            item = self._queue.get()
            if item is None:
                return
            job, owner, fence = item
            valid = 0
            try:
                while not fence.query():
                    time.sleep(POLL_S)
                session = self._session(job, owner)
                ranges = plan_ranges(job.blocks, session.segments, self._segments)
                if self._read(self._kv_memory, session.kv, ranges):
                    tags = self._read_tags(job, session)
                    while valid < len(tags) and tags[valid] == job.versions[valid]:
                        valid += 1
                    if valid < len(job.blocks):
                        self._warn(
                            "UMBP L1 kept %d of %d blocks from %s (%s)",
                            valid,
                            len(job.blocks),
                            job.node_id,
                            "rows reused" if tags else "tag read failed",
                        )
                else:
                    self._warn(
                        "UMBP L1 read of %d blocks from %s failed",
                        len(job.blocks),
                        job.node_id,
                    )
            except Exception:
                logger.warning(
                    "UMBP L1 read failed request=%s", job.request_id, exc_info=True
                )
            self._report(job, valid)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=1)
