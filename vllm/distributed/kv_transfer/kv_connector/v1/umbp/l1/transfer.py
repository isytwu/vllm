# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker side of L1: MoRI-IO registration, peer reads and their validation,
and owners' copies of evicted rows into their host pool."""

from __future__ import annotations

import contextlib
import dataclasses
import mmap
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import msgspec
import numpy as np
import torch

from vllm.logger import init_logger

from ..stats import UMBPStoreConnectorStats
from .config import STATS_LOG_INTERVAL_S, L1Config
from .index import node_endpoint
from .messages import (
    Advertisement,
    L1Job,
    L1StepMetadata,
    OwnerInfo,
    ResolveRequest,
    Segments,
)
from .tags import TAG_BYTES, TagTable, tag_table_name

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Ranges per BatchRead call, calls in flight, bytes per range.
MAX_RANGES_PER_POST = 256
MAX_POSTS_IN_FLIGHT = 16
MAX_RANGE_BYTES = 16 << 20
# A block is one ~25 KB range per layer; one QP reads such ranges at about a
# third of what several do (MoRI-IO's Thor2 read table).
QPS_PER_TRANSFER = 4
# Tags one landing buffer holds: the longest prefix a single job can read.
MAX_ROWS_PER_JOB = 1 << 15
POLL_S = 1e-4
# A read resolves its keys again first; past this the lookup's rows are used.
RESOLVE_TIMEOUT_S = 2.0
HUGE_PAGE_BYTES = 2 << 20


def _block_outermost(group: tuple[tuple[int, int, int], ...]) -> bool:
    """Whether every layer's page of a block sits inside one packed stride."""
    strides = {stride for _, stride, _ in group}
    return len(strides) == 1 and all(
        offset + size <= stride for offset, stride, size in group
    )


def pool_segments(segments: Segments, num_slots: int) -> Segments:
    """The host pool mirrors the HBM layout with `num_slots` blocks: a packed
    block per slot, or each layer's pages of all slots side by side. Strides
    match the HBM ones, so a copy moves whole strides and reads merge alike."""
    result: list[tuple[tuple[int, int, int], ...]] = []
    for group in segments:
        if _block_outermost(group):
            result.append(group)
            continue
        regions: list[tuple[int, int, int]] = []
        offset = 0
        for _, stride, size in group:
            regions.append((offset, stride, size))
            offset += num_slots * stride
        result.append(tuple(regions))
    return tuple(result)


def copy_runs(
    segments: Segments, pool: Segments
) -> list[tuple[int, int, int, int]]:
    """(HBM offset, pool offset, stride, region bytes per slot) per copy run of
    group 0: one packed block, or one run per layer."""
    group, pool_group = segments[0], pool[0]
    if _block_outermost(group):
        return [(0, 0, group[0][1], group[0][1])]
    return [
        (offset, pool_offset, stride, stride)
        for (offset, stride, _), (pool_offset, _, _) in zip(group, pool_group)
    ]


def pool_slot_bytes(cache: KVCacheConfig) -> int:
    """One rank's host pool bytes per slot."""
    segments = cache_segments(cache)
    return sum(run[3] for run in copy_runs(segments, pool_segments(segments, 1)))


def huge_host_buffer(nbytes: int) -> torch.Tensor:
    """Anonymous host memory on transparent huge pages, populated up front: a
    NIC with a small translation cache refuses to register a large region of
    4 KiB pages (MoRI-IO's benchmark notes, "Host (CPU) vs GPU memory")."""
    from vllm.utils.host_memory import exclude_from_core_dump
    from vllm.v1.kv_offload.cpu.shared_offload_region import _get_populate_write_fn

    nbytes = -(-nbytes // HUGE_PAGE_BYTES) * HUGE_PAGE_BYTES
    buffer = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    buffer.madvise(mmap.MADV_HUGEPAGE)
    buffer.madvise(mmap.MADV_DONTFORK)
    exclude_from_core_dump(buffer)
    _get_populate_write_fn(buffer)(buffer, 0, nbytes)
    return torch.frombuffer(buffer, dtype=torch.int8)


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
    """One MoRI-IO engine and the memory it registered, read over RDMA and,
    with `xgmi`, over XGMI for device memory of a peer on the same host."""

    def __init__(self, host: str, xgmi: bool) -> None:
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
        if xgmi:
            # MoRI does not add XGMI by itself for a peer in another process.
            try:
                self.engine.create_backend(BackendType.XGMI, XgmiBackendConfig())
            except Exception:
                logger.warning("UMBP L1: no XGMI backend, peers are read over RDMA")
        self.engine.create_backend(
            BackendType.RDMA,
            RdmaBackendConfig(
                QPS_PER_TRANSFER, -1, 1, PollCqMode.POLLING, enable_notification=False
            ),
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
        ranges: list[tuple[int, int, int]] | tuple[tuple[int, int, int], ...],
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


class _Timing:
    """Read waits and durations, summarized at most every log interval."""

    def __init__(self) -> None:
        self._logged_at = time.monotonic()
        self._clear()

    def _clear(self) -> None:
        self.jobs = self.blocks = self.skipped = self.unresolved = 0
        self.wait_sum = self.wait_max = self.read_sum = self.read_max = 0.0

    def add(self, wait: float, read: float, blocks: int, skipped: int) -> None:
        self.jobs += 1
        self.blocks += blocks
        self.skipped += skipped
        self.wait_sum += wait
        self.wait_max = max(self.wait_max, wait)
        self.read_sum += read
        self.read_max = max(self.read_max, read)

    def take(self) -> str | None:
        now = time.monotonic()
        if not self.jobs or now - self._logged_at < STATS_LOG_INTERVAL_S:
            return None
        self._logged_at = now
        line = (
            f"{self.jobs} jobs ({self.unresolved} read as planned: no fresh resolve), "
            f"{self.blocks} blocks, {self.skipped} skipped "
            f"before reading; wait {1e3 * self.wait_sum / self.jobs:.1f} / "
            f"{1e3 * self.wait_max:.1f} ms, read {1e3 * self.read_sum / self.jobs:.1f}"
            f" / {1e3 * self.read_max:.1f} ms (mean / max)"
        )
        self._clear()
        return line


@dataclass
class _Session:
    kv: Any
    # Its host pool, if any: rows from `num_rows` on are pool slots.
    pool: Any
    # The owner's tag table mapped read-only when it is on this host,
    # otherwise its registered memory, read over RDMA.
    tag_table: TagTable | None
    tags: Any
    segments: Segments
    pool_segments: Segments
    num_rows: int


class L1Transfer:
    """Register this rank's KV storage; owners also register the tag table
    and their host pool and copy evicted rows into it, readers run peer reads
    on a dedicated I/O thread."""

    def __init__(
        self,
        config: L1Config,
        kv_cache_config: KVCacheConfig,
        engine_id: str,
        tp_rank: int,
        tp_size: int = 1,
    ) -> None:
        self._config = config
        self._cache = kv_cache_config
        self._engine_id = engine_id
        self._tp_rank = tp_rank
        self._tp_size = tp_size
        self.advertisement: bytes = b""
        self._endpoint: _Endpoint | None = None
        self._tag_table: TagTable | None = None
        self._segments: Segments = ()
        self._kv: torch.Tensor | None = None
        self._kv_memory: Any = None
        self._landing: torch.Tensor | None = None
        self._landing_memory: Any = None
        # Owners' host pool and the step and completion of each copy into it.
        self._pool: torch.Tensor | None = None
        self._pool_segments: Segments = ()
        self._num_slots = 0
        self._copy_runs: list[tuple[int, int, int, int]] = []
        self._sdma: Any = None
        self._copy_stream: torch.cuda.Stream | None = None
        self._copy_params: Any = None
        # (step, SDMA batch or event) per copy into the pool.
        self._copies: deque[tuple[int, Any]] = deque()
        self._sessions: dict[tuple[str, str], _Session] = {}
        self._owners: dict[str, OwnerInfo] = {}
        self._queue: queue.SimpleQueue[
            tuple[L1Job, OwnerInfo, Any, float] | None
        ] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._finished: set[str] = set()
        self._invalid: set[int] = set()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.last_step = -1
        self._stats = UMBPStoreConnectorStats()
        self._block_bytes: list[int] = []
        self._warned_at = 0.0
        # I/O thread only: read latencies since the last log line, and the
        # client that resolves a job's keys again before it is read.
        self._timing = _Timing()
        self._resolver: Any = None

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
        self._kv = kv
        self._segments = cache_segments(self._cache)
        self._block_bytes = [sum(r[2] for r in group) for group in self._segments]
        self._endpoint = _Endpoint(self._config.rdma_host, self._config.xgmi)
        self._kv_memory, kv_packed = self._endpoint.register(kv)
        tag_packed = pool_packed = b""
        if self._config.owns:
            self._num_slots = self._config.pool_slots(
                pool_slot_bytes(self._cache), self._tp_size
            )
            self._tag_table = TagTable(
                tag_table_name(self._engine_id),
                self._cache.num_blocks + self._num_slots,
            )
            _, tag_packed = self._endpoint.register(self._tag_table.tensor())
            if self._num_slots:
                pool_packed = self._create_pool(storage.device)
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
                pool_memory=pool_packed,
                pool_segments=self._pool_segments,
                num_slots=self._num_slots,
            )
        )

    def _create_pool(self, device: torch.device) -> bytes:
        from vllm.utils.host_memory import host_registration_ranges, pin_tensor

        from . import sdma

        assert self._endpoint is not None and self._kv is not None
        start = time.monotonic()
        self._pool_segments = pool_segments(self._segments, self._num_slots)
        runs = self._copy_runs = copy_runs(self._segments, self._pool_segments)
        regions = [self._num_slots * run[3] for run in runs]
        self._pool = huge_host_buffer(sum(regions))
        # A batched copy fails when a range spans two registrations, so the
        # registrations split the pool between slots.
        for begin, end in host_registration_ranges(
            regions, self._num_slots, self._pool.nbytes, page_size=HUGE_PAGE_BYTES
        ):
            pin_tensor(self._pool[begin:end])
        _, packed = self._endpoint.register(self._pool)
        if sdma.available():
            self._sdma = sdma.SdmaCopier(device)
        else:
            self._copy_params = self._dma_params(device)
        logger.info(
            "UMBP L1 rank %d: host pool of %d slots, %.1f GB, %d copy runs on %s, "
            "ready in %.1f s",
            self._tp_rank,
            self._num_slots,
            self._pool.nbytes / 1e9,
            len(runs),
            "SDMA" if self._sdma is not None else "hipMemcpyBatchAsync",
            time.monotonic() - start,
        )
        return packed

    def _dma_params(self, device: torch.device) -> Any:
        """SimpleCPUOffload's batch copies, without back-to-back SDMA."""
        from vllm.v1.simple_kv_offload import cuda_mem_ops

        assert self._kv is not None and self._pool is not None
        self._copy_stream = torch.cuda.Stream(device)
        runs = self._copy_runs
        return cuda_mem_ops.build_params(
            {
                f"run{i}": torch.as_strided(
                    self._kv, (self._cache.num_blocks, stride), (stride, 1), offset
                )
                for i, (offset, _, stride, _) in enumerate(runs)
            },
            {
                f"run{i}": torch.as_strided(
                    self._pool, (self._num_slots, stride), (stride, 1), pool_offset
                )
                for i, (_, pool_offset, stride, _) in enumerate(runs)
            },
            self._copy_stream,
        )

    # Model thread
    def submit(self, metadata: L1StepMetadata) -> None:
        self.last_step = metadata.step
        self._owners.update(metadata.owners)
        if metadata.writebacks:
            self._copy_to_pool(metadata.step, metadata.writebacks)
        if not metadata.jobs:
            return
        # Only work this step queued (block copies) may still write targets.
        fence = None
        if metadata.fence:
            fence = torch.cuda.Event()
            fence.record()
        now = time.monotonic()
        for job in metadata.jobs:
            owner = self._owners.get(job.node_id)
            if owner is None or owner.incarnation != job.incarnation:
                self._report(job, valid=0)
                continue
            self._queue.put((job, owner, fence, now))

    def _copy_to_pool(self, step: int, writebacks: list[tuple[int, int]]) -> None:
        """Copy withheld rows into their slots on the copy stream. The rows hold
        published KV, so no write to them is pending (the copy may read them
        early), and the scheduler hands them out again only after
        `copied_step` covers this step."""
        rows = [row for row, _ in writebacks]
        slots = [slot for _, slot in writebacks]
        if self._sdma is not None:
            assert self._kv is not None and self._pool is not None
            runs = np.array(self._copy_runs, dtype=np.uint64)
            hbm, pool, stride = runs[:, 0:1], runs[:, 1:2], runs[:, 2:3]
            src = self._kv.data_ptr() + hbm + np.array(rows, dtype=np.uint64) * stride
            dst = self._pool.data_ptr() + pool + np.array(slots, dtype=np.uint64) * stride
            sizes = np.broadcast_to(stride, src.shape)
            self._copies.append(
                (step, self._sdma.submit(src.ravel(), dst.ravel(), sizes.ravel()))
            )
        else:
            from vllm.v1.simple_kv_offload import cuda_mem_ops

            assert self._copy_stream is not None
            cuda_mem_ops.copy_blocks(rows, slots, self._copy_params)
            done = torch.cuda.Event()
            done.record(self._copy_stream)
            self._copies.append((step, done))
        with self._lock:
            self._stats.record(
                "l1_writeback",
                submitted=len(writebacks),
                completed=len(writebacks),
                num_bytes=len(writebacks) * self._block_bytes[0],
            )

    def copied_step(self) -> int:
        """The last step whose pool copies, and all earlier ones, are done."""
        while self._copies:
            copy = self._copies[0][1]
            if not (self._sdma.done(copy) if self._sdma is not None else copy.query()):
                break
            self._copies.popleft()
        return self._copies[0][0] - 1 if self._copies else self.last_step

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

    def _report(
        self,
        job: L1Job,
        valid: int,
        num_rows: int | None = None,
        read: L1Job | None = None,
    ) -> None:
        """`job` as planned; `read` as resolved again and read, if it was."""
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
            if num_rows is None:
                return
            pool = [row >= num_rows for _, row, _ in (read or job).blocks]
            if any(pool):
                kept = sum(pool[:valid])
                self._stats.record(
                    "l1_read_dram",
                    submitted=sum(pool),
                    completed=kept,
                    failed=sum(pool) - kept,
                    num_bytes=kept * self._block_bytes[0],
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
                        advert.tag_table,
                        advert.num_blocks + advert.num_slots,
                        readonly=True,
                    )
            session = _Session(
                self._endpoint.remote_memory(advert.engine, advert.kv_memory),
                self._endpoint.remote_memory(advert.engine, advert.pool_memory)
                if advert.pool_memory
                else None,
                tag_table,
                None
                if tag_table is not None
                else self._endpoint.remote_memory(advert.engine, advert.tag_memory),
                advert.segments,
                advert.pool_segments,
                advert.num_blocks,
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
        self, local: Any, reads: list[tuple[Any, list[tuple[int, int, int]]]]
    ) -> bool:
        """Copy (remote memory, ranges) pairs into `local`."""
        assert self._endpoint is not None
        pending: list[Any] = []
        ok = True
        posts = [
            (remote, ranges[begin : begin + MAX_RANGES_PER_POST])
            for remote, ranges in reads
            for begin in range(0, len(ranges), MAX_RANGES_PER_POST)
        ]
        for remote, chunk in posts:
            status = self._endpoint.status()
            pending.append(status)
            try:
                self._endpoint.post(status, local, remote, chunk)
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

    def _read_tags(
        self, blocks: tuple[tuple[int, int, int], ...], session: _Session
    ) -> list[int]:
        """The rows' tags, read after their data; empty if the read failed."""
        rows = [row for _, row, _ in blocks]
        if session.tag_table is not None:
            array = session.tag_table.array
            return [int(array[row]) for row in rows]
        assert self._landing is not None
        self._landing[: len(rows)].zero_()
        tag_ranges = [
            (index * TAG_BYTES, row * TAG_BYTES, TAG_BYTES)
            for index, row in enumerate(rows)
        ]
        if not self._read(self._landing_memory, [(session.tags, tag_ranges)]):
            return []
        return self._landing[: len(rows)].tolist()

    def _current(self, job: L1Job) -> L1Job:
        """The job with the rows and versions its keys resolve to now, cut
        where the owner no longer has them; as planned if the owner does not
        answer in time or restarted."""
        endpoint = node_endpoint(job.node_id)
        if not job.keys or endpoint is None:
            return job
        if self._resolver is None:
            from .reader import _ResolveClient

            self._resolver = _ResolveClient(RESOLVE_TIMEOUT_S)
        reply = self._resolver.call(endpoint, ResolveRequest(list(job.keys)))
        if reply is None or reply.incarnation != job.incarnation:
            self._timing.unresolved += 1
            return job
        return dataclasses.replace(
            job,
            blocks=tuple(
                (group, row, target)
                for (group, _, target), row in zip(job.blocks, reply.rows)
            ),
            versions=tuple(reply.versions[: len(job.blocks)]),
        )

    def _still_tagged(
        self, job: L1Job, session: _Session
    ) -> tuple[tuple[int, int, int], ...]:
        """The leading blocks whose rows still hold their versions. Only a
        same-host table is checked: reused rows are skipped, not trusted."""
        if session.tag_table is None:
            return job.blocks
        array = session.tag_table.array
        count = 0
        for (_, row, _), version in zip(job.blocks, job.versions):
            if int(array[row]) != version:
                break
            count += 1
        return job.blocks[:count]

    def _reads(
        self, blocks: tuple[tuple[int, int, int], ...], session: _Session
    ) -> list[tuple[Any, list[tuple[int, int, int]]]] | None:
        hbm = [block for block in blocks if block[1] < session.num_rows]
        pool = [
            (group, row - session.num_rows, target)
            for group, row, target in blocks
            if row >= session.num_rows
        ]
        reads = []
        if hbm:
            reads.append(
                (session.kv, plan_ranges(tuple(hbm), session.segments, self._segments))
            )
        if pool:
            if session.pool is None:
                return None
            reads.append(
                (
                    session.pool,
                    plan_ranges(tuple(pool), session.pool_segments, self._segments),
                )
            )
        return reads

    def _run(self) -> None:
        torch.accelerator.set_device_index(self._device)
        while True:
            item = self._queue.get()
            if item is None:
                return
            job, owner, fence, submitted = item
            valid = 0
            num_rows = None
            current = None
            try:
                while fence is not None and not fence.query():
                    time.sleep(POLL_S)
                started = time.monotonic()
                session = self._session(job, owner)
                num_rows = session.num_rows
                current = self._current(job)
                blocks = self._still_tagged(current, session)
                reads = self._reads(blocks, session) if blocks else []
                if reads is None:
                    self._warn("UMBP L1 owner %s has no host pool", job.node_id)
                elif not reads or self._read(self._kv_memory, reads):
                    tags = self._read_tags(blocks, session) if blocks else []
                    while valid < len(tags) and tags[valid] == current.versions[valid]:
                        valid += 1
                    if valid < len(job.blocks):
                        self._warn(
                            "UMBP L1 kept %d of %d blocks from %s (%s)",
                            valid,
                            len(job.blocks),
                            job.node_id,
                            "rows reused" if tags or not blocks else "tag read failed",
                        )
                else:
                    self._warn(
                        "UMBP L1 read of %d blocks from %s failed",
                        len(job.blocks),
                        job.node_id,
                    )
                self._timing.add(
                    started - submitted,
                    time.monotonic() - started,
                    len(job.blocks),
                    len(job.blocks) - len(blocks),
                )
            except Exception:
                logger.warning(
                    "UMBP L1 read failed request=%s", job.request_id, exc_info=True
                )
            self._report(job, valid, num_rows, current)
            line = self._timing.take()
            if line:
                logger.info("UMBP L1 reads (rank %d): %s", self._tp_rank, line)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=1)
