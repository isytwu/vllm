# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of an engine that lends its HBM prefix cache to L1 readers."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import msgspec

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id

from .config import STATS_LOG_INTERVAL_S, L1Config
from .index import MasterPublisher, owner_node_id
from .keys import L1KeyCodec
from .messages import Advertisement, OwnerInfo, ResolveReply, ResolveRequest
from .tags import TagTable, VersionCounter, tag_table_name

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock

logger = init_logger(__name__)


class L1Owner:
    """Publish rows once their KV is written; retract them when evicted.

    Installed as the block pool's lease guard, it only observes: it never pins
    rows or reserves blocks. A row cached while scheduling step s may still be
    written by step s's forward, so it is published once every worker has
    reported step s done; eviction zeroes its tag synchronously (see `tags.py`).
    """

    def __init__(
        self,
        config: L1Config,
        engine_id: str,
        num_blocks: int,
        block_bytes: int,
    ) -> None:
        self._incarnation = uuid4().hex[:16]
        self._tags = TagTable(tag_table_name(engine_id), num_blocks)
        self._tags.clear_all()
        self._versions = VersionCounter()
        self._codec: L1KeyCodec | None = None
        self._info: OwnerInfo | None = None
        # The resolve thread reads these; the scheduler thread writes them.
        self._lock = threading.Lock()
        self._published: dict[str, tuple[int, int]] = {}
        self._row_keys: dict[int, list[str]] = {}
        self._row_version: dict[int, int] = {}
        # Scheduler thread only.
        self._cached_now: dict[int, list[str]] = {}
        self._awaiting: deque[tuple[int, dict[int, list[str]]]] = deque()
        self._server = _ResolveServer(self, config.resolve_port)
        self.node_id = owner_node_id(
            config.node_name,
            self._incarnation,
            f"{config.resolve_host}:{self._server.port}",
        )
        self._publisher = MasterPublisher(
            config.master_address,
            self.node_id,
            num_blocks * block_bytes,
            config.publish_interval_s,
        )
        self.stats = {"published_blocks": 0, "evicted_blocks": 0, "resolves": 0}
        self._logged_at = time.monotonic()
        logger.info(
            "UMBP L1 owner %s: %d rows, tag table %s",
            self.node_id,
            num_blocks,
            self._tags.name,
        )

    def bind(self, codec: L1KeyCodec, adverts: list[Advertisement]) -> None:
        self._codec = codec
        with self._lock:
            self._info = OwnerInfo(self.node_id, self._incarnation, adverts)

    # BlockLeaseGuard
    def on_cached(
        self,
        block: KVCacheBlock,
        key: BlockHashWithGroupId,
        *,
        num_tokens: int | None,
    ) -> None:
        del num_tokens
        if self._codec is None:
            return
        name = self._codec.key(get_block_hash(key), get_group_id(key))
        self._cached_now.setdefault(block.block_id, []).append(name)

    def on_uncached(self, block: KVCacheBlock, *, popped: bool) -> bool:
        del popped
        self._evict(block.block_id)
        return False

    def admission_reserve(self) -> int:
        return 0

    @contextmanager
    def reset_scope(self) -> Iterator[bool]:
        self.reset()
        yield True

    # Engine steps
    def end_schedule(self, step: int) -> None:
        """Rows cached while scheduling `step` wait for that step's forward."""
        if self._cached_now:
            self._awaiting.append((step, self._cached_now))
            self._cached_now = {}

    def step_done(self, step: int) -> None:
        """Every worker finished `step`: tag and publish the rows waiting on it."""
        published: list[str] = []
        while self._awaiting and self._awaiting[0][0] <= step:
            _, rows = self._awaiting.popleft()
            with self._lock:
                for row, keys in rows.items():
                    # A row that gains another key keeps its version, so reads
                    # resolved through the first key stay valid.
                    version = self._row_version.get(row)
                    if version is None:
                        version = self._row_version[row] = self._versions.next()
                        # Tag before the row becomes resolvable.
                        self._tags.set(row, version)
                    names = self._row_keys.setdefault(row, [])
                    for name in keys:
                        if name in self._published:
                            continue
                        self._published[name] = (row, version)
                        names.append(name)
                        published.append(name)
        if published:
            self.stats["published_blocks"] += len(published)
            self._publisher.publish(published)
        now = time.monotonic()
        if now - self._logged_at >= STATS_LOG_INTERVAL_S:
            self._logged_at = now
            logger.info("UMBP L1 owner: %s", self.stats)

    def reset(self) -> None:
        with self._lock:
            keys = list(self._published)
            self._published.clear()
            self._row_keys.clear()
            self._row_version.clear()
            self._tags.clear_all()
        self._cached_now.clear()
        self._awaiting.clear()
        self._publisher.revoke(keys)

    def _evict(self, row: int) -> None:
        with self._lock:
            keys = self._row_keys.pop(row, None)
            if keys:
                for name in keys:
                    if self._published.get(name, (None, 0))[0] == row:
                        del self._published[name]
            self._row_version.pop(row, None)
            # Before the pool hands the row out again.
            self._tags.clear(row)
        self._cached_now.pop(row, None)
        for _, rows in self._awaiting:
            rows.pop(row, None)
        if keys:
            self.stats["evicted_blocks"] += len(keys)
            self._publisher.revoke(keys)

    # Resolve thread
    def resolve(self, request: ResolveRequest) -> ResolveReply:
        rows: list[int] = []
        versions: list[int] = []
        with self._lock:
            for name in request.keys:
                entry = self._published.get(name)
                if entry is None:
                    break
                rows.append(entry[0])
                versions.append(entry[1])
            info = self._info if request.want_owner else None
        self.stats["resolves"] += 1
        return ResolveReply(self._incarnation, rows, versions, info)

    def close(self) -> None:
        self._server.close()
        self._publisher.close()
        self._tags.unlink()


class _ResolveServer:
    """Answer `ResolveRequest`s on a REP socket from one daemon thread."""

    def __init__(self, owner: L1Owner, port: int) -> None:
        import zmq

        self._owner = owner
        self._socket = zmq.Context.instance().socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        if port:
            self._socket.bind(f"tcp://*:{port}")
            self.port = port
        else:
            self.port = self._socket.bind_to_random_port("tcp://*")
        self._stop = threading.Event()
        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(ResolveRequest)
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="umbp-l1-resolve"
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._socket.poll(100):
                continue
            message = self._socket.recv()
            try:
                reply: Any = self._owner.resolve(self._decoder.decode(message))
            except Exception:
                logger.exception("UMBP L1 resolve failed")
                reply = ResolveReply("", [], [])
            self._socket.send(self._encoder.encode(reply))

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        self._socket.close(0)
