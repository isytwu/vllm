# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of an engine that lends its prefix cache to L1 readers."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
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
from .messages import OwnerInfo, ResolveReply, ResolveRequest
from .tags import TagTable, VersionCounter, tag_table_name

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock

logger = init_logger(__name__)

# How long a row moved to the host pool stays readable: a read resolved
# through the row before the move starts up to about this much later.
ROW_GRACE_S = 2.0


class L1Owner:
    """Publish rows once their KV is written; retract them when evicted.

    Installed as the block pool's lease guard. A row cached while scheduling
    step s may still be written by step s's forward, so it is published once
    every worker has reported step s done; eviction zeroes its tag
    synchronously (see `tags.py`).

    With a host pool, an evicted row whose keys the pool lacks is withheld from
    the block pool instead: the workers copy it into a pool slot during the step
    that evicted it, the row stays readable meanwhile, and once every worker
    has finished the copy its keys move to the slot and the row is returned.
    The pool evicts its least recently resolved slot.
    """

    def __init__(
        self,
        config: L1Config,
        engine_id: str,
        num_blocks: int,
        num_slots: int = 0,
    ) -> None:
        self._incarnation = uuid4().hex[:16]
        self._num_rows = num_blocks
        self._num_slots = num_slots
        self._tags = TagTable(tag_table_name(engine_id), num_blocks + num_slots)
        self._tags.clear_all()
        self._versions = VersionCounter()
        self._codec: L1KeyCodec | None = None
        self._info: OwnerInfo | None = None
        self._block_pool: BlockPool | None = None
        # The resolve thread reads these; the scheduler thread writes them.
        self._lock = threading.Lock()
        # Readable keys by location: HBM rows, and pool slots as rows
        # `num_blocks + slot`. A reader gets the HBM row when both hold a key.
        self._hbm: dict[str, tuple[int, int]] = {}
        self._pool: dict[str, tuple[int, int]] = {}
        self._row_keys: dict[int, list[str]] = {}
        self._row_version: dict[int, int] = {}
        # Filled slots and their keys, least recently resolved first.
        self._slots: OrderedDict[int, list[str]] = OrderedDict()
        # Scheduler thread only.
        self._free_slots = list(range(num_slots - 1, -1, -1))
        # Bounds the rows away from the block pool: allocation reserves them.
        # One long prompt handed to a decode evicts hundreds of rows at once.
        self._max_withheld = max(256, num_blocks // 8) if num_slots else 0
        self._withheld: dict[int, tuple[KVCacheBlock, int, list[str]]] = {}
        self._writebacks: list[tuple[int, int]] = []
        self._copying: deque[tuple[int, list[int]]] = deque()
        # Rows whose keys moved to the pool, kept readable for ROW_GRACE_S.
        self._cooling: deque[tuple[float, KVCacheBlock]] = deque()
        self._cached_now: dict[int, list[str]] = {}
        self._awaiting: deque[tuple[int, dict[int, list[str]]]] = deque()
        self._server = _ResolveServer(self, config.resolve_port)
        self.node_id = owner_node_id(
            config.node_name,
            self._incarnation,
            f"{config.resolve_host}:{self._server.port}",
        )
        self._publisher = MasterPublisher(
            config.master_address, self.node_id, config.publish_interval_s
        )
        self.stats = {"published_blocks": 0, "evicted_blocks": 0, "resolves": 0}
        if num_slots:
            self.stats.update(
                written_back=0, not_written_back=0, pool_evicted=0, pool_resolved=0
            )
        self._logged_at = time.monotonic()
        logger.info(
            "UMBP L1 owner %s: %d rows, %d pool slots, tag table %s",
            self.node_id,
            num_blocks,
            num_slots,
            self._tags.name,
        )

    @property
    def num_slots(self) -> int:
        return self._num_slots

    def bind(self, codec: L1KeyCodec, adverts: list[bytes]) -> None:
        self._codec = codec
        with self._lock:
            self._info = OwnerInfo(self.node_id, self._incarnation, adverts)

    def bind_block_pool(self, block_pool: BlockPool) -> None:
        self._block_pool = block_pool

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
        if self._withhold(block):
            return True
        self._evict(block.block_id)
        return False

    def admission_reserve(self) -> int:
        return self._max_withheld - len(self._withheld) - len(self._cooling)

    @contextmanager
    def reset_scope(self) -> Iterator[bool]:
        # Withheld rows may still be copied; they must return before a reset.
        ready = not self._withheld
        if ready:
            self._return_cooled(None)
            self.reset()
        yield ready

    # Engine steps
    def end_schedule(self, step: int) -> list[tuple[int, int]]:
        """Rows cached while scheduling `step` wait for that step's forward;
        rows withheld meanwhile are copied to the pool during it."""
        if self._cached_now:
            self._awaiting.append((step, self._cached_now))
            self._cached_now = {}
        writebacks, self._writebacks = self._writebacks, []
        if writebacks:
            self._copying.append((step, [row for row, _ in writebacks]))
        return writebacks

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
                        if name in self._hbm:
                            continue
                        self._hbm[name] = (row, version)
                        names.append(name)
                        if name not in self._pool:
                            published.append(name)
        if published:
            self.stats["published_blocks"] += len(published)
            self._publisher.publish(published)
        now = time.monotonic()
        if now - self._logged_at >= STATS_LOG_INTERVAL_S:
            self._logged_at = now
            if self._num_slots:
                logger.info(
                    "UMBP L1 owner: %s, pool %d/%d slots, %d rows withheld, "
                    "%d cooling",
                    self.stats,
                    len(self._slots),
                    self._num_slots,
                    len(self._withheld),
                    len(self._cooling),
                )
            else:
                logger.info("UMBP L1 owner: %s", self.stats)

    def copied(self, step: int) -> None:
        """Every worker finished the pool copies of steps up to `step`: move
        the keys to their slots. The rows keep their tags for ROW_GRACE_S, as
        reads resolved through them may still start, then go back to the
        block pool."""
        now = time.monotonic()
        moved = 0
        while self._copying and self._copying[0][0] <= step:
            _, rows = self._copying.popleft()
            with self._lock:
                for row in rows:
                    block, slot, keys = self._withheld.pop(row)
                    version = self._versions.next()
                    # Tag before the slot becomes resolvable.
                    self._tags.set(self._num_rows + slot, version)
                    for name in keys:
                        self._pool[name] = (self._num_rows + slot, version)
                    self._slots[slot] = keys
                    for name in self._row_keys.pop(row, ()):
                        if self._hbm.get(name, (None, 0))[0] == row:
                            del self._hbm[name]
                    self._row_version.pop(row, None)
                    self._cooling.append((now, block))
                    moved += 1
        if moved:
            self.stats["written_back"] += moved
        self._return_cooled(now)

    def _return_cooled(self, now: float | None) -> None:
        """Return the rows moved to the pool ROW_GRACE_S before `now` (all
        rows if None)."""
        returned: list[KVCacheBlock] = []
        with self._lock:
            while self._cooling and (
                now is None or now - self._cooling[0][0] >= ROW_GRACE_S
            ):
                _, block = self._cooling.popleft()
                # Before the pool hands the row out again.
                self._tags.clear(block.block_id)
                returned.append(block)
        if returned:
            assert self._block_pool is not None
            self._block_pool.return_withheld(returned)

    def reset(self) -> None:
        with self._lock:
            keys = list(self._hbm.keys() | self._pool.keys())
            self._hbm.clear()
            self._pool.clear()
            self._row_keys.clear()
            self._row_version.clear()
            self._slots.clear()
            self._tags.clear_all()
        self._free_slots = list(range(self._num_slots - 1, -1, -1))
        self._cached_now.clear()
        self._awaiting.clear()
        self._publisher.revoke(keys)

    def _withhold(self, block: KVCacheBlock) -> bool:
        """Keep an evicted row for a pool copy when the pool lacks its keys."""
        row = block.block_id
        if not self._num_slots or block.ref_cnt or row not in self._row_version:
            return False
        keys = [name for name in self._row_keys.get(row, ()) if name not in self._pool]
        if not keys:
            return False
        away = len(self._withheld) + len(self._cooling)
        slot = self._take_slot() if away < self._max_withheld else None
        if slot is None:
            self.stats["not_written_back"] += 1
            return False
        self._withheld[row] = (block, slot, keys)
        self._writebacks.append((row, slot))
        self._forget_unpublished(row)
        return True

    def _take_slot(self) -> int | None:
        if self._free_slots:
            return self._free_slots.pop()
        if not self._slots:
            return None
        with self._lock:
            slot, keys = self._slots.popitem(last=False)
            row = self._num_rows + slot
            for name in keys:
                if self._pool.get(name, (None, 0))[0] == row:
                    del self._pool[name]
            # Before the workers copy another block into the slot.
            self._tags.clear(row)
        self.stats["pool_evicted"] += 1
        self._publisher.revoke(
            [name for name in keys if name not in self._hbm and name not in self._pool]
        )
        return slot

    def _evict(self, row: int) -> None:
        with self._lock:
            keys = self._row_keys.pop(row, None)
            if keys:
                for name in keys:
                    if self._hbm.get(name, (None, 0))[0] == row:
                        del self._hbm[name]
            self._row_version.pop(row, None)
            # Before the pool hands the row out again.
            self._tags.clear(row)
        self._forget_unpublished(row)
        if keys:
            self.stats["evicted_blocks"] += len(keys)
            self._publisher.revoke(
                [name for name in keys if name not in self._hbm and name not in self._pool]
            )

    def _forget_unpublished(self, row: int) -> None:
        self._cached_now.pop(row, None)
        for _, rows in self._awaiting:
            rows.pop(row, None)

    # Resolve thread
    def resolve(self, request: ResolveRequest) -> ResolveReply:
        rows: list[int] = []
        versions: list[int] = []
        from_pool = 0
        with self._lock:
            for name in request.keys:
                entry = self._hbm.get(name)
                if entry is None:
                    entry = self._pool.get(name)
                    if entry is None:
                        break
                    self._slots.move_to_end(entry[0] - self._num_rows)
                    from_pool += 1
                rows.append(entry[0])
                versions.append(entry[1])
            info = self._info if request.want_owner else None
        self.stats["resolves"] += 1
        if from_pool:
            self.stats["pool_resolved"] += from_pool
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
