# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of an engine that loads prompt prefixes from peer HBM."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import msgspec

from vllm.logger import init_logger

from .config import STATS_LOG_INTERVAL_S, L1Config
from .index import MasterLookup, node_endpoint
from .keys import L1KeyCodec
from .messages import L1Job, OwnerInfo, ResolveReply, ResolveRequest

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

# How long a lookup's answer is reused while the request waits: long enough
# to meet L2's lookup, short enough not to miss rows published meanwhile.
PLAN_TTL_S = 1.0


@dataclass(frozen=True)
class _Found:
    node_id: str
    incarnation: str
    rows: list[int]
    versions: list[int]
    keys: list[str]


@dataclass
class _Lookup:
    request: Request
    local_tokens: int
    num_tokens: int
    future: Future[_Found | None]


@dataclass(frozen=True)
class _Plan:
    local_tokens: int
    num_tokens: int
    # None: L1 has nothing for this request in this state.
    found: _Found | None
    created: float = field(default_factory=time.monotonic)

    @property
    def num_blocks(self) -> int:
        return len(self.found.rows) if self.found is not None else 0


class _ResolveClient:
    """One REQ socket per owner; a timed-out socket is discarded."""

    def __init__(self, timeout_s: float) -> None:
        import zmq

        self._zmq = zmq
        self._timeout_ms = int(timeout_s * 1000)
        self._sockets: dict[str, object] = {}
        self._encoder = msgspec.msgpack.Encoder()
        self._decoder = msgspec.msgpack.Decoder(ResolveReply)

    def call(self, endpoint: str, request: ResolveRequest) -> ResolveReply | None:
        zmq = self._zmq
        socket = self._sockets.get(endpoint)
        if socket is None:
            socket = zmq.Context.instance().socket(zmq.REQ)
            socket.setsockopt(zmq.LINGER, 0)
            socket.connect(f"tcp://{endpoint}")
            self._sockets[endpoint] = socket
        socket.send(self._encoder.encode(request))
        if not socket.poll(self._timeout_ms):
            socket.close(0)
            del self._sockets[endpoint]
            return None
        return self._decoder.decode(socket.recv())


class L1Reader:
    """Find the longest peer-HBM run behind a request's local hit and plan its read.

    Lookups (one master match, one resolve) run on a small thread pool; while
    one is in flight `lookup` returns None and the scheduler retries the
    request on a later step.
    """

    def __init__(self, config: L1Config, block_size: int, group_id: int) -> None:
        self._config = config
        self._block_size = block_size
        self._group_id = group_id
        self._codec: L1KeyCodec | None = None
        self._executor = ThreadPoolExecutor(2, thread_name_prefix="umbp-l1-lookup")
        self._local = threading.local()
        self._owners_lock = threading.Lock()
        self._owners: dict[str, OwnerInfo] = {}
        self._lookups: dict[str, _Lookup] = {}
        self._plans: dict[str, _Plan] = {}
        self._jobs: list[L1Job] = []
        # Requests already given an L1 read: a rescheduled one (its read
        # failed) recomputes instead of reading the same owner again.
        self._attempted: set[str] = set()
        self._new_owners: dict[str, OwnerInfo] = {}
        self._sent_owners: set[tuple[str, str]] = set()
        self.stats = {
            "lookups": 0,
            "matched_blocks": 0,
            "resolved_blocks": 0,
            "planned_blocks": 0,
            "lookup_errors": 0,
        }
        self._logged_at = time.monotonic()
        self._warned_at = 0.0

    def bind(self, codec: L1KeyCodec) -> None:
        self._codec = codec

    def lookup(self, request: Request, local_tokens: int) -> int | None:
        """Tokens L1 can load after `local_tokens`, or None while looking."""
        codec = self._codec
        if codec is None or local_tokens % self._block_size:
            return 0
        first = local_tokens // self._block_size
        # The scheduler must compute at least the final prompt token.
        last = min(
            len(request.block_hashes), (request.num_tokens - 1) // self._block_size
        )
        rid = request.request_id
        if rid in self._attempted:
            return 0
        pending = self._lookups.get(rid)
        if pending is not None and (
            pending.request is not request
            or pending.local_tokens != local_tokens
            or pending.num_tokens != request.num_tokens
        ):
            pending.future.cancel()
            del self._lookups[rid]
            pending = None
        if last - first < self._config.min_blocks:
            self._plans.pop(rid, None)
            return 0
        plan = self._plans.get(rid)
        if (
            pending is None
            and plan is not None
            and plan.local_tokens == local_tokens
            and plan.num_tokens == request.num_tokens
            and time.monotonic() - plan.created < PLAN_TTL_S
        ):
            # Asked again before allocation (e.g. while L2 still looks up):
            # keep the answer rather than racing a new lookup against L2's.
            return plan.num_blocks * self._block_size
        if pending is None:
            keys = [
                codec.key(block_hash, self._group_id)
                for block_hash in request.block_hashes[first:last]
            ]
            self.stats["lookups"] += 1
            future = self._executor.submit(self._find, keys)
            self._lookups[rid] = _Lookup(
                request, local_tokens, request.num_tokens, future
            )
            return None
        if not pending.future.done():
            return None
        del self._lookups[rid]
        try:
            found = pending.future.result()
        except Exception as exc:
            self.stats["lookup_errors"] += 1
            now = time.monotonic()
            if now - self._warned_at >= 60:
                self._warned_at = now
                logger.warning("UMBP L1 lookup failed request=%s: %r", rid, exc)
            found = None
        if found is not None and len(found.rows) < self._config.min_blocks:
            found = None
        plan = self._plans[rid] = _Plan(local_tokens, request.num_tokens, found)
        return plan.num_blocks * self._block_size

    def _find(self, keys: list[str]) -> _Found | None:
        local = self._local
        if not hasattr(local, "master"):
            local.master = MasterLookup(self._config.master_address)
            local.client = _ResolveClient(self._config.resolve_timeout_s)
        best_node, best_run = None, 0
        for node_id, held in local.master.match(keys).items():
            run = 0
            while run < len(keys) and keys[run] in held:
                run += 1
            if run > best_run:
                best_node, best_run = node_id, run
        self.stats["matched_blocks"] += best_run
        if best_node is None or best_run < self._config.min_blocks:
            return None
        endpoint = node_endpoint(best_node)
        assert endpoint is not None
        with self._owners_lock:
            known = best_node in self._owners
        reply = local.client.call(
            endpoint, ResolveRequest(keys[:best_run], want_owner=not known)
        )
        if reply is None or not reply.rows:
            return None
        self.stats["resolved_blocks"] += len(reply.rows)
        if reply.owner is not None:
            with self._owners_lock:
                self._owners[best_node] = reply.owner
        return _Found(
            best_node,
            reply.incarnation,
            reply.rows,
            reply.versions,
            keys[: len(reply.rows)],
        )

    def allocated(
        self, request: Request, block_ids: list[int], num_external_tokens: int
    ) -> bool:
        """Turn the request's plan into a job; False if it no longer applies."""
        plan = self._plans.pop(request.request_id, None)
        if (
            plan is None
            or plan.found is None
            or num_external_tokens != plan.num_blocks * self._block_size
        ):
            return False
        first = plan.local_tokens // self._block_size
        targets = block_ids[first : first + plan.num_blocks]
        if len(targets) != plan.num_blocks:
            return False
        found = plan.found
        with self._owners_lock:
            owner = self._owners.get(found.node_id)
        if owner is None or owner.incarnation != found.incarnation:
            return False
        if (found.node_id, found.incarnation) not in self._sent_owners:
            self._new_owners[found.node_id] = owner
            self._sent_owners.add((found.node_id, found.incarnation))
        self._attempted.add(request.request_id)
        self._jobs.append(
            L1Job(
                request.request_id,
                found.node_id,
                found.incarnation,
                tuple(
                    (self._group_id, row, target)
                    for row, target in zip(found.rows, targets, strict=True)
                ),
                tuple(found.versions),
                tuple(found.keys),
            )
        )
        self.stats["planned_blocks"] += plan.num_blocks
        return True

    def discard(self, request_id: str) -> None:
        pending = self._lookups.pop(request_id, None)
        if pending is not None:
            pending.future.cancel()
        self._plans.pop(request_id, None)

    def finished(self, request_id: str) -> None:
        self.discard(request_id)
        self._attempted.discard(request_id)

    def take(self) -> tuple[list[L1Job], dict[str, OwnerInfo]]:
        jobs, owners = self._jobs, self._new_owners
        self._jobs, self._new_owners = [], {}
        now = time.monotonic()
        if now - self._logged_at >= STATS_LOG_INTERVAL_S:
            self._logged_at = now
            logger.info("UMBP L1 reader: %s", self.stats)
        return jobs, owners

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
