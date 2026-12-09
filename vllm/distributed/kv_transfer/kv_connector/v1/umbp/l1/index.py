# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HBM blocks in the UMBP master's external KV index."""

from __future__ import annotations

import queue
import socket
import threading
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_NODE_PREFIX = "vllm-l1/"
# The owner's UMBP client brings a DRAM tier that L1 never uses.
_OWNER_DRAM_BYTES = 64 << 20


def owner_node_id(name: str, incarnation: str, endpoint: str) -> str:
    # Match results carry only the node id, so it also names the resolve endpoint.
    return f"{_NODE_PREFIX}{name}/{incarnation}@{endpoint}"


def node_endpoint(node_id: str) -> str | None:
    head, sep, endpoint = node_id.rpartition("@")
    return endpoint if sep and head.startswith(_NODE_PREFIX) else None


def _reachable(address: str, timeout_s: float = 0.5) -> bool:
    """Whether the master accepts connections; MoRI's clients are only built
    once it does, since the master may start after the engines."""
    host, _, port = address.rpartition(":")
    try:
        socket.create_connection((host, int(port)), timeout=timeout_s).close()
    except OSError:
        return False
    return True


def _master_types():
    from mori.cpp import UMBPMasterClient, UMBPTierType

    return UMBPMasterClient, UMBPTierType


class MasterLookup:
    """Reader-side matching. The client is not shared across threads."""

    def __init__(self, address: str) -> None:
        self._address = address
        self._client: Any = None
        self._hbm = _master_types()[1].HBM

    def match(self, keys: list[str]) -> dict[str, set[str]]:
        """HBM keys each L1 owner holds, by owner node id."""
        found: dict[str, set[str]] = {}
        if self._client is None:
            if not _reachable(self._address):
                return found
            self._client = _master_types()[0](self._address)
        for match in self._client.match_external_kv(keys):
            hashes = match.hashes_by_tier.get(self._hbm)
            if hashes and node_endpoint(match.node_id) is not None:
                found[match.node_id] = set(hashes)
        return found


def _owner_client(address: str, node_id: str) -> Any:
    """A distributed UMBP client registered as `node_id`.

    The master rejects reports from a node whose heartbeats stopped, and
    UMBPMasterClient cannot send any; this client's do, so a dead owner's
    blocks also expire from the index.
    """
    from mori import cpp

    endpoint = node_endpoint(node_id)
    assert endpoint is not None
    config = cpp.UMBPConfig()
    config.dram.capacity_bytes = _OWNER_DRAM_BYTES
    config.ssd.enabled = False
    master = cpp.UMBPMasterClientConfig()
    master.master_address = address
    master.node_id = node_id
    master.node_address = endpoint
    master.auto_heartbeat = True
    io_engine = cpp.UMBPIoEngineConfig()
    io_engine.host = endpoint.rpartition(":")[0]
    io_engine.port = 0
    distributed = cpp.UMBPDistributedConfig()
    distributed.master_config = master
    distributed.io_engine = io_engine
    config.distributed = distributed
    return cpp.UMBPClient(config)


class MasterPublisher:
    """Owner-side reports and revocations from one background thread.

    Changes queued within one interval collapse to each key's last state, so a
    block evicted right after it was published never reaches the master. A
    failed RPC keeps its changes for the next interval.
    """

    def __init__(self, address: str, node_id: str, interval_s: float) -> None:
        self.node_id = node_id
        self._address = address
        self._interval = interval_s
        self._queue: queue.SimpleQueue[tuple[bool, list[str]] | None] = (
            queue.SimpleQueue()
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="umbp-l1-publish"
        )
        self._thread.start()

    def publish(self, keys: list[str]) -> None:
        if keys:
            self._queue.put((True, keys))

    def revoke(self, keys: list[str]) -> None:
        if keys:
            self._queue.put((False, keys))

    def close(self) -> None:
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=5)

    def _run(self) -> None:
        hbm = _master_types()[1].HBM
        client = None
        held: set[str] = set()
        pending: dict[str, bool] = {}
        last_error = 0.0
        while True:
            deadline = time.monotonic() + self._interval
            stop = False
            while (wait := deadline - time.monotonic()) > 0:
                try:
                    item = self._queue.get(timeout=wait)
                except queue.Empty:
                    break
                if item is None:
                    stop = True
                    break
                present, keys = item
                for key in keys:
                    pending[key] = present
            try:
                if client is None:
                    if not _reachable(self._address):
                        raise ConnectionError(f"UMBP master {self._address} is down")
                    client = _owner_client(self._address, self.node_id)
                if stop or self._stop.is_set():
                    client.revoke_all_external_kv_blocks_at_tier(hbm)
                    return
                removed = [
                    k for k, present in pending.items() if not present and k in held
                ]
                added = [
                    k for k, present in pending.items() if present and k not in held
                ]
                if removed:
                    if not client.revoke_external_kv_blocks(removed, hbm):
                        raise RuntimeError("the master rejected a revocation")
                    held.difference_update(removed)
                if added:
                    if not client.report_external_kv_blocks(added, hbm):
                        raise RuntimeError("the master rejected a report")
                    held.update(added)
                pending.clear()
            except Exception as exc:
                if stop or self._stop.is_set():
                    return
                now = time.monotonic()
                if now - last_error > 60:
                    logger.warning("UMBP L1 master update failed: %s", exc)
                    last_error = now
