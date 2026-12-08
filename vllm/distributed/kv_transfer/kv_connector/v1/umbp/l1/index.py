# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HBM blocks in the UMBP master's external KV index."""

from __future__ import annotations

import queue
import threading
import time

from vllm.logger import init_logger

logger = init_logger(__name__)

_NODE_PREFIX = "vllm-l1/"


def owner_node_id(name: str, incarnation: str, endpoint: str) -> str:
    # Match results carry only the node id, so it also names the resolve endpoint.
    return f"{_NODE_PREFIX}{name}/{incarnation}@{endpoint}"


def node_endpoint(node_id: str) -> str | None:
    head, sep, endpoint = node_id.rpartition("@")
    return endpoint if sep and head.startswith(_NODE_PREFIX) else None


def _master_types():
    from mori.cpp import UMBPMasterClient, UMBPTierType

    return UMBPMasterClient, UMBPTierType


class MasterLookup:
    """Reader-side matching. The client is not shared across threads."""

    def __init__(self, address: str) -> None:
        client, tier = _master_types()
        self._client = client(address)
        self._hbm = tier.HBM

    def match(self, keys: list[str]) -> dict[str, set[str]]:
        """HBM keys each L1 owner holds, by owner node id."""
        found: dict[str, set[str]] = {}
        for match in self._client.match_external_kv(keys):
            hashes = match.hashes_by_tier.get(self._hbm)
            if hashes and node_endpoint(match.node_id) is not None:
                found[match.node_id] = set(hashes)
        return found


class MasterPublisher:
    """Owner-side reports and revocations from one background thread.

    Changes queued within one interval collapse to each key's last state, so a
    block evicted right after it was published never reaches the master. A
    failed RPC keeps its changes for the next interval.
    """

    def __init__(
        self,
        address: str,
        node_id: str,
        capacity_bytes: int,
        interval_s: float,
    ) -> None:
        self.node_id = node_id
        self._address = address
        self._capacity = capacity_bytes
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
        client_type, tier = _master_types()
        client = client_type(self._address, self.node_id, self.node_id)
        hbm = tier.HBM
        registered = False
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
                if not registered:
                    client.register_self({hbm: (self._capacity, self._capacity)})
                    revoke_all = client.revoke_all_external_kv_blocks_at_tier
                    revoke_all(self.node_id, hbm)
                    registered = True
                if stop or self._stop.is_set():
                    client.revoke_all_external_kv_blocks_at_tier(self.node_id, hbm)
                    client.unregister_self()
                    return
                removed = [
                    k for k, present in pending.items() if not present and k in held
                ]
                added = [
                    k for k, present in pending.items() if present and k not in held
                ]
                if removed:
                    client.revoke_external_kv_blocks(self.node_id, removed, hbm)
                    held.difference_update(removed)
                if added:
                    client.report_external_kv_blocks(self.node_id, added, hbm)
                    held.update(added)
                pending.clear()
            except Exception as exc:
                if stop or self._stop.is_set():
                    return
                now = time.monotonic()
                if now - last_error > 60:
                    logger.warning("UMBP L1 master update failed: %s", exc)
                    last_error = now
