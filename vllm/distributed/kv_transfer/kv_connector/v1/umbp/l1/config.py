# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Settings of the UMBP connector's L1 mode."""

from __future__ import annotations

import socket
from dataclasses import dataclass
from typing import Any

ROLES = ("reader", "owner", "both")
# Matches vLLM's own stats logging interval.
STATS_LOG_INTERVAL_S = 10.0
_FIELDS = {
    "role",
    "master_address",
    "node_name",
    "rdma_host",
    "resolve_host",
    "resolve_port",
    "min_blocks",
    "publish_interval_s",
    "resolve_timeout_s",
    "xgmi",
    "wins_ties",
}


def _default_host() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


@dataclass(frozen=True)
class L1Config:
    """`kv_connector_extra_config["l1"]`; absent means L2 only."""

    role: str
    master_address: str
    node_name: str
    rdma_host: str
    resolve_host: str
    resolve_port: int = 0
    # Shorter external runs are not worth a lookup round trip and a read.
    min_blocks: int = 1
    publish_interval_s: float = 0.05
    resolve_timeout_s: float = 2.0
    # Read device memory of same-host peers over XGMI. Needs every engine to
    # see all GPUs with the same numbering and to share one PID namespace.
    xgmi: bool = False
    # Serve a hit from L1 when L2 has one as long (default: L2, the local tier).
    wins_ties: bool = False

    @property
    def reads(self) -> bool:
        return self.role in ("reader", "both")

    @property
    def owns(self) -> bool:
        return self.role in ("owner", "both")

    @classmethod
    def from_extra(cls, extra: dict[str, Any]) -> L1Config | None:
        raw = extra.get("l1")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("l1 must be an object")
        unknown = raw.keys() - _FIELDS
        if unknown:
            raise ValueError(f"unknown l1 options: {sorted(unknown)}")
        role = raw.get("role", "both")
        if role not in ROLES:
            raise ValueError(f"l1.role must be one of {ROLES}, got {role!r}")
        master = raw.get("master_address")
        if not isinstance(master, str) or ":" not in master:
            raise ValueError("l1.master_address must be 'host:port'")
        host = raw.get("rdma_host") or _default_host()
        config = cls(
            role=role,
            master_address=master,
            node_name=str(raw.get("node_name") or socket.gethostname()),
            rdma_host=host,
            resolve_host=raw.get("resolve_host") or host,
            resolve_port=int(raw.get("resolve_port", 0)),
            min_blocks=int(raw.get("min_blocks", 1)),
            publish_interval_s=float(raw.get("publish_interval_s", 0.05)),
            resolve_timeout_s=float(raw.get("resolve_timeout_s", 2.0)),
            xgmi=bool(raw.get("xgmi", False)),
            wins_ties=bool(raw.get("wins_ties", False)),
        )
        if config.min_blocks < 1:
            raise ValueError("l1.min_blocks must be positive")
        if "/" in config.node_name or "@" in config.node_name:
            raise ValueError("l1.node_name must not contain '/' or '@'")
        return config
