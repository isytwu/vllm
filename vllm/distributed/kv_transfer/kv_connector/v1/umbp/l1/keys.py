# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-independent names of KV blocks in the UMBP master's external KV index."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class L1KeyCodec:
    """`umbp:vllm:l1:v1:{namespace}:pcp..:dcp..:pp..:g{group}:{block hash hex}`.

    The namespace is UMBP's layout namespace without its foreign-KV flag (a P/D
    decode engine carries the flag, its prefill does not, and L1 shares exactly
    the blocks the prefill handed over). It fingerprints the TP size, so keys
    carry no TP rank: every rank holds its shard of a block in the same row and
    a reader's rank r reads the owner's rank r. Engines must use the same block
    hash function and seed, as UMBP's cross-engine L2 sharing already requires.
    """

    namespace: str
    pcp_rank: int = 0
    dcp_rank: int = 0
    pp_rank: int = 0

    @property
    def prefix(self) -> str:
        return (
            f"umbp:vllm:l1:v1:{self.namespace}:pcp{self.pcp_rank}:"
            f"dcp{self.dcp_rank}:pp{self.pp_rank}"
        )

    def key(self, block_hash: bytes, group_id: int) -> str:
        if not isinstance(block_hash, bytes) or not block_hash:
            raise ValueError("block_hash must be non-empty bytes")
        return f"{self.prefix}:g{group_id}:{block_hash.hex()}"
