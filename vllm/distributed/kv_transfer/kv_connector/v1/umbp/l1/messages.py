# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Messages between L1 schedulers, their workers and other engines."""

from __future__ import annotations

from dataclasses import dataclass, field

import msgspec

# Layer regions of one KV cache group: (byte offset, row stride, page bytes).
Segments = tuple[tuple[tuple[int, int, int], ...], ...]


class Advertisement(msgspec.Struct, frozen=True):
    """One worker's MoRI-IO registrations, published by its scheduler."""

    engine: bytes
    kv_memory: bytes
    # Owners only: the version tag table every rank of the engine shares, as
    # registered memory and by its /dev/shm name for readers on the same host.
    tag_memory: bytes
    num_blocks: int
    segments: Segments
    host: str = ""
    tag_table: str = ""
    # Owners with a host pool: owner row `num_blocks + slot` is pool slot `slot`,
    # tagged at that row of the tag table.
    pool_memory: bytes = b""
    pool_segments: Segments = ()
    num_slots: int = 0


class ResolveRequest(msgspec.Struct):
    keys: list[str]
    want_owner: bool = False


class OwnerInfo(msgspec.Struct, frozen=True):
    """What a reader's workers need to read an owner engine, per TP rank."""

    node_id: str
    incarnation: str
    # msgpack-encoded Advertisement of each TP rank, in rank order.
    adverts: list[bytes]


class ResolveReply(msgspec.Struct):
    incarnation: str
    # Rows and versions of the leading published keys, stopping at the first
    # miss; rows from the owner's `num_blocks` on are its host pool slots.
    rows: list[int]
    versions: list[int]
    owner: OwnerInfo | None = None


@dataclass(frozen=True)
class L1Job:
    """Copy owner rows into local blocks for one request, then validate them."""

    request_id: str
    node_id: str
    incarnation: str
    # (cache group, owner row, local block); validated in this order.
    blocks: tuple[tuple[int, int, int], ...]
    versions: tuple[int, ...]
    # The blocks' keys: workers resolve them again right before reading, since
    # a row can be evicted or moved to the host pool after the lookup.
    keys: tuple[str, ...] = ()


@dataclass
class L1StepMetadata:
    """Scheduler-to-worker L1 state for one engine step."""

    step: int
    jobs: list[L1Job] = field(default_factory=list)
    # Owners readers are about to read for the first time, by node id.
    owners: dict[str, OwnerInfo] = field(default_factory=dict)
    # Owners: (HBM row, pool slot) copies of rows withheld from the block pool.
    writebacks: list[tuple[int, int]] = field(default_factory=list)
    # Readers: this step's compute-stream work writes some read targets (block
    # copies), so the reads wait for the stream first.
    fence: bool = False
