# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-row version tags that make lock-free peer reads safe.

An owner engine keeps one uint64 per KV row in host shared memory. Its
scheduler writes the table; every worker registers the same pages for RDMA.

- A row's tag is set to a fresh version only after the KV it holds is fully
  written, and the row is published (resolvable, reported to the master) only
  after that.
- When the row is evicted, the scheduler zeroes its tag before returning the
  row to the block pool: the first GPU write into the reused row comes from a
  later forward pass, which the scheduler starts only after this store.
- A reader copies the rows, waits for the copy to complete, then reads their
  tags and keeps a row only if its tag still equals the version it resolved.
  A reader on the owner's host maps the table read-only and loads the tags; a
  reader elsewhere reads them over RDMA.
  The tag read is after every data read, so an unchanged tag means the data
  was read before the row was zeroed, hence before it was overwritten.

Versions are never reused within an owner incarnation and start at a random
offset, so a stale table left by a crashed engine cannot vouch for new rows.
"""

from __future__ import annotations

import contextlib
import hashlib
import mmap
import os
import secrets

import numpy as np
import torch

TAG_BYTES = 8


def tag_table_name(engine_id: str) -> str:
    # The scheduler and every worker of one engine see the same engine id.
    return f"vllm-umbp-l1-{hashlib.sha256(engine_id.encode()).hexdigest()[:24]}"


class TagTable:
    """uint64 per row in /dev/shm; 0 means the row may not be read."""

    def __init__(self, name: str, num_rows: int, *, readonly: bool = False) -> None:
        self.name = name
        self.num_rows = num_rows
        path = f"/dev/shm/{name}"
        size = num_rows * TAG_BYTES
        if readonly:
            fd = os.open(path, os.O_RDONLY)
            try:
                self._mmap = mmap.mmap(fd, size, prot=mmap.PROT_READ)
            finally:
                os.close(fd)
        else:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                os.ftruncate(fd, size)
                self._mmap = mmap.mmap(fd, size)
            finally:
                os.close(fd)
        self.array = np.frombuffer(self._mmap, dtype=np.uint64)

    def tensor(self) -> torch.Tensor:
        """The table as a host tensor over the same pages, for registration."""
        return torch.frombuffer(self._mmap, dtype=torch.int64)

    def clear_all(self) -> None:
        self.array[:] = 0

    def set(self, row: int, version: int) -> None:
        self.array[row] = version

    def clear(self, row: int) -> None:
        self.array[row] = 0

    def unlink(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(f"/dev/shm/{self.name}")


class VersionCounter:
    """Monotonic versions from a random 64-bit start, never 0."""

    def __init__(self) -> None:
        self._next = (secrets.randbits(40) << 20) | 1

    def next(self) -> int:
        version = self._next
        self._next += 1
        return version
