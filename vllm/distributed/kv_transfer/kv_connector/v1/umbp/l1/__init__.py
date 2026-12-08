# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UMBP L1: load prompt-prefix KV from other engines' HBM.

The UMBP master's external KV index (HBM tier) says which engine holds a
block; the owner resolves keys to rows; readers copy rows with one-sided
MoRI-IO RDMA reads and accept them only if the row's version tag, read after
the data, still matches (see `tags.py`).
"""

from .config import L1Config

__all__ = ["L1Config"]
