# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-to-host scatter copies on the SDMA engines through ROCr's batch copy,
as MoRI's HbmCopyEngine does (ROCm/mori#1128): no kernel, so the forward keeps
every compute unit. ROCr must run its SDMA queues back to back, which
HSA_SDMA_LINEAR_B2B=1 selects before the first HIP call; without it a batch is
slower than one hipMemcpy per fragment."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

import numpy as np
import torch

# hsa.h / hsa_ext_amd.h
_SUCCESS = 0
_INFO_BREAK = 1
_AGENT_INFO_DEVICE = 17
_DEVICE_CPU = 0
_DEVICE_GPU = 1
_AMD_AGENT_INFO_BDFID = 0xA006
_AMD_AGENT_INFO_DOMAIN = 0xA00F
_COPY_OP_VERSION = 1
_COPY_OP_LINEAR = 0
# Fragments per op: several ops in one call hang unless ROCr runs back to back,
# and are slower than separate calls when it does.
ENTRIES_PER_OP = 1024


class _CopyOp(ctypes.Structure):
    """hsa_amd_memory_copy_op_t, version 1, in its LINEAR multi-entry form."""

    _fields_ = [
        ("version", ctypes.c_uint16),
        ("type", ctypes.c_uint16),
        ("num_entries", ctypes.c_uint16),
        ("traffic_class", ctypes.c_uint16),
        ("completion_signal", ctypes.c_uint64),
        ("src_list", ctypes.c_void_p),
        ("src_agent", ctypes.c_uint64),
        ("dst_agent_list", ctypes.c_void_p),
        ("dst_list", ctypes.c_void_p),
        ("size_list", ctypes.c_void_p),
        ("reserved0", ctypes.c_uint64),
        ("wait", ctypes.c_uint64 * 4),
        ("signal", ctypes.c_uint64 * 3),
        ("reserved1", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_CopyOp) == 128


def available() -> bool:
    return os.environ.get("HSA_SDMA_LINEAR_B2B") == "1" and torch.version.hip is not None


@dataclass
class Batch:
    signals: list[int]
    # Caller-owned arrays the ops point into, alive until the copies finish.
    arrays: list[np.ndarray]


class SdmaCopier:
    """Copies from one GPU's memory into registered host memory."""

    def __init__(self, device: torch.device) -> None:
        lib = ctypes.CDLL("libhsa-runtime64.so.1", mode=ctypes.RTLD_GLOBAL)
        u64, i64, u32, ptr = ctypes.c_uint64, ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p
        callback = ctypes.CFUNCTYPE(ctypes.c_int, u64, ptr)
        for name, restype, argtypes in (
            ("hsa_init", ctypes.c_int, []),
            ("hsa_iterate_agents", ctypes.c_int, [callback, ptr]),
            ("hsa_agent_get_info", ctypes.c_int, [u64, ctypes.c_int, ptr]),
            ("hsa_signal_create", ctypes.c_int, [i64, u32, ptr, ctypes.POINTER(u64)]),
            ("hsa_signal_load_relaxed", i64, [u64]),
            ("hsa_signal_destroy", ctypes.c_int, [u64]),
            ("hsa_amd_memory_async_batch_copy", ctypes.c_int, [ptr, u32, u32, ptr]),
        ):
            function = getattr(lib, name)
            function.restype, function.argtypes = restype, argtypes
        self._lib = lib
        # Reference counted: HIP has initialised ROCr already.
        if lib.hsa_init() != _SUCCESS:
            raise RuntimeError("hsa_init failed")
        props = torch.cuda.get_device_properties(device)
        want = ((props.pci_bus_id << 8) | (props.pci_device_id << 3), props.pci_domain_id)
        found: dict[str, int] = {}

        def visit(agent: int, _: int) -> int:
            kind = ctypes.c_uint32()
            lib.hsa_agent_get_info(agent, _AGENT_INFO_DEVICE, ctypes.byref(kind))
            if kind.value == _DEVICE_CPU:
                found.setdefault("cpu", agent)
            elif kind.value == _DEVICE_GPU:
                bdf, domain = ctypes.c_uint32(), ctypes.c_uint32()
                lib.hsa_agent_get_info(agent, _AMD_AGENT_INFO_BDFID, ctypes.byref(bdf))
                lib.hsa_agent_get_info(agent, _AMD_AGENT_INFO_DOMAIN, ctypes.byref(domain))
                if (bdf.value, domain.value) == want:
                    found["gpu"] = agent
            return _SUCCESS

        visit_c = callback(visit)
        status = lib.hsa_iterate_agents(visit_c, None)
        if status not in (_SUCCESS, _INFO_BREAK) or "gpu" not in found or "cpu" not in found:
            raise RuntimeError(f"no HSA agents for {device} (found {sorted(found)})")
        self._gpu, self._cpu = found["gpu"], found["cpu"]

    def submit(self, src: np.ndarray, dst: np.ndarray, sizes: np.ndarray) -> Batch:
        """Start copying sizes[i] bytes from device address src[i] to host
        address dst[i] (uint64 arrays)."""
        batch = Batch([], [])
        lib = self._lib
        try:
            for begin in range(0, len(src), ENTRIES_PER_OP):
                end = min(begin + ENTRIES_PER_OP, len(src))
                arrays = [
                    np.ascontiguousarray(src[begin:end], dtype=np.uint64),
                    np.ascontiguousarray(dst[begin:end], dtype=np.uint64),
                    np.ascontiguousarray(sizes[begin:end], dtype=np.uint64),
                    np.full(end - begin, self._cpu, dtype=np.uint64),
                ]
                signal = ctypes.c_uint64()
                if lib.hsa_signal_create(1, 0, None, ctypes.byref(signal)) != _SUCCESS:
                    raise RuntimeError("hsa_signal_create failed")
                op = _CopyOp(
                    version=_COPY_OP_VERSION,
                    type=_COPY_OP_LINEAR,
                    num_entries=end - begin,
                    completion_signal=signal.value,
                    src_list=arrays[0].ctypes.data,
                    src_agent=self._gpu,
                    dst_agent_list=arrays[3].ctypes.data,
                    dst_list=arrays[1].ctypes.data,
                    size_list=arrays[2].ctypes.data,
                )
                status = lib.hsa_amd_memory_async_batch_copy(ctypes.byref(op), 1, 0, None)
                if status != _SUCCESS:
                    lib.hsa_signal_destroy(signal.value)
                    raise RuntimeError(f"hsa_amd_memory_async_batch_copy: status {status}")
                batch.signals.append(signal.value)
                batch.arrays.extend(arrays)
        except Exception:
            # Ops already submitted may still write; their batch is waited for.
            self.wait(batch)
            raise
        return batch

    def done(self, batch: Batch) -> bool:
        """Whether every op finished; raises if one failed. Releases the batch."""
        values = [self._lib.hsa_signal_load_relaxed(s) for s in batch.signals]
        if any(value >= 1 for value in values):
            return False
        self.release(batch)
        if any(value < 0 for value in values):
            raise RuntimeError("an SDMA batch copy failed")
        return True

    def wait(self, batch: Batch) -> None:
        while not self.done(batch):
            pass

    def release(self, batch: Batch) -> None:
        for signal in batch.signals:
            self._lib.hsa_signal_destroy(signal)
        batch.signals, batch.arrays = [], []
