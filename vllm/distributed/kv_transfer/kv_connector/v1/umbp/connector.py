# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-facing shared UMBP connector."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_events import KVCacheEvent, KVConnectorKVEvents
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    PromMetric,
    PromMetricT,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

from .data import (
    BlockIdentityCodec,
    KVLayoutDescriptor,
    KVLayoutPlanner,
    RankTopology,
    UMBPConnectorMetadata,
    UMBPConnectorWorkerMetadata,
    UMBPHandshakeMetadata,
    UMBPNamespace,
    tp_replicated_group_ids,
)
from .l1.config import L1Config
from .l1.keys import L1KeyCodec
from .l1.messages import Advertisement, L1StepMetadata
from .l1.owner import L1Owner
from .l1.reader import L1Reader
from .l1.transfer import L1Transfer, pool_slot_bytes
from .runtime import UMBPRuntimeConfig, UMBPRuntimeFactory
from .scheduler import UMBPStoreConnectorScheduler
from .stats import UMBPStoreConnectorStats, UMBPStorePromMetrics
from .worker import UMBPStoreConnectorWorker

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class UMBPStoreKVEvents(KVConnectorKVEvents):
    """Ordered, deduplicated UMBP events ready for publication."""

    def __init__(self, events: list[KVCacheEvent] | None = None) -> None:
        self._events = list(dict.fromkeys(events or ()))
        self._num_workers = 1

    def add_events(self, events: list[KVCacheEvent]) -> None:
        """Merge duplicate worker reports within one engine step."""
        seen = set(self._events)
        for event in events:
            if event in seen:
                continue
            seen.add(event)
            self._events.append(event)

    def append_events(self, events: Iterable[KVCacheEvent]) -> None:
        """Append events from a later step while preserving repetitions."""
        self._events.extend(events)

    def aggregate(self) -> UMBPStoreKVEvents:
        self._num_workers = 1
        return self

    def pop_common_events(self) -> list[KVCacheEvent]:
        events = self._events
        self._events = []
        return events

    def has_events(self) -> bool:
        return bool(self._events)

    def increment_workers(self, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("count must be positive")
        self._num_workers += count

    def get_all_events(self) -> list[KVCacheEvent]:
        return list(self._events)

    def get_number_of_workers(self) -> int:
        return self._num_workers

    def clear_events(self) -> None:
        self._events.clear()
        self._num_workers = 1


class UMBPStoreConnector(KVConnectorBase_V1, SupportsHMA):
    """vLLM connector lifecycle shared by every UMBP runtime mode."""

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        # Registers the device KV cache with an RDMA engine.
        return KVCacheAccess.REGISTERS

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: KVTransferConfig) -> bool:
        # Objects are whole blocks this cache layout stored. The derived
        # namespace fingerprints every per-layer spec, and engines whose other
        # connectors may load foreign bytes derive a separate one (see
        # UMBPNamespace). An explicit key_namespace skips both, so it may hold
        # foreign bytes.
        extra = kv_transfer_config.kv_connector_extra_config
        return extra.get("key_namespace", "auto") == "auto"

    @classmethod
    def requests_sliding_window_replay(
        cls, kv_transfer_config: KVTransferConfig
    ) -> bool:
        # Opt-in: store only compressed KV (e.g. DeepSeek-V4's C4/C128 latents
        # and indexer) and rebuild the SWA cache and compressor states, which
        # would otherwise be many tiny objects, by recomputing the hit's last
        # window. The rebuilt window state is approximate, so off by default.
        extra = kv_transfer_config.kv_connector_extra_config
        return bool(extra.get("rebuild_sliding_window", False))

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._l1_config = L1Config.from_extra(extra)
        self._l2_enabled = bool(extra.get("l2", True))
        if not self._l2_enabled and self._l1_config is None:
            raise ValueError("UMBP with l2=false needs an l1 configuration")
        topology = RankTopology.from_vllm_config(vllm_config)
        self._topology = topology
        self._replicated_groups: frozenset[int] = frozenset()
        self._store_submitted = False
        self._kv_cache_events: UMBPStoreKVEvents | None = None
        self._namespace: UMBPNamespace | None = None
        self._runtime: Any = None
        self._dedup_tp_replicated = False
        self.connector_scheduler: UMBPStoreConnectorScheduler | None = None
        self.connector_worker: UMBPStoreConnectorWorker | None = None
        if self._l2_enabled:
            self._init_l2(vllm_config, role, kv_cache_config)
        self._init_l1(vllm_config, role, kv_cache_config)

    def _init_l2(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        topology = self._topology
        runtime_config = UMBPRuntimeConfig.from_vllm(
            vllm_config
        ).resolve_for_rank_count(topology.rank_count)
        if topology.pp_size > 1:
            raise NotImplementedError(
                f"{runtime_config.mode} UMBP does not support pipeline parallelism"
            )
        runtime = UMBPRuntimeFactory.build(runtime_config)
        self._runtime = runtime
        # TP-replicated KV (e.g. MLA latents) is identical on every TP rank;
        # a node-shared pool keeps one copy instead of tp_size copies.
        self._dedup_tp_replicated = getattr(
            runtime, "shares_pool_across_ranks", False
        ) and bool(runtime_config.options.get("dedup_tp_replicated_kv", True))
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = UMBPStoreConnectorScheduler(
                vllm_config, kv_cache_config, None, None, topology
            )
            namespace = UMBPNamespace.configured(vllm_config)
            if namespace is not None:
                self._bind_scheduler_namespace(namespace)
        else:
            self._namespace = UMBPNamespace.from_vllm_config(
                vllm_config, kv_cache_config
            )
            layout = KVLayoutPlanner.from_kv_cache_config(kv_cache_config)
            if self._dedup_tp_replicated:
                self._replicated_groups = tp_replicated_group_ids(
                    kv_cache_config, topology
                )
            self.connector_worker = UMBPStoreConnectorWorker(
                runtime.create_worker_handle(
                    self._namespace.value, topology, layout.describe(topology)
                ),
                layout,
                codec=self._codec(self._namespace),
                report_failed_requests=len(kv_cache_config.kv_cache_groups) > 1,
                enable_kv_cache_events=bool(
                    vllm_config.kv_events_config
                    and vllm_config.kv_events_config.enable_kv_cache_events
                ),
            )

    def _init_l1(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        self._l1_reader: L1Reader | None = None
        self._l1_owner: L1Owner | None = None
        self._l1_transfer: L1Transfer | None = None
        self._l1_namespace = ""
        self._l1_step = 0
        # Requests whose external hit comes from L1 rather than L2.
        self._l1_chosen: set[str] = set()
        self._l1_invalid: set[int] = set()
        config = self._l1_config
        if config is None:
            return
        groups = kv_cache_config.kv_cache_groups
        if len(groups) != 1:
            raise NotImplementedError("UMBP L1 supports one KV cache group")
        # Other managers move cached hashes between blocks (copy-on-write)
        # without uncaching the source, which a published row cannot survive.
        if not issubclass(groups[0].manager_config.manager_cls, FullAttentionManager):
            raise NotImplementedError("UMBP L1 supports full-attention KV only")
        if self._topology.pp_size > 1:
            raise NotImplementedError("UMBP L1 does not support pipeline parallelism")
        block_size = groups[0].block_size
        if kv_cache_config.hash_block_size not in (None, block_size):
            raise NotImplementedError("UMBP L1 needs hash blocks equal to KV blocks")
        assert vllm_config.kv_transfer_config is not None
        engine_id = vllm_config.kv_transfer_config.engine_id
        assert engine_id is not None
        if role == KVConnectorRole.SCHEDULER:
            if config.reads:
                self._l1_reader = L1Reader(config, block_size, group_id=0)
            if config.owns:
                self._l1_owner = L1Owner(
                    config,
                    engine_id,
                    kv_cache_config.num_blocks,
                    config.pool_slots(
                        pool_slot_bytes(kv_cache_config), self._topology.tp_size
                    ),
                )
        else:
            self._l1_namespace = UMBPNamespace.from_vllm_config(
                vllm_config, kv_cache_config, include_foreign=False
            ).value
            logger.info(
                "UMBP L1 %s, rank %d: namespace %s",
                config.role,
                self._topology.tp_rank,
                self._l1_namespace,
            )
            self._l1_transfer = L1Transfer(
                config,
                kv_cache_config,
                engine_id,
                self._topology.tp_rank,
                self._topology.tp_size,
            )

    def _codec(self, namespace: UMBPNamespace) -> BlockIdentityCodec:
        topology = self._topology
        return BlockIdentityCodec(
            namespace=namespace,
            tp_rank=topology.tp_rank,
            pp_rank=topology.pp_rank,
            pcp_rank=topology.pcp_rank,
            dcp_rank=topology.dcp_rank,
            replicated_groups=self._replicated_groups,
        )

    def _bind_scheduler_namespace(self, namespace: UMBPNamespace) -> None:
        assert self.connector_scheduler is not None
        self._namespace = namespace
        # Only workers see per-layer specs, so only they plan byte ranges.
        layout = KVLayoutDescriptor(regions=(), topology=self._topology)
        self.connector_scheduler.bind_namespace(
            self._runtime.create_scheduler_handle(
                namespace.value, self._topology, layout
            ),
            self._codec(namespace),
        )

    def get_handshake_metadata(self) -> UMBPHandshakeMetadata | None:
        if self.connector_worker is None and self._l1_transfer is None:
            return None
        if self.connector_worker is not None and self._namespace is None:
            return None
        return UMBPHandshakeMetadata(
            self._namespace.value if self._namespace is not None else "",
            tuple(sorted(self._replicated_groups)),
            self._l1_namespace,
            self._l1_transfer.advertisement if self._l1_transfer is not None else b"",
        )

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        if self.connector_scheduler is not None:
            self._set_l2_handshake(metadata)
        if self._l1_reader is not None or self._l1_owner is not None:
            self._set_l1_handshake(metadata)

    def _set_l2_handshake(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        assert self.connector_scheduler is not None
        reports = [
            report
            for report in metadata.values()
            if isinstance(report, UMBPHandshakeMetadata)
        ]
        # Only workers see per-layer specs, so the scheduler adopts their
        # replicated groups even when the namespace is configured.
        replicated = {report.replicated_groups for report in reports}
        if len(replicated) > 1:
            raise ValueError(
                "UMBP workers must report the same replicated groups, got "
                f"{sorted(replicated)}"
            )
        self._replicated_groups = frozenset(replicated.pop() if replicated else ())
        if self._namespace is not None:
            if self.connector_scheduler.codec is not None:
                self.connector_scheduler.codec = self._codec(self._namespace)
            return
        # Reports are keyed by worker rank, but ranks may share a key (PCP
        # without DCP), so require agreement rather than one per rank.
        namespaces = {report.namespace for report in reports}
        if len(namespaces) != 1:
            raise ValueError(
                "UMBP workers must report exactly one namespace, got "
                f"{sorted(namespaces)}"
            )
        self._bind_scheduler_namespace(UMBPNamespace(namespaces.pop()))

    def _set_l1_handshake(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        reports = [
            report
            for _, report in sorted(metadata.items())
            if isinstance(report, UMBPHandshakeMetadata)
        ]
        namespaces = {report.l1_namespace for report in reports}
        if len(namespaces) != 1 or "" in namespaces:
            raise ValueError(
                f"UMBP L1 workers must report one namespace, got {namespaces}"
            )
        topology = self._topology
        codec = L1KeyCodec(
            namespaces.pop(), topology.pcp_rank, topology.dcp_rank, topology.pp_rank
        )
        if self._l1_reader is not None:
            self._l1_reader.bind(codec)
        if self._l1_owner is not None:
            adverts = [report.l1_advertisement for report in reports]
            if len(adverts) != topology.tp_size or not all(adverts):
                raise ValueError("UMBP L1 owner needs every TP rank's registration")
            slots = {
                msgspec.msgpack.decode(advert, type=Advertisement).num_slots
                for advert in adverts
            }
            if slots != {self._l1_owner.num_slots}:
                raise ValueError(
                    f"UMBP L1 owner has {self._l1_owner.num_slots} pool slots, "
                    f"its workers {sorted(slots)}"
                )
            self._l1_owner.bind(codec, adverts)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self.connector_scheduler is not None:
            l2_tokens, l2_async = self.connector_scheduler.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        else:
            l2_tokens, l2_async = 0, False
        if self._l1_reader is None:
            return l2_tokens, l2_async
        l1_tokens = self._l1_reader.lookup(request, num_computed_tokens)
        if l2_tokens is None or l1_tokens is None:
            return None, False
        assert self._l1_config is not None
        if l1_tokens > l2_tokens or (
            self._l1_config.wins_ties and l1_tokens == l2_tokens > 0
        ):
            self._l1_chosen.add(request.request_id)
            return l1_tokens, True
        # The plan stays until allocation: the request may be asked again.
        self._l1_chosen.discard(request.request_id)
        return l2_tokens, l2_async

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        from_l1 = request.request_id in self._l1_chosen and num_external_tokens > 0
        self._l1_chosen.discard(request.request_id)
        if self.connector_scheduler is not None:
            # L2 still tracks the request's blocks to store them; it loads
            # nothing, and skips the blocks its own hit found in the pool.
            if from_l1:
                self.connector_scheduler.keep_hit_as_residency(request)
            self.connector_scheduler.update_state_after_alloc(
                request, blocks, 0 if from_l1 else num_external_tokens
            )
        if self._l1_reader is None:
            return
        if from_l1:
            block_ids = blocks.get_block_ids()[0]
            if not self._l1_reader.allocated(
                request, list(block_ids), num_external_tokens
            ):
                raise RuntimeError(
                    f"UMBP L1 lost the plan for request {request.request_id}"
                )
        else:
            self._l1_reader.discard(request.request_id)

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.bind_gpu_block_pool(gpu_block_pool)
        if self._l1_owner is not None:
            if gpu_block_pool.lease_guard is not None:
                raise RuntimeError("the GPU block pool already has a lease guard")
            self._l1_owner.bind_block_pool(gpu_block_pool)
            gpu_block_pool.lease_guard = self._l1_owner

    def bind_kv_cache_manager(self, kv_cache_manager: Any) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if self.connector_scheduler is None:
            return

        def local_cache_hit(group_id: int, block_hash: bytes) -> bool:
            manager = kv_cache_manager.coordinator.single_type_managers[group_id]
            return bool(manager.block_pool.get_cached_block(block_hash, [group_id]))

        self.connector_scheduler.bind_local_cache_lookup(local_cache_hit)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        if self.connector_scheduler is not None:
            meta = self.connector_scheduler.build_connector_meta(scheduler_output)
        else:
            meta = UMBPConnectorMetadata()
        if self._l1_config is not None:
            step = self._l1_step
            self._l1_step += 1
            l1 = L1StepMetadata(step)
            if self._l1_reader is not None:
                for request_id in scheduler_output.finished_req_ids:
                    self._l1_reader.finished(request_id)
                l1.jobs, l1.owners = self._l1_reader.take()
                if l1.jobs:
                    l1.fence = self._keep_stream_off_l1_targets(scheduler_output, l1)
            if self._l1_owner is not None:
                l1.writebacks = self._l1_owner.end_schedule(step)
            meta.l1 = l1
        return meta

    @staticmethod
    def _keep_stream_off_l1_targets(
        scheduler_output: SchedulerOutput, l1: L1StepMetadata
    ) -> bool:
        """Whether this step's compute-stream work still writes a block an L1
        read writes, after dropping the read targets from block zeroing: a read
        writes every byte of its targets, and a failed one is recomputed whole.
        Blocks allocated now carry no writes from earlier steps (as MoRIIO's
        reads rely on), so otherwise reads need not wait for the stream."""
        targets = {target for job in l1.jobs for _, _, target in job.blocks}
        zeroed = scheduler_output.new_block_ids_to_zero
        if zeroed:
            scheduler_output.new_block_ids_to_zero = [
                block for block in zeroed if block not in targets
            ] or None
        copied = {
            copy.dst_block_id for copy in scheduler_output.kv_cache_block_copies or ()
        }
        return not copied.isdisjoint(targets)

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._l1_chosen.discard(request.request_id)
        if self._l1_reader is not None:
            self._l1_reader.finished(request.request_id)
        if self.connector_scheduler is None:
            return False, None
        return self.connector_scheduler.request_finished(request, block_ids)

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        if self.connector_scheduler is None:
            return False
        return self.connector_scheduler.register_finished_partial_tail(
            request, block_ids, partial_tail_offloads
        )

    def update_connector_output(self, connector_output: Any) -> None:
        if self._l1_owner is not None:
            metadata = connector_output.kv_connector_worker_meta
            if (
                isinstance(metadata, UMBPConnectorWorkerMetadata)
                and metadata.l1_step >= 0
            ):
                self._l1_owner.step_done(metadata.l1_step)
                self._l1_owner.copied(metadata.l1_copied)
        if self.connector_scheduler is None:
            return
        events = connector_output.kv_cache_events
        if isinstance(events, UMBPStoreKVEvents):
            worker_events = events.get_all_events()
            invalidate = getattr(self.connector_scheduler, "invalidate_kv_events", None)
            if invalidate is not None:
                invalidate(worker_events)
            if self._kv_cache_events is None:
                self._kv_cache_events = events
            else:
                self._kv_cache_events.append_events(worker_events)
        self.connector_scheduler.update_connector_output(connector_output)
        scheduler_events = self.connector_scheduler.take_events()
        if scheduler_events:
            if self._kv_cache_events is None:
                self._kv_cache_events = UMBPStoreKVEvents(scheduler_events)
            else:
                self._kv_cache_events.append_events(scheduler_events)

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self._kv_cache_events is None:
            return
        yield from self._kv_cache_events.pop_common_events()
        if not self._kv_cache_events.has_events():
            self._kv_cache_events = None

    def has_pending_push_work(self) -> bool:
        if self.connector_scheduler is None:
            return False
        return self.connector_scheduler.has_pending_push_work()

    def reset_cache(self) -> bool | None:
        if self.connector_scheduler is None:
            return None
        return self.connector_scheduler.reset_store()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self.connector_worker is not None:
            self.connector_worker.register_kv_caches(kv_caches)
        if self._l1_transfer is not None:
            self._l1_transfer.register(kv_caches)

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        self._store_submitted = False

    def clear_connector_metadata(self) -> None:
        # No-forward steps skip the model runner's wait_for_save hook.
        if self.connector_worker is not None and self.has_connector_metadata():
            self.wait_for_save()
        super().clear_connector_metadata()

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        if self.connector_worker is None:
            return
        assert isinstance(kv_connector_metadata, UMBPConnectorMetadata)
        self.connector_worker.handle_preemptions(kv_connector_metadata)

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        del kwargs
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UMBPConnectorMetadata)
        if self.connector_worker is not None:
            self.connector_worker.start_load_kv(forward_context, metadata)
        if self._l1_transfer is not None and metadata.l1 is not None:
            self._l1_transfer.submit(metadata.l1)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self.connector_worker is not None:
            self.connector_worker.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        # Stores are submitted once per step, from wait_for_save.
        return

    def wait_for_save(self) -> None:
        if self._store_submitted or self.connector_worker is None:
            return
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, UMBPConnectorMetadata)
        self.connector_worker.enqueue_stores(metadata)
        self.connector_worker.wait_for_save()
        self._store_submitted = True

    def _take_l1_results(self) -> set[str]:
        if self._l1_transfer is None:
            return set()
        finished, invalid = self._l1_transfer.take_results()
        # Reported with this step's finished receives, never after them.
        self._l1_invalid |= invalid
        return finished

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        sending, recving = (
            self.connector_worker.get_finished(finished_req_ids)
            if self.connector_worker is not None
            else (None, None)
        )
        l1_finished = self._take_l1_results()
        if l1_finished:
            recving = set(recving or ()) | l1_finished
        return sending, recving

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        finished_sending, finished_recving = self.get_finished(finished_req_ids)
        return KVConnectorTransferResults(
            finished_sending=set(finished_sending or ()),
            finished_recving=set(finished_recving or ()),
            failed_recving=(
                self.connector_worker.get_failed_recving()
                if self.connector_worker is not None
                else set()
            ),
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        invalid = (
            self.connector_worker.get_block_ids_with_load_errors()
            if self.connector_worker is not None
            else set()
        )
        if self._l1_invalid:
            invalid = set(invalid) | self._l1_invalid
            self._l1_invalid = set()
        return invalid

    def build_connector_worker_meta(self) -> UMBPConnectorWorkerMetadata:
        meta = (
            self.connector_worker.build_connector_worker_meta()
            if self.connector_worker is not None
            else UMBPConnectorWorkerMetadata()
        )
        if self._l1_transfer is not None:
            meta.l1_step = self._l1_transfer.last_step
            meta.l1_copied = self._l1_transfer.copied_step()
        return meta

    def get_kv_connector_stats(self) -> UMBPStoreConnectorStats | None:
        stats = (
            self.connector_worker.get_kv_connector_stats()
            if self.connector_worker is not None
            else None
        )
        l1 = self._l1_transfer.take_stats() if self._l1_transfer is not None else None
        if l1 is None:
            return stats
        return l1 if stats is None else stats.aggregate(l1)

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> UMBPStoreConnectorStats | None:
        return UMBPStoreConnectorStats(data=data or {})

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> UMBPStorePromMetrics:
        return UMBPStorePromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )

    def get_kv_connector_kv_cache_events(self) -> UMBPStoreKVEvents | None:
        if self.connector_worker is None:
            return None
        events = self.connector_worker.get_kv_events()
        if not self.connector_worker.enable_kv_cache_events:
            return None
        # An empty container still counts this worker toward the quorum.
        return UMBPStoreKVEvents(events)

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.close()
        if self.connector_worker is not None:
            self.connector_worker.close()
        for part in (self._l1_reader, self._l1_owner, self._l1_transfer):
            if part is not None:
                part.close()
