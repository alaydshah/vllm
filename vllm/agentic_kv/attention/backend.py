# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native packed-page attention with Forge for external prefixes."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from vllm.agentic_kv.attention.forge import DecodeWorkspace, paged_decode
from vllm.agentic_kv.attention.prefill import TiledBinding
from vllm.agentic_kv.statistics.buffers import StatisticsBuffers
from vllm.agentic_kv.statistics.forge import ForgeReductionKernel
from vllm.config.cache import CacheDType
from vllm.platforms import current_platform
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
    RocmAiterUnifiedAttentionBackend,
    RocmAiterUnifiedAttentionImpl,
    RocmAiterUnifiedAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.rocm_attn import RocmAttentionMetadata
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionImpl,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheSpec


_DenseMetadata = TritonAttentionMetadata | RocmAttentionMetadata


@dataclass
class ForgeMetadata:
    """Native batch metadata and the two contiguous attention sub-batches."""

    num_actual_tokens: int
    # One page-table row per Forge query. Slot mapping covers the native batch.
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens_cpu: torch.Tensor | None = None
    external_prefix_lengths: tuple[int, ...] | None = None
    dense_prefill: _DenseMetadata | None = None
    forge_query_lengths: tuple[int, ...] | None = None
    observation_geometry: Any = None

    @property
    def num_forge_tokens(self) -> int:
        if self.dense_prefill is None:
            return self.num_actual_tokens
        return self.num_actual_tokens - self.dense_prefill.num_actual_tokens

    @property
    def num_forge_requests(self) -> int:
        if self.forge_query_lengths is None:
            return self.num_forge_tokens
        return len(self.forge_query_lengths)


@dataclass
class ObservedRocmMetadata(RocmAttentionMetadata):
    observation_geometry: Any = None


@dataclass
class ObservedTritonMetadata(TritonAttentionMetadata):
    observation_geometry: Any = None


class ForgeMetadataBuilder(AttentionMetadataBuilder[ForgeMetadata | _DenseMetadata]):
    _research_observations: bool = False
    # Kernel replay is validated separately. Native capture/job binding is pending.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER
    _native_builder: ClassVar[
        type[TritonAttentionMetadataBuilder]
        | type[RocmAiterUnifiedAttentionMetadataBuilder]
    ] = TritonAttentionMetadataBuilder

    def __init__(
        self,
        kv_cache_spec: "KVCacheSpec",
        layer_names: list[str],
        vllm_config: "VllmConfig",
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        assert isinstance(kv_cache_spec, AttentionSpec)
        self._dense = self._native_builder(
            kv_cache_spec, layer_names, vllm_config, device
        )
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        self._research_observations = bool(
            transfer
            and transfer.kv_connector_extra_config.get("resident_save_codec")
            == "research"
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> ForgeMetadata | _DenseMetadata:
        common = common_attn_metadata
        if common_prefix_len:
            raise NotImplementedError(
                "Forge backend does not support cascade attention"
            )
        prefix_lengths = common.external_prefix_lengths
        if prefix_lengths is not None and (
            prefix_lengths.shape != (common.num_reqs,) or (prefix_lengths < 0).any()
        ):
            raise ValueError("invalid native external prefix lengths")
        if prefix_lengths is None or not prefix_lengths.any():
            result = self._dense.build(common_prefix_len, common, fast_build)
            if self._research_observations and common.is_prefilling is not None:
                from vllm.agentic_kv.research.observations import ObservationGeometry

                cls = (
                    ObservedRocmMetadata
                    if isinstance(result, RocmAttentionMetadata)
                    else ObservedTritonMetadata
                )
                result = cls(
                    **vars(result),
                    observation_geometry=ObservationGeometry.from_common(common),
                )
            return result
        if common.causal is not True:
            raise NotImplementedError(
                "Forge external-prefix attention requires causal masking"
            )
        dense_prefill = None
        block_table = common.block_table_tensor
        forge_query_lengths = None
        if common.max_query_len != 1 or common.num_reqs != common.num_actual_tokens:
            # Native v2 orders non-speculative requests by query length.
            starts = common.query_start_loc_cpu
            query_lengths = (starts[1:] - starts[:-1]).tolist()
            if (
                len(query_lengths) != common.num_reqs
                or int(starts[0]) != 0
                or int(starts[-1]) != common.num_actual_tokens
                or query_lengths[0] <= 0
                or any(a > b for a, b in zip(query_lengths, query_lengths[1:]))
            ):
                raise ValueError("Forge requires native query-length ordering")
            if common.mm_req_doc_ranges or common.rswa_prefix_lens is not None:
                raise NotImplementedError("unsupported Forge mixed prefill metadata")
            decodes, _, _, _ = split_decodes_and_prefills(common)
            last_external = int(prefix_lengths.nonzero()[0][-1])
            forge_requests = max(decodes, last_external + 1)
            forge_tokens = int(starts[forge_requests])
            block_table = block_table[:forge_requests]
            if forge_tokens != forge_requests:
                forge_query_lengths = tuple(query_lengths[:forge_requests])
                if forge_requests == 1:
                    block_table = block_table.expand(forge_tokens, -1)
                else:
                    gpu_starts = common.query_start_loc[: forge_requests + 1]
                    block_table = torch.repeat_interleave(
                        block_table,
                        gpu_starts[1:] - gpu_starts[:-1],
                        dim=0,
                        output_size=forge_tokens,
                    )
            if forge_requests < common.num_reqs:
                dense_prefill = self._build_dense_suffix(
                    common, forge_requests, forge_tokens, fast_build
                )
        geometry = None
        if self._research_observations:
            from vllm.agentic_kv.research.observations import ObservationGeometry

            geometry = ObservationGeometry.from_common(common)
        return ForgeMetadata(
            common.num_actual_tokens,
            block_table,
            common.slot_mapping,
            common.seq_lens_cpu_upper_bound,
            tuple(prefix_lengths.tolist()),
            dense_prefill,
            forge_query_lengths,
            geometry,
        )

    def _build_dense_suffix(
        self,
        common: CommonAttentionMetadata,
        row: int,
        token: int,
        fast_build: bool,
    ) -> _DenseMetadata:
        seq_lens_cpu = common.seq_lens_cpu_upper_bound
        if seq_lens_cpu is None or seq_lens_cpu.device.type != "cpu":
            raise ValueError("Forge mixed prefill requires CPU sequence lengths")
        # Rebase only the dense query offsets; native write slots and page IDs
        # stay physical. The two output slices remain in native token order.
        dense_common = CommonAttentionMetadata(
            query_start_loc=common.query_start_loc[row:] - token,
            query_start_loc_cpu=common.query_start_loc_cpu[row:] - token,
            seq_lens=common.seq_lens[row:],
            seq_lens_cpu_upper_bound=seq_lens_cpu[row:],
            num_reqs=common.num_reqs - row,
            num_actual_tokens=common.num_actual_tokens - token,
            max_query_len=common.max_query_len,
            max_seq_len=int(seq_lens_cpu[row:].max()),
            block_table_tensor=common.block_table_tensor[row:],
            slot_mapping=common.slot_mapping[token:],
        )
        return self._dense.build(0, dense_common, fast_build)


class ForgeAiterMetadataBuilder(ForgeMetadataBuilder):
    _native_builder = RocmAiterUnifiedAttentionMetadataBuilder


FORGE_DECODE_BINDINGS = "agentic_kv_forge_decode_bindings"


@dataclass(frozen=True)
class DecodeBinding:
    """Per-layer kernel inputs, not request state or ownership of a saved history.

    The worker must hold payload leases, stage consistent jobs and routes, and
    reserve workspace before binding. It must keep all buffers alive through GPU
    completion. These requirements do not activate the connector's worker role.
    """

    kernel: Any
    workspace: DecodeWorkspace
    routes: torch.Tensor
    statistics: StatisticsBuffers | None = None
    reduction: ForgeReductionKernel | None = None
    layer_index: int = 0


class _ForgeAttentionImpl(AttentionImpl):
    """Dispatch before the native implementation in the inheritance order."""

    supports_dense_mha_prefill: ClassVar[bool] = False

    binding: DecodeBinding | TiledBinding | None = None

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        result = self._forward_attention(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )
        if getattr(attn_metadata, "observation_geometry", None) is not None:
            from vllm.agentic_kv.research.observations import OBSERVATIONS
            from vllm.forward_context import get_forward_context

            collector = get_forward_context().additional_kwargs.get(OBSERVATIONS)
            if collector is not None:
                collector.capture(layer.layer_name, query, output)
        return result

    def _forward_attention(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: ForgeMetadata | _DenseMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return output.fill_(0)
        if not isinstance(attn_metadata, ForgeMetadata):
            return super().forward(  # type: ignore[safe-super]
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        binding = self.binding
        if binding is None:
            from vllm.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            if is_forward_context_available():
                bindings = get_forward_context().additional_kwargs.get(
                    FORGE_DECODE_BINDINGS, {}
                )
                binding = bindings.get(layer.layer_name)
        if binding is None:
            raise RuntimeError("Forge worker must bind a validated decode payload")
        assert isinstance(self, (TritonAttentionImpl, RocmAiterUnifiedAttentionImpl))
        if (
            self.num_heads != 24
            or self.num_kv_heads != 4
            or self.head_size != 256
            or self.scale != 0.0625
            or self.kv_cache_dtype not in ("auto", "bfloat16")
            or self.alibi_slopes is not None
            or self.sliding_window != (-1, -1)
            or self.logits_soft_cap != 0
            or self.kv_sharing_target_layer_name is not None
            or (
                isinstance(self, TritonAttentionImpl)
                and (self.use_alibi_sqrt or self.chunk_lookback != -1)
            )
            or self.sinks is not None
            or self.attn_type != AttentionType.DECODER
            or output_scale is not None
            or output_block_scale is not None
        ):
            raise NotImplementedError("unsupported Forge attention configuration")
        batch = (
            binding.batch
            if isinstance(binding, TiledBinding)
            else binding.workspace.plan.batch
        )
        if attn_metadata.num_forge_tokens != batch:
            raise ValueError("native batch does not match the bound decode plan")
        # Views only; native do_kv_cache_update already wrote the current tokens.
        key_cache, value_cache = kv_cache.transpose(1, 2).split(256, dim=-1)
        if isinstance(binding, TiledBinding):
            binding.forward(
                query[:batch],
                output[:batch],
                key_cache,
                value_cache,
                attn_metadata.block_table,
            )
        else:
            paged_decode(
                binding.kernel,
                binding.workspace,
                query[:batch].view(batch, 4, 6, 256),
                output[:batch].view(batch, 4, 6, 256),
                key_cache,
                value_cache,
                attn_metadata.block_table,
                binding.routes,
                statistics=binding.statistics,
                reduction=binding.reduction,
                layer=binding.layer_index,
            )
        if attn_metadata.dense_prefill is not None:
            dense_tokens = slice(batch, attn_metadata.num_actual_tokens)
            super().forward(  # type: ignore[safe-super]
                layer,
                query[dense_tokens],
                key[dense_tokens],
                value[dense_tokens],
                kv_cache,
                attn_metadata.dense_prefill,
                output[dense_tokens],
            )
        return output


class ForgeAttentionImpl(_ForgeAttentionImpl, TritonAttentionImpl):
    """Forge over the native Triton writer and dense reader."""


class ForgeAiterAttentionImpl(_ForgeAttentionImpl, RocmAiterUnifiedAttentionImpl):
    """Forge over the native AITER Unified writer and dense reader."""


class ForgeAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update = False
    supports_external_prefix = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @staticmethod
    def get_name() -> str:
        return AttentionBackendEnum.CUSTOM.name

    @staticmethod
    def get_impl_cls() -> type[_ForgeAttentionImpl]:
        return ForgeAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[ForgeMetadataBuilder]:
        return ForgeMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == 256

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER


class ForgeAiterAttentionBackend(ForgeAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[ForgeAiterAttentionImpl]:
        return ForgeAiterAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[ForgeAiterMetadataBuilder]:
        return ForgeAiterMetadataBuilder

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return RocmAiterUnifiedAttentionBackend.get_preferred_block_size(
            default_block_size
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return RocmAiterUnifiedAttentionBackend.supported_kv_cache_layouts()

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return RocmAiterUnifiedAttentionBackend.customize_spec(spec)


def register_forge_backend(
    dense_backend: AttentionBackendEnum = AttentionBackendEnum.TRITON_ATTN,
) -> None:
    """Explicit opt-in through the native CUSTOM registry; no import side effects."""
    backend: type[ForgeAttentionBackend]
    if dense_backend == AttentionBackendEnum.TRITON_ATTN:
        backend = ForgeAttentionBackend
    elif dense_backend == AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN:
        if not current_platform.is_rocm():
            raise ValueError("Forge AITER Unified requires ROCm")
        backend = ForgeAiterAttentionBackend
    else:
        raise ValueError(f"Forge does not support the {dense_backend.name} KV layout")
    register_backend(AttentionBackendEnum.CUSTOM, ".".join(backend.full_cls_name()))
