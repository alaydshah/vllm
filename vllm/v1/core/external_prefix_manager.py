# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in allocation adapter using the native cache-group role registry."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.external_prefix import ExternalPrefixCoverage
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    MambaSpec,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


def configure_external_prefix_groups(
    config: KVCacheConfig, *, enable_gdn: bool = False
) -> KVCacheConfig:
    """Explicit experimental opt-in before constructing the KV cache manager.

    Returns a copy; default groups and the default manager registration are
    unchanged. Serving must not opt in until a compatible attention reader and
    worker metadata path are installed. Hybrid use requires native GDN align mode.
    """
    if not config.kv_cache_groups or any(
        group.role != KVCacheGroupRole.DEFAULT
        or group.is_eagle_group
        or group.host_resident
        for group in config.kv_cache_groups
    ):
        raise ValueError("external prefix requires default full-attention groups")
    roles = []
    for group in config.kv_cache_groups:
        spec = group.kv_cache_spec
        if type(spec) is FullAttentionSpec:
            roles.append(KVCacheGroupRole.EXTERNAL_PREFIX)
        elif (
            enable_gdn
            and isinstance(spec, MambaSpec)
            and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
            and spec.mamba_cache_mode == "align"
            and not spec.num_speculative_blocks
        ):
            roles.append(KVCacheGroupRole.EXTERNAL_PREFIX_GDN)
        else:
            raise ValueError(
                "external prefix requires full-attention or opt-in GDN align groups"
            )
    if KVCacheGroupRole.EXTERNAL_PREFIX not in roles or (
        enable_gdn and KVCacheGroupRole.EXTERNAL_PREFIX_GDN not in roles
    ):
        raise ValueError("GDN external prefix requires both attention and GDN groups")
    KVCacheSpecRegistry.register_role_manager(
        KVCacheGroupRole.EXTERNAL_PREFIX, ExternalPrefixFullAttentionManager
    )
    if enable_gdn:
        KVCacheSpecRegistry.register_role_manager(
            KVCacheGroupRole.EXTERNAL_PREFIX_GDN, ExternalPrefixGDNManager
        )
    return replace(
        config,
        kv_cache_groups=[
            replace(group, role=role)
            for group, role in zip(config.kv_cache_groups, roles)
        ],
    )


def register_external_prefix_coverage(
    manager: "KVCacheManager",
    request: Request,
    num_tokens: int,
    *,
    gdn_blocks: Mapping[int, KVCacheBlock] | None = None,
) -> None:
    """Register a caller-leased prefix across all groups before admission.

    This does not acquire a storage lease or establish readiness. The connector
    must keep its immutable entry alive and report this same external hit count.
    Before admission, retries may repeat coverage while retaining the same lease.
    Changed coverage is rejected; cancellation uses manager.free().
    """
    if (
        request.num_computed_tokens != 0
        or not 0 < num_tokens < min(request.num_tokens, manager.max_model_len)
        or manager.use_eagle
        or manager.coordinator.num_reprefillable_tokens
    ):
        raise ValueError("unsupported external prefix admission")
    groups = manager.coordinator.single_type_managers
    gdn_blocks = gdn_blocks or {}
    if not groups or set(gdn_blocks) != {
        index
        for index, group in enumerate(groups)
        if isinstance(group, ExternalPrefixGDNManager)
    }:
        raise ValueError("external prefix groups are not configured")
    pending = []
    checkpoints = []
    for index, group in enumerate(groups):
        if isinstance(group, ExternalPrefixFullAttentionManager):
            coverage = ExternalPrefixCoverage(num_tokens, group.block_size)
            group.validate_external_prefix(request.request_id, coverage)
            pending.append((group, coverage))
        elif isinstance(group, ExternalPrefixGDNManager):
            block = gdn_blocks[index]
            group.validate_checkpoint(request.request_id, num_tokens, block)
            checkpoints.append((group, block))
        else:
            raise ValueError("external prefix groups are not configured")
    # Validate every group before mutating any, including heterogeneous sizes.
    for group, coverage in pending:
        group.register_external_prefix(request.request_id, coverage)
    for group, block in checkpoints:
        group.external_checkpoints[request.request_id] = (num_tokens, block)


def withdraw_external_prefix_coverage(
    manager: "KVCacheManager", request_id: str
) -> None:
    """Withdraw a failed admission's coverage without freeing native blocks.

    A later lookup may find a native dense hit. Only pending registrations may
    be withdrawn; admitted requests must follow the native free lifecycle.
    """
    pending = []
    entries: dict[str, ExternalPrefixCoverage] | dict[str, tuple[int, KVCacheBlock]]
    for group in manager.coordinator.single_type_managers:
        if isinstance(group, ExternalPrefixFullAttentionManager):
            entries = group.external_prefixes
        elif isinstance(group, ExternalPrefixGDNManager):
            entries = group.external_checkpoints
        else:
            continue
        if request_id in entries:
            if (
                group.req_to_blocks.get(request_id)
                or request_id in group.num_cached_block
            ):
                raise ValueError("cannot withdraw admitted external coverage")
            pending.append(entries)
    for entries in pending:
        del entries[request_id]


class ExternalPrefixFullAttentionManager(FullAttentionManager):
    """Use native blocks only for the suffix of externally backed requests.

    The caller owns external storage leases and registers coverage before
    admission. Coverage stays fixed until native request bookkeeping is popped;
    GPU reader completion and external lease release remain caller duties.
    Local-hit composition, context parallelism and speculative allocation are
    deliberately unsupported for externally backed requests.
    """

    def __init__(self, kv_cache_spec: FullAttentionSpec, **kwargs) -> None:
        if type(kv_cache_spec) is not FullAttentionSpec:
            raise ValueError("external prefix requires a full-attention spec")
        super().__init__(kv_cache_spec, **kwargs)
        self.external_prefixes: dict[str, ExternalPrefixCoverage] = {}

    def register_external_prefix(
        self, request_id: str, coverage: ExternalPrefixCoverage
    ) -> None:
        """Register leased, immutable coverage before native admission."""
        self.validate_external_prefix(request_id, coverage)
        self.external_prefixes[request_id] = coverage

    def validate_external_prefix(
        self, request_id: str, coverage: ExternalPrefixCoverage
    ) -> None:
        """Validate admission without mutating request bookkeeping."""
        if self.dcp_world_size != 1 or self.pcp_world_size != 1:
            raise ValueError("external prefix does not support context parallelism")
        if coverage.block_size != self.block_size or coverage.num_tokens == 0:
            raise ValueError("external prefix requires positive group-aligned coverage")
        if request_id in self.req_to_blocks or request_id in self.num_cached_block:
            raise ValueError("external prefix must be registered before admission")
        previous = self.external_prefixes.get(request_id)
        if previous is not None and previous != coverage:
            raise ValueError("external prefix must be registered before admission")

    def _validate_external_hit(
        self, request_id: str, local_tokens: int, external_tokens: int
    ) -> None:
        if (
            local_tokens
            or external_tokens != self.external_prefixes[request_id].num_tokens
        ):
            raise ValueError("external prefix cannot compose with another cache hit")

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        coverage = self.external_prefixes.get(request_id)
        if coverage is not None:
            if new_computed_blocks or (
                request_id not in self.num_cached_block and num_local_computed_tokens
            ):
                raise ValueError(
                    "external prefix cannot compose with a local cache hit"
                )
            if num_tokens != num_tokens_main_model:
                raise ValueError(
                    "external prefix does not support speculative allocation"
                )
            num_tokens = coverage.native_num_tokens(num_tokens)
            num_tokens_main_model = num_tokens
            total_computed_tokens = coverage.native_num_tokens(total_computed_tokens)
            num_local_computed_tokens = 0
        return super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
        )

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        if request_id in self.external_prefixes:
            if new_computed_blocks:
                raise ValueError(
                    "external prefix cannot compose with a local cache hit"
                )
            self._validate_external_hit(
                request_id, num_local_computed_tokens, num_external_computed_tokens
            )
            num_external_computed_tokens = 0
        super().add_local_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        if request_id in self.external_prefixes:
            self._validate_external_hit(
                request_id, num_local_computed_tokens, num_external_computed_tokens
            )
            return
        super().allocate_external_computed_blocks(
            request_id, num_local_computed_tokens, num_external_computed_tokens
        )

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        coverage = self.external_prefixes.get(request_id)
        if coverage is not None:
            if num_tokens != num_tokens_main_model:
                raise ValueError(
                    "external prefix does not support speculative allocation"
                )
            num_tokens = coverage.native_num_tokens(num_tokens)
            num_tokens_main_model = num_tokens
        return super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model
        )

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if request.request_id in self.external_prefixes:
            # Suffix KV depends on the external representation, not just token
            # hashes. Never publish it into the ordinary exact prefix cache.
            return
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        if self.external_prefixes.keys() & self.req_to_blocks.keys():
            return 0
        return super().get_num_common_prefix_blocks(running_request_id)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        blocks = super().pop_blocks_for_free(request_id)
        self.external_prefixes.pop(request_id, None)
        return blocks


class ExternalPrefixGDNManager(MambaManager):
    """Adopt a native checkpoint through the local-hit allocation path."""

    def __init__(self, kv_cache_spec: MambaSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self.external_checkpoints: dict[str, tuple[int, KVCacheBlock]] = {}

    def validate_checkpoint(
        self, request_id: str, num_tokens: int, block: KVCacheBlock
    ) -> None:
        previous = self.external_checkpoints.get(request_id)
        if (
            not self.enable_caching
            or num_tokens <= 0
            or num_tokens % self.block_size
            or block.is_null
            or (block.block_hash is None and block.ref_cnt <= 0)
            or (
                block.block_hash is not None
                and block.block_hash_num_tokens != num_tokens
            )
            or self.req_to_blocks.get(request_id)
            or request_id in self.num_cached_block
            or (previous is not None and previous[0] != num_tokens)
        ):
            raise ValueError(
                "external GDN requires a cached checkpoint before admission"
            )

    def _checkpoint_blocks(
        self,
        request_id: str,
        blocks: Sequence[KVCacheBlock],
        local_tokens: int,
        total_tokens: int,
    ) -> Sequence[KVCacheBlock]:
        tokens, block = self.external_checkpoints[request_id]
        if blocks or local_tokens or total_tokens != tokens:
            raise ValueError("external GDN checkpoint must cover the entire prefix")
        return [self._null_block] * (tokens // self.block_size - 1) + [block]

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        if (
            request_id in self.external_checkpoints
            and request_id not in self.num_cached_block
        ):
            new_computed_blocks = self._checkpoint_blocks(
                request_id,
                new_computed_blocks,
                num_local_computed_tokens,
                total_computed_tokens,
            )
            num_local_computed_tokens = total_computed_tokens
        return super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
        )

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        if request_id in self.external_checkpoints:
            new_computed_blocks = self._checkpoint_blocks(
                request_id,
                new_computed_blocks,
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
            num_local_computed_tokens = num_external_computed_tokens
            num_external_computed_tokens = 0
        super().add_local_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        if request_id not in self.external_checkpoints:
            super().allocate_external_computed_blocks(
                request_id, num_local_computed_tokens, num_external_computed_tokens
            )

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if request.request_id not in self.external_checkpoints:
            super().cache_blocks(
                request,
                num_tokens,
                retention_interval,
                replay_boundaries=replay_boundaries,
            )
        elif num_tokens % self.block_size == 0:
            prefix, _ = self.external_checkpoints[request.request_id]
            blocks = self.req_to_blocks[request.request_id]
            index = num_tokens // self.block_size - 1
            if num_tokens > prefix and 0 <= index < len(blocks):
                block = blocks[index]
                if not block.is_null and block.block_hash is None:
                    # Export a private boundary through the existing handoff.
                    # Never hash approximate state into the exact prefix cache.
                    self._pending_boundary_state_offloads.append(
                        (request.request_id, self.kv_cache_group_id, block, num_tokens)
                    )
        # A resumed state depends on reconstructed attention history and cannot
        # be advertised as an exact native prefix hit.

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        blocks = super().pop_blocks_for_free(request_id)
        self.external_checkpoints.pop(request_id, None)
        return blocks
