# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import FrozenInstanceError, replace
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.agentic_kv.connector import (
    AgenticKVConnector,
    AgenticKVMetadata,
    AgenticKVReady,
)
from vllm.agentic_kv.history import HistoryDescriptor, HistoryKey, SavedHistory
from vllm.config import KVTransferConfig, ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.external_prefix_manager import (
    configure_external_prefix_groups,
    withdraw_external_prefix_coverage,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


def _budget_config(**extra):
    model = SimpleNamespace(
        max_model_len=65536,
        multimodal_config=None,
        get_num_layers_by_block_type=lambda *_: 16,
    )
    return SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=21 << 30),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=832),
        kv_transfer_config=KVTransferConfig(
            kv_connector="AgenticKVConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "experimental_startup": True,
                "bank_memory_bytes": 15 << 30,
                "resident_prefill_max_queries": 65536,
                **extra,
            },
        ),
    )


def test_bank_budget_derives_history_after_workspace_and_rejects_overcommit():
    from vllm.agentic_kv.memory import bank_memory_plan

    plan = bank_memory_plan(_budget_config(resident_tiled_prefill=False))
    assert plan.history_bytes + plan.workspace_bytes == 15 << 30
    assert plan.capacity.queries == 832
    plan.validate_layout(16, 832)
    with pytest.raises(ValueError, match="geometry"):
        plan.validate_layout(16, 4096)
    large_bank = bank_memory_plan(_budget_config(resident_bank_max_anchors=4096))
    with pytest.raises(ValueError, match="geometry"):
        large_bank.validate_layout(16, 832)
    with pytest.raises(ValueError, match="history bytes"):
        bank_memory_plan(
            _budget_config(history_capacity_bytes=4 << 30, resident_tiled_prefill=False)
        )
    with pytest.raises(ValueError, match="encoder backend"):
        bank_memory_plan(
            _budget_config(
                resident_save_codec="research", research_encoder_backend="unknown"
            )
        )


@pytest.mark.parametrize("reservation", [None, True, -1, 21 << 30])
def test_invalid_bank_reservation_fails_at_startup(reservation):
    from vllm.agentic_kv.memory import bank_memory_plan

    with pytest.raises(ValueError, match="bank_memory_bytes"):
        bank_memory_plan(_budget_config(bank_memory_bytes=reservation))


def test_native_memory_sizing_subtracts_once_without_mutating_user_budget(monkeypatch):
    from vllm.v1.worker import gpu_worker

    config = _budget_config()
    worker = SimpleNamespace(
        vllm_config=config,
        cache_config=config.cache_config,
        model_config=config.model_config,
        parallel_config=config.parallel_config,
        init_snapshot=SimpleNamespace(free_memory=288 << 30),
        model_runner=SimpleNamespace(profile_run=Mock()),
    )
    worker._reserve_kv_cache_memory = lambda available: (
        gpu_worker.Worker._reserve_kv_cache_memory(worker, available)
    )
    monkeypatch.setattr(gpu_worker, "maybe_apply_startup_plan", lambda _: None)
    for _ in range(2):
        assert gpu_worker.Worker.determine_available_memory(worker) == 6 << 30
        assert config.cache_config.kv_cache_memory_bytes == 21 << 30
    config.kv_transfer_config = None
    assert gpu_worker.Worker.determine_available_memory(worker) == 21 << 30


@pytest.fixture
def setup():
    init_none_hash(sha256)

    def create(
        num_blocks=12,
        *,
        forge=False,
        block_size=16,
        max_num_seqs=1,
        prefill_queries=1,
        save_tokens=0,
        gdn=False,
        retain_gdn=False,
    ):
        heads, size, dtype = (
            (4, 256, torch.bfloat16) if forge else (1, 1, torch.float32)
        )
        groups = [
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size, num_kv_heads=heads, head_size=size, dtype=dtype
                ),
            )
        ]
        if gdn:
            groups.append(
                KVCacheGroupSpec(
                    ["gdn"],
                    MambaSpec(
                        block_size,
                        shapes=((3, 48), (1, 16, 16)),
                        dtypes=(torch.bfloat16, torch.float32),
                        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
                        mamba_cache_mode="align",
                    ),
                )
            )
        cache = configure_external_prefix_groups(
            KVCacheConfig(num_blocks, [], groups), enable_gdn=gdn
        )
        config = SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector="AgenticKVConnector",
                kv_role="kv_both",
                kv_connector_module_path=(
                    "vllm.distributed.kv_transfer.kv_connector.v1.agentic_kv_connector"
                ),
                kv_connector_extra_config={
                    "history_namespace": "test-engine",
                    "history_capacity_bytes": 16_000 if forge else 300,
                    "history_max_entries": 3,
                    "experimental_resident_decode": forge,
                    "resident_prefill_max_queries": prefill_queries,
                    "resident_save_max_tokens": save_tokens,
                    "resident_save_candidate_bytes": 13_000 if save_tokens else 0,
                    "resident_gdn_max_checkpoints": int(gdn),
                    "resident_retain_gdn_checkpoints": retain_gdn,
                },
            ),
            use_v2_model_runner=True,
            speculative_config=None,
            parallel_config=ParallelConfig(),
            scheduler_config=SimpleNamespace(
                disable_hybrid_kv_cache_manager=False,
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=128,
            ),
            model_config=SimpleNamespace(max_model_len=256),
            max_concurrent_batches=2,
        )
        connector = KVConnectorFactory.create_connector(
            config, KVConnectorRole.SCHEDULER, cache
        )
        assert isinstance(connector, AgenticKVConnector)
        manager = KVCacheManager(
            cache, 256, block_size, block_size, enable_caching=True, log_stats=forge
        )
        connector.bind_kv_cache_manager(manager)
        return connector, manager, config, cache

    return create


def request(name="A", tokens=None, *, block_size=16):
    return Request(
        name,
        list(range(81)) if tokens is None else tokens,
        SamplingParams(),
        None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def publish(connector, req, name="saved"):
    history = SavedHistory(
        name,
        64,
        16,
        "bank7",
        100,
        object(),
        HistoryKey("test-engine", 16, 64, req.block_hashes[3]),
    )
    assert connector.history_store.reserve(name, 100)
    connector.history_store.publish(name, history)
    return history


def metadata(connector, manager, req):
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData.from_request(req, manager.get_block_ids(req.request_id))
    ]
    return connector.build_connector_meta(output)


def test_real_factory_keeps_worker_serving_gated(setup):
    _, _, config, cache = setup()
    with pytest.raises(NotImplementedError, match="reader"):
        KVConnectorFactory.create_connector(config, KVConnectorRole.WORKER, cache)


@pytest.mark.parametrize("research", [False, True])
@pytest.mark.parametrize("gdn", [False, True])
def test_native_return_research_keeps_published_correction_choices(
    setup, research, gdn
):
    """Dense returns must not silently replace immutable rows via full encoding."""
    connector, manager, config, _ = setup(
        48, forge=True, save_tokens=96, gdn=gdn, retain_gdn=gdn
    )
    if research:
        config.kv_transfer_config.kv_connector_extra_config["resident_save_codec"] = (
            "research"
        )
    req = request("native-return")
    old = publish(connector, req)
    for position in range(0, 80, 16):
        req.num_computed_tokens = position
        manager.new_step_starts()
        assert manager.allocate_slots(req, 16) is not None
        if gdn:
            connector._gdn.capture(
                req.request_id, manager.take_boundary_state_offloads()[req.request_id]
            )
    req.num_computed_tokens = 80
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    blocks = manager.get_block_ids(req.request_id)
    assert connector.request_finished_all_groups(req, blocks) == (not research, None)
    if research:
        assert connector._pending_save is None
        assert connector.history_store.reserved_bytes == 0
        assert not connector._admissions and not connector._awaiting_completion
    else:
        assert connector._pending_save.base_history is None
        connector.update_connector_output(
            KVConnectorOutput(finished_sending={req.request_id})
        )
    manager.free(req)
    assert all(
        manager.block_pool.blocks[block].ref_cnt == 0
        for group in blocks
        for block in group
        if block != manager.block_pool.null_block.block_id
    )
    if gdn:
        assert req.request_id not in connector._gdn.captured
    # The temporary finish-time lookup must not leave a reader hold behind.
    assert connector.history_store.evict(old.entry_id) is old
    assert connector.history_store.disposable() == (old,)


def test_pending_save_is_a_miss_without_waiting(setup):
    connector, _, _, _ = setup()
    assert connector.history_store.reserve("pending", 100)
    assert connector.get_num_new_matched_tokens(request(), 0) == (0, False)


def test_save_admission_receipts_preserve_busy_hold_and_completion(setup):
    """Observability must neither queue another save nor extend the native hold."""
    connector, manager, _, _ = setup(24, forge=True, save_tokens=32)

    def finish(name):
        req = request(name, list(range(35)))
        manager.new_step_starts()
        assert manager.allocate_slots(req, 35) is not None
        req.num_computed_tokens = 35
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return req, connector.request_finished_all_groups(
            req, manager.get_block_ids(name)
        )

    first, result = finish("first")
    assert result == (True, None)
    pending = connector._pending_save
    reserved = connector.history_store.reserved_bytes
    second, result = finish("second")
    assert result == (False, None)
    assert connector.save_admission_counts == {"accepted": 1, "busy": 1}
    assert connector._pending_save is pending
    assert connector.history_store.reserved_bytes == reserved
    connector.update_connector_output(KVConnectorOutput(finished_sending={"first"}))
    assert connector._pending_save is None
    assert connector._pending_save_started is None
    assert connector.history_store.reserved_bytes == 0
    manager.free(first)
    manager.free(second)
    third, result = finish("third")
    assert result == (True, None)
    assert connector.save_admission_counts == {"accepted": 2, "busy": 1}
    connector.update_connector_output(KVConnectorOutput(finished_sending={"third"}))
    manager.free(third)


def test_hybrid_checkpoint_is_reclaimable_after_save_and_rechecked_on_retry(setup):
    admission, manager, _, _ = setup(
        12,
        forge=True,
        gdn=True,
        save_tokens=32,
        prefill_queries=4,
    )
    gdn = admission._gdn
    pool = manager.block_pool
    source = request("source", list(range(35)))
    competing = request("competing", [203] * 35)

    def allocate_and_capture(req):
        manager.new_step_starts()
        assert manager.allocate_slots(req, 16) is not None
        offers = manager.take_boundary_state_offloads()[req.request_id]
        gdn.capture(req.request_id, offers)

    allocate_and_capture(source)
    older = gdn.captured["source"].blocks[1]
    allocate_and_capture(competing)
    assert set(gdn.captured) == {"source"}
    manager.free(competing)
    source.num_computed_tokens = 16
    allocate_and_capture(source)
    newest = gdn.captured["source"].blocks[1]
    assert newest is not older and older.ref_cnt == 1 and newest.ref_cnt == 2

    page_ids = manager.get_block_ids("source")
    source.num_computed_tokens = 32
    source.status = RequestStatus.FINISHED_LENGTH_CAPPED
    assert admission.request_finished_all_groups(source, page_ids) == (True, None)
    descriptor = admission._pending_save.descriptor
    assert descriptor.key.prefix_tokens == 32
    admission.update_connector_output(
        KVConnectorOutput(
            finished_sending={"source"},
            kv_connector_worker_meta=AgenticKVReady(((descriptor, 100),)),
        )
    )
    manager.free(source)
    assert newest.ref_cnt == 0 and older.ref_cnt == 0
    assert newest in pool.free_block_queue.get_all_free_blocks()
    pool.evict_blocks(set(page_ids[0]))

    # Native capacity failure can be retried using the same connector lease.
    manager.new_step_starts()
    held = [b for b in pool.free_block_queue.get_all_free_blocks() if b is not newest]
    pool.touch(held)
    resumed = request("resumed", list(range(35)))
    assert admission.get_num_new_matched_tokens(resumed, 0) == (32, False)
    assert manager.allocate_slots(resumed, 3, num_external_computed_tokens=32) is None
    assert newest.ref_cnt == 0
    pool.free_blocks(held)
    assert admission.get_num_new_matched_tokens(resumed, 0) == (32, False)
    assert (
        manager.allocate_slots(resumed, 3, num_external_computed_tokens=32) is not None
    )
    dense_tail, gdn_row = manager.get_block_ids("resumed")
    assert len(dense_tail) == 1
    assert gdn_row[:2] == [pool.null_block.block_id, newest.block_id]
    assert len(gdn_row) == 3 and newest.ref_cnt == 1
    manager.free(resumed)
    assert newest.ref_cnt == 0

    pending = request("pending", list(range(35)))
    assert admission.get_num_new_matched_tokens(pending, 0) == (32, False)
    pool.evict_blocks({newest.block_id})
    assert admission.get_num_new_matched_tokens(pending, 0) == (0, False)
    assert "pending" not in admission._admissions
    assert manager.allocate_slots(pending, 16) is not None
    admission.shutdown()
    assert newest.ref_cnt == 0


def test_retained_checkpoint_replacement_waits_for_readers_and_worker_disposal(setup):
    connector, manager, _, _ = setup(
        20,
        forge=True,
        gdn=True,
        retain_gdn=True,
        save_tokens=48,
        prefill_queries=4,
    )
    gdn = connector._gdn

    def save(name, count):
        req = request(name, list(range(count + 3)))
        for position in range(0, count, 16):
            req.num_computed_tokens = position
            manager.new_step_starts()
            assert manager.allocate_slots(req, 16) is not None
            gdn.capture(name, manager.take_boundary_state_offloads()[name])
        req.num_computed_tokens = count
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        assert connector.request_finished_all_groups(req, manager.get_block_ids(name))[
            0
        ]
        descriptor = connector._pending_save.descriptor
        checkpoint = gdn.captured[name]
        connector.update_connector_output(
            KVConnectorOutput(
                finished_sending={name},
                kv_connector_worker_meta=AgenticKVReady(((descriptor, 100),)),
            )
        )
        manager.free(req)
        return descriptor, checkpoint

    old, old_checkpoint = save("first", 32)
    block = old_checkpoint.blocks[1]
    assert block.ref_cnt == 1
    assert block not in manager.block_pool.free_block_queue.get_all_free_blocks()
    reader = connector.history_store.acquire("reader", old.entry_id)
    new, new_checkpoint = save("second", 48)
    assert old.entry_id in gdn.published and new.entry_id in gdn.published
    assert block.ref_cnt == new_checkpoint.blocks[1].ref_cnt == 1
    assert connector.history_store.acquire("late", old.entry_id) is None
    assert (
        connector.build_connector_meta(SchedulerOutput.make_empty()).retired_histories
        == ()
    )
    connector.history_store.release(reader)
    metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
    assert metadata.retired_histories == (old,)
    # Retention is released only after worker disposal acknowledges GPU safety.
    assert block.ref_cnt == 1 and connector.history_store.resident_bytes == 200
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=AgenticKVReady((), disposed=(old,)),
        )
    )
    assert block.ref_cnt == 0 and connector.history_store.resident_bytes == 100
    connector.shutdown()
    assert new_checkpoint.blocks[1].ref_cnt == 0


def test_retention_budget_rejects_pins_that_consume_native_admission_headroom(setup):
    from vllm.agentic_kv.gdn import ResidentGDN

    _, manager, _, _ = setup(20, forge=True, gdn=True, save_tokens=32)
    with pytest.raises(ValueError, match="headroom"):
        ResidentGDN(
            manager.block_pool,
            (1,),
            4,
            16,
            48,
            published_capacity=5,
            native_headroom=11,
        )


def test_failed_native_admission_retries_same_lease_and_defers_release(setup):
    connector, manager, _, _ = setup(3)
    req = request()
    history = publish(connector, req)
    blocker = request("blocker", [999] * 16)
    assert manager.allocate_slots(blocker, 16) is not None
    assert connector.get_num_new_matched_tokens(req, 0) == (64, False)
    assert manager.allocate_slots(req, 17, num_external_computed_tokens=64) is None
    assert connector.build_connector_meta(SchedulerOutput.make_empty()).histories == {}
    publish(connector, req, "newer")
    assert connector.get_num_new_matched_tokens(req, 0) == (64, False)
    assert connector.history_store.evict("saved") is None
    assert connector.history_store.evict("newer") is not None
    manager.free(blocker)
    blocks = manager.allocate_slots(req, 17, num_external_computed_tokens=64)
    assert blocks is not None and len(blocks.blocks[0]) == 2
    connector.update_state_after_alloc(req, blocks, 64)
    with pytest.raises(ValueError, match="admitted"):
        withdraw_external_prefix_coverage(manager, req.request_id)
    assert metadata(connector, manager, req).get_external_prefix_lengths() == {"A": 64}
    with pytest.raises(ValueError, match="unexpected"):
        connector.update_connector_output(KVConnectorOutput(finished_sending={"A"}))
    assert connector.history_store.evict("saved") is None
    assert connector.request_finished(req, blocks.get_block_ids()[0]) == (True, None)
    assert connector.history_store.evict("saved") is None
    connector.update_connector_output(KVConnectorOutput(finished_sending={"A"}))
    manager.free(req)  # Native scheduler does this after consuming completion.
    assert connector.history_store.evict("saved") is history
    assert manager.block_pool.get_num_free_blocks() == 2


@pytest.mark.parametrize("allocated", [False, True])
def test_pending_cancellation_releases_without_worker_ack(setup, allocated):
    connector, manager, _, _ = setup()
    req = request()
    history = publish(connector, req)
    connector.get_num_new_matched_tokens(req, 0)
    if allocated:
        blocks = manager.allocate_slots(req, 17, num_external_computed_tokens=64)
        connector.update_state_after_alloc(req, blocks, 64)
    assert connector.request_finished(req, []) == (False, None)
    manager.free(req)
    assert connector.history_store.evict("saved") is history
    assert not manager.coordinator.single_type_managers[0].external_prefixes


def test_dense_hit_appearing_during_retry_withdraws_only_pending_coverage(setup):
    connector, manager, _, _ = setup()
    req = request()
    history = publish(connector, req)
    assert connector.get_num_new_matched_tokens(req, 0) == (64, False)
    donor = request("donor")
    assert manager.allocate_slots(donor, 64) is not None
    dense, num_tokens, _ = manager.get_computed_blocks(req)
    assert num_tokens == 64
    assert connector.get_num_new_matched_tokens(req, num_tokens) == (0, False)
    assert connector.history_store.evict("saved") is history
    assert (
        manager.allocate_slots(
            req, 17, num_new_computed_tokens=num_tokens, new_computed_blocks=dense
        )
        is not None
    )
    assert len(manager.get_blocks("A").blocks[0]) == 6
    assert metadata(connector, manager, req).histories == {}
    manager.free(req)
    manager.free(donor)


def test_preemption_recomputes_natively_but_keeps_inflight_history_alive(setup):
    connector, manager, _, _ = setup()
    req = request()
    history = publish(connector, req)
    connector.get_num_new_matched_tokens(req, 0)
    blocks = manager.allocate_slots(req, 17, num_external_computed_tokens=64)
    connector.update_state_after_alloc(req, blocks, 64)
    metadata(connector, manager, req)
    manager.free(req)
    req.num_preemptions += 1
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    assert manager.allocate_slots(req, 81) is not None
    assert metadata(connector, manager, req).histories == {}
    assert connector.history_store.evict("saved") is None
    assert connector.request_finished(req, []) == (True, None)
    connector.update_connector_output(KVConnectorOutput(finished_sending={"A"}))
    manager.free(req)
    assert connector.history_store.evict("saved") is history


def test_metadata_transports_immutable_identity_without_payload(setup):
    class LocalPayload:
        pass

    connector, manager, _, _ = setup()
    req = request()
    history = SavedHistory(
        "original",
        64,
        16,
        "bank7",
        100,
        LocalPayload(),
        HistoryKey("test-engine", 16, 64, req.block_hashes[3]),
    )
    connector.history_store.reserve("original", 100)
    connector.history_store.publish("original", history)
    connector.get_num_new_matched_tokens(req, 0)
    newer = replace(history, entry_id="replacement", bank_version="bank8")
    connector.history_store.reserve("replacement", 100)
    connector.history_store.publish("replacement", newer)
    blocks = manager.allocate_slots(req, 17, num_external_computed_tokens=64)
    connector.update_state_after_alloc(req, blocks, 64)
    encoded = MsgpackEncoder().encode(metadata(connector, manager, req))
    assert len(encoded) == 1  # No out-of-band tensor buffers.
    transported = MsgpackDecoder(AgenticKVMetadata).decode(encoded)
    descriptor = transported.histories["A"]
    assert descriptor.entry_id == "original" and descriptor.bank_version == "bank7"
    assert descriptor.key == history.key
    assert not hasattr(descriptor, "payload")
    with pytest.raises(FrozenInstanceError):
        descriptor.entry_id = "replacement"
    offsets = transported.get_external_prefix_lengths()
    offsets["A"] = 0
    assert transported.get_external_prefix_lengths() == {"A": 64}
    cached_step = SchedulerOutput.make_empty()
    cached_step.num_scheduled_tokens["A"] = 1
    continuing = connector.build_connector_meta(cached_step)
    assert continuing.get_external_prefix_lengths() == {}
    assert continuing.continuing_histories == {"A": descriptor}


def test_native_scheduler_admits_suffix_and_owns_delayed_free(setup):
    from tests.v1.core.utils import create_scheduler

    connector, manager, _, cache = setup(3)
    scheduler = create_scheduler(
        num_blocks=3,
        max_num_batched_tokens=128,
        max_model_len=256,
        skip_tokenizer_init=True,
        use_v2_model_runner=True,
    )
    # Explicit experimental wiring; production startup remains gated.
    scheduler.kv_cache_config = cache
    scheduler.kv_cache_manager = manager
    scheduler.connector = connector
    req = request()
    history = publish(connector, req)
    blocker = request("blocker", [999] * 16)
    manager.allocate_slots(blocker, 16)
    scheduler.add_request(req)
    assert scheduler.schedule().total_num_scheduled_tokens == 0
    manager.free(blocker)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"A": 17}
    assert output.scheduled_new_reqs[0].num_computed_tokens == 64
    assert len(output.scheduled_new_reqs[0].block_ids[0]) == 2
    assert output.kv_connector_metadata.get_external_prefix_lengths() == {"A": 64}
    scheduler.finish_requests(["A"], RequestStatus.FINISHED_ABORTED)
    assert "A" in scheduler.requests
    assert connector.history_store.evict("saved") is None
    scheduler._update_from_kv_xfer_finished(KVConnectorOutput(finished_sending={"A"}))
    assert "A" not in scheduler.requests
    assert connector.history_store.evict("saved") is history


def _forge_device():
    if not (torch.cuda.is_available() and torch.version.hip):
        pytest.skip("Forge requires ROCm")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    if not torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx950"):
        pytest.skip("Forge requires gfx950")
    return device


def _constant_history_layer(prefix, value, device):
    from vllm.agentic_kv.attention.plans import ForgeHistoryLayer

    # Zero K and unit scales give an independent dense reference.
    records = torch.tensor([0, 0x3C003C00, -1, -1], device=device, dtype=torch.int32)
    return ForgeHistoryLayer(
        records.repeat(4, prefix, 1),
        torch.zeros((1, 64), device=device, dtype=torch.uint8),
        torch.zeros((1, 68), device=device, dtype=torch.uint8),
        torch.zeros(1, device=device),
        torch.zeros((4, 1, 256), device=device),
        torch.full((4, 1, 256), value, device=device, dtype=torch.float32),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
    )


def _forge_planner(device, max_batch, max_seq_len, **kwargs):
    from vllm.agentic_kv.attention.forge import load_paged_forge
    from vllm.agentic_kv.attention.plans import ForgeBatchPlanner

    return ForgeBatchPlanner(
        load_paged_forge(),
        ("layer",),
        torch.zeros((max_seq_len, 68), device=device),
        torch.zeros((512, 4), device=device),
        max_batch=max_batch,
        max_seq_len=max_seq_len,
        copy_slots=2,
        **kwargs,
    )


def _prepare_hybrid_return(config, cache_config, caches, new_request, query_count):
    from vllm.agentic_kv.attention.backend import ForgeAiterMetadataBuilder
    from vllm.config.compilation import CUDAGraphMode
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateCopyFuncCalculator,
    )
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    device = caches["layer"].device
    prefix = new_request.num_computed_tokens
    page = config.cache_config.block_size
    tables = BlockTables(
        [page, page],
        1,
        query_count,
        [2, 4],
        device,
        [page, page],
        external_prefix_groups=[True, False],
    )
    tables.append_block_ids(0, new_request.block_ids, overwrite=True)
    tables.apply_staged_writes()
    idx = torch.zeros(1, dtype=torch.int32, device=device)
    starts = np.array([0, query_count], dtype=np.int32)
    positions = torch.arange(prefix, prefix + query_count, device=device)
    seq_lens = torch.tensor([prefix + query_count], dtype=torch.int32)
    batch = SimpleNamespace(
        idx_mapping=idx,
        num_reqs=1,
        num_tokens=query_count,
        query_start_loc=torch.from_numpy(starts).to(device),
        query_start_loc_np=starts,
        positions=positions,
        seq_lens=seq_lens.to(device),
        seq_lens_cpu_upper_bound=seq_lens,
        num_scheduled_tokens=np.array([query_count]),
        is_prefilling_np=np.array([True]),
        dcp_local_seq_lens=None,
        prompt_lens=None,
        external_prefix_lengths=np.array([prefix], dtype=np.int64),
    )
    native_tables = tables.gather_block_tables(idx, num_reqs_padded=1)
    slots = tables.compute_slot_mappings(
        idx,
        batch.query_start_loc,
        positions,
        num_tokens_padded=query_count,
        external_prefix_lengths=torch.tensor([prefix], device=device),
    )
    attention_page = new_request.block_ids[0][-1]
    read_state, write_state = new_request.block_ids[1][-2:]
    assert slots[0].tolist() == [attention_page * page + i for i in range(query_count)]
    assert slots[1].tolist() == [write_state * page + i for i in range(query_count)]

    config.compilation_config.static_forward_context["gdn"] = SimpleNamespace(
        kv_cache=caches["gdn"]
    )
    model_state = MambaHybridModelState.__new__(MambaHybridModelState)
    model_state.vllm_config = config
    model_state.cache_config = config.cache_config
    model_state.device = device
    model_state.max_num_reqs = 1
    model_state.rope_state = model_state.prompt_embeds_state = None
    model_state._align_mode = True
    model_state.recoverssm = model_state._mamba_ctx = model_state._mamba_spec = None
    model_state._mamba_group_ids = []
    copy_funcs = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
    model_state._mamba_state_copy_funcs = {
        MambaAttentionBackendEnum.GDN_ATTN: copy_funcs
    }
    model_state.num_accepted_tokens_gpu = torch.ones_like(idx)
    model_state._mamba_state_idx_gpu = torch.zeros_like(idx)
    model_state._mamba_src_col_gpu = torch.empty_like(idx)
    model_state._mamba_src_off_gpu = torch.empty_like(idx)
    model_state.add_request(0, new_request)
    model_state.preprocess_state(
        batch,
        native_tables,
        cache_config,
        torch.tensor([prefix], dtype=torch.int32, device=device),
    )
    for state in caches["gdn"]:
        torch.testing.assert_close(
            state[write_state], state[read_state], rtol=0, atol=0
        )

    forge = ForgeAiterMetadataBuilder.__new__(ForgeAiterMetadataBuilder)
    gdn = GDNAttentionMetadataBuilder(
        cache_config.kv_cache_groups[1].kv_cache_spec, ["gdn"], config, device
    )
    groups = [
        [SimpleNamespace(get_metadata_builder=lambda _: forge, layer_names=["layer"])],
        [SimpleNamespace(get_metadata_builder=lambda _: gdn, layer_names=["gdn"])],
    ]
    metadata = model_state.prepare_attn(
        batch, CUDAGraphMode.NONE, native_tables, slots, groups, cache_config
    )
    assert metadata["gdn"].prefill_state_indices.tolist() == [write_state]
    assert metadata["gdn"].prefill_has_initial_state.tolist() == [True]
    return slots[0], metadata


@pytest.mark.parametrize("reject", [False, True], ids=["publish", "reject"])
@pytest.mark.parametrize("gdn", [False, True], ids=["attention", "gdn-hybrid"])
def test_native_finish_saves_pages_and_returning_turn_reads_history(
    setup, monkeypatch, reject, gdn
):
    device = _forge_device()
    pytest.importorskip("aiter.ops.triton.unified_attention")
    from tests.v1.core.utils import create_scheduler
    from vllm.agentic_kv.attention.backend import (
        ForgeAiterAttentionImpl,
        ForgeAiterMetadataBuilder,
    )
    from vllm.agentic_kv.save_codec import FrozenAnchorCodec
    from vllm.agentic_kv.worker import ResidentDecode
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionMetadata
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    page = 64
    num_blocks = 8 if gdn else 5
    admission, manager, config, cache_config = setup(
        num_blocks,
        forge=True,
        block_size=page,
        save_tokens=2 * page,
        gdn=gdn,
        prefill_queries=3 if gdn else 1,
    )
    connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.WORKER, cache_config
    )
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector)
    scheduler = create_scheduler(
        max_num_seqs=1,
        num_blocks=num_blocks,
        max_num_batched_tokens=128,
        max_model_len=256,
        block_size=page,
        skip_tokenizer_init=True,
        use_v2_model_runner=True,
        enable_prefix_caching=True,
    )
    scheduler.kv_cache_config = cache_config
    scheduler.kv_cache_manager = manager
    scheduler.connector = admission
    if gdn:
        scheduler.has_mamba_layers = scheduler.need_mamba_block_aligned_split = True
        scheduler.cache_config.mamba_cache_mode = "align"
    planner = _forge_planner(device, 3 if gdn else 1, 256)
    score_scale = 0.0625 * 1.4426950408889634
    planner.rotary[:, :64].view(-1, 16, 4)[::2, :, :2] = score_scale
    planner.rotary[:, :64].view(-1, 16, 4)[1::2, :, 2:] = score_scale
    planner.rotary[:, 64:66] = score_scale
    resident = ResidentDecode(
        "test-engine", planner, capacity_bytes=16_000, max_entries=2
    )
    connector.install_resident_decode(resident)
    cache = torch.zeros(num_blocks, 4, page, 512, device=device, dtype=torch.bfloat16)
    caches = {"layer": cache}
    if gdn:
        spec = cache_config.kv_cache_groups[1].kv_cache_spec
        caches["gdn"] = [
            torch.zeros((num_blocks, *shape), device=device, dtype=dtype)
            for shape, dtype in zip(spec.shapes, spec.dtypes)
        ]
    worker = ActiveKVConnector(config, caches)
    key_anchor = torch.zeros(4, 256, device=device)
    key_anchor[:, 0] = 1
    key_anchor[:, 75] = -1
    value_anchor = torch.ones_like(key_anchor)
    started, release = Event(), Event()

    class GatedCodec(FrozenAnchorCodec):
        def encode(self, job, caches):
            started.set()
            assert release.wait(20), "test did not release the save"
            return super().encode(job, caches)

    connector.install_async_save(
        GatedCodec(
            {"layer": (key_anchor, value_anchor)},
            planner.rotary,
            page,
            max_relative_error=0.01,
        )
    )
    layer = SimpleNamespace(
        layer_name="layer",
        impl=ForgeAiterAttentionImpl(24, 256, 0.0625, 4, None, None, "auto"),
        kv_cache=cache,
        _k_scale=torch.ones((), device=device),
        _v_scale=torch.ones((), device=device),
    )

    def idle(step):
        with override_forward_context(ForwardContext({}, {}, {})):
            return worker.no_forward(step).kv_connector_output

    def returning(name):
        return request(name, list(range(page)) + [200], block_size=page)

    try:
        first = Request(
            "first",
            list(range(page + 1)),
            SamplingParams(max_tokens=1),
            None,
            block_hasher=get_request_block_hasher(page, sha256),
        )
        scheduler.add_request(first)
        prefill = scheduler.schedule()
        first_blocks = prefill.scheduled_new_reqs[0].block_ids
        if gdn:
            assert prefill.num_scheduled_tokens == {"first": page}
            (source,) = first_blocks[0]
            (checkpoint,) = first_blocks[1]
            checkpoint_block = manager.block_pool.blocks[checkpoint]
            assert checkpoint_block.ref_cnt == 2
            assert admission._gdn.captured["first"].blocks[1] is checkpoint_block
            for seed, state in enumerate(caches["gdn"], start=1):
                state[checkpoint].fill_(seed)
            scheduler.update_from_output(
                prefill, ModelRunnerOutput(["first"], {"first": 0}, [[]])
            )
            prefill = scheduler.schedule()
            assert prefill.num_scheduled_tokens == {"first": 1}
            source, tail = manager.get_block_ids("first")[0]
        else:
            source, tail = first_blocks[0]
        slots = torch.tensor(
            [*range(source * page, (source + 1) * page), tail * page], device=device
        )
        keys = key_anchor.expand(page + 1, -1, -1).clone().to(cache.dtype)
        keys[1::2, :, 0] = 0
        keys[1::2, :, 32] = 1
        values = value_anchor.expand_as(keys).clone().to(cache.dtype)
        values[1::2] *= 3
        if reject:
            values[0, :, 3] = 32
        layer.impl.do_kv_cache_update(layer, keys, values, cache, slots)
        outputs = scheduler.update_from_output(
            prefill, ModelRunnerOutput(["first"], {"first": 0}, [[201]])
        )
        assert outputs[0].outputs[0].finish_reason is not None
        assert first.is_finished() and first not in scheduler.running
        block = manager.block_pool.blocks[source]
        assert block.ref_cnt == 1
        assert admission.history_store.reserved_bytes == 13_000

        save_step = scheduler.schedule()
        assert save_step.total_num_scheduled_tokens == 0
        job = save_step.kv_connector_metadata.save_job
        assert job.block_ids == (source,)
        assert job.descriptor.key.prefix_tokens == page
        wire = MsgpackEncoder().encode(save_step.kv_connector_metadata)
        save_step.kv_connector_metadata = MsgpackDecoder(AgenticKVMetadata).decode(wire)
        assert save_step.kv_connector_metadata.save_job == job
        assert idle(save_step) is None
        assert started.wait(10)
        assert admission.history_store.resident_bytes == 0
        assert "first" in scheduler.requests

        early = returning("early")
        scheduler.add_request(early)
        early_step = scheduler.schedule()
        assert early_step.num_scheduled_tokens == {"early": 1}
        early_source, early_suffix = early_step.scheduled_new_reqs[0].block_ids[0]
        assert early_source == source
        if gdn:
            assert early_step.scheduled_new_reqs[0].block_ids[1][0] == checkpoint
        assert not early_step.kv_connector_metadata.histories
        assert block.ref_cnt == 2
        early_slot = torch.tensor([early_suffix * page], device=device)
        early_meta = RocmAttentionMetadata(
            num_actual_tokens=1,
            max_query_len=1,
            query_start_loc=torch.tensor([0, 1], device=device, dtype=torch.int32),
            max_seq_len=page + 1,
            seq_lens=torch.tensor([page + 1], device=device, dtype=torch.int32),
            block_table=torch.tensor(
                [[source, early_suffix]], device=device, dtype=torch.int32
            ),
            slot_mapping=early_slot,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )
        early_query = torch.zeros(1, 24, 256, device=device, dtype=cache.dtype)
        early_output = torch.empty_like(early_query)
        with override_forward_context(
            ForwardContext(
                {"layer": layer}, {"layer": early_meta}, {"layer": early_slot}
            )
        ):
            worker.pre_forward(early_step, request_ids=["early"])
            layer.impl.do_kv_cache_update(
                layer, keys[-1:], values[-1:], cache, early_slot
            )
            layer.impl.forward(
                layer,
                early_query,
                keys[-1:],
                values[-1:],
                cache,
                early_meta,
                early_output,
            )
            worker.finish_forward()
            assert not worker.post_forward(early_step.finished_req_ids).finished_sending
        torch.testing.assert_close(
            early_output[..., 0],
            torch.full_like(early_output[..., 0], (2 * page + 1) / (page + 1)),
            rtol=0.01,
            atol=0.01,
        )
        scheduler.finish_requests(["early"], RequestStatus.FINISHED_ABORTED)
        assert block.ref_cnt == 1
        assert idle(scheduler.schedule()) is None

        release.set()
        deadline = monotonic() + 10
        while monotonic() < deadline:
            completion = idle(scheduler.schedule())
            if completion is not None and completion.finished_sending:
                break
            sleep(0.01)
        else:
            pytest.fail("worker did not acknowledge the async save")
        assert completion.finished_sending == {"first"}
        scheduler._update_from_kv_xfer_finished(completion)
        assert "first" not in scheduler.requests
        assert block.ref_cnt == 0
        assert admission.history_store.reserved_bytes == 0
        if gdn:
            assert checkpoint_block.ref_cnt == 0
            manager.block_pool.evict_blocks({source})
        else:
            assert manager.reset_prefix_cache()
        # The return must read the published history even after native reuse.
        cache[source].fill_(float("nan"))
        resume_queries = 3 if gdn else 1
        scheduler.add_request(
            request("return", list(range(page + 1)) + [200, 201], block_size=page)
            if gdn
            else returning("return")
        )
        resumed = scheduler.schedule()
        if reject:
            assert (
                resident.resident_bytes == admission.history_store.resident_bytes == 0
            )
            assert not resumed.kv_connector_metadata.histories
            assert resumed.num_scheduled_tokens == {"return": page if gdn else page + 1}
            return

        assert (
            admission.history_store.resident_bytes == resident.resident_bytes == 12_424
        )
        assert resumed.kv_connector_metadata.histories == {"return": job.descriptor}
        assert resumed.num_scheduled_tokens == {"return": resume_queries}
        (suffix,) = resumed.scheduled_new_reqs[0].block_ids[0]
        if gdn:
            read_state, write_state = resumed.scheduled_new_reqs[0].block_ids[1]
            assert read_state == checkpoint and read_state != write_state
            assert checkpoint_block.ref_cnt == 1
            slot, metadata = _prepare_hybrid_return(
                scheduler.vllm_config,
                cache_config,
                caches,
                resumed.scheduled_new_reqs[0],
                resume_queries,
            )
        else:
            slot = torch.tensor([suffix * page], device=device)
            metadata = {
                "layer": ForgeAiterMetadataBuilder.__new__(
                    ForgeAiterMetadataBuilder
                ).build(
                    0,
                    SimpleNamespace(
                        causal=True,
                        max_query_len=1,
                        num_reqs=1,
                        num_actual_tokens=1,
                        block_table_tensor=torch.tensor(
                            [[suffix]], device=device, dtype=torch.int32
                        ),
                        slot_mapping=slot,
                        seq_lens_cpu_upper_bound=torch.tensor([page + 1]),
                        external_prefix_lengths=np.array([page]),
                    ),
                )
            }
        query = torch.ones(resume_queries, 24, 256, device=device, dtype=cache.dtype)
        query[..., 32] = 3
        suffix_key = torch.zeros_like(keys[-resume_queries:])
        suffix_value = torch.full_like(suffix_key, 7)
        output = torch.empty_like(query)
        with override_forward_context(
            ForwardContext({"layer": layer}, metadata, {"layer": slot})
        ):
            worker.pre_forward(resumed, request_ids=["return"])
            layer.impl.do_kv_cache_update(layer, suffix_key, suffix_value, cache, slot)
            layer.impl.forward(
                layer, query, suffix_key, suffix_value, cache, metadata["layer"], output
            )
            worker.finish_forward()
            worker.post_forward(set())
        dense_keys = torch.cat((keys[:page], suffix_key)).float()
        dense_values = torch.cat((values[:page], suffix_value)).float()
        scores = torch.einsum(
            "nhqd,thd->nhqt", query.view(-1, 4, 6, 256).float(), dense_keys
        )
        causal = torch.arange(page + resume_queries, device=device) > (
            page + torch.arange(resume_queries, device=device)[:, None]
        )
        scores.masked_fill_(causal[:, None, None, :], -torch.inf)
        expected = torch.einsum(
            "nhqt,thd->nhqd", (scores / 16).softmax(-1), dense_values
        )
        torch.testing.assert_close(
            output, expected.reshape_as(output).to(output.dtype), rtol=0.01, atol=0.01
        )
    finally:
        release.set()
        connector.shutdown()
        admission.shutdown()


@pytest.mark.parametrize("aiter", [False, True], ids=["triton", "aiter-unified"])
@pytest.mark.parametrize("prefill_queries", [1, 3])
@pytest.mark.parametrize("tiled", [False, True], ids=["decode-expanded", "tiled"])
def test_native_returning_prefill_decode_and_cancellation(
    setup, monkeypatch, aiter, prefill_queries, tiled
):
    """A returning prompt attends causally, then decodes beside dense prefill."""
    device = _forge_device()
    from tests.v1.core.utils import create_scheduler
    from vllm.agentic_kv.attention.backend import (
        register_forge_backend,
    )
    from vllm.agentic_kv.worker import ResidentDecode
    from vllm.config import CUDAGraphMode
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.attention.attention import (
        unified_attention_with_output,
        unified_kv_cache_update,
    )
    from vllm.v1.attention.backends import registry
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu.states import RequestState

    monkeypatch.setattr(registry, "_ATTN_OVERRIDES", {})
    if aiter:
        pytest.importorskip("aiter.ops.triton.unified_attention")
        register_forge_backend(registry.AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN)
    else:
        register_forge_backend()
    backend = registry.AttentionBackendEnum.CUSTOM.get_class()
    page = backend.get_preferred_block_size(16)

    admission, manager, config, cache_config = setup(
        3, forge=True, block_size=page, max_num_seqs=2, prefill_queries=prefill_queries
    )
    connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.WORKER, cache_config
    )
    assert isinstance(connector, AgenticKVConnector)
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector)
    scheduler = create_scheduler(
        max_num_seqs=2,
        num_blocks=3,
        max_num_batched_tokens=128,
        max_model_len=256,
        block_size=page,
        skip_tokenizer_init=True,
        use_v2_model_runner=True,
    )
    scheduler.kv_cache_config = cache_config
    scheduler.kv_cache_manager = manager
    scheduler.connector = admission
    prompt_end = page + prefill_queries
    req = request(tokens=list(range(prompt_end)), block_size=page)
    descriptor = HistoryDescriptor(
        "fixed",
        "bank1",
        page,
        HistoryKey("test-engine", page, page, req.block_hashes[0]),
    )
    from vllm.agentic_kv.attention.prefill import load_tiled_prefill

    planner_options = (
        {"tiled_kernel": load_tiled_prefill(), "max_decode_batch": 2} if tiled else {}
    )
    resident = ResidentDecode(
        "test-engine",
        _forge_planner(device, 2 * prefill_queries, 256, **planner_options),
        capacity_bytes=16_000,
        max_entries=2,
    )
    if prefill_queries > 1:
        with monkeypatch.context() as patch:
            patch.setattr(resident.planner, "max_batch", 2)
            with pytest.raises(ValueError, match="capacity does not cover"):
                connector.install_resident_decode(resident)
    connector.install_resident_decode(resident)
    packed = {"layer": _constant_history_layer(page, 1, device)}
    ready = torch.cuda.Event()
    assert not connector.register_resident_history(descriptor, packed, ready)
    assert admission.get_num_new_matched_tokens(req, 0) == (0, False)
    ready.record()
    ready.synchronize()
    assert connector.register_resident_history(descriptor, packed, ready)
    assert not connector.register_resident_history(
        replace(descriptor, entry_id="over-budget"), packed, ready
    )
    assert admission.get_num_new_matched_tokens(req, 0) == (0, False)

    kv = torch.zeros(3, 4, page, 512, device=device, dtype=torch.bfloat16)
    worker = ActiveKVConnector(config, {"layer": kv})
    with override_forward_context(ForwardContext({}, {}, {})):
        registration = worker.no_forward(scheduler.schedule()).kv_connector_output
    ready_credit = registration.kv_connector_worker_meta
    wire = MsgpackEncoder().encode(ready_credit)
    assert len(wire) == 1
    registration.kv_connector_worker_meta = MsgpackDecoder(AgenticKVReady).decode(wire)
    scheduler._update_from_kv_xfer_finished(registration)
    assert admission.history_store.resident_bytes == resident.resident_bytes > 0
    too_long = request("over-cap", list(range(prompt_end + 1)), block_size=page)
    assert admission.get_num_new_matched_tokens(too_long, 0) == (0, False)
    assert (
        too_long.request_id
        not in manager.coordinator.single_type_managers[0].external_prefixes
    )

    scheduler.add_request(req)
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {"A": prefill_queries}
    assert scheduled.has_sync_kv_loads
    (native_block,) = scheduled.scheduled_new_reqs[0].block_ids[0]
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = device
    runner.decode_query_len = 1
    runner.max_num_reqs = 2
    runner.req_states = RequestState(2, 256, 8, 0, 256, device)
    runner.block_tables = BlockTables([page], 2, 8, [2], device, [page])
    runner.input_buffers = InputBuffers(2, 8, device)
    runner.fast_prefill = runner.statistics_sampler = None
    runner.model_config = config.model_config
    config.model_config.rswa_window = None
    config.model_config.get_num_attention_heads = lambda _: 24
    config.model_config.get_num_kv_heads = lambda _: 4
    config.model_config.get_head_size = lambda: 256
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
    )
    builder = backend.get_builder_cls()(
        cache_config.kv_cache_groups[0].kv_cache_spec, ["layer"], config, device
    )
    runner.attn_groups = [
        [
            SimpleNamespace(
                backend=backend,
                get_metadata_builder=lambda _: builder,
                layer_names=["layer"],
            )
        ]
    ]
    runner.model_state = Mock()
    runner.model_state.num_new_sampled_tokens_per_step = 1
    runner.lora_state = Mock()
    runner.adaptive_verification = runner.pooling_runner = runner.pp_handler = None
    runner.encoder_cache = runner.prompt_logprobs_worker = runner.sampler = None
    runner.is_last_pp_rank = False
    runner.pcp_manager = None
    runner.add_requests(scheduled)
    layer = SimpleNamespace(
        layer_name="layer",
        impl=backend.get_impl_cls()(24, 256, 0.0625, 4, None, None, "auto"),
        kv_cache=kv,
        _k_scale=torch.ones((), device=device),
        _v_scale=torch.ones((), device=device),
    )
    default_state = DefaultModelState.__new__(DefaultModelState)
    default_state.supports_mm_inputs = False
    key = torch.arange(1024, device=device, dtype=torch.bfloat16).view(1, 4, 256)
    completion = torch.cuda.Event()

    class ControlledCompletion:
        allow_query = False

        def record(self, stream):
            completion.record(stream)

        def query(self):
            return self.allow_query and completion.query()

    controlled = ControlledCompletion()

    def enqueue(step, position, expected_slots, values, hold_completion=False):
        runner.block_tables.apply_staged_writes()
        count = len(values)
        batch_state, _ = runner.gather_batch_req_state(step, dummy_run=False)
        batch = runner.prepare_inputs(
            step, batch_state, BatchExecutionDescriptor(CUDAGraphMode.NONE, count, None)
        )
        tables, mappings = runner.prepare_attn(batch)
        slots = mappings[0]
        assert slots.tolist() == expected_slots
        metadata = default_state.prepare_attn(
            batch,
            CUDAGraphMode.NONE,
            tables,
            mappings,
            runner.attn_groups,
            cache_config,
        )
        context = ForwardContext({"layer": layer}, metadata, {"layer": slots})
        query = torch.zeros(count, 24, 256, device=device, dtype=kv.dtype)
        keys = key.expand(count, -1, -1).contiguous()
        output = torch.empty_like(query)
        value = torch.tensor(values, device=device, dtype=kv.dtype).view(count, 1, 1)
        value = value.expand_as(keys).contiguous()
        with override_forward_context(context):
            if position == page:
                # A missing or wrong descriptor must not reinterpret the page table.
                wrong = replace(
                    descriptor, key=replace(descriptor.key, prefix_tokens=2 * page)
                )
                with pytest.raises(ValueError, match="native prefix lengths"):
                    resident.prepare(["A"], {"A": wrong})
            worker.pre_forward(step, request_ids=batch.req_ids)
            dep = unified_kv_cache_update(keys, value, "layer")
            unified_attention_with_output(
                query, keys, value, output, "layer", kv_cache_dummy_dep=dep
            )
            # Force a pending observation while retaining the real GPU event.
            with monkeypatch.context() as patch:
                if hold_completion:
                    patch.setattr(torch.cuda, "Event", lambda: controlled)
                worker.finish_forward()
            reply = worker.post_forward(set())
        assert reply.finished_sending is None
        return output, reply, batch

    first, reply, batch = enqueue(
        scheduled,
        page,
        list(range(native_block * page, native_block * page + prefill_queries)),
        [page + 2 + 2 * i for i in range(prefill_queries)],
    )
    runner.postprocess_sampled(
        batch.idx_mapping,
        torch.tensor([[prompt_end]], device=device, dtype=torch.int32),
        torch.ones(1, device=device, dtype=torch.int32),
        torch.zeros(1, device=device, dtype=torch.int32),
        batch.query_start_loc,
    )
    scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(["A"], {"A": 0}, [[prompt_end]], kv_connector_output=reply),
    )
    scheduler.add_request(request("B", [201, 202, 203], block_size=page))
    second_step = scheduler.schedule()
    assert second_step.num_scheduled_tokens == {"A": 1, "B": 3}
    assert second_step.kv_connector_metadata.continuing_histories == {"A": descriptor}
    (dense_block,) = second_step.scheduled_new_reqs[0].block_ids[0]
    assert dense_block != native_block
    runner.add_requests(second_step)
    runner.update_requests(second_step)
    a_slot = runner.req_states.req_id_to_index["A"]
    assert runner.req_states.num_computed_tokens_np[a_slot] == prompt_end
    decode_value = page + 2 + 2 * prefill_queries
    second, _, mixed = enqueue(
        second_step,
        prompt_end,
        [
            native_block * page + prefill_queries,
            *range(dense_block * page, dense_block * page + 3),
        ],
        [decode_value, 2, 4, 6],
        hold_completion=True,
    )
    assert mixed.req_ids == ["A", "B"]
    assert mixed.query_start_loc_np.tolist() == [0, 1, 4]
    scheduler.finish_requests(["A", "B"], RequestStatus.FINISHED_ABORTED)
    finished = scheduler.schedule()
    runner.finish_requests(finished)
    with override_forward_context(ForwardContext({}, {}, {})):
        assert runner.req_states.num_reqs == 0
        assert admission.history_store.evict("fixed") is None
        assert worker.no_forward(finished).kv_connector_output is None
        assert scheduler.has_requests()
        completion.synchronize()
        controlled.allow_query = True
        completed = worker.no_forward(scheduler.schedule()).kv_connector_output
    assert completed.finished_sending == {"A"}
    scheduler._update_from_kv_xfer_finished(completed)
    assert "A" not in scheduler.requests
    assert admission.history_store.evict("fixed") is not None
    assert not scheduler.has_requests()
    first_ref = torch.arange(2, prefill_queries + 2, device=device, dtype=kv.dtype)
    torch.testing.assert_close(
        first, first_ref.view(-1, 1, 1).expand_as(first), rtol=0, atol=0
    )
    expected = torch.tensor(
        [prefill_queries + 2, 2, 3, 4], device=device, dtype=kv.dtype
    ).view(4, 1, 1)
    torch.testing.assert_close(second, expected.expand_as(second), rtol=0, atol=0)
    torch.testing.assert_close(
        kv[native_block, :, prefill_queries, :256], key[0], rtol=0, atol=0
    )
    assert bool((kv[native_block, :, prefill_queries, 256:] == decode_value).all())


def test_forge_planner_reads_distinct_histories_in_mixed_batch():
    """Packed owners follow row order across a split boundary and a dense row."""
    device = _forge_device()
    from vllm.agentic_kv.attention.forge import paged_decode

    planner = _forge_planner(device, 3, 80)
    long = {"layer": _constant_history_layer(64, 1, device)}
    short = {"layer": _constant_history_layer(16, 2, device)}
    binding = planner.build([4, 17, 80], [None, short, long])["layer"]
    query = torch.zeros((3, 4, 6, 256), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(query)
    key = torch.zeros((3, 16, 4, 256), device=device, dtype=torch.bfloat16)
    value = torch.empty_like(key)
    value[:, ...] = torch.tensor([6, 4, 19], device=device, dtype=torch.bfloat16).view(
        3, 1, 1, 1
    )
    table = torch.tensor([[1], [2], [0]], device=device, dtype=torch.int32)
    paged_decode(
        binding.kernel, binding.workspace, query, out, key, value, table, binding.routes
    )
    # Queue another read on the same device metadata without synchronizing.
    reordered = planner.build([80, 4, 17], [long, None, short])["layer"]
    reordered_out = torch.empty_like(out)
    paged_decode(
        reordered.kernel,
        reordered.workspace,
        query,
        reordered_out,
        key,
        value,
        table[[2, 0, 1]],
        reordered.routes,
    )
    expected = torch.tensor([4, 3, 2], device=device, dtype=torch.bfloat16).view(
        3, 1, 1, 1
    )
    torch.testing.assert_close(out, expected.expand_as(out), rtol=0, atol=0)
    torch.testing.assert_close(
        reordered_out, expected[[2, 0, 1]].expand_as(out), rtol=0, atol=0
    )


def test_reference_residual_codec_matches_its_dense_reconstruction():
    device = _forge_device()
    from vllm.agentic_kv.attention.forge import paged_decode
    from vllm.agentic_kv.residual_codec import ResidualCodec, build_decode_lookup
    from vllm.agentic_kv.save import SaveJob

    page = 16
    generator = torch.Generator(device=device).manual_seed(21)
    planner = _forge_planner(device, 1, 32)
    planner.rotary[:, 0:64:4] = planner.rotary[:, 1:64:4] = 0.0625 * np.log2(np.e)
    planner.rotary[:, 64:66] = 0.0625 * np.log2(np.e)
    planner.lookup.copy_(build_decode_lookup(device))
    cos = torch.ones(32, 32, device=device)
    codec = ResidualCodec(("layer",), cos, torch.zeros_like(cos), page)
    indices = torch.arange(256, device=device, dtype=torch.int32)
    bits = (indices[:, None] & indices)[:, :, None] >> torch.arange(8, device=device)
    hadamard = (1 - 2 * ((bits & 1).sum(-1) % 2)).float() / 16
    choices = torch.randint(4, (4, page, 256), generator=generator, device=device)
    centroids = torch.tensor(
        [-0.09434741, -0.028285746, 0.028285746, 0.09434741], device=device
    )
    key = (centroids[choices] @ hadamard).to(torch.bfloat16)
    value = torch.randint(4, key.shape, generator=generator, device=device).to(
        key.dtype
    )
    caches = {"layer": torch.cat((key, value), dim=-1).unsqueeze(0)}
    desc = HistoryDescriptor(
        "residual",
        "zero",
        page,
        HistoryKey("residual", page, page, b"test"),
    )
    history = codec.encode(
        SaveJob("A", desc, (0,), codec.candidate_bytes(page)), caches
    )
    assert history is not None
    suffix = torch.zeros((1, page, 4, 256), device=device, dtype=key.dtype)
    binding = planner.build([page + 1], [history])["layer"]
    query = torch.randn(
        (1, 4, 6, 256), generator=generator, device=device, dtype=key.dtype
    )
    out = torch.empty_like(query)
    table = torch.zeros((1, 1), device=device, dtype=torch.int32)
    paged_decode(
        binding.kernel,
        binding.workspace,
        query,
        out,
        suffix,
        suffix,
        table,
        binding.routes,
    )
    dense_key = torch.cat((key.float(), torch.zeros_like(key[:, :1]).float()), dim=1)
    dense_value = torch.cat(
        (value.float(), torch.zeros_like(value[:, :1]).float()), dim=1
    )
    logits = (query.float() @ dense_key.transpose(1, 2)) * 0.0625
    expected = (logits.softmax(-1) @ dense_value).to(out.dtype)
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.01)


def test_append_only_bank_preserves_published_history_across_saves():
    device = _forge_device()
    from vllm.agentic_kv.append_only_bank import AppendOnlyBank
    from vllm.agentic_kv.attention.forge import paged_decode
    from vllm.agentic_kv.residual_codec import ResidualCodec, build_decode_lookup
    from vllm.agentic_kv.save import SaveJob

    page = 16
    planner = _forge_planner(device, 1, 32)
    planner.rotary[:, 0:64:4] = planner.rotary[:, 1:64:4] = 0.0625 * np.log2(np.e)
    planner.rotary[:, 64:66] = 0.0625 * np.log2(np.e)
    planner.lookup.copy_(build_decode_lookup(device))
    cos = torch.ones(32, 32, device=device)
    names = ("layer",)
    bank = AppendOnlyBank(names, 2, device)
    codec = ResidualCodec(names, cos, torch.zeros_like(cos), page, bank=bank)
    native = torch.zeros((3, 4, page, 512), device=device, dtype=torch.bfloat16)
    native[0, ..., 2], native[1, ..., 75] = 1, 2
    native[0, ..., 256:] = 3
    native[1, ..., 256::2] = 4
    native[1, ..., 257::2] = -4
    native[2].copy_(native[1])
    native[2, ..., 256] = float("nan")
    query = torch.zeros((1, 4, 6, 256), device=device, dtype=native.dtype)
    query[..., 2], query[..., 75] = 7, -3
    suffix = torch.zeros((1, page, 4, 256), device=device, dtype=native.dtype)
    table = torch.zeros((1, 1), device=device, dtype=torch.int32)

    def encode(block):
        key = HistoryKey("test", page, page, b"source")
        descriptor = HistoryDescriptor(str(block), str(block), page, key)
        return codec.encode(
            SaveJob(str(block), descriptor, (block,), codec.candidate_bytes(page)),
            {"layer": native},
        )

    def read(history):
        binding = planner.build([page + 1], [history])["layer"]
        out = torch.empty_like(query)
        paged_decode(
            binding.kernel,
            binding.workspace,
            query,
            out,
            suffix,
            suffix,
            table,
            binding.routes,
        )
        return out

    first = encode(0)
    assert first is not None and bank.size == 1
    old = first["layer"]
    anchors = old.bank_k[:, :1].clone(), old.bank_v[:, :1].clone()
    records = old.records.clone()
    writer = torch.cuda.Stream(device=device)
    writer.wait_stream(torch.cuda.current_stream(device))
    first_output = read(first)
    with torch.cuda.stream(writer):
        assert encode(2) is None and bank.size == 1
        second = encode(1)

    assert second is not None and bank.size == 2
    new = second["layer"]
    assert new.bank_k.data_ptr() == old.bank_k.data_ptr()
    assert new.bank_v.data_ptr() == old.bank_v.data_ptr()
    assert torch.all(new.records[..., 0] == 1 | (1 << 16))
    assert torch.all(new.records[..., 1] != 0)
    torch.testing.assert_close(old.bank_k[:, :1], anchors[0], rtol=0, atol=0)
    torch.testing.assert_close(old.bank_v[:, :1], anchors[1], rtol=0, atol=0)
    torch.testing.assert_close(old.records, records, rtol=0, atol=0)
    torch.testing.assert_close(read(first), first_output, rtol=0, atol=0)

    # A full bank reuses the best existing anchors. Constant token rows are
    # represented exactly by their mean and a zero residual.
    at_capacity = encode(1)
    assert at_capacity is not None and bank.size == 2
    torch.testing.assert_close(at_capacity["layer"].records, new.records)
    for block, history in enumerate((first, at_capacity)):
        key, value = native[block].float().split(256, dim=-1)
        key = torch.cat((key, torch.zeros_like(key[:, :1])), dim=1)
        value = torch.cat((value, torch.zeros_like(value[:, :1])), dim=1)
        expected = (query.float() @ key.transpose(1, 2) / 16).softmax(-1) @ value
        torch.testing.assert_close(
            read(history), expected.to(native.dtype), rtol=0.01, atol=0.01
        )


def test_tiled_budget_uses_native_decode_limit_and_bounded_prefill():
    from vllm.agentic_kv.memory import bank_memory_plan, prefill_gpu_bytes

    legacy = bank_memory_plan(_budget_config(resident_tiled_prefill=False))
    tiled = bank_memory_plan(_budget_config())
    assert tiled.capacity.queries == 2
    assert tiled.prefill_queries == 832
    assert tiled.workspace_bytes < 1 << 30
    assert legacy.capacity.queries == 832
    assert tiled.history_bytes + tiled.workspace_bytes == 15 << 30
    assert prefill_gpu_bytes(832, 8) < 200 << 20


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("page,parts", [(16, 1), (32, 128), (832, 2)])
def test_tiled_prefill_causal_pages_and_mixed_owner_rows(page, parts, paged):
    """Causal means independently expose page, owner and query-offset mistakes."""
    from vllm.agentic_kv.attention.forge import load_paged_forge
    from vllm.agentic_kv.attention.plans import ForgeBatchPlanner
    from vllm.agentic_kv.attention.prefill import load_tiled_prefill

    device = _forge_device()
    count, prior = 33, 5
    prefix = page
    end = prefix + prior + count
    planner = ForgeBatchPlanner(
        load_paged_forge(),
        ("layer",),
        torch.zeros((end, 68), device=device),
        torch.zeros((512, 4), device=device),
        max_batch=count + 1,
        max_seq_len=end,
        copy_slots=2,
        tiled_kernel=load_tiled_prefill(),
        max_decode_batch=2,
        prefill_parts=parts,
    )
    history = {"layer": _constant_history_layer(prefix, 3, device)}
    if paged:
        from vllm.agentic_kv.attention.pages import PagedHistoryLayer, split_new_pages

        history["layer"] = PagedHistoryLayer.append(
            split_new_pages(history["layer"], page)
        )
    # One dense query and one returning prefill in the Forge sub-batch.
    lengths = [1, end]
    binding = planner.build(lengths, [None, history], query_lengths=(1, count))["layer"]
    pages = (prior + count + page - 1) // page
    cache = torch.full(
        (pages + 3, 4, page, 512), float("nan"), device=device, dtype=torch.bfloat16
    )
    key, value = cache.transpose(1, 2).split(256, dim=-1)
    key.zero_()
    ids = torch.arange(pages, 0, -1, device=device, dtype=torch.int32)
    table = torch.full((count + 1, pages + 2), -1, device=device, dtype=torch.int32)
    table[0, 0] = pages + 1
    value[pages + 1, 0] = 7
    table[1:, :pages] = ids
    for pos in range(prior + count):
        value[ids[pos // page], pos % page] = pos + 1
    q = torch.zeros((count + 1, 24, 256), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    binding.forward(q, out, key, value, table)
    expected = torch.tensor(
        [
            (prefix * 3 + (prior + i + 1) * (prior + i + 2) / 2)
            / (prefix + prior + i + 1)
            for i in range(count)
        ],
        device=device,
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(out[0], torch.full_like(out[0], 7), rtol=0, atol=0)
    torch.testing.assert_close(
        out[1:], expected[:, None, None].expand_as(out[1:]), rtol=0.008, atol=0.01
    )
    # Queued reuse must not overwrite metadata still needed by the previous launch.
    again = planner.build(lengths, [None, history], query_lengths=(1, count))["layer"]
    replay = torch.empty_like(out)
    again.forward(q, replay, key, value, table)
    torch.testing.assert_close(out, replay, rtol=0, atol=0)


@pytest.mark.parametrize("with_bank", [False, True])
def test_extension_reuses_compressed_prefix_without_reading_old_native_pages(with_bank):
    from vllm.agentic_kv.append_only_bank import AppendOnlyBank
    from vllm.agentic_kv.residual_codec import ResidualCodec
    from vllm.agentic_kv.save import SaveJob

    device = torch.device("cpu")
    page = 16
    torch.manual_seed(42)
    angles = torch.arange(32, dtype=torch.float32)[:, None].expand(32, 32) / 100
    bank = AppendOnlyBank(("layer",), 2, device) if with_bank else None
    codec = ResidualCodec(("layer",), angles.cos(), angles.sin(), page, bank=bank)
    cache = torch.randn((2, 4, page, 512), dtype=torch.bfloat16)
    old_desc = HistoryDescriptor(
        "old", "old", page, HistoryKey("test", page, page, b"a")
    )
    old = codec.encode(SaveJob("first", old_desc, (0,), 100_000), {"layer": cache})
    assert old is not None
    before = tuple(t.clone() for t in old["layer"].tensors[:4])
    # An extension must never reread or requantize the old exact prefix.
    cache[0].fill_(float("nan"))
    new_desc = HistoryDescriptor("new", "new", page, HistoryKey("test", page, 32, b"b"))
    job = SaveJob("second", new_desc, (1,), 100_000, base_history=old_desc)
    new = codec.extend(job, {"layer": cache}, old)
    assert new is not None
    old_layer, new_layer = old["layer"], new["layer"]
    torch.testing.assert_close(
        new_layer.records[:, :page], old_layer.records, rtol=0, atol=0
    )
    for h in range(4):
        new_rows = slice(h * 32, h * 32 + page)
        old_rows = slice(h * page, (h + 1) * page)
        torch.testing.assert_close(
            new_layer.k_codes[new_rows], old_layer.k_codes[old_rows]
        )
        torch.testing.assert_close(
            new_layer.v_codes[new_rows], old_layer.v_codes[old_rows]
        )
        torch.testing.assert_close(
            new_layer.k_scales[new_rows], old_layer.k_scales[old_rows]
        )
    for previous, unchanged in zip(before, old_layer.tensors[:4]):
        torch.testing.assert_close(previous, unchanged, rtol=0, atol=0)
    cache[0].zero_()
    full = codec.encode(SaveJob("full", new_desc, (0, 1), 100_000), {"layer": cache})
    assert full is not None
    # New tokens use their absolute rotary positions, not positions zero onward.
    for h in range(4):
        rows = slice(h * 32 + page, (h + 1) * 32)
        torch.testing.assert_close(new_layer.k_codes[rows], full["layer"].k_codes[rows])
        torch.testing.assert_close(new_layer.v_codes[rows], full["layer"].v_codes[rows])


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("backend", ["reference", "batched", "fused"])
def test_research_save_consumes_observations_and_forge_reads_sparse_corrections(
    paged, backend, monkeypatch
):
    """Research selection and packet adaptation must agree with decoded attention."""
    device = _forge_device()
    from vllm.agentic_kv.append_only_bank import AppendOnlyBank
    from vllm.agentic_kv.attention.forge import paged_decode
    from vllm.agentic_kv.research.codec import ResearchCodec
    from vllm.agentic_kv.research.observations import (
        ObservationGeometry,
        QueryObservations,
    )
    from vllm.agentic_kv.residual_codec import build_decode_lookup
    from vllm.agentic_kv.save import SaveJob

    torch.manual_seed(33)
    page, n = 64, 512
    observations = QueryObservations(("layer",), 2, 4, device)
    bank = AppendOnlyBank(("layer",), 4, device)
    cos = torch.ones(n + page, 32, device=device)
    codec = ResearchCodec(
        ("layer",),
        cos,
        torch.zeros_like(cos),
        page,
        bank=bank,
        observations=observations,
        paged_history=paged,
        encoder_backend=backend,
    )
    caches = {
        "layer": torch.randn((8, 4, page, 512), device=device, dtype=torch.bfloat16)
    }
    observations.prepare(["A"], ObservationGeometry((0, n), (n,), (True,)))
    observations.capture(
        "layer",
        torch.randn((n, 24, 256), device=device, dtype=torch.bfloat16),
        torch.randn((n, 24, 256), device=device, dtype=torch.bfloat16),
    )
    desc = HistoryDescriptor(
        "research", "append-only", page, HistoryKey("research", page, n, b"hash")
    )
    job = SaveJob(
        "A", desc, tuple(range(8)), codec.candidate_bytes(n), None, tuple(range(8)), n
    )
    assert codec.begin_save(job)
    history = codec.encode(job, caches)
    assert history is not None
    layer = history["layer"]
    layer.validate(n, device)
    from vllm.agentic_kv.research import admission

    original_projection = admission.projection
    original_exact = codec._exact_positions

    def uncached_projection(x, bank, *, norm=None):
        return original_projection(x, bank)

    def uncached_exact(job, native, head, positions, page_ids):
        return original_exact(
            job,
            native,
            head,
            positions,
            torch.tensor(job.block_ids, device=native.device, dtype=torch.long),
        )

    with monkeypatch.context() as reference:
        reference.setattr(codec, "encoder_backend", "reference")
        reference.setattr(admission, "projection", uncached_projection)
        reference.setattr(codec, "_exact_positions", uncached_exact)
        expected_layer = codec.encode(job, caches)["layer"]
    actual_pages = layer.pages if paged else (layer,)
    expected_pages = expected_layer.pages if paged else (expected_layer,)
    assert len(actual_pages) == len(expected_pages)
    for actual, expected_page in zip(actual_pages, expected_pages):
        for field in ("records", "k_codes", "v_codes", "k_scales", "bank_k", "bank_v"):
            assert torch.equal(getattr(actual, field), getattr(expected_page, field))
        assert actual.k_bases == expected_page.k_bases
        assert actual.v_bases == expected_page.v_bases
    records = (
        torch.cat([p.records for p in layer.pages], dim=1) if paged else layer.records
    )
    assert 0 < (records[:, :, 2] >= 0).sum() < n * 4
    assert not hasattr(layer, "auxiliary")
    assert codec.receipts[-1]["layers"][0]["prefill_samples"] == 32
    planner = _forge_planner(device, 1, n + page)
    planner.rotary[:, 0:64:4] = planner.rotary[:, 1:64:4] = 0.0625 * np.log2(np.e)
    planner.rotary[:, 64:66] = 0.0625 * np.log2(np.e)
    planner.lookup.copy_(build_decode_lookup(device))
    binding = planner.build([n + 1], [history])["layer"]
    q = torch.randn((1, 4, 6, 256), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    suffix = torch.zeros((1, page, 4, 256), device=device, dtype=torch.bfloat16)
    paged_decode(
        binding.kernel,
        binding.workspace,
        q,
        out,
        suffix,
        suffix,
        torch.zeros((1, 1), device=device, dtype=torch.int32),
        binding.routes,
    )
    k = torch.stack([codec._decoded(layer, h, 0, n, "key") for h in range(4)])
    v = torch.stack([codec._decoded(layer, h, 0, n, "value") for h in range(4)])
    k = torch.cat((k, torch.zeros_like(k[:, :1])), 1)
    v = torch.cat((v, torch.zeros_like(v[:, :1])), 1)
    expected = ((q.float() @ k.transpose(1, 2) / 16).softmax(-1) @ v).to(out.dtype)
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.02)
    codec.finish_save(job)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("backend", ["reference", "batched", "fused"])
def test_research_append_keeps_old_records_without_original_sources(paged, backend):
    """Only new rows are encoded; poisoned old native KV must never be read."""
    device = _forge_device()
    from vllm.agentic_kv.append_only_bank import AppendOnlyBank
    from vllm.agentic_kv.research.codec import ResearchCodec
    from vllm.agentic_kv.research.observations import (
        ObservationGeometry,
        QueryObservations,
    )
    from vllm.agentic_kv.save import SaveJob

    torch.manual_seed(7)
    page, n = 64, 512
    observations = QueryObservations(("layer",), 2, 4, device)
    bank = AppendOnlyBank(("layer",), 4, device)
    cos = torch.ones(n + page, 32, device=device)
    codec = ResearchCodec(
        ("layer",),
        cos,
        torch.zeros_like(cos),
        page,
        bank=bank,
        observations=observations,
        paged_history=paged,
        encoder_backend=backend,
    )
    caches = {
        "layer": torch.randn((9, 4, page, 512), device=device, dtype=torch.bfloat16)
    }
    previous = None
    old_descriptor = None
    saved_bank_k = saved_bank_v = None
    for turn, prefix in enumerate((n, n + page)):
        req = f"turn-{turn}"
        qcount = n if turn == 0 else page
        observations.prepare(
            [req], ObservationGeometry((0, qcount), (prefix,), (True,))
        )
        q = torch.randn((qcount, 24, 256), device=device, dtype=torch.bfloat16)
        observations.capture("layer", q, q)
        descriptor = HistoryDescriptor(
            req, "append-only", page, HistoryKey("test", page, prefix, req.encode())
        )
        blocks = tuple(range(8)) if turn == 0 else (8,)
        job = SaveJob(
            req,
            descriptor,
            blocks,
            codec.candidate_bytes(prefix),
            old_descriptor,
            blocks,
            prefix,
        )
        assert codec.begin_save(job)
        history = (
            codec.encode(job, caches)
            if previous is None
            else codec.extend(job, caches, previous)
        )
        assert history is not None
        layer = history["layer"]
        layer.validate(prefix, device)
        assert not hasattr(layer, "auxiliary")
        if previous is not None:
            old = previous["layer"]
            if paged:
                assert len(layer.pages) == len(old.pages) + 1
                assert all(a is b for a, b in zip(layer.pages, old.pages))
                assert not any(t is old.table for t in layer.tensors)
                old = old.pages[0]
                shared = layer.pages[0]
                assert all(
                    a.data_ptr() == b.data_ptr()
                    for a, b in zip(shared.tensors, old.tensors)
                )
            else:
                assert torch.equal(layer.records[:, :n], old.records)
            for head in () if paged else range(4):
                for data, offsets, prior, prior_offsets in (
                    (layer.k_codes, layer.k_bases, old.k_codes, old.k_bases),
                    (layer.v_codes, layer.v_bases, old.v_codes, old.v_bases),
                    (layer.k_scales, layer.k_bases, old.k_scales, old.k_bases),
                ):
                    count = (
                        prior_offsets[head + 1] if head < 3 else len(prior)
                    ) - prior_offsets[head]
                    assert torch.equal(
                        data[offsets[head] : offsets[head] + count],
                        prior[prior_offsets[head] : prior_offsets[head] + count],
                    )
            assert torch.equal(old.bank_k, saved_bank_k)
            assert torch.equal(old.bank_v, saved_bank_v)
        storages = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in layer.tensors
        }
        assert sum(storages.values()) <= codec.candidate_bytes(prefix)
        codec.finish_save(job)
        previous = history
        old_descriptor = descriptor
        if turn == 0:
            saved_bank_k = layer.bank_k.clone()
            saved_bank_v = layer.bank_v.clone()
            caches["layer"][:8].fill_(float("nan"))
    assert codec.receipts[-1]["base_tokens"] == n
    assert codec.receipts[-1]["encoded_tokens"] == page
    assert codec.receipts[-1]["old_rows_reselected"] == 0
    assert codec.receipts[-1]["originals_archive"] is False


@pytest.mark.parametrize("page", [16, 32, 832])
def test_page_table_preserves_sparse_attention_and_shared_prefix_after_retirement(page):
    """Page relocation must preserve decode, fast/precise prefill and ownership."""
    from vllm.agentic_kv.attention.pages import PagedHistoryLayer, split_new_pages
    from vllm.agentic_kv.attention.prefill import load_tiled_prefill
    from vllm.agentic_kv.residual_codec import ResidualCodec, build_decode_lookup
    from vllm.agentic_kv.save import SaveJob
    from vllm.agentic_kv.worker import ResidentDecode

    device = _forge_device()
    torch.manual_seed(190)
    n, queries, tail = 3 * page, 97, 133
    maximum = n + tail + queries
    cos = torch.ones((maximum, 32), device=device)
    codec = ResidualCodec(("layer",), cos, torch.zeros_like(cos), page)
    desc = HistoryDescriptor(
        "flat", "bank", page, HistoryKey("test", page, n, b"prefix")
    )
    native = torch.randn((5, 4, page, 512), device=device, dtype=torch.bfloat16)
    flat = codec.encode(SaveJob("A", desc, (2, 0, 4), 1 << 30), {"layer": native})[
        "layer"
    ]
    # Unequal sparse correction patterns, including a head without any correction.
    flat.records[0, :, 2:] = -1
    flat.records[1:, ::3, 2] = -1
    flat.records[1:, 1::4, 3] = -1
    pages = split_new_pages(flat, page)
    prior = PagedHistoryLayer.append(pages[:2])
    paged = PagedHistoryLayer.append(pages[2:], prior)
    assert all(a is b for a, b in zip(prior.pages, paged.pages))
    old_payload = tuple(t.clone() for p in prior.pages for t in p.tensors)
    planner = _forge_planner(
        device,
        queries,
        maximum,
        tiled_kernel=load_tiled_prefill(),
        max_decode_batch=2,
        prefill_parts=2,
    )
    planner.lookup.copy_(build_decode_lookup(device))
    planner.rotary[:, 0:64:4] = planner.rotary[:, 1:64:4] = 0.0625 * np.log2(np.e)
    planner.rotary[:, 64:66] = 0.0625 * np.log2(np.e)
    resident = ResidentDecode("test", planner, capacity_bytes=1 << 30, max_entries=4)
    old_desc = replace(
        desc, entry_id="old", key=replace(desc.key, prefix_tokens=2 * page)
    )
    new_desc = replace(desc, entry_id="paged")
    ready = torch.cuda.Event()
    ready.record()
    ready.synchronize()
    assert resident.register(old_desc, {"layer": prior}, ready)
    assert resident.register(new_desc, {"layer": paged}, ready)
    resident.retire(old_desc)
    del prior, pages
    # Physical suffix pages are deliberately non-monotonic, with poisoned holes.
    blocks = (tail + queries + page - 1) // page
    storage = torch.randn(
        (blocks + 3, page, 4, 512), device=device, dtype=torch.bfloat16
    )
    key, value = storage.split(256, dim=-1)
    ids = torch.arange(blocks, 0, -1, device=device, dtype=torch.int32)[None]
    for count, sample in ((1, False), (1, True), (queries, False)):
        start = n + tail
        q = torch.randn((count, 24, 256), device=device, dtype=torch.bfloat16)
        results, captured = [], []
        for history in ({"layer": flat}, resident.resolve(new_desc)):
            binding = planner.build([start + count], [history], query_lengths=(count,))[
                "layer"
            ]
            out = torch.empty_like(q)
            if count == 1:
                from vllm.agentic_kv.attention.forge import paged_decode

                workspace, destination, reduction = binding.workspace, None, None
                routes = binding.routes
                if sample:
                    from vllm.agentic_kv.attention.forge import DecodeWorkspace
                    from vllm.agentic_kv.statistics.buffers import (
                        StatisticsBuffers,
                        StatisticsCapacity,
                    )
                    from vllm.agentic_kv.statistics.forge import load_forge_reduction

                    workspace = DecodeWorkspace(workspace.plan, collect_statistics=True)
                    destination = StatisticsBuffers(
                        StatisticsCapacity(1, 1, 4, start + 1), device
                    )
                    destination.reset(0, start + 1)
                    routes = torch.tensor(
                        [[0, start + 1]], device=device, dtype=torch.int64
                    )
                    reduction = load_forge_reduction()
                    captured.append(destination)
                paged_decode(
                    binding.kernel,
                    workspace,
                    q.view(1, 4, 6, 256),
                    out.view(1, 4, 6, 256),
                    key,
                    value,
                    ids,
                    routes,
                    statistics=destination,
                    reduction=reduction,
                )
            else:
                binding.forward(q, out, key, value, ids)
            results.append(out)
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        if sample:
            for field in ("sums", "counts", "flags"):
                torch.testing.assert_close(
                    getattr(captured[0], field),
                    getattr(captured[1], field),
                    rtol=0,
                    atol=0,
                )
            assert not captured[1].flags.any()
    with pytest.raises(ValueError, match="format"):
        planner.build([n + 1, n + 1], [{"layer": flat}, {"layer": paged}])
    for before, after in zip(
        old_payload, (t for p in paged.pages[:2] for t in p.tensors)
    ):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    resident.retire(new_desc)
    assert resident.resident_bytes == 0


@pytest.mark.parametrize("allocated", [False, True])
def test_restored_gdn_ownership_transfers_without_touch_and_survives_native_cancel(
    setup, allocated
):
    from vllm.v1.core.external_prefix_manager import register_external_prefix_coverage

    connector, manager, _, _ = setup(
        64, forge=True, gdn=True, retain_gdn=True, save_tokens=32
    )
    gdn, pool = connector._gdn, manager.block_pool
    resumed = request("cpu-return", list(range(35)))
    key = HistoryKey(connector.namespace, 16, 32, resumed.block_hashes[1])
    block = pool.get_new_blocks(1)[0]
    gdn.adopt_restored("cpu-history", key, {1: block})
    checkpoint = gdn.lookup(32, key.prefix_hash, entry_id="cpu-history")
    assert checkpoint is not None and checkpoint.approximate
    assert block.ref_cnt == 1 and block.block_hash is None
    register_external_prefix_coverage(
        manager, resumed, 32, gdn_blocks=checkpoint.blocks
    )
    if allocated:
        assert manager.allocate_slots(resumed, 3, num_external_computed_tokens=32)
        assert block.ref_cnt == 2  # Provider hold plus native request adoption.
        gdn.discard_history("cpu-history")
        assert block.ref_cnt == 1  # Native request remains the source's owner.
    manager.free(resumed)  # Cancellation uses native cleanup in either phase.
    if not allocated:
        assert block.ref_cnt == 1
        gdn.discard_history("cpu-history")
    gdn.discard_history("cpu-history")  # Stale disposal is idempotent.
    assert block.ref_cnt == 0 and block.block_hash is None
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize(
    "invalid",
    [
        "groups",
        "duplicate-block",
        "foreign",
        "unheld",
        "shared",
        "cached",
        "hash-size",
        "unaligned",
        "too-long",
        "entry",
    ],
)
def test_restored_gdn_rejects_incoherent_destination_without_taking_holds(invalid):
    from vllm.agentic_kv.gdn import ResidentGDN
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

    pool = BlockPool(20, True, 16)
    foreign = BlockPool(20, True, 16)
    gdn = ResidentGDN(pool, (1, 2), 1, 32, 64)
    a, b = pool.get_new_blocks(2)
    blocks = {1: a, 2: b}
    key, entry = HistoryKey("model", 16, 32, b"prefix"), "restored"
    if invalid == "groups":
        blocks.pop(2)
    elif invalid == "duplicate-block":
        blocks[2] = a
    elif invalid == "foreign":
        blocks[2] = foreign.get_new_blocks(1)[0]
    elif invalid == "unheld":
        blocks[2] = pool.blocks[-1]
    elif invalid == "shared":
        pool.touch([a])
    elif invalid == "cached":
        a.set_block_hash(make_block_hash_with_group_id(BlockHash(b"cached"), 1), 32)
    elif invalid == "hash-size":
        key = replace(key, hash_block_size=8)
    elif invalid == "unaligned":
        key = replace(key, prefix_tokens=48)
    elif invalid == "too-long":
        key = replace(key, prefix_tokens=96)
    elif invalid == "entry":
        entry = ""
    refs = a.ref_cnt, b.ref_cnt
    with pytest.raises(ValueError, match="private block ownership"):
        gdn.adopt_restored(entry, key, blocks)
    assert gdn.published == {} and (a.ref_cnt, b.ref_cnt) == refs
    a.reset_hash()
    pool.free_blocks([a] * a.ref_cnt + [b] * b.ref_cnt)


def test_restored_gdn_duplicate_or_capacity_failure_preserves_existing_generation():
    from vllm.agentic_kv.gdn import ResidentGDN
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(12, True, 16)
    gdn = ResidentGDN(pool, (1,), 1, 16, 64)
    original, candidate = pool.get_new_blocks(2)
    key = HistoryKey("model", 16, 32, b"prefix")
    gdn.adopt_restored("ready", key, {1: original})
    for entry in ("ready", "other"):
        with pytest.raises(ValueError, match="private block ownership"):
            gdn.adopt_restored(entry, key, {1: candidate})
        assert original.ref_cnt == candidate.ref_cnt == 1
    assert gdn.lookup(32, b"other", entry_id="ready") is None
    assert gdn.lookup(32, key.prefix_hash, entry_id="ready").blocks == {1: original}
    gdn.close()
    assert original.ref_cnt == 0 and candidate.ref_cnt == 1
    pool.free_blocks([candidate])


def test_cpu_preemption_quarantines_checkpoint_sources_and_rejects_later_save(setup):
    from vllm.agentic_kv.cpu_checkpoints import CPUCheckpointCopies

    connector, manager, _, _ = setup(
        64, forge=True, gdn=True, retain_gdn=True, save_tokens=32
    )
    connector._cpu_mode = True
    connector._cpu_copies = CPUCheckpointCopies(connector._gdn, 2)
    req = request("preempted-source", list(range(35)))
    manager.new_step_starts()
    assert manager.allocate_slots(req, 16) is not None
    offers = manager.take_boundary_state_offloads()
    output = SchedulerOutput.make_empty()
    output.kv_connector_block_state = SimpleNamespace(
        req_ids={req.request_id}, boundary_state_offloads=offers
    )
    first = connector.build_connector_meta(output)
    (ticket,) = first.checkpoint_copies
    source = manager.block_pool.blocks[ticket.gdn_blocks[0][1]]
    original_refs = source.ref_cnt
    assert original_refs >= 2

    # Native preemption drops its ownership; the asynchronous copy still owns
    # one extra reference until the worker acknowledges its completion fence.
    output.preempted_req_ids = {req.request_id}
    preempted = connector.build_connector_meta(output)
    assert preempted.discarded_checkpoint_sources == (req.request_id,)
    assert preempted.checkpoint_copies == ()
    assert req.request_id not in connector._gdn.captured
    assert source.ref_cnt == original_refs - 1
    manager.free(req)
    assert source.ref_cnt == 1

    # The worker quarantines snapshots before processing further copy commands.
    checkpoint_store = Mock()
    connector._cpu_storage = SimpleNamespace(checkpoint_store=checkpoint_store)
    connector.bind_connector_metadata(preempted)
    connector.start_load_kv(None)
    checkpoint_store.discard_request.assert_called_once_with(req.request_id)
    checkpoint_store.submit.assert_not_called()
    connector.clear_connector_metadata()
    connector._cpu_storage = None

    # A recomputed boundary has a different source. It must not be offered under
    # the old request+position identity, either before or after the old D2H ack.
    req.num_preemptions += 1
    manager.new_step_starts()
    assert manager.allocate_slots(req, 16) is not None
    output.preempted_req_ids = set()
    output.kv_connector_block_state.boundary_state_offloads = (
        manager.take_boundary_state_offloads()
    )
    assert connector.build_connector_meta(output).checkpoint_copies == ()
    assert connector._cpu_copies.acknowledge(ticket)
    assert source.ref_cnt == 0
    assert connector.build_connector_meta(output).checkpoint_copies == ()
    assert req.request_id not in connector._gdn.captured
    req.num_computed_tokens = 32
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    assert connector.request_finished_all_groups(
        req, manager.get_block_ids(req.request_id)
    ) == (False, None)
    assert connector._pending_save is None
    assert req.request_id not in connector._cpu_preempted_sources
    manager.free(req)


def test_stale_cpu_stage_failure_does_not_evict_new_generation_or_request_lease(setup):
    from vllm.agentic_kv.cpu_placement import CPUPlacement

    connector, manager, _, _ = setup(
        64, forge=True, gdn=True, retain_gdn=True, save_tokens=64
    )
    req = request("waiting-for-stage")
    history = publish(connector, req)
    descriptor = HistoryDescriptor.from_history(history)
    placement = CPUPlacement(connector._gdn, 1024, 1)
    connector._cpu_placement = placement
    connector._cpu_gpu_sizes[history.entry_id] = 100
    assert placement.ensure(descriptor, 100, lambda _: False) == "pending"
    (old,), _ = placement.take_operations()
    assert placement.acknowledge_stage(old, False)
    assert placement.ensure(descriptor, 100, lambda _: False) == "pending"
    (current,), _ = placement.take_operations()
    lease = connector.history_store.acquire_matching(
        req.request_id, connector.namespace, req.block_hashes, 16, req.num_tokens
    )
    assert lease is not None
    admission = SimpleNamespace(lease=lease, submitted=False)
    connector._admissions[req.request_id] = admission

    # A delayed duplicate failure belongs to the previous operation generation.
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=AgenticKVReady((), staged=((old, False, 0),))
        )
    )
    assert connector._admissions[req.request_id] is admission
    assert connector.history_store.is_leased(history.entry_id)
    assert connector._cpu_gpu_sizes[history.entry_id] == 100
    assert connector.history_store.disposable() == ()
    assert placement.reserved_bytes == 100 and placement.contains(descriptor)
    assert placement.acknowledge_stage(current, True, 100)
    assert placement.lookup_ready(descriptor) == current
    connector.history_store.release(lease)
    connector._admissions.clear()
    assert placement.retire(descriptor, connector.history_store.is_leased)
    _, (retired,) = placement.take_operations()
    assert placement.acknowledge_disposed(retired)
