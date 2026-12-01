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
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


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
    ):
        heads, size, dtype = (
            (4, 256, torch.bfloat16) if forge else (1, 1, torch.float32)
        )
        cache = configure_external_prefix_groups(
            KVCacheConfig(
                num_blocks,
                [],
                [
                    KVCacheGroupSpec(
                        ["layer"],
                        FullAttentionSpec(
                            block_size, num_kv_heads=heads, head_size=size, dtype=dtype
                        ),
                    )
                ],
            )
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


def test_pending_save_is_a_miss_without_waiting(setup):
    connector, _, _, _ = setup()
    assert connector.history_store.reserve("pending", 100)
    assert connector.get_num_new_matched_tokens(request(), 0) == (0, False)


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


def _forge_planner(device, max_batch, max_seq_len):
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
    )


@pytest.mark.parametrize("reject", [False, True], ids=["publish", "reject"])
def test_native_finish_saves_pages_and_returning_turn_reads_history(
    setup, monkeypatch, reject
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
    admission, manager, config, cache_config = setup(
        5, forge=True, block_size=page, save_tokens=2 * page
    )
    connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.WORKER, cache_config
    )
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector)
    scheduler = create_scheduler(
        max_num_seqs=1,
        num_blocks=5,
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
    planner = _forge_planner(device, 1, 256)
    score_scale = 0.0625 * 1.4426950408889634
    planner.rotary[:, :64].view(-1, 16, 4)[::2, :, :2] = score_scale
    planner.rotary[:, :64].view(-1, 16, 4)[1::2, :, 2:] = score_scale
    planner.rotary[:, 64:66] = score_scale
    resident = ResidentDecode(
        "test-engine", planner, capacity_bytes=16_000, max_entries=2
    )
    connector.install_resident_decode(resident)
    cache = torch.zeros(5, 4, page, 512, device=device, dtype=torch.bfloat16)
    worker = ActiveKVConnector(config, {"layer": cache})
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
        source, tail = prefill.scheduled_new_reqs[0].block_ids[0]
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
        assert manager.reset_prefix_cache()
        # The return must read the published history even after native reuse.
        cache[source].fill_(float("nan"))
        scheduler.add_request(returning("return"))
        resumed = scheduler.schedule()
        if reject:
            assert (
                resident.resident_bytes == admission.history_store.resident_bytes == 0
            )
            assert not resumed.kv_connector_metadata.histories
            assert resumed.num_scheduled_tokens == {"return": page + 1}
            return

        assert (
            admission.history_store.resident_bytes == resident.resident_bytes == 12_424
        )
        assert resumed.kv_connector_metadata.histories == {"return": job.descriptor}
        assert resumed.num_scheduled_tokens == {"return": 1}
        (suffix,) = resumed.scheduled_new_reqs[0].block_ids[0]
        slot = torch.tensor([suffix * page], device=device)
        meta = ForgeAiterMetadataBuilder.__new__(ForgeAiterMetadataBuilder).build(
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
        query = torch.ones(1, 24, 256, device=device, dtype=cache.dtype)
        query[..., 32] = 3
        suffix_key = torch.zeros_like(keys[-1:])
        suffix_value = torch.full_like(suffix_key, 7)
        output = torch.empty_like(query)
        with override_forward_context(
            ForwardContext({"layer": layer}, {"layer": meta}, {"layer": slot})
        ):
            worker.pre_forward(resumed, request_ids=["return"])
            layer.impl.do_kv_cache_update(layer, suffix_key, suffix_value, cache, slot)
            layer.impl.forward(
                layer, query, suffix_key, suffix_value, cache, meta, output
            )
            worker.finish_forward()
            worker.post_forward(set())
        dense_keys = torch.cat((keys[:page], suffix_key)).float()
        dense_values = torch.cat((values[:page], suffix_value)).float()
        scores = torch.einsum("hqd,thd->hqt", query.view(4, 6, 256).float(), dense_keys)
        expected = torch.einsum("hqt,thd->hqd", (scores / 16).softmax(-1), dense_values)
        torch.testing.assert_close(
            output, expected.reshape_as(output).to(output.dtype), rtol=0.01, atol=0.01
        )
    finally:
        release.set()
        connector.shutdown()


@pytest.mark.parametrize("aiter", [False, True], ids=["triton", "aiter-unified"])
@pytest.mark.parametrize("prefill_queries", [1, 3])
def test_native_returning_prefill_decode_and_cancellation(
    setup, monkeypatch, aiter, prefill_queries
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
    resident = ResidentDecode(
        "test-engine",
        _forge_planner(device, 2 * prefill_queries, 256),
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
