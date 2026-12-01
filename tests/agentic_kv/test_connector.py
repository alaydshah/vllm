# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.agentic_kv.connector import AgenticKVConnector, AgenticKVMetadata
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
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


@pytest.fixture
def setup():
    init_none_hash(sha256)

    def create(num_blocks=12, *, forge=False):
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
                            16, num_kv_heads=heads, head_size=size, dtype=dtype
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
                    "history_capacity_bytes": 300,
                    "history_max_entries": 3,
                },
            ),
            use_v2_model_runner=True,
            speculative_config=None,
            parallel_config=ParallelConfig(),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        )
        connector = KVConnectorFactory.create_connector(
            config, KVConnectorRole.SCHEDULER, cache
        )
        assert isinstance(connector, AgenticKVConnector)
        manager = KVCacheManager(cache, 256, 16, 16, enable_caching=True)
        connector.bind_kv_cache_manager(manager)
        return connector, manager, config, cache

    return create


def request(name="A", tokens=None):
    return Request(
        name,
        list(range(81)) if tokens is None else tokens,
        SamplingParams(),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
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


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip), reason="ROCm"
)
def test_native_resident_decode_and_cancelled_reader_completion(setup, monkeypatch):
    """One scheduled request reaches Forge using the native connector callbacks."""
    from tests.v1.core.utils import create_scheduler
    from vllm.agentic_kv.attention.backend import (
        DecodeBinding,
        ForgeAttentionBackend,
        ForgeAttentionImpl,
        ForgeMetadataBuilder,
    )
    from vllm.agentic_kv.attention.forge import (
        DecodeWorkspace,
        PagedDecodePlan,
        load_paged_forge,
    )
    from vllm.agentic_kv.worker import ResidentDecode
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.attention.attention import (
        unified_attention_with_output,
        unified_kv_cache_update,
    )
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        pytest.skip("Forge requires gfx950")

    admission, manager, config, cache_config = setup(3, forge=True)
    config.kv_transfer_config.kv_connector_extra_config[
        "experimental_resident_decode"
    ] = True
    connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.WORKER, cache_config
    )
    assert isinstance(connector, AgenticKVConnector)
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector)
    scheduler = create_scheduler(
        num_blocks=3,
        max_num_batched_tokens=128,
        max_model_len=256,
        skip_tokenizer_init=True,
        use_v2_model_runner=True,
    )
    scheduler.kv_cache_config = cache_config
    scheduler.kv_cache_manager = manager
    scheduler.connector = admission
    req = request(tokens=list(range(17)))
    history = SavedHistory(
        "fixed",
        16,
        16,
        "bank1",
        100,
        object(),
        HistoryKey("test-engine", 16, 16, req.block_hashes[0]),
    )

    device = torch.device("cuda", torch.accelerator.current_device_index())
    # Zero K, unit V and absent corrections give an independent dense reference.
    records = torch.tensor(
        [[0, 0x3C003C00, -1, -1]] * 64, device=device, dtype=torch.int32
    )
    payloads = (
        records,
        torch.zeros(64, device=device, dtype=torch.uint8),
        torch.zeros(68, device=device, dtype=torch.uint8),
        torch.zeros(1, device=device),
        torch.zeros(256, device=device),
        torch.ones(256, device=device),
    )
    plan = PagedDecodePlan(
        meta=torch.tensor(
            [[h * 16, 16, 1, 0, 0, 0, 0, h, 1, 0] for h in range(4)],
            device=device,
        ),
        jobs=torch.tensor(
            [
                [h, 0, 0, 17, 16, 17, h * 16, 0, 0, 0, 0, 0, h, 0, 0, 0]
                for h in range(4)
            ],
            device=device,
            dtype=torch.int32,
        ),
        owner_ptrs=torch.tensor(
            [[*(tensor.data_ptr() for tensor in payloads), 0, 0]] * 4,
            device=device,
        ),
        rotary=torch.zeros(16, 68, device=device),
        lookup=torch.zeros(512, 4, device=device),
        payloads=payloads,
        batch=1,
        max_seq_len=17,
    )
    binding = DecodeBinding(
        load_paged_forge(),
        DecodeWorkspace(plan, collect_statistics=False),
        torch.full((1, 2), -1, dtype=torch.int64, device=device),
    )
    ready = torch.cuda.Event()
    with pytest.raises(ValueError, match="not ready"):
        ResidentDecode(
            HistoryDescriptor.from_history(history), 17, {"layer": binding}, ready
        )
    ready.record()
    ready.synchronize()
    connector.install_resident_decode(
        ResidentDecode(
            HistoryDescriptor.from_history(history), 17, {"layer": binding}, ready
        )
    )
    assert admission.history_store.reserve("fixed", 100)
    admission.history_store.publish("fixed", history)
    scheduler.add_request(req)
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens == {"A": 1}
    assert scheduled.has_sync_kv_loads
    (native_block,) = scheduled.scheduled_new_reqs[0].block_ids[0]

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = RequestState(1, 256, 8, 0, 256, device)
    runner.block_tables = BlockTables([16], 1, 8, [2], device, [16])
    runner.attn_groups = [[SimpleNamespace(backend=ForgeAttentionBackend)]]
    runner.model_state = Mock()
    runner.lora_state = Mock()
    runner.adaptive_verification = runner.pooling_runner = runner.pp_handler = None
    runner.encoder_cache = runner.prompt_logprobs_worker = runner.sampler = None
    runner.is_last_pp_rank = False
    runner.pcp_manager = None
    runner.add_requests(scheduled)
    runner.block_tables.apply_staged_writes()
    (table,), (slots,) = runner.prepare_attn(
        SimpleNamespace(
            idx_mapping=torch.tensor([0], dtype=torch.int32, device=device),
            num_reqs_after_padding=1,
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
            positions=torch.tensor([16], dtype=torch.int64, device=device),
            num_tokens_after_padding=1,
        )
    )
    assert slots.item() == native_block * 16
    layer_metadata = ForgeMetadataBuilder(None, [], None, device).build(
        0,
        SimpleNamespace(
            causal=True,
            max_query_len=1,
            num_reqs=1,
            num_actual_tokens=1,
            block_table_tensor=table,
            slot_mapping=slots,
            seq_lens_cpu_upper_bound=torch.tensor([17]),
        ),
    )
    kv = torch.zeros(3, 4, 16, 512, device=device, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        layer_name="layer",
        impl=ForgeAttentionImpl(24, 256, 0.0625, 4, None, None, "auto"),
        kv_cache=kv,
        _k_scale=torch.ones((), device=device),
        _v_scale=torch.ones((), device=device),
    )
    worker = ActiveKVConnector(config, {"layer": kv})
    context = ForwardContext(
        {"layer": layer}, {"layer": layer_metadata}, {"layer": slots}
    )
    query = torch.zeros(1, 24, 256, device=device, dtype=torch.bfloat16)
    key = torch.zeros(1, 4, 256, device=device, dtype=torch.bfloat16)
    value = torch.full_like(key, 18)
    output = torch.empty_like(query)
    completion = torch.cuda.Event()

    class ControlledCompletion:
        allow_query = False

        def record(self, stream):
            completion.record(stream)

        def query(self):
            return self.allow_query and completion.query()

    controlled = ControlledCompletion()
    with override_forward_context(context):
        worker.pre_forward(scheduled, request_ids=["A"])
        dep = unified_kv_cache_update(key, value, "layer")
        unified_attention_with_output(
            query, key, value, output, "layer", kv_cache_dummy_dep=dep
        )
        # Keep the real GPU event and force a reproducible pending observation.
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "Event", lambda: controlled)
            worker.finish_forward()
        assert worker.post_forward(set()).finished_sending is None

        scheduler.finish_requests(["A"], RequestStatus.FINISHED_ABORTED)
        finished = scheduler.schedule()
        runner.finish_requests(finished)
        assert runner.req_states.num_reqs == 0
        assert "A" in scheduler.requests
        assert admission.history_store.evict("fixed") is None
        assert worker.no_forward(finished).kv_connector_output is None
        assert scheduler.has_requests()

        completion.synchronize()
        controlled.allow_query = True
        torch.testing.assert_close(output, torch.full_like(query, 2), rtol=0, atol=0)
        torch.testing.assert_close(kv[native_block, :, 0, 256:], value[0])
        completed = worker.no_forward(scheduler.schedule()).kv_connector_output
        assert completed.finished_sending == {"A"}
        scheduler._update_from_kv_xfer_finished(completed)
        assert "A" not in scheduler.requests
        assert admission.history_store.evict("fixed") is history
        assert not scheduler.has_requests()
