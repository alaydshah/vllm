# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest

from vllm.agentic_kv.history import HistoryKey, SavedHistory
from vllm.agentic_kv.store import HistoryStore


def _cpu_prefix(cache, key, *, anchor=None, parent=None, source="execution"):
    reservation = cache.reserve(60)
    assert reservation is not None
    owned_anchor = anchor is None
    anchor = anchor or cache.put_anchor(reservation, b"a" * 10)
    page = cache.put_page(
        reservation, key, b"p" * 20, (anchor,), source=source, parent=parent
    )
    gdn = cache.put_gdn(reservation, key, b"g" * 30, source=source)
    assert cache.publish(page, gdn)
    result = anchor.resource, page.resource, gdn.resource
    page.release()
    gdn.release()
    if owned_anchor:
        anchor.release()
    reservation.close()
    return result


def test_cpu_page_gc_keeps_shared_parent_and_releases_only_its_checkpoint():
    from vllm.agentic_kv.cpu_cache import CPUPageCache

    cache = CPUPageCache(1000, 8, 100, 16)
    first = HistoryKey("model", 16, 16, b"page1")
    second = replace(first, prefix_tokens=32, prefix_hash=b"page2")
    a, p, g = _cpu_prefix(cache, first)
    anchor, parent = cache.retain(a), cache.retain(p)
    _, child, child_gdn = _cpu_prefix(cache, second, anchor=anchor, parent=parent)
    anchor.release()
    parent.release()
    assert cache.resident_bytes == 110
    assert cache.retire(first)
    assert not cache.contains(g)
    assert all(cache.contains(x) for x in (a, p, child, child_gdn))
    assert cache.resident_bytes == 80
    assert cache.retire(second)
    assert cache.resident_bytes == cache.reserved_bytes == 0
    assert not any(cache.contains(x) for x in (a, p, child, child_gdn))


def test_cpu_eviction_waits_for_gpu_or_transfer_lease_before_freeing_anchors():
    from vllm.agentic_kv.cpu_cache import CPUPageCache

    cache = CPUPageCache(60, 4, 100, 16)
    key = HistoryKey("model", 16, 16, b"prefix")
    a, p, g = _cpu_prefix(cache, key)
    lease = cache.acquire(key)
    transfer = lease.clone()
    assert cache.reserve(1) is None  # LFU cannot free an in-use prefix.
    assert cache.retire(key) and cache.acquire(key) is None
    lease.release()
    assert cache.resident_bytes == 60
    assert all(cache.contains(x) for x in (a, p, g))
    transfer.release()
    transfer.release()  # Stale completion must not change another generation.
    assert cache.resident_bytes == 0
    with pytest.raises(ValueError, match="reclaimed"):
        cache.retain(a)


def test_cpu_lfu_counts_use_once_not_polling_and_new_objects_never_alias_old_ids():
    from vllm.agentic_kv.cpu_cache import CPUPageCache

    cache = CPUPageCache(120, 4, 100, 16)
    hot = HistoryKey("model", 16, 16, b"hot")
    cold = replace(hot, prefix_hash=b"cold")
    _, _, _ = _cpu_prefix(cache, hot)
    cold_anchor, _, _ = _cpu_prefix(cache, cold)
    for _ in range(5):
        assert cache.lookup("model", [b"cold"], 16, 17) == cold
    lease = cache.acquire(hot)
    cache.mark_used(lease)
    cache.mark_used(lease)
    lease.release()
    reservation = cache.reserve(60)
    assert reservation is not None
    assert cache.acquire(cold) is None and not cache.contains(cold_anchor)
    replacement = cache.put_anchor(reservation, b"new")
    assert replacement.resource != cold_anchor
    assert cache.lookup("other-model", [b"hot"], 16, 17) is None
    replacement.release()
    reservation.close()
    assert cache.reserved_bytes == 0


def test_cpu_restart_rejects_wrong_boundary_or_different_execution_atomically():
    from vllm.agentic_kv.cpu_cache import CPUPageCache

    cache = CPUPageCache(1000, 8, 100, 16)
    key = HistoryKey("model", 16, 16, b"prefix")
    reservation = cache.reserve(100)
    anchor = cache.put_anchor(reservation, b"anchor")
    page = cache.put_page(reservation, key, b"page", (anchor,), source="A")
    for checkpoint_key, source in [
        (key, "B"),
        (replace(key, prefix_hash=b"other"), "A"),
    ]:
        gdn = cache.put_gdn(reservation, checkpoint_key, b"state", source=source)
        with pytest.raises(ValueError, match="one execution"):
            cache.publish(page, gdn)
        gdn.release()
    assert cache.acquire(key) is None
    page.release()
    anchor.release()
    reservation.close()
    assert cache.resident_bytes == cache.reserved_bytes == 0


def test_cpu_bank_resumes_after_gc_without_changing_live_anchor_slots():
    from vllm.agentic_kv.cpu_bank import CPUAnchorBank
    from vllm.agentic_kv.cpu_cache import CPUPageCache

    cache = CPUPageCache(1000, 8, 100, 16)
    bank = CPUAnchorBank(cache, 2, 10)
    first, second = bank.reserve(), bank.reserve()
    assert (first.slot, second.slot) == (0, 1)
    a, b = first.commit(b"a" * 10), second.commit(b"b" * 10)
    key = HistoryKey("model", 16, 16, b"prefix")
    _cpu_prefix(cache, key, anchor=a)
    a.release()
    assert bank.reserve() is None
    gpu = bank.snapshot()
    assert cache.retire(key)
    # A queued transfer/reader still needs the old anchor, even without a prefix.
    assert bank.reserve() is None
    old_identity = gpu[0].resource
    gpu[0].release()
    admission = bank.reserve()
    assert admission.slot == 0
    new = admission.commit(b"c" * 10)
    assert new.resource != old_identity
    assert gpu[1].snapshot()[b.resource].data == b"b" * 10
    assert not cache.contains(old_identity)
    gpu[1].release()
    b.release()
    new.release()
    assert cache.resident_bytes == cache.reserved_bytes == 0


def test_cpu_bank_aborted_or_invalid_admission_does_not_leak_capacity():
    from vllm.agentic_kv.cpu_bank import CPUAnchorBank
    from vllm.agentic_kv.cpu_cache import CPUPageCache

    cache = CPUPageCache(100, 8, 100, 16)
    bank = CPUAnchorBank(cache, 1, 10)
    ticket = bank.reserve()
    assert bank.reserve() is None and cache.reserved_bytes == 10
    with pytest.raises(ValueError, match="size"):
        ticket.commit(b"wrong")
    ticket.close()
    ticket.close()
    assert cache.reserved_bytes == 0
    with pytest.raises(ValueError, match="stale"):
        ticket.commit(b"a" * 10)
    replacement = bank.reserve()
    assert replacement.slot == ticket.slot
    anchor = replacement.commit(b"b" * 10)
    anchor.release()
    assert cache.resident_bytes == cache.reserved_bytes == 0


def entry(name="v1", size=100):
    return SavedHistory(name, 64, 16, "bank7", size, object())


def test_retry_holds_once_and_cancel_allows_eviction():
    store = HistoryStore(200, 2)
    assert store.reserve("save", 100)
    assert store.acquire("A", "v1") is None  # Reserved does not mean ready.
    history = entry()
    store.publish("save", history)
    lease = store.acquire("A", "v1")
    assert lease is not None
    assert store.acquire("A", "v1") is lease
    assert store.evict("v1") is None
    store.release(lease)
    store.release(lease)
    assert store.evict("v1") is history
    assert store.resident_bytes == 100
    store.confirm_disposed(history)
    store.confirm_disposed(history)
    assert store.resident_bytes == store.reserved_bytes == 0


def test_multiple_readers_and_stale_completion():
    store = HistoryStore(200, 2)
    store.reserve("save", 100)
    store.publish("save", entry())
    a = store.acquire("A", "v1")
    b = store.acquire("B", "v1")
    assert a is not None and b is not None
    store.release(a)
    newer_a = store.acquire("A", "v1")
    assert newer_a is not None and newer_a is not a
    store.release(a)
    store.release(b)
    assert store.evict("v1") is None
    store.release(newer_a)
    assert store.evict("v1") is not None


def test_reservations_charge_publication_overlap_and_preserve_old_entry():
    store = HistoryStore(200, 3)
    assert store.reserve("old", 120)
    store.publish("old", entry("old", 120))
    assert not store.reserve("new", 100)
    assert store.resident_bytes == 120
    assert store.reserve("new", 80)
    with pytest.raises(ValueError, match="reservation"):
        store.publish("new", entry("new", 81))
    assert store.reserved_bytes == 80
    store.abort("new")
    store.abort("new")
    assert store.reserved_bytes == 0
    assert store.acquire("A", "old") is not None


def test_replacement_retires_lookup_but_charges_readers_until_worker_disposal():
    store = HistoryStore(200, 1, replacement_slots=1)
    old = publish_keyed(store, "old")
    lease = store.acquire("reader", "old")
    assert not store.reserve("unrelated", 100)
    assert store.reserve("new", 100, replaces="old")
    assert not store.reserve("third", 1, replaces="old")
    new = replace(old, entry_id="new", bank_version="new")
    store.publish("new", new)
    assert store.resident_bytes == 200
    assert store.acquire("late", "old") is None
    assert store.acquire("new-reader", "new").history is new
    assert store.disposable() == ()
    store.release(lease)
    assert store.disposable() == (old,)
    assert not store.reserve("next", 1, replaces="new")
    store.confirm_disposed(old)
    assert store.resident_bytes == 100
    assert store.reserve("next", 100, replaces="new")


def test_failed_replacement_keeps_old_history_and_releases_only_candidate_budget():
    store = HistoryStore(200, 1, replacement_slots=1)
    old = publish_keyed(store, "old")
    assert store.reserve("new", 100, replaces="old")
    store.abort("new")
    assert store.acquire("reader", "old").history is old
    assert store.resident_bytes == 100 and store.reserved_bytes == 0


def test_entry_limit_and_generation_are_immutable():
    store = HistoryStore(1000, 1)
    assert store.reserve("save", 100)
    assert store.reserve("save", 100)
    assert not store.reserve("second", 1)
    with pytest.raises(ValueError, match="change"):
        store.reserve("save", 101)
    store.publish("save", entry())
    assert not store.reserve("second", 1)
    with pytest.raises(ValueError, match="immutable"):
        store.publish("save", entry())
    assert store.acquire("A", "v1") is not None
    with pytest.raises(ValueError, match="different"):
        store.acquire("A", "v2")


@pytest.mark.parametrize(
    "tokens,block_size,size", [(0, 16, 10), (65, 16, 10), (64, 0, 10), (64, 16, 0)]
)
def test_invalid_history_is_rejected(tokens, block_size, size):
    with pytest.raises(ValueError):
        SavedHistory("v1", tokens, block_size, "bank7", size, object())


def test_eviction_does_not_return_capacity_before_disposal():
    store = HistoryStore(100, 1)
    store.reserve("save", 100)
    history = entry()
    store.publish("save", history)
    assert store.evict("v1") is history
    assert store.acquire("A", "v1") is None
    assert not store.reserve("next", 100)
    store.confirm_disposed(history)
    assert store.reserve("next", 100)


def publish_keyed(store, name, tokens=64, prefix_hash=b"h8"):
    key = HistoryKey("engine1", 8, tokens, prefix_hash)
    history = replace(entry(name), prefix_tokens=tokens, key=key)
    assert store.reserve(name, 100)
    store.publish(name, history)
    return history


HASHES = [f"h{i}".encode() for i in range(1, 9)]


def test_matching_uses_longest_ready_prefix_and_keeps_prompt_token():
    store = HistoryStore(300, 3)
    publish_keyed(store, "short", 32, b"h4")
    publish_keyed(store, "long")
    store.reserve("pending", 100)
    # Native hash size (8) need not equal the saved page size (16).
    lease = store.acquire_matching("A", "engine1", HASHES, 8, 65)
    assert lease is not None and lease.history.entry_id == "long"
    lease = store.acquire_matching("B", "engine1", HASHES, 8, 64)
    assert lease is not None and lease.history.entry_id == "short"
    assert store.acquire_matching("C", "engine1", HASHES, 8, 32) is None


def test_matching_rejects_different_namespace_hash_or_hash_size():
    store = HistoryStore(100, 1)
    publish_keyed(store, "saved")
    assert store.acquire_matching("A", "engine2", HASHES, 8, 65) is None
    assert store.acquire_matching("A", "engine1", HASHES, 16, 65) is None
    changed = [*HASHES[:-1], b"different-salt-or-prefix"]
    assert store.acquire_matching("A", "engine1", changed, 8, 65) is None
    assert store.acquire_matching("A", "engine1", [], 8, 65) is None
    assert store.acquire_matching("A", "engine1", HASHES, 8, 65) is not None
    with pytest.raises(ValueError, match="identity"):
        store.acquire_matching("A", "engine1", changed, 8, 65)


def test_publication_during_retry_preserves_leased_generation():
    store = HistoryStore(300, 3)
    publish_keyed(store, "old", 32, b"h4")
    lease = store.acquire_matching("A", "engine1", HASHES, 8, 65)
    assert lease is not None
    publish_keyed(store, "replacement", 32, b"h4")
    publish_keyed(store, "longer")
    assert store.acquire_matching("A", "engine1", HASHES, 8, 65) is lease
    newer = store.acquire_matching("B", "engine1", HASHES, 8, 65)
    assert newer is not None and newer.history.entry_id == "longer"
    store.release(lease)
    assert store.evict("old") is lease.history
    replacement = store.acquire_matching("C", "engine1", HASHES, 8, 64)
    assert replacement is not None
    assert replacement.history.entry_id == "replacement"


def test_eviction_removes_lookup_before_disposal_credit():
    store = HistoryStore(100, 1)
    history = publish_keyed(store, "saved")
    assert store.evict("saved") is history
    assert store.acquire_matching("A", "engine1", HASHES, 8, 65) is None
    assert not store.reserve("next", 100)
    store.confirm_disposed(history)
    assert store.reserve("next", 100)


def test_saved_identity_must_cover_same_prefix():
    with pytest.raises(ValueError, match="saved prefix"):
        replace(entry(), key=HistoryKey("engine1", 8, 32, b"h4"))


def _placement_cache(capacity=100, entries=2, native_blocks=16):
    """Model only native block holds; real native adoption is tested separately."""
    from types import SimpleNamespace

    from vllm.agentic_kv.cpu_placement import CPUPlacement
    from vllm.agentic_kv.history import HistoryDescriptor

    blocks = [SimpleNamespace(block_id=i, ref_cnt=0) for i in range(native_blocks)]

    def free_count():
        return sum(b.ref_cnt == 0 for b in blocks[1:])

    def allocate(count):
        selected = [b for b in blocks[1:] if b.ref_cnt == 0][:count]
        assert len(selected) == count
        for block in selected:
            block.ref_cnt = 1
        return selected

    def free(held):
        for block in held:
            assert block.ref_cnt > 0
            block.ref_cnt -= 1

    pool = SimpleNamespace(
        num_gpu_blocks=native_blocks,
        blocks=blocks,
        hash_block_size=16,
        get_num_free_blocks=free_count,
        get_new_blocks=allocate,
        free_blocks=free,
    )
    published = {}

    def adopt(entry_id, key, owned):
        assert entry_id not in published and owned.keys() == {1}
        assert all(b.ref_cnt == 1 for b in owned.values())
        published[entry_id] = key, dict(owned)

    def discard(entry_id):
        if entry_id in published:
            free(published.pop(entry_id)[1].values())

    gdn = SimpleNamespace(
        pool=pool,
        groups=frozenset({1}),
        group_ids=[1],
        published_capacity=entries,
        max_pinned_blocks=entries + 1,
        max_tokens=128,
        alignment=16,
        adopt_restored=adopt,
        discard_history=discard,
        published=published,
    )
    cache = CPUPlacement(gdn, capacity, entries)

    def descriptor(name):
        return HistoryDescriptor(
            name, "bank", 16, HistoryKey("model", 16, 32, name.encode())
        )

    return cache, gdn, descriptor


def test_cpu_placement_retries_hold_once_and_eviction_waits_for_disposal():
    cache, gdn, descriptor = _placement_cache()
    a, b = descriptor("A"), descriptor("B")
    leased: set[str] = set()
    guard = leased.__contains__
    assert cache.ensure(a, 80, guard) == cache.ensure(a, 80, guard) == "pending"
    assert cache.reserved_bytes == 80 and cache.entry_count == 1
    stages, retires = cache.take_operations()
    assert len(stages) == 1 and not retires
    assert cache.take_operations() == ((), ())
    assert not cache.retire(a, guard)  # Source entry stays alive through H2D.
    assert cache.lookup_ready(a) is None and cache.pending_work
    assert cache.acknowledge_stage(stages[0], True, 50)
    assert cache.reserved_bytes == 80  # Conservatively hold the whole ticket.
    assert cache.lookup_ready(a) == stages[0] and not cache.pending_work
    assert not cache.acknowledge_stage(stages[0], True, 50)
    leased.add("A")
    assert cache.ensure(b, 50, guard) == "declined"
    assert not cache.contains(b) and cache.take_operations() == ((), ())
    leased.clear()
    assert cache.ensure(b, 50, guard) == "pending"
    stages, retires = cache.take_operations()
    assert not stages and len(retires) == 1
    assert cache.reserved_bytes == 80 and cache.lookup_ready(a) is None
    assert cache.acknowledge_disposed(retires[0])
    assert not cache.acknowledge_disposed(retires[0])
    assert cache.reserved_bytes == 0 and not gdn.published
    assert cache.ensure(b, 50, guard) == "pending"
    assert len(cache.take_operations()[0]) == 1


def test_cpu_placement_stale_completion_cannot_free_a_reused_entry_generation():
    cache, gdn, descriptor = _placement_cache(entries=1)
    a = descriptor("A")
    guard = lambda _: False
    assert cache.ensure(a, 10, guard) == "pending"
    first = cache.take_operations()[0][0]
    assert cache.acknowledge_stage(first, True, 10)
    assert cache.retire(a, guard)
    retired = cache.take_operations()[1][0]
    assert cache.acknowledge_disposed(retired)
    assert cache.ensure(a, 10, guard) == "pending"
    second = cache.take_operations()[0][0]
    assert (
        first.gdn_blocks == second.gdn_blocks
        and first.operation_id != second.operation_id
    )
    assert not cache.acknowledge_stage(first, False)
    assert not cache.acknowledge_disposed(retired)
    assert cache.reserved_bytes == 10 and cache.contains(a)
    assert gdn.pool.blocks[second.gdn_blocks[0][1]].ref_cnt == 1
    assert cache.acknowledge_stage(second, False)
    assert cache.reserved_bytes == cache.entry_count == 0 and not cache.pending_work
    assert gdn.pool.get_num_free_blocks() == gdn.pool.num_gpu_blocks - 1


def test_cpu_placement_declines_without_native_blocks_and_rejects_bad_ack_credit():
    cache, gdn, descriptor = _placement_cache(entries=1)
    a, b = descriptor("A"), descriptor("B")
    guard = lambda _: False
    assert cache.ensure(a, 101, guard) == "declined"
    held = gdn.pool.get_new_blocks(15)
    assert cache.ensure(a, 10, guard) == "declined"
    assert cache.reserved_bytes == 0 and cache.take_operations() == ((), ())
    gdn.pool.free_blocks(held)
    assert cache.ensure(a, 10, guard) == "pending"
    stage = cache.take_operations()[0][0]
    with pytest.raises(ValueError, match="reservation"):
        cache.acknowledge_stage(stage, True, 11)
    with pytest.raises(ValueError, match="identity"):
        cache.ensure(replace(a, bank_version="different"), 10, guard)
    assert cache.reserved_bytes == 10 and not gdn.published
    assert cache.acknowledge_stage(stage, True, 10)
    # Byte capacity has room, but the resident-entry bound still requires a fence.
    assert cache.ensure(b, 1, guard) == "pending"
    assert cache.entry_count == 1 and cache.reserved_bytes == 10
    retire = cache.take_operations()[1][0]
    assert cache.acknowledge_disposed(retire)
    assert cache.ensure(b, 1, guard) == "pending"


def test_cpu_placement_capacity_guard_preserves_native_checkpoint_headroom():
    from vllm.agentic_kv.cpu_placement import CPUPlacement

    _, gdn, _ = _placement_cache()
    with pytest.raises(ValueError, match="checkpoint limits"):
        CPUPlacement(gdn, 100, 3)
    with pytest.raises(ValueError, match="checkpoint limits"):
        CPUPlacement(gdn, 100, 2, native_headroom=gdn.pool.num_gpu_blocks)


def _cpu_codec_bank():
    import torch

    from vllm.agentic_kv.cpu_bank import CPUAnchorBank
    from vllm.agentic_kv.cpu_cache import CPUPageCache
    from vllm.agentic_kv.cpu_codec_bank import CPUCodecBank

    cache = CPUPageCache(1 << 20, 8, 100, 16)
    inventory = CPUAnchorBank(cache, 3, 8192)

    def serialize(layers, slots):
        key, value = layers["layer"]
        return {
            slot: torch.stack((key[:, slot], value[:, slot])).numpy().tobytes()
            for slot in slots
        }

    def restore(pins, layers):
        for slot, lease in pins.items():
            data = lease.snapshot()[lease.resource].data
            pair = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(
                2, 4, 256
            )
            for target, source in zip(layers["layer"], pair):
                target[:, slot].copy_(source)

    bank = CPUCodecBank(
        ("layer",),
        3,
        torch.device("cpu"),
        inventory,
        restore_anchors=restore,
        serialize_anchors=serialize,
    )
    return cache, inventory, bank


def test_cpu_codec_projects_live_ids_and_reuses_gc_slot_without_persistent_mirror():
    import torch

    cache, inventory, bank = _cpu_codec_bank()
    bank.begin_encode(100)
    assert bank.new_slots == (0, 1, 2)
    for slot in bank.new_slots:
        key = torch.full((4, 256), float(slot + 1))
        bank.stage("layer", slot, key, key + 1)
    bank.commit_encoded()
    leases = bank.anchor_leases()
    key = HistoryKey("test", 16, 16, b"prefix")
    reservation = cache.reserve(2)
    page = cache.put_page(
        reservation, key, b"p", (leases[0], leases[2]), source="execution"
    )
    gdn = cache.put_gdn(reservation, key, b"g", source="execution")
    assert cache.publish(page, gdn)
    page.release()
    gdn.release()
    reservation.close()
    for lease in leases.values():
        lease.release()
    bank.end_encode()
    assert bank.layers == {} and cache.reserved_bytes == 0

    # A different producer owns the free hole. Never project against its
    # uninitialized GPU bytes, including ties on a zero-valued query.
    blocked = inventory.reserve()
    assert blocked.slot == 1
    bank.begin_encode(1)
    assert bank.new_slots == () and bank.active_ids.tolist() == [0, 2]
    restored, _ = bank.projection_bank("layer")
    assert restored.shape == (4, 2, 256)
    assert torch.all(restored[:, 0] == 1) and torch.all(restored[:, 1] == 3)
    bank.commit_encoded()
    bank.end_encode()
    blocked.close()

    bank.begin_encode(1)
    assert bank.new_slots == (1,)
    bank.stage("layer", 1, torch.full((4, 256), 9.0), torch.full((4, 256), 10.0))
    assert bank.active_ids.tolist() == [0, 1, 2]
    bank.commit_encoded()
    publisher = bank.anchor_leases()
    bank.end_encode()
    for lease in publisher.values():
        lease.release()
    cache.retire(key)
    assert cache.resident_bytes == cache.reserved_bytes == 0
    assert bank.layers == {}


def test_cpu_codec_failed_serialization_preserves_cleanup_until_caller_fence():
    import torch

    cache, inventory, bank = _cpu_codec_bank()
    bank.serialize_anchors = lambda layers, slots: {slot: b"bad" for slot in slots}
    bank.begin_encode(1)
    bank.stage("layer", 0, torch.ones((4, 256)), torch.zeros((4, 256)))
    with pytest.raises(ValueError, match="fixed-size"):
        bank.commit_encoded()
    assert cache.reserved_bytes == inventory.anchor_bytes
    # The bridge calls this only after already-queued GPU source reads drain.
    bank.end_encode()
    bank.end_encode()
    assert cache.resident_bytes == cache.reserved_bytes == 0
    assert inventory.snapshot() == {} and bank.layers == {}


def _checkpoint_copies(limit=2):
    from types import SimpleNamespace

    from vllm.agentic_kv.cpu_checkpoints import CPUCheckpointCopies

    _, gdn, _ = _placement_cache()
    for block in gdn.pool.blocks:
        block.is_null = block.block_id == 0
        block.block_hash = None
        block.block_hash_num_tokens = None

    def touch(blocks):
        for block in blocks:
            assert block.ref_cnt > 0
            block.ref_cnt += 1

    gdn.pool.touch = touch

    def checkpoint(tokens, approximate=False):
        block = gdn.pool.get_new_blocks(1)[0]
        if not approximate:
            block.block_hash = f"hash-{tokens}".encode()
            block.block_hash_num_tokens = tokens
        return SimpleNamespace(
            tokens=tokens, approximate=approximate, blocks={1: block}
        )

    return CPUCheckpointCopies(gdn, limit), gdn, checkpoint


def test_cpu_checkpoint_copy_keeps_exact_or_private_sources_until_d2h_ack():
    copies, gdn, checkpoint = _checkpoint_copies()
    exact, private = checkpoint(32), checkpoint(64, approximate=True)
    assert copies.capture("A", exact)
    assert not copies.capture("A", exact)  # Repeated native offer holds once.
    assert copies.capture("B", private)
    tickets = copies.take_operations()
    assert len(tickets) == copies.pending_count == 2
    assert copies.pending_work and copies.take_operations() == ()
    assert not tickets[0].approximate and tickets[1].approximate
    for state in (exact, private):
        assert state.blocks[1].ref_cnt == 2
        gdn.pool.free_blocks(state.blocks.values())  # Native request/capture ends.
        assert state.blocks[1].ref_cnt == 1
    assert copies.acknowledge(tickets[1])  # Out-of-order D2H completion.
    assert private.blocks[1].ref_cnt == 0 and exact.blocks[1].ref_cnt == 1
    assert copies.acknowledge(tickets[0])
    assert not copies.acknowledge(tickets[0])
    assert exact.blocks[1].ref_cnt == 0 and not copies.pending_work
    assert exact.blocks[1].block_hash == b"hash-32"
    assert private.blocks[1].block_hash is None  # No approximate APC publication.


def test_cpu_checkpoint_copy_full_pool_skips_and_stale_ack_cannot_release_new_copy():
    copies, gdn, checkpoint = _checkpoint_copies(limit=1)
    first, skipped = checkpoint(32), checkpoint(64)
    assert copies.capture("A", first)
    old = copies.take_operations()[0]
    assert not copies.capture("B", skipped)
    assert skipped.blocks[1].ref_cnt == 1 and copies.pending_count == 1
    assert copies.acknowledge(old)
    assert copies.capture("A", first)
    current = copies.take_operations()[0]
    assert old.operation_id != current.operation_id
    assert not copies.acknowledge(old)
    assert first.blocks[1].ref_cnt == 2
    with pytest.raises(ValueError, match="changed its ticket"):
        copies.acknowledge(replace(current, approximate=True))
    assert first.blocks[1].ref_cnt == 2
    assert copies.acknowledge(current)
    assert first.blocks[1].ref_cnt == skipped.blocks[1].ref_cnt == 1
    gdn.pool.free_blocks([first.blocks[1], skipped.blocks[1]])


def test_cpu_checkpoint_copy_rejects_wrong_boundary_and_changed_source_atomically():
    from types import SimpleNamespace

    from vllm.agentic_kv.cpu_checkpoints import CPUCheckpointCopies

    copies, gdn, checkpoint = _checkpoint_copies()
    source, other = checkpoint(32), checkpoint(32)
    assert copies.capture("A", source)
    with pytest.raises(ValueError, match="source changed"):
        copies.capture("A", other)
    assert other.blocks[1].ref_cnt == 1
    with pytest.raises(ValueError, match="materialized boundary"):
        copies.capture("B", SimpleNamespace(**{**vars(other), "tokens": 48}))
    with pytest.raises(ValueError, match="materialized boundary"):
        copies.capture("B", SimpleNamespace(**{**vars(other), "approximate": True}))
    assert other.blocks[1].ref_cnt == 1
    with pytest.raises(ValueError, match="headroom"):
        CPUCheckpointCopies(gdn, 20)
    assert copies.acknowledge(copies.take_operations()[0])
    gdn.pool.free_blocks([source.blocks[1], other.blocks[1]])


def _checkpoint_storage(monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace

    import torch

    from vllm.agentic_kv import cpu_checkpoint_storage as module
    from vllm.agentic_kv.cpu_cache import CPUPageCache
    from vllm.agentic_kv.transport import pack_tensors

    source = {"0/gdn/0": torch.arange(8, dtype=torch.float32)}
    blob = pack_tensors(source, metadata={"kind": "gdn"})
    host = torch.empty(4096, dtype=torch.uint8)
    futures = []

    class Executor:
        def submit(self, *args):
            future: Future[bytes | None] = Future()
            futures.append(future)
            return future

        def shutdown(self, **kwargs):
            pass

    class Event:
        waits = 0

        def record(self, stream):
            pass

        def synchronize(self):
            Event.waits += 1

    monkeypatch.setattr(module, "ThreadPoolExecutor", lambda **kwargs: Executor())
    monkeypatch.setattr(module.torch, "empty", lambda *args, **kwargs: host)
    monkeypatch.setattr(module.torch.cuda, "Stream", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(module.torch.cuda, "Event", Event)
    monkeypatch.setattr(module.torch.cuda, "current_stream", lambda device: object())
    cache = CPUPageCache(4096, 16, 100, 16)
    storage = module.CPUCheckpointStorage(
        cache, lambda blocks: source, torch.device("cpu")
    )
    return cache, storage, futures, blob, Event


def test_checkpoint_storage_take_reaps_without_wait_and_preserves_ack_and_credit(
    monkeypatch,
):
    from vllm.agentic_kv.cpu_checkpoints import CopyTicket

    cache, storage, futures, blob, event = _checkpoint_storage(monkeypatch)
    first = CopyTicket("A", 16, 1, ((0, 1),))
    second = CopyTicket("A", 32, 2, ((0, 2),))
    third = CopyTicket("B", 16, 3, ((0, 3),))
    assert storage.submit(first) and storage.submit(second)
    assert storage.submit(first) and len(futures) == 2  # Idempotent retry.
    assert not storage.submit(third)
    assert storage.take("A", 16) is None and event.waits == 0
    futures[0].set_result(blob)
    transferred = storage.take("A", 16)
    assert transferred is not None and transferred[0] == blob
    assert storage.pending_count == 2  # Unacknowledged completion still owns a slot.
    assert not storage.submit(third)
    assert storage.poll() == (first,)
    assert storage.submit(third)
    transferred[1].close()  # Publisher owns this reservation after take.
    storage.discard_request("A")
    assert cache.reserved_bytes > 0  # Queued copies still own their sources/window.
    futures[1].set_result(blob)
    futures[2].set_result(blob)
    assert storage.poll() == (second, third)
    assert storage.take("A", 32) is None
    storage.discard_request("B")
    storage.close()
    assert cache.reserved_bytes == cache.resident_bytes == event.waits == 0


def test_checkpoint_storage_broken_fence_cannot_ack_or_recycle_source(monkeypatch):
    from vllm.agentic_kv.cpu_checkpoints import CopyTicket

    cache, storage, futures, blob, event = _checkpoint_storage(monkeypatch)
    ticket = CopyTicket("A", 16, 1, ((0, 1),))
    assert storage.submit(ticket)
    held = cache.reserved_bytes
    futures[0].set_exception(RuntimeError("GPU completion fence failed"))
    storage.discard_request("A")
    with pytest.raises(RuntimeError, match="fence"):
        storage.poll()
    assert storage.pending_count == 1 and cache.reserved_bytes == held
    assert event.waits == 0


def test_checkpoint_storage_gpu_copy_survives_native_source_reuse():
    import time

    import torch

    from vllm.agentic_kv.cpu_cache import CPUPageCache
    from vllm.agentic_kv.cpu_checkpoint_storage import CPUCheckpointStorage
    from vllm.agentic_kv.cpu_checkpoints import CopyTicket
    from vllm.agentic_kv.transport import unpack_tensors

    if not torch.cuda.is_available():
        pytest.skip("Actual GDN D2H copy requires a CUDA-like GPU")
    device = torch.device("cuda", 0)
    source = torch.arange(128, dtype=torch.float32, device=device)
    cache = CPUPageCache(1 << 20, 16, 100, 16)
    storage = CPUCheckpointStorage(cache, lambda blocks: {"0/gdn/0": source}, device)
    try:
        ticket = CopyTicket("A", 16, 1, ((0, 1),))
        assert storage.submit(ticket)
        deadline = time.monotonic() + 10
        completed = ()
        while not completed and time.monotonic() < deadline:
            completed = storage.poll()
            time.sleep(0.001)
        assert completed == (ticket,)
        blob, reservation = storage.take("A", 16)
        source.fill_(float("nan"))  # The scheduler may now recycle this source.
        restored = unpack_tensors(blob)
        assert restored.metadata == {"kind": "gdn"}
        torch.testing.assert_close(
            restored.tensors["0/gdn/0"], torch.arange(128).float()
        )
        checkpoint = cache.put_gdn(
            reservation, HistoryKey("model", 16, 16, b"hash"), blob, source="A"
        )
        reservation.close()
        assert cache.resident_bytes == len(blob) and cache.reserved_bytes == 0
        checkpoint.release()
        assert cache.resident_bytes == 0
    finally:
        storage.close()
