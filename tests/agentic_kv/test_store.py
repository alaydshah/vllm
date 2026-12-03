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
