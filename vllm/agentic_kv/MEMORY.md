# One KV budget, a startup reservation

Give stock and Agentic KV the same `--kv-cache-memory-bytes B`. In the bank
connector's `kv_connector_extra_config`, set `bank_memory_bytes` to `R`.
Native vLLM sizes its page pool from `B - R`; the extension stays within its
planned `R`. Weights and the ordinary model runtime are outside this explicit
KV budget. Native page rounding can leave a small remainder.

For example, `B = 22548578304` (21 GiB) and `R = 16106127360` (15 GiB)
give stock 21 GiB of native KV and the bank arm 6 GiB. The bank reservation
contains attention workspace, GPU metadata/tables, encoder allowance and saved
history. It is not an additional allocation above `B`.

`history_capacity_bytes` is optional with explicit startup. When omitted, the
history store receives the reservation's remainder after fixed workspace.
An explicit smaller history cap is allowed; a cap exceeding that remainder
fails startup. Pending encoded outputs consume history-store reservations,
so their candidate bytes are not added twice. Retained native source pages
and GDN checkpoint blocks are charged to the native page pool.

## Boundaries

The native worker calls the connector class's default-zero
`get_kv_cache_memory_reservation` before sizing pages. Stock and other
connectors keep their existing behavior. Both explicit-byte and profiled
memory sizing use this callback. No scheduler, request lifecycle, eviction
or block-pool policy changes are required.

The bank's `memory.py` computes a startup-only immutable plan. The calculation
does not mutate the user's cache budget or accumulate a deduction across
repeated calls. `ForgeCapacity` and `scratch_shapes` also drive the actual
attention allocations, with tests comparing tensor bytes to accounting.

The decode-expanded reference layout reserves approximately 11.71 GiB at 832
query rows and 64K context. The tiled layout below separates decode and prefill
capacity. Scratch is shared across sequential layers on one model stream;
decode metadata has per-layer storage. CPU pinned staging copies are host memory.
Tables have a conservative geometry-based allowance. The encoder gets a
256 MiB allowance for page temporaries and allocator headroom, with a page
geometry guard checked before extension allocations. Statistics capture and
concurrent model streams are not enabled by this startup path; enabling either
requires extending the memory plan.

The reservation accounts for the supported implementation; it is not a
driver-enforced allocator quota. Validate sampled total HBM and allocator peaks
when changing codecs, workspace layouts or execution limits. Allocation
receipts distinguish live tensors from the caching allocator's reserved bytes.

## Failure behavior

Experimental startup requires a positive `bank_memory_bytes`. Reject a
reservation that consumes the native budget, cannot fit fixed workspace and
history, or does not support the actual layer/page geometry. Native vLLM still
checks whether the remaining pages can serve the configured model length.
The existing bounded save path defers or declines saves when its history
reservation or encoder is unavailable.

With utilization-based sizing, the connector reservation is subtracted from
the KV budget native profiling derives. An explicit byte budget is preferable
for matched-budget benchmarks.

## Tiled returning prefill

`resident_tiled_prefill` defaults to true for experimental startup. Ordinary
non-speculative decode reserves query capacity from `max_num_seqs`, capped by
the native token budget. Tiled prefill reserves its query capacity from
`min(max_num_seqs * resident_prefill_max_queries, max_num_batched_tokens)`.
`resident_prefill_parts` bounds history partitions (default 128), while a
120 MiB partial-buffer pool limits their storage independently. The source Forge
launch-cost model chooses each region's partitions, capped by both the partition
limit and its available partial rows. Choices are computed once per request
during batch metadata preparation and reused across layers; no GPU readback or
per-layer search is needed. Setting
`resident_tiled_prefill=false` restores the decode-expanded reference path.

For the measured launch (two requests, 832 token rows, 64K context, 16 full
attention layers), decode scratch/metadata/routes consume 28.824 MiB. Tiled
prefill output and partial/softmax buffers consume 139.493 MiB:

```text
Q * 24 * 256 * 4                      FP32 final-output staging
C * 24 * (256 + 2) * 4                FP32 partial outputs and (max, sum)
C = min(Q * P, floor(120 MiB / (24 * (256 + 2) * 4)))
Q = 832, P = 128
```

Total attention reservation is 0.164371 GiB. Adding the same tables/anchor
allowance and 256 MiB encoder allowance gives 0.478824 GiB fixed extension
workspace, down from 12.024007 GiB in the decode-expanded layout. A 4 GiB bank
reservation therefore leaves 3.521176 GiB for histories and, within a 21 GiB
cache budget, 17 GiB for native pages. These are allocation allowances, not
measured whole-server peaks.

Prefill uses compact per-request/head descriptors in the existing device
metadata allocation; no query-by-history split-job list is built. Each model
stream reuses one preallocated prefill buffer across requests and layers.
Decode-only batches retain the existing bank-aware decode kernel. A Forge
sub-batch containing returning prefill uses the tiled reader for its rows,
including any one-query row in that sub-batch. Dense-only batches and the
separate dense-prefill sub-batch still use the selected native backend.

The port reconstructs only 16-token tiles in LDS and preserves the source's
fast-body/precise-last-32 arithmetic policy. It writes native BF16 outputs via
bounded FP32 staging. Statistics collection remains disabled. Increasing
execution concurrency, enabling statistics, or changing kernel buffer layouts
requires extending the accounting. No scheduler or KV-manager policy changes
are introduced by this port.

## Opt-in retained GDN histories

`resident_retain_gdn_checkpoints=true` pairs each published history with retained
native GDN block references. The default remains the reclaimable-checkpoint
path. This option requires the existing hybrid GDN-align configuration; it does
not create an independent GDN tensor allocation in `bank_memory_bytes`.
Native resume still copies the checkpoint into its writable working state.

For the measured Qwen layout, 48 GDN layers form three groups of 16. One
checkpoint holds three native block IDs (52 MiB each), or 156 MiB. Four steady
histories retain 12 IDs / 624 MiB inside the native allowance.

Retention startup validates both persistent and temporary ownership:

```text
checkpoint reference bound =
    pending capture limit + history entry limit + one replacement slot
native block bound = checkpoint reference bound * GDN group count

native serving/source headroom = (max_num_seqs + one pending save) *
    (sum(ceil(max_model_len / attention_group_page_size)) + 4 * GDN groups)

require: native block bound + headroom <= usable native blocks
```

The supported native align path needs read/write and transient GDN state; the
four-block term conservatively covers those states per request/group. The
single background writer bounds delayed-free source saves. This is a startup
capacity check, not a second request scheduler or a driver reservation. Native
allocation, preemption and completion remain authoritative. Other execution
modes need their own bounds before enabling retention.

With four histories, four pending captures and three GDN groups, the checkpoint
bound is 27 block references / 1,404 MiB including replacement overlap. With two
sequences and 64K context, serving/source headroom is 273 blocks. The measured
17 GiB native allowance has 333 usable blocks, so this check passes. The earlier
28-block native pool would fail startup rather than repeat its pinned-state
admission stall. Shared physical blocks can make actual retention smaller than
the conservative reference bound.

A replacement reserves a full candidate while the old compressed generation
stays charged. It uses the existing shared anchor bank, copies old compressed
streams unchanged and encodes only newly eligible complete native pages.
`ExtendingSaveCodec` is optional: a codec without it declines the refresh.
The history catalog permits one extra physical slot for a replacement, not a
fifth unrelated steady history. Old/new bytes must still fit the same history
capacity; the slot is not extra byte credit.

After the new attention/checkpoint pair is ready, publication retires the old
lookup. Existing history readers retain their generation. Native connector
metadata carries retirement to the worker only after readers finish; worker
disposal acknowledgment returns history byte credit and releases the paired
native GDN references. Native pending-work hooks drain idle cleanup without
changing scheduler source. Failed saves leave the old history/checkpoint pair
available. Approximate resumed checkpoints remain unhashed/private to the
extension and are not exact native prefix-cache entries.

Copying uses exact-sized contiguous compressed streams for now. Compressed-page
indirection is a separate future optimization; native paging currently applies
to the exact suffix. Live bytes, candidate credit, caching-allocator reservations
and whole-device HBM should continue to be reported separately.
