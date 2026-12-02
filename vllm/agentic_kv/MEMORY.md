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

At 832 query rows and 64K context, the attention buffers require approximately
11.71 GiB. Scratch is shared across sequential layers on one model stream;
metadata has per-layer storage. CPU pinned staging copies are host memory.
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
