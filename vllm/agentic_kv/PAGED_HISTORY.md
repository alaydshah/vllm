# Compressed history pages

Opt in with `resident_compressed_pages: true` in the native connector's
`kv_connector_extra_config`, together with `resident_save_codec: "research"`.
The default remains the flat format. Choose a distinct `history_namespace` for
each engine/codec configuration, as with the existing connector contract.

The objective is to extend compressed history without copying its old records,
scales or correction streams. This changes storage/addressing, not token-anchor
selection, quantization, sampling, native scheduling or native KV allocation.

## Encoder and publication

`research/codec.py` projects and selects corrections for the new whole-page span.
In paged mode `_packet` receives no old history. `attention/pages.py` groups only
that new packet into independent, immutable pages with page-local correction
indices. `PagedHistoryLayer.append` retains prior page objects and uploads a
new small pointer table. It does not retain the old history's table.

```python
new_packet = packet(project_new_rows(exact_new_pages))
new_pages = split_new_pages(new_packet, native_page_size)
new_history = PagedHistoryLayer.append(new_pages, previous_history)
assert new_history.pages[:len(previous_history.pages)] == previous_history.pages
```

Statistics replay can still reconstruct/read old history in its existing
bounded background workspace. Avoiding prefix-payload copies does not remove
that research computation. The new span is temporarily packed and repacked;
this first implementation does not claim zero-copy encoding of new rows.

## Reader contract

Each GPU table row contains four int64 addresses for one page and KV head:

| Address | Points to |
| --- | --- |
| records | This head's page of 16-byte token records |
| K codes | This page/head's K correction bytes |
| V codes | This page/head's V correction bytes and affine headers |
| K scales | This page/head's FP32 correction scales |

Anchor K/V arrays remain shared and bank-owned. The eight-word owner descriptor
keeps its existing first six fields; words 6 and 7 contain the compressed table
address and page size. Absolute positions still address RoPE. Native suffix
positions still use vLLM's existing suffix-only block table.

```python
page, row = divmod(absolute_position, compressed_page_size)
streams = compressed_table[kv_head, page]
record = streams.records[row]
k, v = reconstruct(record, streams, shared_anchor_bank)
```

Decode refreshes stream resources at page transitions. Tiled prefill resolves
the stream resources for each aligned pair, in both fast and precise paths.
Pages must have even size; 16, 32 and Qwen's hybrid-aligned 832 are supported.
Flat and paged kernels are separate compile-time specializations, so opting out
does not execute the page-addressing branch. A worker uses one compressed-history format per batch; dense rows can mix
with either format and read only native pages. The planner rejects mixed flat
and paged history payloads, rather than carrying both resource sets through
the paged kernel. This is a codec-format contract, not a scheduling decision.

## Ownership, memory and scope

The existing resident catalog and native request/history leases own lifecycle.
A child history owns references to the same page objects as its parent. Retiring
the parent drops its references; child pages survive. Existing GPU reader events
still gate retirement. Launch plans retain immutable owners and validate only
small launch tensors; page geometry is validated at registration.

A GPU table costs `4 heads * 4 addresses * 8 bytes = 128 bytes/page/layer`.
Each page/head also keeps an in-bounds dummy K and V correction row, for 544
bytes/page/layer in total. Candidate estimates include both. Pinned host tables
mirror GPU metadata and are retained through publication. Per-entry GPU
accounting still conservatively charges the full referenced backing allocations;
cross-entry deduplicated budget credit is a separate change.

This is GPU-resident page addressing. CPU serialization, asynchronous staging,
CPU-bank admission/GC and per-boundary CPU GDN checkpoint transfer remain separate
integration work. The kernels do not dereference CPU memory.

## Files and checks

- `attention/pages.py`: payload grouping, shared-page append and pointer tables.
- `research/codec.py`: new-span-only packet production and paged stats replay.
- `attention/plans.py`: format-independent prefix length, offsets and owner refs.
- `attention/forge_paged.cu`, `forge_prefill.cu`, `compressed_pages.cuh`: GPU reads.
- `attention/forge.py`, `prefill.py`: explicit specialized launch selection.
- `startup.py`: opt-in flag. Worker/save/connector changes are payload types.
- `tests/agentic_kv/test_connector.py`: shared-page lifetime, real research append,
  sparse decode/prefill equivalence and causal dense/paged mixed batches.
- `benchmarks/kernels/benchmark_forge_history_pages.py`: isolated timing, eager
  wrapper costs, metadata prep and publication costs; no model-quality claim.

No native scheduler, KV manager, GDN manager or model implementation changes are
part of this feature.
