# Append-only research codec

Opt in with `resident_save_codec=research` and
`research_statistics_producer=captured_query_replay`. Stock attention and the
reference codecs remain available. This is the original research numerical
selection/quantization machinery adapted to immutable, append-only publication,
not the legacy whole-prefix refresh engine.

## Ownership

The native connector supplies final request order and delayed-free source page
holds. The attention adapter captures actual sampled queries and output energies
into a fixed GPU pool; no model-stream host wait is added. The codec seals that
buffer lease through `ObservedSaveCodec.begin_save`. AsyncSave's existing event
orders source writes before the background save stream. `finish_save` returns
the lease after background completion, including failed encodes.

Cancellation and unsaved completions retire captures through native completion
callbacks. Replayed/preempted generations, overflow, absent observations and
invalid values decline publication. Discarded native in-flight tail queries are
excluded when sealing. No synthetic uniform weights or reference-codec fallback
is used to masquerade as research encoding.

## Immutable publication

- Published anchors are never overwritten. Initial anchors use the original R1
  70%-mass / 30%-seeded-random selection and original 4-bit quantizer arithmetic.
- Project and select corrections only for the new whole-page span. Original
  K/V utility formulas, stable rankings, separate quotas and 2-bit quantizers
  are preserved. Existing correction rows consume their quota first.
- Copy old compressed records and residual bytes unchanged. Their parent IDs,
  scales and selected positions stay fixed. There is no bank refresh, old-row
  reselection, persistent original KV, or old projection/EMA archive.
- Exact new vectors are fetched directly from native pages while the existing
  save hold protects them. After publication they are reclaimable normally.
- Current packets are contiguous, so extending still copies compressed bytes.
  Compressed-page indirection is an independent storage optimization.

## Statistics and numerical scope

The producer retains the latest 32 prefill queries and decode ordinals 1, 9,
17, etc. On the save stream, probability replay reads the same representation
used by the turn: old compressed K and exact native suffix K. A temporary
one-head K buffer is bounded by encoder workspace and does not survive the save.
Query/output observations are real model data. The four resulting moments are
mass, w2, qw2 and qoutw2. Prefill and decode query-energy normalization follows
the original producers; output energy is measured from BF16 model output,
so bitwise equivalence to the legacy FP32 fused-energy producer is not claimed.

Newly generated positions use actual decode observations because they did not
exist during prefill. A boundary beyond the latest sampled query is rejected.
Old positions are not reranked. The quota helper's nominal 10x reference-format
budget is not a claim of 10x physical serving memory, which also includes native
tails, GDN, packet layout and preallocated workspace.

Imported numerical function ASTs are checked against the original project
sources in the experiment's `ported-sources.json`. Projection/admission policy,
quantizers and the packet reader can evolve inside the extension without
changing native scheduling or ownership. No source-stack engine is imported.
