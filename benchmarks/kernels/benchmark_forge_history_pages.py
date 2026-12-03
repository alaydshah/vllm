# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolate compressed-page addressing against the unchanged flat Forge variant.

Run on one gfx950 GPU. Measures GPU execution with graphs, eager host+GPU time,
old-payload copy cost and pointer-table publication separately. No serving or
quality claim follows from this microbenchmark. Output includes raw trials.
"""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path

import torch

from vllm.agentic_kv.attention.forge import load_paged_forge, paged_decode
from vllm.agentic_kv.attention.pages import PagedHistoryLayer, split_new_pages
from vllm.agentic_kv.attention.plans import ForgeBatchPlanner, ForgeHistoryLayer
from vllm.agentic_kv.attention.prefill import load_tiled_prefill
from vllm.agentic_kv.residual_codec import build_decode_lookup


def packet(tokens, device):
    records = torch.zeros((4, tokens, 4), dtype=torch.int32, device=device)
    records[:, :, 0] = torch.randint(0, 224, (4, tokens), device=device)
    records[:, :, 0] |= torch.randint(0, 224, (4, tokens), device=device) << 16
    records[:, :, 1] = 0x38003800  # FP16 scales: 0.5
    records[:, :, 2:] = -1
    keys, values, scales, kb, vb = [], [], [], [], []
    for head in range(4):
        kb.append(sum(len(t) for t in keys))
        vb.append(sum(len(t) for t in values))
        for col, stride, width, output in ((2, 8, 64, keys), (3, 4, 68, values)):
            pos = torch.arange(head, tokens, stride, device=device)
            records[head, pos, col] = torch.arange(len(pos), device=device).int()
            data = torch.randint(
                0, 256, (len(pos) + 1, width), device=device, dtype=torch.uint8
            )
            if col == 2:
                scales.append(torch.full((len(data),), 0.01, device=device))
            else:
                data[:, 64:] = torch.tensor(
                    [0.1, 0.0], device=device, dtype=torch.float16
                ).view(torch.uint8)
            output.append(data)
    bank = torch.randn((4, 224, 256), device=device) * 0.05
    return ForgeHistoryLayer(
        records,
        torch.cat(keys),
        torch.cat(values),
        torch.cat(scales),
        bank,
        bank.clone(),
        tuple(kb),
        tuple(vb),
    )


def graph_trials(fn, trials=7, repeats=200):
    for _ in range(15):
        fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    samples = []
    for _ in range(trials):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(samples), "trials_us": samples}


def eager_trials(fn, repeats=20):
    samples = []
    for _ in range(5):
        torch.accelerator.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.accelerator.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / repeats)
    return {"median_us": statistics.median(samples), "trials_us": samples}


def codec_trials(device):
    """Matched one-layer research extension, including replay and host waits."""
    from vllm.agentic_kv.append_only_bank import AppendOnlyBank
    from vllm.agentic_kv.history import HistoryDescriptor, HistoryKey
    from vllm.agentic_kv.research.codec import ResearchCodec
    from vllm.agentic_kv.research.observations import (
        ObservationGeometry,
        QueryObservations,
    )
    from vllm.agentic_kv.save import SaveJob

    torch.manual_seed(193)
    cases = []
    for page, n in ((32, 8192), (832, 8320)):
        cos = torch.ones((n + page, 32), device=device)
        native = {
            "layer": torch.randn(
                (n // page + 1, 4, page, 512), device=device, dtype=torch.bfloat16
            )
        }
        seed_q = torch.randn((n, 24, 256), device=device, dtype=torch.bfloat16)
        new_q = torch.randn((page, 24, 256), device=device, dtype=torch.bfloat16)
        arms = {}
        for paged in (False, True):
            obs = QueryObservations(("layer",), 2, 4, device)
            bank = AppendOnlyBank(("layer",), 224, device)
            codec = ResearchCodec(
                ("layer",),
                cos,
                torch.zeros_like(cos),
                page,
                bank=bank,
                observations=obs,
                paged_history=paged,
            )
            desc = HistoryDescriptor(
                "seed", "bank", page, HistoryKey("benchmark", page, n, b"seed")
            )
            blocks = tuple(range(n // page))
            obs.prepare(["seed"], ObservationGeometry((0, n), (n,), (True,)))
            obs.capture("layer", seed_q, seed_q)
            seed = SaveJob(
                "seed", desc, blocks, codec.candidate_bytes(n), None, blocks, n
            )
            assert codec.begin_save(seed)
            base = codec.encode(seed, native)
            assert base is not None
            codec.finish_save(seed)
            samples = []
            for trial in range(4):
                req = f"append-{trial}"
                end = n + page
                obs.prepare([req], ObservationGeometry((0, page), (end,), (True,)))
                obs.capture("layer", new_q, new_q)
                result_desc = HistoryDescriptor(
                    req, "bank", page, HistoryKey("benchmark", page, end, b"extended")
                )
                job = SaveJob(
                    req,
                    result_desc,
                    (n // page,),
                    codec.candidate_bytes(end),
                    desc,
                    (n // page,),
                    end,
                )
                torch.accelerator.synchronize()
                start = time.perf_counter()
                assert codec.begin_save(job)
                extended = codec.extend(job, native, base)
                assert extended is not None
                codec.finish_save(job)
                torch.accelerator.synchronize()
                if trial:
                    samples.append((time.perf_counter() - start) * 1000)
                if paged:
                    assert all(
                        a is b
                        for a, b in zip(extended["layer"].pages, base["layer"].pages)
                    )
            # Decode only for correctness, outside the measured extension.
            decoded = tuple(
                codec._decoded(extended["layer"], h, n, n + page, plane)
                for h in range(4)
                for plane in ("key", "value")
            )
            arms["paged" if paged else "flat"] = dict(
                median_ms=statistics.median(samples), trials_ms=samples, decoded=decoded
            )
        for a, b in zip(arms["flat"].pop("decoded"), arms["paged"].pop("decoded")):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        cases.append(
            dict(
                page=page,
                prefix=n,
                new_tokens=page,
                layers=1,
                includes=(
                    "observation detach, replay, research projection/selection, "
                    "packet publication, GPU completion"
                ),
                new_span_bitwise_equal=True,
                **arms,
            )
        )
    return cases


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--codec", action="store_true")
    args = args.parse_args()
    device = torch.device("cuda", 0)
    torch.manual_seed(17)
    decode, prefill = load_paged_forge(), load_tiled_prefill()
    result = {
        "device": str(torch.cuda.get_device_properties(0)),
        "torch": torch.__version__,
        "resources": {
            "decode": decode.resources().tolist(),
            "prefill_flat": prefill.resources().tolist(),
            "prefill_paged": prefill.resources_pages().tolist(),
        },
        "cases": [],
        "extension": [],
    }
    for page in (32, 832):
        for groups in (256, 1024) if page == 32 else (10, 40):
            n = page * groups
            flat = packet(n, device)
            pages = split_new_pages(flat, page)
            old = PagedHistoryLayer.append(pages[:-1])
            paged = PagedHistoryLayer.append(pages[-1:], old)
            flat.validate(n, device)
            paged.validate(n, device)
            # Isolate the old-payload copies the legacy extension performs.
            copy_layer = packet(n - page, device)
            old_sources = copy_layer.tensors[:4]
            destinations = tuple(torch.empty_like(t) for t in old_sources)

            def copy_old(destinations=destinations, old_sources=old_sources):
                for dst, src in zip(destinations, old_sources):
                    dst.copy_(src)

            publication = eager_trials(
                lambda pages=pages, old=old: PagedHistoryLayer.append(pages[-1:], old),
                5,
            )
            result["extension"].append(
                {
                    "page": page,
                    "prefix": n,
                    "old_prefix": n - page,
                    "old_payload_bytes": sum(
                        t.numel() * t.element_size() for t in old_sources
                    ),
                    "table_bytes": paged.table.numel() * paged.table.element_size(),
                    "old_payload_copy": graph_trials(copy_old),
                    "pointer_table_append_eager": publication,
                    "paged_old_payload_bytes_copied": 0,
                }
            )
            for batch, tail, queries in (
                (1, 32, 1),
                (4, 32, 1),
                (1, 4096, 1),
                (4, 4096, 1),
                (1, 32, 97),
            ):
                end = n + tail + queries
                planners, functions, outputs, preparations = [], [], [], []
                suffix_pages = (tail + queries + page - 1) // page
                storage = torch.randn(
                    (batch * suffix_pages, page, 4, 512),
                    device=device,
                    dtype=torch.bfloat16,
                )
                key, value = storage.split(256, dim=-1)
                ids = torch.arange(
                    batch * suffix_pages, device=device, dtype=torch.int32
                ).reshape(batch, suffix_pages)
                table = ids.repeat_interleave(queries, dim=0)
                q = torch.randn(
                    (batch * queries, 24, 256), device=device, dtype=torch.bfloat16
                )
                for history in (flat, paged):
                    rotary = torch.zeros((end, 68), device=device)
                    rotary[:, 0:64:4] = rotary[:, 1:64:4] = 0.0625 * 1.4426950408889634
                    rotary[:, 64:66] = 0.0625 * 1.4426950408889634
                    planner = ForgeBatchPlanner(
                        decode,
                        ("layer",),
                        rotary,
                        build_decode_lookup(device),
                        max_batch=max(batch, queries),
                        max_seq_len=end,
                        copy_slots=2,
                        tiled_kernel=prefill,
                        max_decode_batch=max(batch, 1),
                        prefill_parts=16,
                    )
                    planners.append(planner)
                    prepare = partial(
                        planner.build,
                        [end] * batch,
                        [{"layer": history}] * batch,
                        query_lengths=(queries,) * batch,
                    )
                    preparations.append(prepare)
                    binding = prepare()["layer"]
                    out = torch.empty_like(q)
                    outputs.append(out)
                    if queries == 1:

                        def fn(
                            binding=binding,
                            out=out,
                            q=q,
                            batch=batch,
                            key=key,
                            value=value,
                            ids=ids,
                            table=table,
                        ):
                            paged_decode(
                                binding.kernel,
                                binding.workspace,
                                q.view(batch, 4, 6, 256),
                                out.view(batch, 4, 6, 256),
                                key,
                                value,
                                ids,
                                binding.routes,
                            )
                    else:

                        def fn(
                            binding=binding,
                            out=out,
                            q=q,
                            batch=batch,
                            key=key,
                            value=value,
                            ids=ids,
                            table=table,
                        ):
                            binding.forward(
                                q,
                                out,
                                key,
                                value,
                                table,
                            )

                    functions.append(fn)
                for fn in functions:
                    fn()
                torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
                # Alternate arm order across cases; retain every timing trial.
                order = (0, 1) if len(result["cases"]) % 2 == 0 else (1, 0)
                gpu, eager, preparation = {}, {}, {}
                for arm in order:
                    name = ("flat", "paged")[arm]
                    gpu[name] = graph_trials(functions[arm])
                    eager[name] = eager_trials(functions[arm])
                    preparation[name] = eager_trials(preparations[arm], repeats=1)
                case = {
                    "page": page,
                    "prefix": n,
                    "batch": batch,
                    "tail": tail,
                    "queries": queries,
                    "bitwise_equal": True,
                    "gpu": gpu,
                    "eager": eager,
                    "metadata_preparation": preparation,
                    "gpu_delta_pct": 100
                    * (gpu["paged"]["median_us"] / gpu["flat"]["median_us"] - 1),
                }
                result["cases"].append(case)
                args.output.write_text(json.dumps(result, indent=2))
                print(json.dumps(case), flush=True)
    if args.codec:
        result["codec_extension"] = codec_trials(device)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
