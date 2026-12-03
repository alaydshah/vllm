# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare tiled native-page prefill with decode-expanded and source Forge.

Reference inputs use the earlier project's original fixture/packing code.
Pass --reference-root containing serving/source_stack and serving/experiments.
All compilation, packing, page writes and metadata preparation precede timing.
"""

import argparse
import hashlib
import importlib
import json
import statistics
import sys
from pathlib import Path

import torch

from vllm.agentic_kv.attention.forge import load_paged_forge, paged_decode
from vllm.agentic_kv.attention.plans import ForgeBatchPlanner, ForgeHistoryLayer
from vllm.agentic_kv.attention.prefill import load_tiled_prefill
from vllm.agentic_kv.memory import ForgeCapacity, prefill_gpu_bytes


def measure(fn, repeats=30):
    for _ in range(3):
        fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(5):
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        begin.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(times), "samples_us": times}


def source_no_stats(source):
    from torch.utils.cpp_extension import load_inline

    hip = "\n".join(
        line
        for line in source._HIP.splitlines()
        if "hipLaunchKernelGGL(fused_qy," not in line
        and "hipLaunchKernelGGL(fused_mom_kernel," not in line
    )
    digest = hashlib.sha256(hip.encode()).hexdigest()[:12]
    return load_inline(
        name="source_tiled_no_stats_" + digest,
        cpp_sources=source._CPP,
        cuda_sources=hip,
        functions=["run_fused", "suffix_resources"],
        with_cuda=True,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--offload-arch=gfx950"],
    )


def run_case(base, original, source_mod, prefix, count, page, parts, prior=37):
    end = prefix + prior + count
    packed, _ = base.make_case(1, prefix + prior, True, True, 42, suffix_tokens=prior)
    device = packed.rot.device
    history = ForgeHistoryLayer(
        packed.records.view(torch.int32).view(4, prefix, 4),
        packed.kres.view(-1, 64),
        packed.vres.view(-1, 68),
        packed.kscale,
        packed.banks_k[0],
        packed.banks_v[0],
        tuple(int(x) for x in packed.meta[:, 9].cpu()),
        tuple(int(x) // 68 for x in packed.meta[:, 5].cpu()),
    )
    suffix_k = torch.randn((count, 4, 256), device=device, dtype=torch.bfloat16)
    suffix_v = torch.randn_like(suffix_k)
    q = torch.randn((count, 24, 256), device=device, dtype=torch.bfloat16)
    perm = torch.tensor(base.forge._KPERM, device=device)
    sign = torch.tensor(base.forge._KSIGN, device=device, dtype=torch.bfloat16)
    prior_k = torch.empty_like(packed.tail_k[0])
    prior_k[..., perm] = packed.tail_k[0] * sign
    exact_k = torch.cat((prior_k.transpose(0, 1), suffix_k))
    exact_v = torch.cat((packed.tail_v[0].transpose(0, 1), suffix_v))
    pages = (prior + count + page - 1) // page
    cache = torch.full(
        (pages + 3, 4, page, 512), float("nan"), device=device, dtype=q.dtype
    )
    key, value = cache.transpose(1, 2).split(256, dim=-1)
    ids = torch.randperm(pages, device=device, dtype=torch.int32) + 1
    for pos in range(prior + count):
        key[ids[pos // page], pos % page] = exact_k[pos]
        value[ids[pos // page], pos % page] = exact_v[pos]
    table = torch.full((count, pages + 2), -1, device=device, dtype=torch.int32)
    table[:, :pages] = ids
    layers = {"layer": history}
    legacy_planner = ForgeBatchPlanner(
        load_paged_forge(),
        ("layer",),
        packed.rot,
        packed.lut,
        max_batch=count,
        max_seq_len=end,
        copy_slots=2,
    )
    legacy = legacy_planner.build([end], [layers], query_lengths=(count,))["layer"]
    legacy_out = torch.empty_like(q)

    def run_legacy():
        paged_decode(
            legacy.kernel,
            legacy.workspace,
            q.view(count, 4, 6, 256),
            legacy_out.view(count, 4, 6, 256),
            key,
            value,
            table,
            legacy.routes,
        )

    tiled_planner = ForgeBatchPlanner(
        load_paged_forge(),
        ("layer",),
        packed.rot,
        packed.lut,
        max_batch=count,
        max_seq_len=end,
        copy_slots=2,
        tiled_kernel=load_tiled_prefill(),
        max_decode_batch=1,
        prefill_parts=parts,
    )
    tiled = tiled_planner.build([end], [layers], query_lengths=(count,))["layer"]
    tiled_out = torch.empty_like(q)

    def run_tiled():
        tiled.forward(q, tiled_out, key, value, table)

    # Original packed-tail source path, with statistics launches disabled for timing.
    original._extension = lambda: source_mod
    source_plan = original.prepare(
        packed, suffix_k, suffix_v, owner_index=0, logical_start=prefix + prior
    )
    original_out = torch.empty(q.shape, device=device, dtype=torch.float32)
    moments = torch.empty((4, 4, end), device=device)
    counts = torch.empty(4, device=device, dtype=torch.int32)
    status = torch.empty_like(counts)

    def run_source():
        original.prefill(source_plan, q, original_out, moments, counts, status)

    run_legacy()
    run_tiled()
    run_source()
    torch.accelerator.synchronize()
    torch.testing.assert_close(
        tiled_out.float(), legacy_out.float(), rtol=0.01, atol=0.002
    )
    torch.testing.assert_close(tiled_out.float(), original_out, rtol=0.01, atol=0.002)
    error = {
        "exact_fraction_vs_source_bf16": float(
            (tiled_out == original_out.to(tiled_out.dtype)).float().mean()
        ),
        "max_abs_vs_decode_expanded": float(
            (tiled_out.float() - legacy_out.float()).abs().max()
        ),
        "max_abs_vs_source_prefill": float(
            (tiled_out.float() - original_out).abs().max()
        ),
        "relative_l2_vs_source": float(
            (tiled_out.float() - original_out).norm() / original_out.norm()
        ),
    }
    row = {
        "prefix": prefix,
        "prior_exact_tokens": prior,
        "queries": count,
        "page": page,
        "parts": parts,
        "selected_partitions": tiled.partitions,
        "correctness": error,
        "legacy": measure(run_legacy),
        "tiled": measure(run_tiled),
        "source_tiled_no_stats": measure(run_source),
        "scratch_bytes_legacy": legacy_planner._scratch.partial.numel() * 2
        + legacy_planner._scratch.ml.numel() * 4
        + legacy_planner._scratch.summary.numel() * 4
        + legacy_planner._scratch.scores.numel() * 4,
        "scratch_bytes_tiled": tiled_planner._prefill_scratch.tensor_bytes,
        "device_metadata_bytes_legacy": legacy_planner._gpu.numel() * 8,
        "device_metadata_bytes_tiled_active": tiled.plan.meta.numel() * 8
        + tiled.plan.owner_ptrs.numel() * 8,
    }
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--long-tail-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference_root / "experiments/statistics_replay"))
    sys.path.insert(0, str(args.reference_root / "source_stack/kernels"))
    base = importlib.import_module("benchmark")
    original = importlib.import_module("forge_suffix_kernel")
    source_mod = source_no_stats(original)
    cases = (
        [(256, 33, 16, 2)]
        if args.quick
        else [
            (4096, 32, 16, 128),
            (32768, 128, 32, 128),
            (64000, 832, 32, 128),
            (63232, 832, 832, 128),
        ]
    )
    if args.long_tail_only:
        cases = [(32768, 832, 32, 128, 8192)]
    result = {
        "gpu": torch.cuda.get_device_name(),
        "architecture": torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).gcnArchName,
        "compute_units": torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        ).multi_processor_count,
        "ported_resources": load_tiled_prefill().resources().tolist(),
        "source_resources": source_mod.suffix_resources().tolist(),
        "precision": "source fast-body / precise-last-32 policy",
        "scope": (
            "graph-replayed attention only; no statistics; "
            "one owner, one attention layer"
        ),
        "capacity_832_64k_16layers": {
            "legacy_bytes": ForgeCapacity(832, 65536, 16).gpu_bytes,
            "tiled_bytes": ForgeCapacity(2, 65536, 16).gpu_bytes
            + prefill_gpu_bytes(832, 128),
        },
        "cases": [],
    }
    for case in cases:
        row = run_case(base, original, source_mod, *case)
        result["cases"].append(row)
        print(json.dumps(row), flush=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
