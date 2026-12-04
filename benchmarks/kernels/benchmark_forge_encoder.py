# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Matched reference/batched/fused save codecs, including replay/publication.

One layer; fixed reference GEMM panels. Numerical packet checks run outside
measured regions. Includes host dispatch and GPU completion, not serving.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from vllm.agentic_kv.append_only_bank import AppendOnlyBank
from vllm.agentic_kv.history import HistoryDescriptor, HistoryKey
from vllm.agentic_kv.research.codec import ResearchCodec
from vllm.agentic_kv.research.observations import ObservationGeometry, QueryObservations
from vllm.agentic_kv.save import SaveJob


def run(n, repeats, profile_dir=None, append=False):
    torch.manual_seed(193)
    device, page = torch.device("cuda", 0), 832
    native = {
        "layer": torch.randn(
            (n // page + 1, 4, page, 512), device=device, dtype=torch.bfloat16
        )
    }
    queries = torch.randn((32, 24, 256), device=device, dtype=torch.bfloat16)
    angles = torch.randn((n + page, 32), device=device)
    cos, sin = angles.cos(), angles.sin()
    next_queries = torch.randn_like(queries)
    arms = ("reference", "batched", "fused")
    times = {arm: [] for arm in arms}
    peaks = {arm: [] for arm in arms}
    traces = {}
    for trial in range(repeats + 1 + bool(profile_dir)):
        expected = None
        expected_bases = None
        order = arms[trial % 3 :] + arms[: trial % 3]
        for arm in order:
            obs = QueryObservations(("layer",), 2, 4, device)
            bank = AppendOnlyBank(("layer",), 224, device)
            codec = ResearchCodec(
                ("layer",),
                cos,
                sin,
                page,
                bank=bank,
                observations=obs,
                paged_history=True,
                encoder_backend=arm,
            )
            desc = HistoryDescriptor(
                "seed", "bank", page, HistoryKey("bench", page, n, b"seed")
            )
            blocks = tuple(range(n // page))
            job = SaveJob(
                "seed", desc, blocks, codec.candidate_bytes(n), None, blocks, n
            )
            obs.prepare(["seed"], ObservationGeometry((0, 32), (n,), (True,)))
            obs.capture("layer", queries, queries)
            previous = None
            if append:
                assert codec.begin_save(job)
                previous = codec.encode(job, native)
                assert previous is not None
                codec.finish_save(job)
                end = n + page
                obs.prepare(["append"], ObservationGeometry((0, 32), (end,), (True,)))
                obs.capture("layer", next_queries, next_queries)
                descriptor = HistoryDescriptor(
                    "append", "bank", page, HistoryKey("bench", page, end, b"append")
                )
                job = SaveJob(
                    "append",
                    descriptor,
                    (n // page,),
                    codec.candidate_bytes(end),
                    desc,
                    (n // page,),
                    end,
                )
            torch.accelerator.synchronize()
            before = torch.accelerator.memory_allocated()
            torch.accelerator.reset_peak_memory_stats()
            profiling = profile_dir is not None and trial == repeats + 1
            profiler = (
                torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                )
                if profiling
                else None
            )
            if profiler:
                profiler.__enter__()
            start = time.perf_counter()
            assert codec.begin_save(job)
            result = (
                codec.encode(job, native)
                if previous is None
                else codec.extend(job, native, previous)
            )
            assert result is not None
            codec.finish_save(job)
            torch.accelerator.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            peak = torch.accelerator.max_memory_allocated() - before
            if profiler:
                profiler.__exit__(None, None, None)
                path = profile_dir / f"codec-{n}-{arm}.json"
                profiler.export_chrome_trace(str(path))
                traces[arm] = str(path)
            values = tuple(
                t.cpu().clone() for p in result["layer"].pages for t in p.tensors
            )
            bases = tuple((p.k_bases, p.v_bases) for p in result["layer"].pages)
            if expected is None:
                expected = values
                expected_bases = bases
            else:
                assert bases == expected_bases
                assert len(values) == len(expected)
                for a, b in zip(values, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            if trial and not profiling:
                times[arm].append(elapsed)
                peaks[arm].append(peak)
            del result, values, codec, bank, obs, previous
    return dict(
        tokens=n,
        operation="append" if append else "seed",
        new_rows=page if append else n,
        layers=1,
        page=page,
        anchors=224,
        samples=32,
        bitwise_equal=True,
        trials_ms=times,
        median_ms={k: statistics.median(v) for k, v in times.items()},
        incremental_peak_torch_bytes={k: max(v) for k, v in peaks.items()},
        traces=traces,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tokens", type=int, nargs="+", default=[8320, 33280])
    p.add_argument("--profile-dir", type=Path)
    p.add_argument("--append", action="store_true")
    args = p.parse_args()
    if args.profile_dir:
        args.profile_dir.mkdir(parents=True, exist_ok=True)
    result = dict(
        torch=torch.__version__,
        device=str(torch.cuda.get_device_properties(0)),
        cases=[],
    )
    for n in args.tokens:
        result["cases"].append(
            run(
                n,
                args.repeats,
                args.profile_dir if n == args.tokens[0] else None,
                args.append,
            )
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["cases"][-1]), flush=True)


if __name__ == "__main__":
    main()
