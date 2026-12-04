# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare save-local invariant reuse with the equivalent uncached operations.

One layer, actual research selection and captured-query replay. Interleaved
trials include host dispatch and GPU completion, excluding input allocation.
This is a codec microbenchmark; serving coverage is measured separately.
"""

import argparse
import json
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from vllm.agentic_kv.append_only_bank import AppendOnlyBank
from vllm.agentic_kv.history import HistoryDescriptor, HistoryKey
from vllm.agentic_kv.research import admission
from vllm.agentic_kv.research import codec as module
from vllm.agentic_kv.research.observations import ObservationGeometry, QueryObservations
from vllm.agentic_kv.save import SaveJob


def run(n, repeats):
    torch.manual_seed(193)
    device, page = torch.device("cuda", 0), 832
    native = {
        "layer": torch.randn(
            (n // page + 1, 4, page, 512), device=device, dtype=torch.bfloat16
        )
    }
    queries = torch.randn((32, 24, 256), device=device, dtype=torch.bfloat16)
    cos = torch.ones((n + page, 32), device=device)
    sin = torch.zeros_like(cos)
    original_read = module.ResearchCodec._exact_positions
    original_projection = admission.projection

    def uncached_read(self, job, cache, head, positions, page_ids):
        page_ids = torch.tensor(job.block_ids, device=cache.device, dtype=torch.long)
        return original_read(self, job, cache, head, positions, page_ids)

    def uncached_projection(x, bank, **kwargs):
        return original_projection(x, bank)

    timings = {"uncached": [], "reused": []}
    for trial in range(repeats + 1):
        reference = None
        for arm in ("uncached", "reused") if trial % 2 == 0 else ("reused", "uncached"):
            observations = QueryObservations(("layer",), 2, 4, device)
            bank = AppendOnlyBank(("layer",), 224, device)
            codec = module.ResearchCodec(
                ("layer",),
                cos,
                sin,
                page,
                bank=bank,
                observations=observations,
                paged_history=True,
            )
            desc = HistoryDescriptor(
                "seed", "bank", page, HistoryKey("bench", page, n, b"seed")
            )
            blocks = tuple(range(n // page))
            job = SaveJob(
                "seed", desc, blocks, codec.candidate_bytes(n), None, blocks, n
            )
            observations.prepare(["seed"], ObservationGeometry((0, 32), (n,), (True,)))
            observations.capture("layer", queries, queries)
            with ExitStack() as stack:
                if arm == "uncached":
                    stack.enter_context(
                        patch.object(
                            module.ResearchCodec, "_exact_positions", uncached_read
                        )
                    )
                    stack.enter_context(
                        patch(
                            "vllm.agentic_kv.research.admission.projection",
                            uncached_projection,
                        )
                    )
                torch.accelerator.synchronize()
                start = time.perf_counter()
                assert codec.begin_save(job)
                result = codec.encode(job, native)
                assert result is not None
                codec.finish_save(job)
                torch.accelerator.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
            tensors = tuple(
                t.cpu().clone() for p in result["layer"].pages for t in p.tensors
            )
            if reference is None:
                reference = tensors
            else:
                assert len(reference) == len(tensors)
                for a, b in zip(reference, tensors):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            if trial:
                timings[arm].append(elapsed)
    return dict(
        tokens=n,
        layers=1,
        page=page,
        bitwise_equal=True,
        trials_ms=timings,
        median_ms={k: statistics.median(v) for k, v in timings.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    result = dict(
        torch=torch.__version__,
        device=str(torch.cuda.get_device_properties(0)),
        cases=[],
    )
    for n in (8320, 33280):
        result["cases"].append(run(n, args.repeats))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["cases"][-1]), flush=True)


if __name__ == "__main__":
    main()
