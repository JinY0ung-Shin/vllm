# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2's Hopper routed experts (Humming GEMMs, bf16 activations) of one
EP rank: CUDA graph latency, peak activation memory and per-kernel time.

Defaults are an EP8 rank of Inkling 2 Small (48 of 384 experts, top-8,
hidden 4608, expert intermediate 2304); tokens route uniformly, so about 1/8
of the rows are local. `--all-local-frac` makes a share of the tokens pick
only this rank's experts (skewed routing).
"""

import functools
import inspect
import statistics

import torch
from tabulate import tabulate

from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts
from vllm.utils.argparse_utils import FlexibleArgumentParser

TOPK = 8


def make_experts(fmt: str, num_experts: int, hidden: int, inter: int):
    nvfp4 = fmt == "nvfp4"

    def random_weights(n: int, k: int):
        if nvfp4:
            values = torch.randint(
                0, 256, (num_experts, n, k // 2), dtype=torch.uint8, device="cuda"
            )
            scales = torch.rand(num_experts, n, k // 16, device="cuda") + 0.5
            scales = scales.to(torch.float8_e4m3fn)
            global_scale = torch.full((num_experts,), 1 / 64, device="cuda")
            return values, scales, global_scale
        values = torch.stack(
            [
                torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
                for _ in range(num_experts)
            ]
        )
        scales = torch.randint(
            120, 128, (num_experts, n, k // 32), dtype=torch.uint8, device="cuda"
        )
        return values, scales, None

    weights = {
        "w13": random_weights(2 * inter, hidden),
        "w2": random_weights(hidden, inter),
    }
    return HummingExperts(weights, ((2 * inter, hidden), (hidden, inter)), nvfp4)


def make_routing(tokens: int, num_experts: int, num_global: int, all_local: float):
    ids = torch.argsort(torch.rand(tokens, num_global, device="cuda"), dim=1)
    ids = ids[:, :TOPK]
    skewed = int(tokens * all_local)
    if skewed:
        local = torch.argsort(torch.rand(skewed, num_experts, device="cuda"), dim=1)
        ids[:skewed] = local[:, :TOPK]
    ids = torch.where(ids < num_experts, ids, -1).int()
    weights = torch.rand(tokens * TOPK, device="cuda")
    return ids, weights


def call_args(experts, x, ids, weights, num_global):
    # The base commit's experts also take the identity `src2dst`; passing it
    # when asked for lets this script compare both.
    args = [x, ids, weights]
    if "src2dst" in inspect.signature(experts.__call__).parameters:
        rows = torch.arange(ids.numel(), device="cuda", dtype=torch.int32)
        args.append(torch.where(ids.flatten() >= 0, rows, -1))
    return (*args, num_global, 4.0, 25.0)


def time_graph(run, warmup: int, repeats: int, trials: int) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    times = []
    for _ in range(trials):
        for _ in range(warmup):
            graph.replay()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / repeats)
    return statistics.median(times)


def peak_mib(run) -> float:
    torch.accelerator.synchronize()
    base = torch.accelerator.memory_allocated()
    torch.accelerator.reset_peak_memory_stats()
    run()
    torch.accelerator.synchronize()
    return (torch.accelerator.max_memory_allocated() - base) / 2**20


def kernel_us(run, iters: int) -> dict[str, float]:
    """Mean CUDA time per call of each kernel group, from eager runs."""
    from torch.profiler import ProfilerActivity, profile

    run()
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            run()
        torch.accelerator.synchronize()
    groups = {"swiglu": 0.0, "humming": 0.0, "align": 0.0}
    for event in prof.key_averages():
        name = event.key.lower()
        total = event.device_time_total
        if "swiglu" in name:
            groups["swiglu"] += total
        elif "humming" in name:
            groups["humming"] += total
        elif "align" in name or "sort_expert" in name:
            groups["align"] += total
    return {k: v / iters for k, v in groups.items()}


def bench_format(fmt: str, num_global: int, args) -> list[list]:
    experts = make_experts(fmt, args.num_experts, args.hidden, args.inter)
    rows = []
    for tokens in args.tokens:
        ids, weights = make_routing(
            tokens, args.num_experts, num_global, args.all_local_frac
        )
        x = torch.randn(tokens, args.hidden, device="cuda").bfloat16()
        run = functools.partial(
            experts, *call_args(experts, x, ids, weights, num_global)
        )
        latency = time_graph(run, args.warmup, args.repeats, args.trials)
        row = [fmt, tokens, int((ids >= 0).sum()), latency, peak_mib(run)]
        if args.profile:
            row += list(kernel_us(run, args.profile_iters).values())
        rows.append(row)
    return rows


@torch.inference_mode()
def main(args):
    torch.manual_seed(0)
    num_global = args.num_experts * args.ep_size
    rows = []
    for fmt in args.formats:
        rows += bench_format(fmt, num_global, args)
        torch.accelerator.empty_cache()

    headers = ["format", "tokens", "local rows", "graph us", "peak MiB"]
    if args.profile:
        headers += ["swiglu us", "humming us", "align us"]
    print(
        f"Inkling2 Hopper experts: {args.num_experts} of {num_global} experts, "
        f"top-{TOPK}, hidden {args.hidden}, intermediate {args.inter}"
    )
    print(tabulate(rows, headers=headers, floatfmt=".1f"))


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument("--formats", nargs="+", default=["nvfp4", "mxfp8"])
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 8, 64, 512, 4096, 8192]
    )
    parser.add_argument("--num-experts", type=int, default=48)
    parser.add_argument("--ep-size", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4608)
    parser.add_argument("--inter", type=int, default=2304)
    parser.add_argument("--all-local-frac", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-iters", type=int, default=10)
    main(parser.parse_args())
