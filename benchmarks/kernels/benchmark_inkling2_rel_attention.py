# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark Inkling 2 relative attention on the portable Triton path (SM90,
SM8x, SM12x) for one tensor-parallel rank.

Defaults are Inkling-2-Small at TP8: 6 query heads, 1 KV head, head dim 128,
relative extent and window 1024 and 256-token KV pages. Arms:

- prefill `kernel`: `rel_attention` with fp32 output and LSE and one split
  (the kernel alone, comparable across commits).
- prefill `layer`: the model's prefill attention to the gated bf16 output:
  the kernel plus `gate_sink` where `rel_prefill_attention` does not exist,
  else `rel_prefill_attention` with `plan_rel_attention`'s splits.
- prefill `forced`: `rel_prefill_attention` at each `--prefill-splits`
  count, to re-fit the split planner.
- decode `layer`: `rel_decode_attention` with `plan_decode_attention`'s
  splits.

Run the same command on the base and candidate commits, for example:
    .venv/bin/python benchmarks/kernels/benchmark_inkling2_rel_attention.py \
        --json base.json
    (switch commits)
    .venv/bin/python benchmarks/kernels/benchmark_inkling2_rel_attention.py \
        --compare base.json --prefill-splits 1 2 4 8
"""

import json
import statistics

import numpy as np
import torch
from flashinfer.testing import bench_gpu_time_with_cupti
from tabulate import tabulate

from vllm.models.inkling2.nvidia.ops import attention as ops
from vllm.models.inkling2.nvidia.ops import attention_sm90 as sm90
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

KV_DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}
CASE_KEYS = ["phase", "layer", "arm", "batch", "q_len", "context"]


def case_key(result: dict) -> tuple:
    """The key matching a result across commits; forced split counts compare
    like for like, planned ones whatever they are."""
    splits = result["splits"] if result["arm"] == "forced" else 0
    return (*(result[k] for k in CASE_KEYS), splits)


def make_kv(args, kv_lens: list[int]):
    """Return `(key_cache, value_cache, block_table)` for requests of
    `kv_lens` keys in a shuffled `[blocks, page, kv_heads, (K | V)]` cache."""
    page, dim = args.page_size, args.head_dim
    max_blocks = -(-max(kv_lens) // page)
    num_blocks = len(kv_lens) * max_blocks + 1
    kv = torch.randn(
        num_blocks,
        page,
        args.num_kv_heads,
        2 * dim,
        device="cuda",
        dtype=torch.bfloat16,
    ).to(KV_DTYPES[args.kv_dtype])
    key_cache, value_cache = kv.split(dim, dim=-1)
    block_table = torch.randperm(num_blocks - 1, device="cuda") + 1
    block_table = block_table[: len(kv_lens) * max_blocks]
    return key_cache, value_cache, block_table.view(len(kv_lens), -1).int()


def make_query(args, q_lens: list[int], kv_lens: list[int]) -> dict:
    """Inputs of one launch: q, sheared relative logits, gate and sinks as
    strided slices of a projection, and the batch metadata."""
    heads, dim = args.num_heads, args.head_dim
    num_tokens = sum(q_lens)
    width = heads * dim
    proj = torch.randn(num_tokens, width + heads + 8, device="cuda").bfloat16()
    q = torch.nn.functional.normalize(
        torch.randn(num_tokens, heads, dim, device="cuda"), dim=-1
    )
    rel = torch.randn(num_tokens + 128, heads, args.rel_extent + 256, device="cuda")
    key_cache, value_cache, block_table = make_kv(args, kv_lens)
    cu_seqlens_q = torch.tensor(np.cumsum([0, *q_lens]), device="cuda").int()
    return dict(
        q=(q * 3).bfloat16(),
        key_cache=key_cache,
        value_cache=value_cache,
        rel_logits=rel.bfloat16(),
        gate=proj[:, :width],
        sinks=proj[:, width : width + heads],
        block_table=block_table,
        cache_seqlens=torch.tensor(kv_lens, device="cuda").int(),
        cu_seqlens_q=cu_seqlens_q,
        query_lens=np.array(q_lens),
        seq_lens=np.array(kv_lens),
    )


def bench_us(fn) -> float:
    fn()
    torch.accelerator.synchronize()
    return statistics.median(bench_gpu_time_with_cupti(fn, use_cuda_graph=True)) * 1e3


def attention_flops(args, q_lens, kv_lens, window: int) -> float:
    """QK and PV FLOPs over the visible keys of every query."""
    flops = 0.0
    for q_len, kv_len in zip(q_lens, kv_lens):
        pos = np.arange(kv_len - q_len, kv_len, dtype=np.float64)
        keys = np.minimum(pos + 1, window) if window else pos + 1
        flops += keys.sum() * 4 * args.head_dim * args.num_heads
    return flops


def prefill_runners(args, inputs: dict, window: int) -> list:
    """Return `(arm, num_splits, fn)` of the prefill arms over `inputs`."""
    q = inputs["q"]
    num_tokens, heads, dim = q.shape
    max_query_len = int(inputs["query_lens"].max())
    common = dict(
        block_table=inputs["block_table"],
        cache_seqlens=inputs["cache_seqlens"],
        cu_seqlens_q=inputs["cu_seqlens_q"],
        max_query_len=max_query_len,
        softmax_scale=dim**-0.5,
        window=window,
    )
    caches = (q, inputs["key_cache"], inputs["value_cache"])
    out = torch.empty(num_tokens, heads, dim, device="cuda")
    lse = torch.empty(heads, num_tokens, device="cuda")
    gated = torch.empty(inputs["gate"].shape, device="cuda", dtype=torch.bfloat16)

    def kernel():
        sm90.rel_attention(
            *caches,
            out,
            lse,
            inputs["rel_logits"],
            num_splits=1,
            mode=sm90.MODE_OUT_LSE,
            **common,
        )

    def base_layer():
        kernel()
        ops.gate_sink(out, inputs["gate"], lse.t(), inputs["sinks"], gated)

    prefill = getattr(ops, "rel_prefill_attention", None)
    if prefill is None:
        return [("kernel", 1, kernel), ("layer", 1, base_layer)]

    def layer(num_splits: int) -> None:
        prefill(
            *caches,
            inputs["rel_logits"],
            inputs["gate"],
            inputs["sinks"],
            gated,
            num_actual_tokens=num_tokens,
            num_splits=num_splits,
            **common,
        )

    splits = sm90.plan_rel_attention(
        window > 0,
        inputs["query_lens"],
        inputs["seq_lens"],
        heads,
        inputs["key_cache"].shape[2],
    )
    runners = [("kernel", 1, kernel), ("layer", splits, lambda: layer(splits))]
    for s in args.prefill_splits:
        runners.append(("forced", s, lambda s=s: layer(s)))
    if args.check:
        base_layer()
        expected = gated.clone()
        for _, _, fn in runners[1:]:
            fn()
            torch.testing.assert_close(gated, expected, atol=2e-2, rtol=2e-2)
    return runners


def decode_runner(args, inputs: dict, window: int, q_len: int):
    q = inputs["q"]
    num_reqs = len(inputs["query_lens"])
    num_splits = ops.plan_decode_attention(
        window > 0,
        num_reqs,
        q_len,
        args.num_heads,
        args.num_kv_heads,
        args.rel_extent,
    )
    gated = torch.empty(inputs["gate"].shape, device="cuda", dtype=torch.bfloat16)

    def run():
        ops.rel_decode_attention(
            q,
            inputs["key_cache"],
            inputs["value_cache"],
            inputs["rel_logits"],
            inputs["gate"],
            inputs["sinks"],
            gated,
            block_table=inputs["block_table"],
            cache_seqlens=inputs["cache_seqlens"],
            cu_seqlens_q=inputs["cu_seqlens_q"],
            max_query_len=q_len,
            num_actual_tokens=q.shape[0],
            softmax_scale=args.head_dim**-0.5,
            is_local=window > 0,
            num_splits=num_splits,
        )

    return num_splits, run


def kv_bytes(args, kv_lens: list[int], window: int) -> float:
    """K and V bytes of the keys a decode step reads (each once)."""
    keys = sum(min(kv_len, window) if window else kv_len for kv_len in kv_lens)
    elem = torch.finfo(KV_DTYPES[args.kv_dtype]).bits // 8
    return keys * args.num_kv_heads * 2 * args.head_dim * elem


@torch.inference_mode()
def main(args):
    torch.manual_seed(0)
    windows = {"full": 0, "local": args.window}
    results = []
    if not args.skip_prefill:
        for layer in args.layers:
            window = windows[layer]
            for prefix in args.prefixes:
                for chunk in args.chunks:
                    q_lens, kv_lens = [chunk], [prefix + chunk]
                    inputs = make_query(args, q_lens, kv_lens)
                    flops = attention_flops(args, q_lens, kv_lens, window)
                    for arm, splits, fn in prefill_runners(args, inputs, window):
                        us = bench_us(fn)
                        results.append(
                            dict(
                                phase="prefill",
                                layer=layer,
                                arm=arm,
                                splits=splits,
                                batch=1,
                                q_len=chunk,
                                context=prefix + chunk,
                                us=us,
                                tflops=flops / us / 1e6,
                            )
                        )
                    del inputs
    if not args.skip_decode:
        for layer in args.layers:
            window = windows[layer]
            for context in args.contexts:
                for batch in args.batch_sizes:
                    if batch * context > args.max_kv_tokens:
                        continue
                    for q_len in args.query_lens:
                        q_lens, kv_lens = [q_len] * batch, [context] * batch
                        inputs = make_query(args, q_lens, kv_lens)
                        splits, fn = decode_runner(args, inputs, window, q_len)
                        us = bench_us(fn)
                        results.append(
                            dict(
                                phase="decode",
                                layer=layer,
                                arm="layer",
                                splits=splits,
                                batch=batch,
                                q_len=q_len,
                                context=context,
                                us=us,
                                tflops=attention_flops(args, q_lens, kv_lens, window)
                                / us
                                / 1e6,
                                gbps=kv_bytes(args, kv_lens, window) / us / 1e3,
                            )
                        )
                        del inputs

    print(
        f"Inkling2 relative attention on {current_platform.get_device_name()}: "
        f"H={args.num_heads} KV={args.num_kv_heads} D={args.head_dim} "
        f"E={args.rel_extent} page={args.page_size} kv={args.kv_dtype} "
        "(CUPTI, CUDA graph, cold L2, median)"
    )
    baseline = {}
    if args.compare:
        with open(args.compare) as f:
            baseline = {case_key(r): r["us"] for r in json.load(f)}
    headers = [*CASE_KEYS, "splits", "us", "tflops", "kv GB/s"]
    rows = []
    for r in results:
        rows.append([r[k] for k in CASE_KEYS] + [r["splits"], r["us"], r["tflops"]])
        rows[-1].append(r.get("gbps", ""))
        if args.compare:
            us = baseline.get(case_key(r))
            rows[-1].append(us / r["us"] if us else "")
    if args.compare:
        headers.append("speedup")
    print(tabulate(rows, headers=headers, floatfmt=".2f"))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="+", default=["full", "local"])
    parser.add_argument("--chunks", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument(
        "--prefixes", type=int, nargs="+", default=[8192, 32768, 131072]
    )
    parser.add_argument(
        "--prefill-splits",
        type=int,
        nargs="*",
        default=[],
        help="Also time the prefill layer path at these split counts.",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 64])
    parser.add_argument("--query-lens", type=int, nargs="+", default=[1, 8])
    parser.add_argument(
        "--contexts", type=int, nargs="+", default=[8192, 32768, 131072]
    )
    parser.add_argument(
        "--max-kv-tokens",
        type=int,
        default=1 << 24,
        help="Skip decode cases with more cached tokens than this.",
    )
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--num-kv-heads", type=int, default=1)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--rel-extent", type=int, default=1024)
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--kv-dtype", choices=list(KV_DTYPES), default="bf16")
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the prefill layer arms against the kernel plus gate_sink.",
    )
    parser.add_argument("--json", help="Write the results to this JSON file.")
    parser.add_argument(
        "--compare", help="Add the speedup over the results of this JSON file."
    )
    main(parser.parse_args())
