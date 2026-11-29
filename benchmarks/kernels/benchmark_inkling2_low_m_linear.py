# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling 2 low-M BF16 projections: cuBLAS against the Triton low-latency
kernels of `ll_gemm_sm120` (which Inkling 2 only selects on SM12x).

Run on the target GPU to decide whether the Triton kernels should also serve
it. Shapes are one TP rank's projections of Inkling 2 Small at the given TP
size: the attention qkvr and output projections, the full layers' grouped
q/k/v projection and the vocab-parallel LM head.
"""

from functools import partial

import torch
import torch.nn.functional as F
from tabulate import tabulate

from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import (
    MAX_M,
    qkv_bmm,
    sm12x_bf16_ll_gemm,
)
from vllm.triton_utils import triton
from vllm.utils.argparse_utils import FlexibleArgumentParser

HIDDEN = 4608
HEADS = 48
KV_HEADS = 8
HEAD_DIM = 128
D_REL = 16
VOCAB = 201024


def projection_shapes(tp_size: int) -> dict[str, tuple[int, int]]:
    heads, kv_heads = HEADS // tp_size, KV_HEADS // tp_size
    q_side = 2 * heads * HEAD_DIM + heads * D_REL + heads
    qkvr = q_side + 2 * kv_heads * HEAD_DIM
    return {
        "qkvr": (qkvr + -qkvr % 8, HIDDEN),
        "wo": (HIDDEN, heads * HEAD_DIM),
        "lm_head": (VOCAB // tp_size, HIDDEN),
    }


def three_linears(xq, xk, xv, w, k_start: int, v_start: int) -> None:
    F.linear(xq, w[:k_start])
    F.linear(xk, w[k_start:v_start])
    F.linear(xv, w[v_start:])


def bench(fn) -> float:
    return triton.testing.do_bench(fn, warmup=50, rep=200, return_mode="median") * 1e3


def main(args) -> None:
    torch.manual_seed(0)
    rows = []
    for name, (n, k) in projection_shapes(args.tp_size).items():
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        for m in args.num_tokens:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            torch.testing.assert_close(
                sm12x_bf16_ll_gemm(x, w), F.linear(x, w), atol=0.5, rtol=2e-2
            )
            cublas = bench(partial(F.linear, x, w))
            triton_us = bench(partial(sm12x_bf16_ll_gemm, x, w))
            gbps = w.numel() * w.element_size() / triton_us / 1e3
            rows.append([name, m, n, k, cublas, triton_us, cublas / triton_us, gbps])

    heads, kv_heads = HEADS // args.tp_size, KV_HEADS // args.tp_size
    q_side = 2 * heads * HEAD_DIM + heads * D_REL + heads
    kv = kv_heads * HEAD_DIM
    n = q_side + 2 * kv
    w = torch.randn(n, HIDDEN, device="cuda", dtype=torch.bfloat16)
    for m in args.num_tokens:
        xs = [
            torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        cublas = bench(partial(three_linears, *xs, w, q_side, q_side + kv))
        triton_us = bench(partial(qkv_bmm, *xs, w, q_side, q_side + kv))
        gbps = w.numel() * w.element_size() / triton_us / 1e3
        rows.append(
            [
                "qkv_bmm (full)",
                m,
                n,
                HIDDEN,
                cublas,
                triton_us,
                cublas / triton_us,
                gbps,
            ]
        )

    print(
        f"{torch.cuda.get_device_name()} TP{args.tp_size} "
        "(speedup > 1: the Triton kernel is faster)"
    )
    print(
        tabulate(
            rows,
            headers=[
                "proj",
                "M",
                "N",
                "K",
                "cuBLAS us",
                "Triton us",
                "speedup",
                "Triton GB/s",
            ],
            floatfmt=".2f",
        )
    )


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument(
        "--num-tokens",
        type=int,
        nargs="+",
        default=[m for m in (1, 2, 4, 8, 16) if m <= MAX_M],
    )
    main(parser.parse_args())
