# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 relative-bias paged attention for Hopper and SM12x (Triton).

Stands in for tml_fa4 (prefill) and the tcgen05 decode/verify kernel of
`ops/attention.py`, reading the same sheared relative logits of
`attention_prologue`: column `c` of token `t` holds key
`c + cdiv(past + tile_end, 128) * 128 - (E + 256)`, where `tile_end` ends
the token's 128-row query tile (see `qr_clip_rel_tokens`).

A program owns `BLOCK_M` rows (tokens x GQA group) of one request and KV
head, and one KV split: split `s` of `S` takes key blocks `s, s + S, ...`
of the rows' visible range, so a split count that depends only on the batch
holds for every replay of a CUDA graph. Key blocks that all rows of a
program see whole skip the masks: on full layers, those past the relative
extent of every row also skip the bias, and those within it of every row
gather it unmasked (a block ahead for prefill programs).
"""

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

# The query tile of tml_fa4 that shears the relative logits.
_SHEAR_TILE = tl.constexpr(128)

# Output of `_rel_attention_kernel`: fp32 output and natural-log LSE (the
# tml_fa4 replacement), the gated bf16 output, or fp32 split partials with
# log2 LSEs (merged by `_rel_decode_combine_kernel`).
MODE_OUT_LSE = 0
MODE_GATED = 1
MODE_PARTIAL = 2


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
    # Load each E4M3 pair once, retaining 16-bit packing for BF16 MMA order.
    half = tl.arange(0, D // 2)
    ptrs = (
        ptr.to(tl.pointer_type(tl.uint16))
        + tl.multiple_of(offsets // 2, D // 2)[:, None]
        + half[None, :]
    )
    pair = tl.load(ptrs) if mask is None else tl.load(ptrs, mask=mask[:, None], other=0)
    lo, hi = tl.inline_asm_elementwise(
        "{ .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $2; mov.b32 {$0, $1}, pair; }",
        "=h,=h,h",
        [pair],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=1,
    )
    return tl.interleave(lo, hi).to(dtype)


@triton.jit
def _split_blocks(end, n_lo, split, num_splits):
    # The key blocks of split `split` below block `end`.
    return tl.maximum(end - n_lo - split + num_splits - 1, 0) // num_splits


@triton.jit
def _load_bias(rel_row, n, row_mask, BLOCK_N: tl.constexpr):
    keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
    return tl.load(rel_row[:, None] + keys[None, :], mask=row_mask[:, None], other=0.0)


@triton.jit
def _attend_block(
    acc,
    m_i,
    l_i,
    q,
    n,
    kv,
    rows,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
    BIAS: tl.constexpr,
    bias=None,
):
    """Fold key block `n` into the online softmax, adding the relative bias
    if `BIAS` (`bias` if given). Unless `MASKED`, every row sees all keys of
    the block, and all within its extent if `BIAS`."""
    LOG2E: tl.constexpr = 1.4426950408889634
    D: tl.constexpr = q.shape[1]
    K, V, block_table, kv_off, stride_kv_blk, stride_kv_slot = kv
    rel_row, pos, row_valid, seqlen_k, qk_scale = rows
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    keys = n * BLOCK_N + offs_n
    key_valid = keys < seqlen_k
    if PAGE % BLOCK_N == 0:
        page = tl.load(block_table + n * BLOCK_N // PAGE).to(tl.int64)
        slots = n * BLOCK_N % PAGE + offs_n
    elif MASKED:
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        page = page.to(tl.int64)
        slots = keys % PAGE
    else:
        page = tl.load(block_table + keys // PAGE).to(tl.int64)
        slots = keys % PAGE
    kv_ptrs = page * stride_kv_blk + slots * stride_kv_slot + kv_off
    kv_mask = key_valid if MASKED else None
    if K.dtype.element_ty.primitive_bitwidth == 8:
        k = _load_fp8_kv(K, kv_ptrs, kv_mask, q.dtype, D).T
    elif MASKED:
        k_ptrs = K + kv_ptrs[None, :] + offs_d[:, None]
        k = tl.load(k_ptrs, mask=key_valid[None, :], other=0.0).to(q.dtype)
    else:
        k = tl.load(K + kv_ptrs[None, :] + offs_d[:, None]).to(q.dtype)
    s = tl.dot(q, k) * qk_scale
    if MASKED:
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
    if BIAS:
        if bias is None:
            bias_mask = row_valid[:, None]
            if MASKED:
                bias_mask &= visible & (dist < E)
            bias = tl.load(rel_row[:, None] + keys[None, :], mask=bias_mask, other=0.0)
        s += bias.to(tl.float32) * LOG2E
    if MASKED:
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = m_new
    alpha = tl.exp2(m_i - m_safe)
    p = tl.exp2(s - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    if V.dtype.element_ty.primitive_bitwidth == 8:
        v = _load_fp8_kv(V, kv_ptrs, kv_mask, q.dtype, D)
    elif MASKED:
        v_ptrs = V + kv_ptrs[:, None] + offs_d[None, :]
        v = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0).to(q.dtype)
    else:
        v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :]).to(q.dtype)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, m_new, l_i


@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])
def _rel_attention_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    Gate,
    Sink,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    # Visible key blocks of the tile, split `split` taking every
    # `num_splits`-th of them.
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    # Blocks every row sees whole: `[n_lo, n_far)` past the extent of every
    # row (full layers), `[n_in, n_out)` within it.
    n_far = n_lo
    if WINDOW == 0 and not DRAFT:
        n_far = tl.minimum(tl.maximum(pos_lo - (E - 1), 0) // BLOCK_N, n_hi)
    n_in = n_far
    if not DRAFT:
        n_in = tl.maximum(
            n_in, (tl.maximum(pos_hi - (E - 1), 0) + BLOCK_N - 1) // BLOCK_N
        )
    if WINDOW > 0:
        n_in = tl.maximum(
            n_in, (tl.maximum(pos_hi - (WINDOW - 1), 0) + BLOCK_N - 1) // BLOCK_N
        )
    n_in = tl.minimum(n_in, n_hi)
    n_out = tl.minimum(tl.maximum((pos_lo + 1) // BLOCK_N, n_in), n_hi)

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    rel_row = Rel
    if not DRAFT:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv = (K, V, block_table, kv_head * stride_kv_h, stride_kv_blk, stride_kv_slot)
    rows = (rel_row, pos, row_valid, seqlen_k, qk_scale)
    i_far = _split_blocks(n_far, n_lo, split, num_splits)
    i_in = _split_blocks(n_in, n_lo, split, num_splits)
    i_out = _split_blocks(n_out, n_lo, split, num_splits)
    num_iters = _split_blocks(n_hi, n_lo, split, num_splits)
    if WINDOW == 0 and not DRAFT:
        for i in range(i_far):
            n = n_lo + split + i * num_splits
            acc, m_i, l_i = _attend_block(
                acc, m_i, l_i, q, n, kv, rows, E, PAGE, WINDOW, BLOCK_N, False, False
            )
    # Prefill tiles load the next block's bias over the current block.
    PREFETCH: tl.constexpr = BLOCK_M == 128 and not DRAFT
    bias = None
    if PREFETCH:
        n = n_lo + split + i_in * num_splits
        bias = _load_bias(rel_row, n, row_valid & (i_in < i_out), BLOCK_N)
    for i in range(i_in, i_out):
        n = n_lo + split + i * num_splits
        if PREFETCH:
            bias_next = _load_bias(
                rel_row, n + num_splits, row_valid & (i + 1 < i_out), BLOCK_N
            )
        acc, m_i, l_i = _attend_block(
            acc,
            m_i,
            l_i,
            q,
            n,
            kv,
            rows,
            E,
            PAGE,
            WINDOW,
            BLOCK_N,
            False,
            not DRAFT,
            bias,
        )
        if PREFETCH:
            bias = bias_next
    # The masked blocks either side of `[n_in, n_out)`, in one loop.
    num_lower = i_in - i_far
    for j in range(num_lower + num_iters - i_out):
        i = i_far + j + (j >= num_lower) * (i_out - i_in)
        n = n_lo + split + i * num_splits
        acc, m_i, l_i = _attend_block(
            acc, m_i, l_i, q, n, kv, rows, E, PAGE, WINDOW, BLOCK_N, True, not DRAFT
        )

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
            + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(
            Lse + head * stride_lse_h + token * stride_lse_t,
            lse2 * 0.6931471805599453,
            mask=row_valid,
        )
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        if not DRAFT:
            gate = tl.load(
                Gate + token[:, None] * stride_gate + cols,
                mask=row_valid[:, None],
                other=0.0,
            )
            sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
            o = o * _sigmoid(gate.to(tl.float32))
            o = o * _sigmoid(lse2 * 0.6931471805599453 - sink.to(tl.float32))[:, None]
        tl.store(
            Out + token[:, None] * stride_out_t + cols,
            o.to(Out.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


def _block_m(max_query_len: int, group: int) -> int:
    rows = max_query_len * group
    return 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128


def _block_n(block_m: int) -> int:
    return 128 if block_m <= 32 else 64


# Full-layer prefill split estimate for `_rel_attention_kernel`, set for H100
# (re-fit with benchmarks/kernels/benchmark_inkling2_rel_attention.py): a CTA
# computes at ~2.5 TFLOPS on its SM plus ~1 us of setup, the split merge
# writes and reads fp32 partials at ~2.5 TB/s after a ~3 us launch, and the
# split-partial kernel runs ~10% slower than the gated one (on SM120).
_REL_SM_FLOPS_PER_US = 2.5e6
_REL_CTA_US = 1.0
_REL_MERGE_BYTES_PER_US = 2.5e6
_REL_MERGE_US = 3.0
_REL_SPLIT_SLOWDOWN = 1.1


def plan_rel_attention(
    is_local: bool,
    query_lens: np.ndarray,
    seq_lens: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int = 128,
) -> int:
    """Return the split count of one `rel_attention` prefill launch over
    requests of `query_lens` new tokens and `seq_lens` keys.

    Window layers never split KV. Full layers split the keys of every CTA `s`
    ways, minimizing the estimated time: the larger of the wave-quantized
    time of the longest CTAs and the total CTA time spread over the SMs plus
    half the spread of CTA times (slowed down for split partials), plus the
    merge of `s` fp32 partials (within 64 MiB). Split counts within 2% of the
    best estimate resolve to the smallest.
    """
    num_tokens = int(query_lens.sum())
    if is_local or num_tokens == 0:
        return 1
    partial_bytes = num_tokens * num_heads * (head_dim + 1) * 4
    max_splits = min(16, 2**26 // partial_bytes)
    if max_splits <= 1:
        return 1
    group = num_heads // num_kv_heads
    block_m = _block_m(int(query_lens.max()), group)
    block_n = _block_n(block_m)
    tokens = block_m // group
    # The key blocks of every query tile, most first.
    tiles = -(-query_lens // tokens)
    req = np.repeat(np.arange(len(tiles)), tiles)
    tile = np.arange(len(req)) - np.repeat(np.cumsum(tiles) - tiles, tiles)
    keys = seq_lens[req] - query_lens[req]
    keys += np.minimum((tile + 1) * tokens, query_lens[req])
    blocks = np.sort(-(-keys // block_n))[::-1]
    block_us = block_m * block_n * 4 * head_dim / _REL_SM_FLOPS_PER_US
    splits = np.arange(1, max_splits + 1)[:, None]
    cta_us = -(-blocks // splits) * block_us + _REL_CTA_US
    ctas = np.arange(1, len(blocks) + 1) * splits * num_kv_heads
    num_sms = num_compute_units()
    span = np.maximum(
        (np.ceil(ctas / num_sms) * cta_us).max(axis=1),
        ctas[:, -1] * cta_us.mean(axis=1) / num_sms
        + (cta_us[:, 0] - cta_us[:, -1]) / 2,
    )
    split = splits[:, 0] > 1
    cost = np.where(
        split,
        span * _REL_SPLIT_SLOWDOWN
        + splits[:, 0] * 2 * partial_bytes / _REL_MERGE_BYTES_PER_US
        + _REL_MERGE_US,
        span,
    )
    return int(np.argmax(cost <= 1.02 * cost.min())) + 1


def rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    rel_logits: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
) -> None:
    """Launch `_rel_attention_kernel` over the requests of `cu_seqlens_q`.

    `rel_logits` (sheared, `(T + 128, H, extent + 256)`) is None for the
    DSpark draft: plain block attention with all queries of a request at
    its last position. `window` (keys up to a query's position, inclusive) is
    0 for full layers. `mode` selects the output: `MODE_OUT_LSE` writes the
    fp32 `out` `(T, H, D)` and natural-log `lse` `(H, T)`; `MODE_GATED`
    the bf16 `(T, H * D)` `out` (gated by `gate` and `sinks` unless
    drafting; a single split); `MODE_PARTIAL` the fp32 `out`
    `(S, T, H, D)` and log2 `lse` `(S, T, H)` partials.
    """
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1
    assert mode != MODE_GATED or num_splits == 1
    draft = rel_logits is None
    extent = 0
    if rel_logits is not None:
        extent = rel_logits.shape[2] - 256
        assert rel_logits.stride(1) == rel_logits.shape[2]
        assert rel_logits.stride(2) == 1
    if mode == MODE_GATED and not draft:
        assert gate is not None and sinks is not None
        assert gate.stride(1) == sinks.stride(1) == 1
    # Unused pointers keep the launches typed alike.
    rel = q if rel_logits is None else rel_logits
    gate = q if gate is None else gate
    sinks = q if sinks is None else sinks
    if lse is None:
        lse = out
    block_m = _block_m(max_query_len, group)
    tokens_per_tile = block_m // group
    num_reqs = cache_seqlens.shape[0]
    grid = (
        triton.cdiv(max_query_len, tokens_per_tile),
        num_kv_heads * num_splits,
        num_reqs,
    )
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    elif mode == MODE_GATED:
        assert out.is_contiguous()
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        assert out.is_contiguous() and lse.is_contiguous()
        out_strides = (0, 0, 0, 0)
    _rel_attention_kernel[grid](
        q,
        key_cache,
        value_cache,
        rel,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse,
        gate,
        sinks,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel.stride(0),
        block_table.stride(0),
        *out_strides,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=_block_n(block_m),
        num_warps=8 if block_m >= 128 else 4,
        num_stages=2,
    )
