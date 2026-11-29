# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity test for the fused sconv seq-metadata kernel.

`sconv_seq_metadata` fills the per-token `seq_idx` (owning request) and
`query_start` (first x-row of that request) buffers in a single launch. Actual
tokens must match the searchsorted-based reference, while CUDA graph padding
must be initialized to safe zero values.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.inkling.nvidia.ops.sconv import sconv_seq_metadata
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadataBuilder
from vllm.platforms import current_platform

CASES = [
    # (query_lens, extra_pad_tokens)
    ([1], 0),  # bsz1 decode
    ([1] * 8, 0),  # uniform decode
    ([1] * 8, 3),  # uniform decode, padded tokens past the last request
    ([2] * 4, 0),  # uniform spec-decode
    ([2048], 0),  # single prefill
    ([517, 1, 1, 33, 1, 128], 0),  # mixed prefill/decode
    ([517, 1, 1, 33, 1, 128], 5),  # mixed, padded
    ([1] * 500, 0),  # many requests (deep binary search)
]


def _ref(query_start_loc: torch.Tensor, num_reqs: int, num_tokens: int):
    cu_seqlens = query_start_loc[: num_reqs + 1].to(torch.int64)
    token_idx = torch.arange(num_tokens, device=cu_seqlens.device, dtype=torch.int64)
    seq_idx = (torch.searchsorted(cu_seqlens, token_idx, right=True) - 1).clamp(
        max=num_reqs - 1
    )
    return seq_idx.to(torch.int32), cu_seqlens[seq_idx].to(torch.int32)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires CUDA or XPU",
)
@pytest.mark.parametrize("query_lens,extra_pad", CASES)
def test_sconv_seq_metadata_matches_searchsorted(query_lens, extra_pad):
    device = current_platform.device_type
    num_reqs = len(query_lens)
    query_start_loc = torch.tensor(
        [0] + list(torch.tensor(query_lens).cumsum(0)), dtype=torch.int32
    ).to(device)
    num_actual_tokens = int(query_start_loc[-1])
    num_padded_tokens = num_actual_tokens + extra_pad

    ref_seq, ref_qs = _ref(query_start_loc, num_reqs, num_actual_tokens)

    seq_idx = torch.full((num_padded_tokens,), -1, dtype=torch.int32, device=device)
    query_start = torch.full_like(seq_idx, -1)
    sconv_seq_metadata(
        query_start_loc,
        num_reqs,
        num_actual_tokens,
        seq_idx,
        query_start,
        num_padded_tokens,
    )

    torch.testing.assert_close(seq_idx[:num_actual_tokens], ref_seq, rtol=0, atol=0)
    torch.testing.assert_close(query_start[:num_actual_tokens], ref_qs, rtol=0, atol=0)
    assert torch.count_nonzero(seq_idx[num_actual_tokens:]) == 0
    assert torch.count_nonzero(query_start[num_actual_tokens:]) == 0


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires CUDA or XPU",
)
def test_sconv_metadata_reuses_padded_static_buffers():
    device = torch.device(current_platform.device_type)
    builder = object.__new__(InklingSconvMetadataBuilder)
    builder.seq_idx_buffer = torch.empty(8, dtype=torch.int32, device=device)
    builder.query_start_buffer = torch.empty(8, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = None

    class CommonMetadata:
        num_reqs = 1
        num_actual_tokens = 8
        query_start_loc = torch.tensor([0, 3], dtype=torch.int32, device=device)
        query_start_loc_cpu = torch.tensor([0, 3], dtype=torch.int32)
        block_table_tensor = torch.zeros((1, 1), dtype=torch.int32, device=device)
        slot_mapping = torch.tensor(
            [0, 1, 2, -1, -1, -1, -1, -1],
            dtype=torch.int64,
            device=device,
        )

    common = CommonMetadata()
    first = builder.build(0, common)
    pointers = tuple(
        tensor.data_ptr()
        for tensor in (
            first.block_table,
            first.slot_mapping,
            first.seq_idx,
            first.query_start,
        )
    )

    common.query_start_loc[1] = 5
    common.query_start_loc_cpu[1] = 5
    common.slot_mapping[:5] = torch.arange(5, dtype=torch.int64, device=device)
    second = builder.build(0, common)

    assert second.slot_mapping.shape == (8,)
    assert second.seq_idx.shape == (8,)
    assert second.query_start.shape == (8,)
    assert pointers == tuple(
        tensor.data_ptr()
        for tensor in (
            second.block_table,
            second.slot_mapping,
            second.seq_idx,
            second.query_start,
        )
    )
    assert torch.count_nonzero(second.seq_idx[5:]) == 0
    assert torch.count_nonzero(second.query_start[5:]) == 0
    assert torch.all(second.slot_mapping[5:] == -1)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires CUDA or XPU",
)
def test_sconv_seq_metadata_moves_null_block_slots_to_the_write_sink():
    """Tail-only conv caches leave the rows nobody reads in null block-table
    entries: their slots (block 0) move to the write-sink block, so no kernel
    writes the null block, while real and padding slots are kept."""
    device = current_platform.device_type
    block_size = 4
    query_start_loc = torch.tensor([0, 6, 9], dtype=torch.int32, device=device)
    slots = torch.tensor(
        [0, 1, 2, 3, 0, 37, 2, 3, 40, -1, -1], dtype=torch.int64, device=device
    )
    seq_idx = torch.empty(11, dtype=torch.int32, device=device)
    query_start = torch.empty_like(seq_idx)
    out = torch.full_like(slots, -7)
    sconv_seq_metadata(
        query_start_loc,
        2,
        9,
        seq_idx,
        query_start,
        11,
        slot_mapping=slots,
        slot_mapping_out=out,
        block_size=block_size,
        sink_block=1,
    )
    assert out.tolist() == [4, 5, 6, 7, 4, 37, 6, 7, 40, -1, -1]
    assert seq_idx[:9].tolist() == [0] * 6 + [1] * 3


@pytest.mark.parametrize("enable_dbo", [False, True])
def test_conv_state_tail_only_falls_back_under_microbatching(monkeypatch, enable_dbo):
    """Microbatching splits a request's step across forwards, whose later part
    reads conv rows a tail-only cache leaves unbacked, so it keeps the
    sliding-window cache."""
    import vllm.models.inkling.nvidia.sconv_swa_attn as sconv_swa_attn
    from vllm.v1.core.single_type_kv_cache_manager import (
        ConvWindowManager,
        SlidingWindowManager,
    )

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(use_ubatching=enable_dbo),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False, prefix_cache_retention_interval=None
        ),
        num_speculative_tokens=0,
        max_concurrent_batches=1,
    )
    monkeypatch.setattr(sconv_swa_attn, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        sconv_swa_attn, "get_tensor_model_parallel_world_size", lambda: 1
    )
    state = sconv_swa_attn.InklingConvState(
        num_kv_heads=1,
        head_dim=8,
        hidden_size=16,
        kernel_size=4,
        prefix="layers.0.conv_state",
        tail_only=True,
    )
    assert state.tail_only is not enable_dbo
    manager = state.get_kv_cache_config(config).manager_cls
    assert manager is (SlidingWindowManager if enable_dbo else ConvWindowManager)
