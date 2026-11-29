# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling short-conv state managed as a sliding-window KV cache.

Each decoder layer owns one `InklingConvState` (an `AttentionLayerBase`) that
emits a single sliding-window KV cache for the layer's 4 sconv streams (K, V,
attn-output, mlp-output), packed head-major into one block:

    H = num_kv_heads (per-rank), N = block_size = sconv_kernel_size,
    D = head_dim(K) + head_dim(V) + hidden/H(attn) + hidden/H(mlp)

`D` is TP-invariant; per rank we store `H/TP` heads of width `D`. The conv
reads/writes this cache out-of-band via a custom backend; the (smaller) conv page
is padded up to the uniform attention page by `unify_kv_cache_spec_page_size`.

With `tail_only`, the cache is managed by `ConvWindowManager`, which backs only
the rows a later step or prefix-cache hit reads; the rows a step writes to null
block-table entries are redirected to the pool's write-sink block. This needs
kernels that read the cache only below each request's first token of a step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.core.kv_cache_utils import WRITE_SINK_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import (
    ConvWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from .ops.sconv import sconv_seq_metadata

# Stream order within the per-head packed D (== contiguous sub-ranges).
_K, _V, _ATTN, _MLP = 0, 1, 2, 3


@dataclass
class InklingSconvMetadata(AttentionMetadata):
    block_table: torch.Tensor  # [num_reqs, max_blocks] physical blocks per req
    slot_mapping: torch.Tensor  # [T] int64 flat slot of each token (-1 => skip)
    seq_idx: torch.Tensor  # [T] int32 token -> batch request
    query_start: torch.Tensor  # [T] int32 first x-row of each token's request


class InklingSconvMetadataBuilder(AttentionMetadataBuilder[InklingSconvMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        assert isinstance(kv_cache_spec, AttentionSpec)
        # Persistent per-token buffers for CUDA graph capture.
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.seq_idx_buffer = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )
        self.query_start_buffer = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )
        # Tail-only caches redirect the rows written to null block-table
        # entries into the write sink, through their own slot mapping buffer.
        forward_context = vllm_config.compilation_config.static_forward_context
        tail_only = {forward_context[name].tail_only for name in layer_names}
        assert len(tail_only) == 1
        self.slot_mapping_buffer = (
            torch.empty(max_num_tokens, dtype=torch.int64, device=device)
            if tail_only.pop()
            else None
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingSconvMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
        num_padded_tokens = common_attn_metadata.slot_mapping.shape[0]
        assert num_padded_tokens >= num_actual_tokens

        # Per-token seq_idx (owning request) and query_start (first x-row of
        # that request; the fused kernel uses it to tell same-forward taps,
        # read from x, from pre-forward taps, read from cache) in one launch,
        # which also redirects the slot mapping of tail-only caches.
        slot_mapping = common_attn_metadata.slot_mapping[:num_padded_tokens]
        redirect: dict[str, Any] = {}
        if self.slot_mapping_buffer is not None:
            redirect = dict(
                slot_mapping=slot_mapping,
                slot_mapping_out=self.slot_mapping_buffer,
                block_size=self.kv_cache_spec.block_size,
                sink_block=WRITE_SINK_BLOCK_ID,
            )
            slot_mapping = self.slot_mapping_buffer[:num_padded_tokens]
        sconv_seq_metadata(
            common_attn_metadata.query_start_loc,
            num_reqs,
            num_actual_tokens,
            self.seq_idx_buffer,
            self.query_start_buffer,
            num_padded_tokens,
            **redirect,
        )

        return InklingSconvMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=slot_mapping,
            seq_idx=self.seq_idx_buffer[:num_padded_tokens],
            query_start=self.query_start_buffer[:num_padded_tokens],
        )


class InklingSconvBackend(AttentionBackend):
    """Custom dummy backend for the sconv sliding-window cache management."""

    @staticmethod
    def get_name() -> str:
        return "INKLING_SCONV_SWA"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError(
            "InklingSconvBackend has no attention impl; the conv runs out-of-band."
        )

    @staticmethod
    def get_builder_cls() -> type[InklingSconvMetadataBuilder]:
        return InklingSconvMetadataBuilder


class InklingConvState(nn.Module, AttentionLayerBase):
    """Per-decoder-layer owner emitting one sliding-window conv-state spec."""

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        kernel_size: int,
        prefix: str,
        replicate_hidden: bool = False,
        tail_only: bool = False,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        vllm_config = get_current_vllm_config()
        # Microbatching can split a request's step across forwards; the later
        # part then reads rows a tail-only cache does not back.
        self.tail_only = tail_only and not vllm_config.parallel_config.use_ubatching
        # Bound to the manager-allocated paged cache by bind_kv_cache; a
        # placeholder until then. Read out-of-band by InklingShortConv.
        self.kv_cache = torch.tensor([])
        tp_size = get_tensor_model_parallel_world_size()
        # Guardrails for the conv-state layout below; only these are exercised.
        # tp_size <= num_kv_heads keeps >=1 whole KV head per rank (no
        # replication/clamping).
        assert tp_size <= num_kv_heads, (
            f"sconv SWA cache supports tp_size <= num_kv_heads ({num_kv_heads}), "
            f"got {tp_size}"
        )
        # By default the attn-/mlp-output sconv streams are hidden-sharded:
        # each rank owns its H/tp chunk (the sublayer outputs are
        # reduce-scattered / all-gathered around the conv), so D is
        # TP-invariant. With ``replicate_hidden``, each rank spreads the full
        # hidden width over its local heads, so D grows with TP.
        self.num_kv_heads = num_kv_heads // tp_size
        hidden_per_head = hidden_size // (
            self.num_kv_heads if replicate_hidden else num_kv_heads
        )
        # Packed per-head width: K + V + attn-output chunk + mlp-output chunk,
        # padded to a power of two so every layer's conv page is the same size.
        # The page unifier may still scale the logical conv block size up to
        # match a larger attention page; index the bound cache with its runtime
        # token dim (``cache_block_size``), not this kernel window size.
        raw_head_size = 2 * head_dim + 2 * hidden_per_head
        self.head_size = 1 << (raw_head_size - 1).bit_length()
        self.sliding_window = kernel_size
        self.block_size = kernel_size
        # Per-head D-sub-range (offset, width) for each stream. Streams share
        # the cache; each writes/reads its own width across all H heads.
        self.stream_ranges: tuple[tuple[int, int], ...] = (
            (0, head_dim),  # _K
            (head_dim, head_dim),  # _V
            (2 * head_dim, hidden_per_head),  # _ATTN
            (2 * head_dim + hidden_per_head, hidden_per_head),  # _MLP
        )
        self._dtype = vllm_config.model_config.dtype
        assert self._dtype == torch.bfloat16, (
            f"sconv SWA cache supports bfloat16 only, got {self._dtype}"
        )
        # Register in the forward context so the runner enumerates this owner as
        # an attention-like layer (get_kv_cache_config / get_attn_backend).
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def forward(self): ...

    @property
    def cache_block_size(self) -> int:
        """Return the block size used by cache metadata and physical indexing."""
        if self.kv_cache.numel() > 0:
            return self.kv_cache.shape[2]
        return self.block_size

    def get_attn_backend(self) -> type[AttentionBackend]:
        return InklingSconvBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,  # all 4 streams packed into head_size
            dtype=self._dtype,
        )
        if not self.tail_only:
            return SlidingWindowManager.layer_config(
                spec, sliding_window=self.sliding_window
            )
        cache_config = vllm_config.cache_config
        return ConvWindowManager.layer_config(
            spec,
            sliding_window=self.sliding_window,
            num_speculative_tokens=vllm_config.num_speculative_tokens,
            max_in_flight_steps=vllm_config.max_concurrent_batches,
            cache_checkpoints=cache_config.enable_prefix_caching,
            checkpoint_interval=cache_config.prefix_cache_retention_interval,
        )
