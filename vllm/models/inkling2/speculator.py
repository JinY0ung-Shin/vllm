# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator for the Inkling2 draft: stores the raw target features
(each draft layer mixes them itself) and runs its recurrent Markov head,
batch-sharded across TP ranks under batch-sharded sampling."""

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.worker.gpu.sample.batch_shard import all_to_all_vocab_shards
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model


class Inkling2DSparkSpeculator(DSparkSpeculator):
    _speculator_name = "Inkling2 DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        config = self.draft_model_config.hf_config
        assert not self.sample_from_anchor
        assert self._draft_topk is None and not self.enable_adaptive_verification
        self.hidden_states = torch.zeros(
            self.max_num_tokens,
            len(config.target_layer_ids) * config.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        # combine_hidden_states is the identity: store features eagerly.
        self._aux_staging = None
        # Read by prepare_context_anchor inside the FULL draft graph.
        self._num_rejected = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.f_rnn = torch.zeros(
            self.max_num_reqs, config.hidden_size, dtype=self.dtype, device=device
        )

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # Draft base logits come from a bf16 GEMM, unlike the target's fp32 head.
        return self.dtype, 0.0

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        model.attach_target(target_model.get_language_model())
        return model

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        if self._sharded_sequential_comm is not None:
            self.model.fold_full_vocab()

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        assert num_rejected is not None
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        rows = self.hidden_states[(ends - 1).clamp_min(0).long()]
        self.f_rnn[:num_reqs] = self.model.compute_f_rnn(rows)

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        num_sample = num_reqs * self.num_speculative_steps
        hidden = head_hidden[self.sample_indices[:num_sample]]
        self._run_markov_chain(
            self.model.compute_draft_logits_local(hidden),
            hidden,
            self.f_rnn[:num_reqs],
            self.input_buffers.input_ids[self._anchor_idx[:num_reqs]],
            self.sample_idx_mapping[:num_sample],
            self.sample_pos[:num_sample],
            self.draft_tokens[:num_reqs],
        )

    def _sample_sequential_sharded(
        self, num_reqs: int, head_hidden: torch.Tensor
    ) -> None:
        """`_sample_sequential` with each TP rank running the Markov chain of
        only the requests it owns, on full-vocab rows: the base logits are
        re-sharded from the vocab to the batch dimension once, and the drafts
        all-gathered at the end, as in `DSparkSpeculator`."""
        assert self._sharded_sequential_comm is not None
        tp_group = get_tp_group()
        tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
        capacity, send_reqs, send_rows, gathered_src_idxs = (
            self._sharded_sequential_layout(num_reqs)
        )
        send_hidden = head_hidden[self.sample_indices[send_rows.flatten()]]
        num_local_rows = capacity * self.num_speculative_steps
        base_logits = all_to_all_vocab_shards(
            self.model.compute_draft_logits_local(send_hidden),
            [num_local_rows] * tp_size,
            num_local_rows,
        )
        local_reqs = send_reqs[tp_rank]
        local_rows = send_rows[tp_rank]
        owned_reqs = local_reqs.clamp(min=0)
        local_tokens = self.draft_tokens.new_empty(capacity, self.num_speculative_steps)
        self._run_markov_chain(
            base_logits,
            send_hidden.view(tp_size, num_local_rows, -1)[tp_rank],
            self.f_rnn[owned_reqs],
            self.input_buffers.input_ids[self._anchor_idx[owned_reqs]],
            # Padding slots are inert: no draft logits cache writes.
            torch.where(
                local_reqs.view(-1, 1) >= 0, self.sample_idx_mapping[local_rows], -1
            ),
            self.sample_pos[local_rows],
            local_tokens,
        )
        gathered = local_tokens.new_empty(tp_size * capacity, local_tokens.shape[1])
        self._sharded_sequential_comm.all_gather(gathered, local_tokens)
        self.draft_tokens[:num_reqs] = gathered[gathered_src_idxs]

    def _run_markov_chain(
        self,
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        f_rnn: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> None:
        """Sample the `[num_rows, num_speculative_steps]` drafts `out_tokens`
        left to right. `base_logits` (over the Markov head's vocabulary),
        `hidden`, `idx_map` and `sample_pos` are `(row, step)`-ordered; `f_rnn`
        and `prev` (the anchors) have one entry per row."""
        num_rows, n_spec = out_tokens.shape
        base_logits = base_logits.view(num_rows, n_spec, -1)
        idx_map = idx_map.view(num_rows, n_spec)
        sample_pos = sample_pos.view(num_rows, n_spec)
        context = self.model.model.markov_head.context(hidden, f_rnn)
        state = hidden.new_zeros(num_rows, self.model.config.markov_rank)
        for i in range(n_spec):
            state, bias = self.model.markov_step(state, prev, context[i])
            if self.draft_logits is None:
                prev = self.model.markov_argmax(base_logits[:, i], bias)
            else:
                logits = self.model.markov_logits(base_logits[:, i], bias)
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            out_tokens[:, i] = prev
