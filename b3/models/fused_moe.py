# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Replace LLaDA2.1's per-expert MoE loop with vLLM's fused `fused_experts` kernel.

The kernel sums the experts in a different order than the loop, so outputs are close but not
bit-identical to the unfused model. Every number in the paper uses it.
"""
import gc
import os

import torch
from torch import nn


def _fused_experts():
    # vLLM's import calls getpass.getuser(), which fails for a uid with no passwd entry.
    os.environ.setdefault("USER", "b3")
    from vllm.model_executor.layers.fused_moe import fused_experts

    return fused_experts


class FusedSparseMoeBlock(nn.Module):
    """Drop-in for `LLaDA2MoeSparseMoeBlock` that reuses its gate and shared experts."""

    def __init__(self, block, config):
        super().__init__()
        self.config = config
        self.gate = block.gate
        self.shared_experts = getattr(block, "shared_experts", None)
        self._fused_experts = _fused_experts()
        experts = block.experts
        w13 = torch.stack(
            [torch.cat([e.gate_proj.weight, e.up_proj.weight], dim=0) for e in experts], dim=0
        )
        w2 = torch.stack([e.down_proj.weight for e in experts], dim=0)
        self.w13 = nn.Parameter(w13, requires_grad=False)
        self.w2 = nn.Parameter(w2, requires_grad=False)

    def forward(self, hidden_states):
        bsz, seq_len, hidden = hidden_states.shape
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        # Triton launches on the current device, which under a multi-GPU device_map is not the tensors'.
        with torch.cuda.device(hidden_states.device):
            y = self._fused_experts(
                hidden_states.view(-1, hidden),
                self.w13,
                self.w2,
                topk_weight.to(torch.float32),
                topk_idx.to(torch.int32),
                inplace=False,
            )
        y = y.view(bsz, seq_len, hidden)
        if self.shared_experts is not None:
            y = y + self.shared_experts(hidden_states)
        return y


def fuse_moe_(model):
    swapped = 0
    for layer in model.model.layers:
        block = layer.mlp
        if not isinstance(getattr(block, "experts", None), nn.ModuleList):
            continue
        layer.mlp = FusedSparseMoeBlock(block, model.config)
        del block
        gc.collect()
        swapped += 1
    if swapped == 0:
        raise RuntimeError("fused_moe: found no MoE blocks to swap")
