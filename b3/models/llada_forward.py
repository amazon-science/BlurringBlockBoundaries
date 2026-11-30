# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Exact prefix KV cache for LLaDA2.1: forward only the positions that can still change.

The decoders write only at or past `safe_prefix_end`, so cropping the cache there after each forward
keeps exactly the finalized prefix. The block that just finalized is re-forwarded once, with its
final tokens, on the first step of the next block.
"""
import torch
from transformers.cache_utils import DynamicCache


class CachedForward:
    def __init__(self, model):
        self.model = model
        self.cache = None

    def logits(self, x, block_mask, position_ids, window_end, live_len, safe_prefix_end):
        """fp32 logits for the last `live_len` positions of `x[:, :window_end]`."""
        if self.cache is None:
            self.cache = DynamicCache()
        cache_len = self.cache.get_seq_length()
        if not 0 <= cache_len <= window_end - live_len:
            raise RuntimeError(f"cache holds {cache_len} positions, more than the "
                               f"{window_end - live_len} frozen ones")

        out = self.model.get_decoder()(
            input_ids=x[:, cache_len:window_end],
            attention_mask=block_mask[:, :, cache_len:window_end, :window_end],
            position_ids=position_ids[:, cache_len:window_end],
            past_key_values=self.cache,
            use_cache=True,
            output_attentions=False,
            output_router_logits=False,
            return_dict=True,
        )
        # Under a multi-GPU device_map the hidden states end on the last device.
        logits = self.model.lm_head(out.last_hidden_state[:, -live_len:, :]).float().to(x.device)

        # `crop(0)` keeps the whole cache in transformers 5.x, so an empty prefix is a fresh cache.
        self.cache = None if safe_prefix_end <= 0 else out.past_key_values
        if self.cache is not None:
            self.cache.crop(safe_prefix_end)
        return logits


def block_attention_mask(num_blocks, block_length, device):
    """(1, 1, T, T) bool block-causal mask over T = num_blocks * block_length positions."""
    tril = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
    return (
        tril.repeat_interleave(block_length, dim=0)
        .repeat_interleave(block_length, dim=1)
        .unsqueeze(0)
        .unsqueeze(0)
        .bool()
    )
