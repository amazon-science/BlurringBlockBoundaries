# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0 AND Apache-2.0
# Derived from inclusionAI LLaDA2.1 modeling code (Apache-2.0); modified. See THIRD_PARTY_NOTICES.md.
"""LLaDA2.1 block-diffusion decoding: the reference loop of `LLaDA2MoeModelLM.generate`, plus B3.

Each step commits masked positions whose confidence clears `threshold` (M2T) and rewrites committed
ones whose argmax changed with confidence above `editing_threshold` (T2T). With `b3`, once the gate
fires the next block is kept live in the same window, so one block-causal forward denoises both;
the lead cannot attend the trail, so its logits are those of single-block decoding.

The reference builds its block mask as a 0/1 bf16 tensor, which sdpa adds to the scores instead of
masking with; here it is a bool mask. Batch size 1.
"""
import torch

from b3.gate import SpawnGate, entropy
from b3.models.llada_forward import CachedForward, block_attention_mask


def clamp_gen_length(model, prompt_length, gen_length):
    max_pos = getattr(model.config, "max_position_embeddings", None)
    if max_pos is not None and prompt_length + gen_length > max_pos:
        if prompt_length >= max_pos:
            raise ValueError(f"prompt of {prompt_length} tokens leaves no room in {max_pos}.")
        gen_length = max_pos - prompt_length
    return gen_length


def first_eos_span(x, prompt_length, gen_length, eos_id):
    """The generated span, truncated after its first EOS."""
    generated = x[:, prompt_length:prompt_length + gen_length]
    eos_positions = (generated[0] == eos_id).nonzero(as_tuple=True)[0]
    first_eos = int(eos_positions[0]) if len(eos_positions) > 0 else gen_length
    return generated[:, :first_eos + 1]


class GrowingBlockMask:
    """A block-causal mask sliced per window and regrown by doubling."""

    def __init__(self, num_blocks, block_length, device):
        self.num_blocks, self.block_length, self.device = num_blocks, block_length, device
        self.blocks = 0
        self.mask = None

    def covering(self, blocks):
        if blocks > self.blocks:
            self.mask = None
            self.blocks = min(self.num_blocks, max(2 * self.blocks, blocks))
            self.mask = block_attention_mask(self.blocks, self.block_length, self.device)
        return self.mask


def _transfer(block_view, x0, x0_p, active, num_active, prompt_mask, threshold, editing_threshold,
              num_to_transfer, force_min=True):
    """One block's M2T commit and T2T edit, in place. Returns (M2T index, T2T index).

    `force_min` commits the `num_to_transfer` most confident positions when none clears `threshold`.
    """
    old_tokens = block_view.clone()

    mask_transfer_index = torch.zeros_like(x0, dtype=torch.bool)
    if num_active > 0:
        mask_confidence = torch.where(active, x0_p, -torch.inf)
        high_conf_mask = (mask_confidence[0] > threshold) & active[0]
        if int(high_conf_mask.sum()) >= num_to_transfer:
            mask_transfer_index[0] = high_conf_mask
        elif force_min:
            _, idx = torch.topk(mask_confidence[0], k=min(num_to_transfer, num_active))
            mask_transfer_index[0, idx] = True
        else:
            mask_transfer_index[0] = high_conf_mask

    editing_transfer_index = torch.zeros_like(x0, dtype=torch.bool)
    editable_positions = (~active) & (~prompt_mask)[None, :]
    editing_confidence = torch.where(editable_positions, x0_p, -torch.inf)
    high_conf_editing = (editing_confidence[0] > editing_threshold) & editable_positions[0]
    editing_transfer_index[0] = high_conf_editing & (x0[0] != old_tokens[0])

    final_transfer_index = mask_transfer_index | editing_transfer_index
    if final_transfer_index.any():
        block_view[final_transfer_index] = x0[final_transfer_index]
    return mask_transfer_index, editing_transfer_index


class LLaDAEngine:
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def generate(self, input_ids, gen_length, block_length, temperature, top_p, top_k, threshold,
                 editing_threshold, max_post_steps, num_to_transfer, eos_early_stop, eos_id, mask_id,
                 b3=False):
        """Returns `(generated_ids, num_forwards)`; the ids stop after the first EOS."""
        model = self.model
        forward = CachedForward(model)
        gate = SpawnGate() if b3 else None

        device = model.device
        input_ids = input_ids.to(device)
        prompt_length = input_ids.shape[1]
        gen_length = clamp_gen_length(model, prompt_length, gen_length)

        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        position_ids = torch.arange(total_length, device=device).unsqueeze(0)
        x = torch.full((1, total_length), mask_id, dtype=torch.long, device=device)
        x[:, :prompt_length] = input_ids.clone()
        masks = GrowingBlockMask(num_blocks, block_length, device)
        # A trail always starts past the prompt, so none of its positions are protected.
        no_prompt = torch.zeros(block_length, dtype=torch.bool, device=device)

        num_forwards = 0
        for num_block in range(prompt_length // block_length, num_blocks):
            lead_start = num_block * block_length
            lead_end = lead_start + block_length
            prompt_mask_lead = torch.zeros(block_length, dtype=torch.bool, device=device)
            if lead_start < prompt_length:
                prompt_mask_lead[: min(prompt_length - lead_start, block_length)] = True

            can_trail = b3 and num_block + 1 < num_blocks
            trail_open = False
            post_steps = 0
            if gate is not None:
                gate.new_block()
            while True:
                # Re-read every step: the previous block's trail may have filled part of this one.
                lead_view = x[:, lead_start:lead_end]
                lead_active = lead_view == mask_id
                lead_num_active = int(lead_active.sum())
                if lead_num_active == 0:
                    post_steps += 1
                if post_steps > max_post_steps:
                    break

                if trail_open:
                    trail_view = x[:, lead_end:lead_end + block_length]
                    trail_active = trail_view == mask_id
                    trail_num_active = int(trail_active.sum())

                live_blocks = 2 if trail_open else 1
                window_end = lead_start + live_blocks * block_length
                logits = forward.logits(
                    x, masks.covering(num_block + live_blocks), position_ids, window_end,
                    live_blocks * block_length, lead_start,
                )
                num_forwards += 1
                x0, x0_p = model._sample_with_temperature_topk_topp(
                    logits, temperature=temperature, top_k=top_k, top_p=top_p
                )

                lead_m2t, lead_t2t = _transfer(
                    lead_view, x0[:, :block_length], x0_p[:, :block_length], lead_active,
                    lead_num_active, prompt_mask_lead, threshold, editing_threshold, num_to_transfer,
                )
                if trail_open:
                    # The trail never stalls (it becomes the lead later), so it gets no forced commit.
                    _transfer(
                        trail_view, x0[:, block_length:], x0_p[:, block_length:], trail_active,
                        trail_num_active, no_prompt, threshold, editing_threshold, num_to_transfer,
                        force_min=False,
                    )
                elif can_trail and bool(gate.step(entropy(logits[0]), (lead_active & ~lead_m2t)[0])):
                    trail_open = True

                if lead_num_active == 0 and not lead_t2t.any():
                    break

            # The lead's end, not the window's: a half-filled trail would block every early stop.
            if eos_early_stop:
                generated_part = x[0, prompt_length:lead_end]
                if (generated_part == mask_id).sum() == 0 and (generated_part == eos_id).any():
                    break

        return first_eos_span(x, prompt_length, gen_length, eos_id), num_forwards
