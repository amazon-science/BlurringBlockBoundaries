# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0 AND Apache-2.0
# Derived from Red-EAD/FlowBlock (Apache-2.0); modified. See THIRD_PARTY_NOTICES.md.
"""FlowBlock's training-free wavefront decoding, on the same LLaDA2.1 forward as B3.

Port of `FlowBlockJointDiffusionLLM.flowblock_joint_generate` (Red-EAD/FlowBlock @ 8f730a2, dInfer
`generate_uniform.py`) with `JointThresholdParallelDecoder.decode_joint` as the per-block update and
the acceptance-ratio spawn signal. Up to `window` blocks are live in one block-causal forward; blocks
commit left to right once each is locally finished.
"""
import torch

from b3.models.llada_engine import GrowingBlockMask, clamp_gen_length
from b3.models.llada_forward import CachedForward


def acceptance_ratio(max_p, masked, threshold):
    n_mask = max(int(masked.sum()), 1)
    return float(((max_p >= threshold) & masked).sum()) / n_mask


def decode_joint(block, x0, x0_p, state, threshold, editing_threshold, max_post_steps):
    """One update of `block` (1, L) in place. Marks the block finished when it has no masks and its
    post-edit budget is spent, or when nothing transferred."""
    if state["finished"]:
        return
    old = block.clone()
    m2t = torch.zeros_like(old, dtype=torch.bool)
    t2t = torch.zeros_like(old, dtype=torch.bool)
    masked = old[0] == state["mask_id"]
    if bool(masked.any()):
        conf = torch.where(masked, x0_p[0], -torch.inf)
        m2t[0] = conf > threshold
        if not bool(m2t.any()):
            m2t[0, torch.topk(conf, k=1).indices] = True
    else:
        state["post_edit_steps"] += 1
        if state["post_edit_steps"] > max_post_steps:
            state["finished"] = True
            return
    editable = ~masked & ~state["prompt_mask"]
    t2t[0] = (x0_p[0] > editing_threshold) & (old[0] != x0[0]) & editable
    transfer = m2t | t2t
    if not bool(transfer.any()):
        state["finished"] = True
        return
    block[transfer] = x0[transfer]


class FlowBlockEngine:
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def generate(self, input_ids, gen_length, block_length, temperature, top_p, top_k, threshold,
                 editing_threshold, max_post_steps, num_to_transfer, eos_early_stop, eos_id, mask_id,
                 window=2, spawn_threshold=0.6):
        """Returns `(generated_ids, num_forwards)`."""
        if num_to_transfer != 1:
            raise ValueError("FlowBlock commits exactly one position when none clears the threshold")
        model = self.model
        forward = CachedForward(model)
        device = model.device
        input_ids = input_ids.to(device)
        prompt_length = input_ids.shape[1]
        gen_length = clamp_gen_length(model, prompt_length, gen_length)

        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        position_ids = torch.arange(total_length, device=device).unsqueeze(0)
        x = torch.full((1, total_length), mask_id, dtype=torch.long, device=device)
        x[:, :prompt_length] = input_ids
        max_block_steps = block_length + max_post_steps + 1
        masks = GrowingBlockMask(num_blocks, block_length, device)

        num_forwards = 0
        states = {}
        left = right = prompt_length // block_length
        terminated = False

        def spawn(right):
            # Gate on the rightmost live block's signal; a freshly spawned block's is 0.
            while right < num_blocks and right - left < window:
                if right - 1 in states and states[right - 1]["signal"] < spawn_threshold:
                    break
                start = right * block_length
                states[right] = {
                    "mask_id": mask_id,
                    "prompt_mask": x[0, start:start + block_length] != mask_id,
                    "post_edit_steps": 0,
                    "finished": False,
                    "steps": 0,
                    "signal": 0.0,
                }
                right += 1
            return right

        right = spawn(right)
        while left < num_blocks and states and not terminated:
            window_start, window_end = left * block_length, right * block_length
            logits = forward.logits(x, masks.covering(right), position_ids, window_end,
                                    window_end - window_start, window_start)
            num_forwards += 1
            x0, x0_p = model._sample_with_temperature_topk_topp(
                logits, temperature=temperature, top_k=top_k, top_p=top_p
            )

            r_start = (right - 1) * block_length
            max_p = torch.softmax(logits[0, r_start - window_start:].float(), dim=-1).amax(-1)
            states[right - 1]["signal"] = acceptance_ratio(
                max_p, x[0, r_start:r_start + block_length] == mask_id, threshold
            )

            for b in range(left, right):
                state = states[b]
                start = b * block_length
                off = start - window_start
                decode_joint(
                    x[:, start:start + block_length], x0[:, off:off + block_length],
                    x0_p[:, off:off + block_length], state, threshold, editing_threshold,
                    max_post_steps,
                )
                state["steps"] += 1
                if state["steps"] >= max_block_steps:
                    state["finished"] = True

            while left in states and states[left]["finished"]:
                committed = x[:, left * block_length:(left + 1) * block_length]
                states.pop(left)
                left += 1
                if eos_early_stop and bool((committed == eos_id).any()):
                    terminated = True
                    break
            if not terminated:
                right = spawn(right)

        eos_positions = (x[0, prompt_length:prompt_length + gen_length] == eos_id).nonzero(as_tuple=True)[0]
        first_eos = int(eos_positions[0]) if len(eos_positions) > 0 else gen_length
        return x[:, prompt_length:prompt_length + first_eos + 1], num_forwards
