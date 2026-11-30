# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0 AND MIT
# Derived from SJTU-DENG-Lab/Diffulex (MIT, Copyright (c) 2025 DENG Lab @ SJTU); modified. See THIRD_PARTY_NOTICES.md.
"""MBD-LMs' training-free MultiBD decoding, on the same LLaDA2.1 forward as B3.

Port of Diffulex `multi_bd` with the `LLaDA2dot1Sampler` (SJTU-DENG-Lab/Diffulex @ 9d1a04e): the
block state machine of `strategy_template/multi_block/engine/request.py` and `engine/dllm_block.py`,
and the edit sampler `sampler/llada2.py:_build_edit_writes_map`. A buffer of `buffer_size` block
slots slides over the canvas; one forward denoises every active block in it.

Diffulex's prompt-only prefill forward and its forward that only moves a finished block into the
KV cache are not ported: neither samples anything, so no decision changes, and NFE omits them.
"""
import torch

from b3.models.llada_engine import GrowingBlockMask, clamp_gen_length, first_eos_span
from b3.models.llada_forward import CachedForward

DUMMY, ACTIVE, TO_CACHE, IN_CACHE = "dummy", "active", "to_cache", "in_cache"
# Whether a buffer slot lies before, at, or after the block that holds the EOS.
IN_CTX, LAST_CTX, OUT_CTX = "in", "last", "out"


def sample_block(logits, tokens, editable_start, total_steps, post_edit_steps, accept_threshold,
                 edit_threshold, max_post_edit_steps, mask_id, temperature=0.0):
    """One active block's M2T/T2T decision, without writing. Returns `(new_tokens, state)`."""
    block_size = tokens.shape[0]
    logits_fp32 = logits.float()
    if temperature > 0:
        u = torch.rand_like(logits_fp32).clamp_(1e-6, 1 - 1e-6)
        x = torch.argmax(logits_fp32 + (-torch.log(-torch.log(u))) * temperature, dim=-1)
    else:
        x = torch.argmax(logits_fp32, dim=-1)
    p = torch.exp(logits_fp32.gather(-1, x[:, None]).squeeze(-1) - torch.logsumexp(logits_fp32, -1))

    editable = torch.arange(block_size, device=tokens.device) >= editable_start
    mask_index = tokens == mask_id
    has_mask = bool(mask_index.any())

    m2t = torch.zeros(block_size, dtype=torch.bool, device=tokens.device)
    if has_mask:
        conf = torch.where(mask_index & editable, p, torch.full_like(p, -float("inf")))
        m2t = conf > accept_threshold
        if not m2t.any():
            m2t = torch.zeros_like(m2t)
            m2t[torch.topk(conf, k=1).indices] = True
    else:
        post_edit_steps += 1

    t2t = (p > edit_threshold) & (tokens != x) & ~mask_index & editable
    transfer = m2t | t2t
    any_transfer = bool(transfer.any())

    timed_out = total_steps >= block_size + max_post_edit_steps
    finished = timed_out or not any_transfer or (not has_mask and post_edit_steps > max_post_edit_steps)
    if timed_out:
        write = (mask_index & editable) | t2t
    elif not finished:
        write = transfer & editable
    else:
        write = torch.zeros_like(transfer)
    new_tokens = torch.where(write, x, tokens)

    same_as_previous = not any_transfer and not timed_out
    comparable = ~mask_index & editable
    if bool(comparable.any()) and not timed_out:
        same_token_ratio = float((x[comparable] == tokens[comparable]).float().mean())
    else:
        same_token_ratio = 1.0
    return new_tokens, {
        "committable": finished or (same_as_previous and not has_mask),
        "same_token_ratio": same_token_ratio,
        "post_edit_steps": post_edit_steps,
        "timed_out": timed_out,
    }


class MBDLMsEngine:
    """`threshold`, `editing_threshold` and `max_post_steps` are MBD's `accept_threshold`,
    `edit_threshold` and `max_post_edit_steps`; `eos_early_stop=False` is its `ignore_eos`."""

    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def generate(self, input_ids, gen_length, block_length, temperature, top_p, top_k, threshold,
                 editing_threshold, max_post_steps, num_to_transfer, eos_early_stop, eos_id, mask_id,
                 buffer_size=2, add_block_threshold=0.1, token_stability_threshold=0.0):
        """Returns `(generated_ids, num_forwards)`. top_p and top_k are unused, as in the source."""
        if num_to_transfer != 1:
            raise ValueError("MBD-LMs commits exactly one position when none clears the threshold")
        model = self.model
        forward = CachedForward(model)
        device = model.device
        input_ids = input_ids.to(device)
        prompt_length = input_ids.shape[1]
        gen_length = clamp_gen_length(model, prompt_length, gen_length)

        L = block_length
        num_blocks = (prompt_length + gen_length + L - 1) // L
        total_length = num_blocks * L
        position_ids = torch.arange(total_length, device=device).unsqueeze(0)
        x = torch.full((1, total_length), mask_id, dtype=torch.long, device=device)
        x[:, :prompt_length] = input_ids
        ignore_eos = not eos_early_stop
        masks = GrowingBlockMask(num_blocks, L, device)

        # Buffer slots may index past the last block.
        n_state = num_blocks + buffer_size
        prefix_blocks = prompt_length // L
        status = [IN_CACHE] * prefix_blocks + [DUMMY] * (n_state - prefix_blocks)
        ctype = [IN_CTX] * n_state
        total_steps = [0] * n_state
        post_edit = [0] * n_state
        stab_ratio = [0.0] * n_state
        commit_ready = [False] * n_state
        editable_start = [0] * n_state
        if prompt_length % L:
            status[prefix_blocks] = ACTIVE
            editable_start[prefix_blocks] = prompt_length % L
        first = prefix_blocks

        def block(b):
            return x[0, b * L:(b + 1) * L]

        def st(b):
            return status[b] if b < num_blocks else DUMMY

        def complete(b):
            return b < num_blocks and not bool((block(b) == mask_id).any())

        def should_add(b):
            if b >= num_blocks:
                return False
            progress = float((block(b) != mask_id).sum()) / L
            return (progress >= add_block_threshold
                    and stab_ratio[b] >= token_stability_threshold and ctype[b] != LAST_CTX)

        def eos_generated():
            return not ignore_eos and bool((x[0, prompt_length:] == eos_id).any())

        def buffer():
            return [first + i for i in range(buffer_size)]

        def last_valid(buf):
            n_valid = sum(st(b) != DUMMY for b in buf)
            return buf[n_valid - 1], n_valid  # n_valid == 0 reads buf[-1], as the source does

        num_forwards = 0
        stalled = False
        while first < num_blocks:
            buf = buffer()
            for b in buf:
                if st(b) == ACTIVE:
                    total_steps[b] += 1
            lv, n_valid = last_valid(buf)
            activate = n_valid < buffer_size and should_add(lv)
            backup = (
                not any(st(b) == ACTIVE for b in buf) and not eos_generated()
                and st(buf[0]) == DUMMY and first > 0 and status[first - 1] == IN_CACHE
            )
            if (activate or backup) and buf[n_valid] < num_blocks:
                status[buf[n_valid]] = ACTIVE

            active = [b for b in buf if st(b) == ACTIVE]
            if active:
                lead, tail = active[0], active[-1]
                window_end = (tail + 1) * L
                # Everything below the earliest active block is in or headed to the cache: final.
                logits = forward.logits(x, masks.covering(tail + 1), position_ids, window_end,
                                        window_end - lead * L, lead * L)
                num_forwards += 1

                # Every block samples off the same pre-write canvas; writes land afterwards.
                results = []
                for b in active:
                    rel = (b - lead) * L
                    new, state = sample_block(
                        logits[0, rel:rel + L], block(b), editable_start[b], total_steps[b],
                        post_edit[b], threshold, editing_threshold, max_post_steps, mask_id, temperature,
                    )
                    results.append((b, new, state))
                for b, new, state in results:
                    block(b).copy_(new)
                    # A timed-out lead whose argmax is the mask can never change; the source spins
                    # on it until max_nfe.
                    stalled |= b == lead and state["timed_out"] and bool((new == mask_id).any())
                    post_edit[b] = state["post_edit_steps"]
                    commit_ready[b] = state["committable"]
                    stab_ratio[b] = state["same_token_ratio"]

            # Retire committed blocks in order and slide the buffer (`request.py:494-513`).
            i, popped = 0, False
            while i < buffer_size:
                b = first + i
                prev_ready = b == 0 or status[b - 1] in (TO_CACHE, IN_CACHE)
                if st(b) == ACTIVE and complete(b) and commit_ready[b] and prev_ready:
                    status[b] = TO_CACHE
                    i += 1
                elif st(b) == TO_CACHE:
                    status[b] = IN_CACHE
                    first += 1
                    popped = True
                    pushed = first + buffer_size - 1
                    if ctype[pushed - 1] in (LAST_CTX, OUT_CTX):
                        ctype[pushed] = OUT_CTX
                else:
                    i += 1

            eos = eos_generated()
            buf = buffer()
            if eos:
                lv, _ = last_valid(buf)
                if ctype[lv] == IN_CTX:
                    ctype[lv] = LAST_CTX
                if st(buf[0]) == DUMMY and ctype[buf[0]] == LAST_CTX and ctype[first - 1] == IN_CTX:
                    ctype[first - 1] = LAST_CTX
            prev = first - 1
            last_finished = prev >= 0 and complete(prev) and ctype[prev] == LAST_CTX
            if eos and last_finished and all(complete(b) for b in buf if st(b) != DUMMY):
                break
            if stalled:
                break
            if not active and not popped:
                break

        return first_eos_span(x, prompt_length, gen_length, eos_id), num_forwards
