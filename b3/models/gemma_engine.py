# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0 AND Apache-2.0
# Derived from huggingface/transformers (Apache-2.0); modified. See THIRD_PARTY_NOTICES.md.
"""DiffusionGemma decoding loops: the single-block baseline and B3.

Both are built from the bound helpers of a loaded `DiffusionGemmaForBlockDiffusion`
(transformers @ a8609be, `generation_diffusion_gemma.py`). The baseline is that file's
`generate()` loop; B3 runs a lead and a trail canvas in one block-causal decoder forward.
"""
import contextlib
import math

import torch

from b3.gate import SpawnGate, entropy


class _Block:
    """Denoising state of one live canvas. Each block owns its sampler and stopper, which keep state."""

    def __init__(self, sampler, stopper, current_canvas, sc_logits, mask_mapping, finished,
                 position_ids, max_denoising_steps):
        self.sampler = sampler
        self.stopper = stopper
        self.current_canvas = current_canvas
        self.argmax = current_canvas
        self.sc_logits = sc_logits
        self.mask_mapping = mask_mapping
        self.finished = finished
        self.position_ids = position_ids
        self.cur_step = max_denoising_steps
        self.steps_run = 0

    def ready(self, gate):
        """Trail-spawn decision as a 0-dim GPU bool."""
        device = self.current_canvas.device
        accepted = self.sampler.accepted_token_mask
        if self.steps_run == 0 or accepted is None:
            return torch.zeros((), dtype=torch.bool, device=device)
        return gate.step(entropy(self.sc_logits[0]), ~accepted[0].bool())


class GemmaEngine:
    def __init__(self, model):
        self.model = model
        self._sc_zero_rows = None
        self._sc_zero_installed = False

    @torch.no_grad()
    def generate(self, input_ids, b3=False, **kwargs):
        """Returns `(sequences, decoder_forward_passes)`; sequences include the prompt."""
        if b3:
            return self._generate_b3(input_ids, **kwargs)
        return self._generate_base(input_ids, **kwargs)

    def _generate_base(self, input_ids, **kwargs):
        model = self.model
        config = model.config
        generation_config, model_kwargs = model._prepare_generation_config(None, **kwargs)

        batch_size, cur_len = input_ids.shape
        max_length, max_new_tokens = model._prepare_generated_length(generation_config, cur_len)
        canvas_length = config.canvas_length
        max_new_canvases = math.ceil(max_new_tokens / canvas_length)

        device = input_ids.device
        eos_tensor = None
        finished_sequences = torch.zeros(batch_size, dtype=torch.bool, device=device)
        decoder_forward_passes = torch.zeros(batch_size, dtype=torch.int, device=device)
        past_key_values = model._prepare_cache_for_generation(
            generation_config=generation_config, batch_size=batch_size, max_length=max_length
        )
        if past_key_values.is_compileable and not generation_config.disable_compile:
            raise NotImplementedError("compiled decoding is not supported")
        if generation_config.eos_token_id is not None:
            eos_tensor = torch.tensor(generation_config.eos_token_id, device=device)

        encoder_position_ids = self._positions(0, cur_len, device)
        decoder_position_ids = self._positions(cur_len, canvas_length, device)

        if "attention_mask" in kwargs:
            if len(model_kwargs["attention_mask"].shape) > 2:
                raise ValueError("`attention_mask` passed to `generate` must be 2D.")
            attention_mask = model_kwargs.pop("attention_mask").bool()
        else:
            attention_mask = torch.ones((batch_size, cur_len), dtype=torch.bool, device=device)
        decoder_attention_mask = torch.nn.functional.pad(attention_mask, (0, canvas_length), value=True)

        sampler = model._prepare_sampler(generation_config)
        logits_processor = model._prepare_logits_processor(generation_config, None)
        stopping_criteria = model._prepare_ar_stopping_criteria(generation_config, None)
        diffusion_stopping_criteria = model._prepare_diffusion_stopping_criteria(generation_config)

        is_prefill = True
        for _ in range(max_new_canvases):
            unprocessed_input_ids, encoder_mask_mapping = model._prepare_encoder_inputs(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_position_ids=encoder_position_ids,
                past_key_values=past_key_values,
                is_prefill=is_prefill,
                canvas_length=canvas_length,
                batch_size=batch_size,
                **model_kwargs,
            )
            encoder_outputs = model.model.encoder(
                input_ids=unprocessed_input_ids,
                attention_mask=encoder_mask_mapping,
                past_key_values=past_key_values,
                position_ids=encoder_position_ids,
                **model_kwargs,
            )
            past_key_values = encoder_outputs.past_key_values
            is_prefill = False

            current_canvas, sc_logits, mask_mapping, finished_denoising = model._prepare_denoiser_inputs(
                decoder_attention_mask=decoder_attention_mask,
                past_key_values=past_key_values,
                sampler=sampler,
                diffusion_stopping_criteria=diffusion_stopping_criteria,
                batch_size=batch_size,
                device=device,
                model_kwargs=model_kwargs,
            )
            argmax_canvas = current_canvas

            for cur_step in reversed(range(1, generation_config.max_denoising_steps + 1)):
                decoder_forward_passes += ~(finished_denoising | finished_sequences)
                current_canvas, argmax_canvas, sc_logits, finished_denoising = model._denoising_step(
                    decoder_forward=model.forward,
                    current_canvas=current_canvas,
                    argmax_canvas=argmax_canvas,
                    input_ids=input_ids,
                    decoder_position_ids=decoder_position_ids,
                    self_conditioning_logits=sc_logits,
                    mask_mapping=mask_mapping,
                    past_key_values=past_key_values,
                    finished_denoising=finished_denoising,
                    cur_step=cur_step,
                    sampler=sampler,
                    logits_processor=logits_processor,
                    diffusion_stopping_criteria=diffusion_stopping_criteria,
                    **model_kwargs,
                )
                if torch.all(finished_denoising):
                    break

            input_ids = torch.cat([input_ids, argmax_canvas], dim=-1)
            input_ids, finished_sequences = model._finalize_canvas(
                input_ids=input_ids,
                finished_sequences=finished_sequences,
                generation_config=generation_config,
                stopping_criteria=stopping_criteria,
                canvas_length=canvas_length,
                eos_tensor=eos_tensor,
            )
            if torch.all(finished_sequences):
                break

            cur_len, decoder_attention_mask, attention_mask, encoder_position_ids, decoder_position_ids = (
                model._prepare_kwargs_for_next_canvas(
                    attention_mask=attention_mask,
                    decoder_attention_mask=decoder_attention_mask,
                    decoder_position_ids=decoder_position_ids,
                    canvas_length=canvas_length,
                    cur_len=cur_len,
                )
            )

        return input_ids, decoder_forward_passes

    def _generate_b3(self, input_ids, **kwargs):
        """One decoder forward per tick over cat(lead, trail): trail attends lead's live canvas, lead
        never attends trail. A lead that converges is encoded into the cache and the trail becomes lead.
        Batch size 1, unpadded prompt."""
        model = self.model
        gate = SpawnGate()

        generation_config, model_kwargs = model._prepare_generation_config(None, **kwargs)
        incoming_mask = model_kwargs.pop("attention_mask", None)
        if incoming_mask is not None and not bool(incoming_mask.bool().all()):
            raise NotImplementedError("B3 decoding assumes an unpadded prompt.")
        batch_size, cur_len = input_ids.shape
        if batch_size != 1:
            raise NotImplementedError(f"B3 decoding supports batch size 1 only; got {batch_size}.")

        device = input_ids.device
        L = model.config.canvas_length
        max_length, max_new_tokens = model._prepare_generated_length(generation_config, cur_len)
        max_new_canvases = math.ceil(max_new_tokens / L)
        max_denoising_steps = generation_config.max_denoising_steps

        eos_tensor = None
        if generation_config.eos_token_id is not None:
            eos_tensor = torch.tensor(generation_config.eos_token_id, device=device)
        finished_sequences = torch.zeros(batch_size, dtype=torch.bool, device=device)
        decoder_forward_passes = torch.zeros(batch_size, dtype=torch.int, device=device)

        logits_processor = model._prepare_logits_processor(generation_config, None)
        stopping_criteria = model._prepare_ar_stopping_criteria(generation_config, None)
        encoder_forward = model.model.encoder

        cache = model._prepare_cache_for_generation(
            generation_config=generation_config, batch_size=batch_size, max_length=max_length
        )
        if cache.is_compileable:
            raise RuntimeError("B3 decoding requires a non-compileable (dynamic) cache.")
        cache = self._encode_into(
            encoder_forward, cache, input_ids, self._positions(0, cur_len, device), batch_size, model_kwargs
        )
        S = cur_len

        output = input_ids
        committed = 0
        lead = self._new_block(generation_config, cache, self._positions(S, L, device), batch_size,
                               device, model_kwargs)
        trail = None

        stop = False
        # A safety cap; every canvas commits within max_denoising_steps ticks.
        for _ in range((max_new_canvases + 2) * (max_denoising_steps + 2)):
            if trail is None:
                lead_live = not bool(lead.finished.all())
                do_fuse = False
            else:
                lead_done, trail_done = torch.stack([lead.finished.all(), trail.finished.all()]).tolist()
                lead_live = not lead_done
                do_fuse = lead_live and not trail_done

            if lead_live:
                decoder_forward_passes += ~finished_sequences
                if do_fuse:
                    self._overlapped_step(lead, trail, cache, output, logits_processor, model_kwargs)
                else:
                    self._denoise_block(lead, cache, output, logits_processor, model_kwargs)

            if trail is None and committed + 1 < max_new_canvases and not bool(lead.finished.all()):
                if bool(lead.ready(gate)):
                    trail = self._new_block(generation_config, cache, self._positions(S + L, L, device),
                                            batch_size, device, model_kwargs)

            if bool(lead.finished.all()):
                output = torch.cat([output, lead.argmax], dim=-1)
                output, finished_sequences = model._finalize_canvas(
                    input_ids=output,
                    finished_sequences=finished_sequences,
                    generation_config=generation_config,
                    stopping_criteria=stopping_criteria,
                    canvas_length=L,
                    eos_tensor=eos_tensor,
                )
                S += L
                committed += 1
                stop = bool(finished_sequences.all()) or committed >= max_new_canvases
                if not stop:
                    cache = self._encode_into(encoder_forward, cache, lead.argmax, lead.position_ids,
                                              batch_size, model_kwargs)
                gate.new_block()
                if trail is not None:
                    lead, trail = trail, None
                elif not stop:
                    lead = self._new_block(generation_config, cache, self._positions(S, L, device),
                                           batch_size, device, model_kwargs)
            if stop:
                break

        return output, decoder_forward_passes

    @staticmethod
    def _positions(start, length, device):
        return torch.arange(start, start + length, dtype=torch.int32, device=device).unsqueeze(0)

    def _encode_into(self, encoder_forward, cache, tokens, position_ids, batch_size, model_kwargs):
        """One encoder forward that appends `tokens`' KV to `cache` at `position_ids`."""
        model = self.model
        attn = torch.ones((batch_size, cache.get_seq_length() + tokens.shape[1]), dtype=torch.bool,
                          device=tokens.device)
        unprocessed_input_ids, encoder_mask_mapping = model._prepare_encoder_inputs(
            input_ids=tokens,
            attention_mask=attn,
            encoder_position_ids=position_ids,
            past_key_values=cache,
            is_prefill=True,
            canvas_length=model.config.canvas_length,
            batch_size=batch_size,
            **model_kwargs,
        )
        return encoder_forward(
            input_ids=unprocessed_input_ids,
            attention_mask=encoder_mask_mapping,
            past_key_values=cache,
            position_ids=position_ids,
            **model_kwargs,
        ).past_key_values

    def _new_block(self, generation_config, cache, position_ids, batch_size, device, model_kwargs):
        """A canvas at full noise with its own sampler and stopper."""
        model = self.model
        sampler = model._prepare_sampler(generation_config)
        stopper = model._prepare_diffusion_stopping_criteria(generation_config)
        decoder_attention_mask = torch.ones(
            (batch_size, cache.get_seq_length() + position_ids.shape[1]), dtype=torch.bool, device=device
        )
        current_canvas, sc_logits, mask_mapping, finished = model._prepare_denoiser_inputs(
            decoder_attention_mask=decoder_attention_mask,
            past_key_values=cache,
            sampler=sampler,
            diffusion_stopping_criteria=stopper,
            batch_size=batch_size,
            device=device,
            model_kwargs=model_kwargs,
        )
        # With a dynamic cache and no padding the helper returns null masks, which do not depend on
        # the context length; _build_overlap_mask relies on that.
        assert mask_mapping.get("full_attention") is None and mask_mapping.get("sliding_attention") is None
        return _Block(sampler, stopper, current_canvas, sc_logits, mask_mapping, finished, position_ids,
                      generation_config.max_denoising_steps)

    def _denoise_block(self, block, cache, input_ids, logits_processor, model_kwargs):
        new_current, new_argmax, sc_logits, finished = self.model._denoising_step(
            decoder_forward=self.model.forward,
            current_canvas=block.current_canvas,
            argmax_canvas=block.argmax,
            input_ids=input_ids,
            decoder_position_ids=block.position_ids,
            self_conditioning_logits=block.sc_logits,
            mask_mapping=block.mask_mapping,
            past_key_values=cache,
            finished_denoising=block.finished,
            cur_step=block.cur_step,
            sampler=block.sampler,
            logits_processor=logits_processor,
            diffusion_stopping_criteria=block.stopper,
            **model_kwargs,
        )
        block.current_canvas = new_current
        block.argmax = new_argmax
        block.sc_logits = sc_logits
        block.finished = finished
        self._advance(block)

    @staticmethod
    def _advance(block):
        block.steps_run += 1
        block.cur_step -= 1
        if block.cur_step < 1:
            block.finished = torch.ones_like(block.finished)

    def _overlapped_step(self, lead, trail, cache, input_ids, logits_processor, model_kwargs):
        """One decoder forward over cat(lead, trail), then each block's own sample/accept/stop."""
        L = lead.current_canvas.shape[1]
        canvas = torch.cat([lead.current_canvas, trail.current_canvas], dim=1)
        positions = torch.cat([lead.position_ids, trail.position_ids], dim=1)
        trail_first_step = trail.sc_logits is None
        trail_sc = torch.zeros_like(lead.sc_logits) if trail_first_step else trail.sc_logits
        sc = torch.cat([lead.sc_logits, trail_sc], dim=1)
        mask_mapping = self._build_overlap_mask(cache, L, sc.dtype, canvas.device)

        with self._zero_sc_rows(L, 2 * L) if trail_first_step else contextlib.nullcontext():
            logits = self.model.forward(
                decoder_input_ids=canvas,
                self_conditioning_logits=sc,
                decoder_attention_mask=mask_mapping,
                past_key_values=cache,
                decoder_position_ids=positions,
                **model_kwargs,
            ).logits

        self._apply_block_step(lead, logits[:, :L], input_ids, logits_processor)
        self._apply_block_step(trail, logits[:, L:], input_ids, logits_processor)

    def _build_overlap_mask(self, cache, L, dtype, device):
        """Additive (1, 1, 2L, cache + 2L) mask: everything attends everything except lead -> trail."""
        neg = torch.finfo(dtype).min

        # Sliding-window layers hold fewer cached positions than full-attention ones.
        def make(idx):
            keys = getattr(cache.layers[idx], "keys", None)
            c = keys.shape[-2] if (keys is not None and keys.numel()) else 0
            m = torch.zeros((1, 1, 2 * L, c + 2 * L), dtype=dtype, device=device)
            m[:, :, :L, c + L:] = neg
            return m

        return {
            "full_attention": make(cache.is_sliding.index(False)),
            "sliding_attention": make(cache.is_sliding.index(True)),
        }

    def _apply_block_step(self, block, raw_logits, input_ids, logits_processor):
        """The post-forward half of upstream `_denoising_step`, for one block's slice of the logits."""
        model = self.model
        cur_step = torch.tensor(block.cur_step, device=raw_logits.device, dtype=torch.int32)

        processed_logits = logits_processor(input_ids, raw_logits, cur_step=cur_step)
        probs = torch.softmax(processed_logits, dim=-1, dtype=torch.float32)
        vocab_size = model.config.text_config.vocab_size
        batch_size, canvas_length = block.current_canvas.shape
        denoiser_canvas = torch.multinomial(probs.view(-1, vocab_size), num_samples=1)
        denoiser_canvas = denoiser_canvas.squeeze(-1).view(batch_size, canvas_length)
        new_argmax = torch.argmax(processed_logits, dim=-1)

        accepted_canvas = block.sampler.accept_canvas(
            block.current_canvas, denoiser_canvas, processed_logits, cur_step
        ).clone()
        new_current = block.sampler.renoise_canvas(accepted_canvas, cur_step).clone()

        if block.stopper is not None:
            if block.finished.any():
                new_argmax = torch.where(block.finished[:, None], block.argmax, new_argmax)
                new_current = torch.where(block.finished[:, None], block.current_canvas, new_current)
                processed_logits = torch.where(block.finished[:, None, None], block.sc_logits, processed_logits)
            block.finished = block.finished | block.stopper(new_argmax, processed_logits)

        block.current_canvas = new_current
        block.argmax = new_argmax
        block.sc_logits = processed_logits.to(model.model.decoder.embed_tokens.weight.dtype)
        self._advance(block)

    @contextlib.contextmanager
    def _zero_sc_rows(self, start, stop):
        """Zero the self-conditioning signal on rows [start, stop) for one forward.

        A block's first step has no logits to condition on, which the decoder turns into a zero signal;
        a trail sharing its first forward with the lead needs the same on its rows only.
        """
        if not self._sc_zero_installed:
            module = self.model.model.decoder.self_conditioning
            orig_forward = module.forward

            def forward(inputs_embeds, self_conditioning_signal):
                if self._sc_zero_rows is not None:
                    a, b = self._sc_zero_rows
                    self_conditioning_signal = self_conditioning_signal.clone()
                    self_conditioning_signal[:, a:b] = 0
                return orig_forward(inputs_embeds, self_conditioning_signal)

            module.forward = forward
            self._sc_zero_installed = True
        self._sc_zero_rows = (start, stop)
        try:
            yield
        finally:
            self._sc_zero_rows = None
