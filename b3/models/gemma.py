# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""DiffusionGemma: chat formatting, decoding through `GemmaEngine`, and answer extraction."""
import time
from dataclasses import dataclass

import torch

from b3.generation import Generation
from b3.models.gemma_engine import GemmaEngine


@dataclass
class GemmaConfig:
    model_name: str
    canvas_length: int = 256
    max_denoising_steps: int = 48
    t_min: float = 0.4
    t_max: float = 0.8
    entropy_bound: float = 0.1
    confidence_threshold: float = 0.005
    stability_threshold: int = 1
    enable_thinking: bool = True
    b3: bool = False


class GemmaDiffusion:
    def __init__(self, config: GemmaConfig):
        from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

        self.config = config
        self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(
            config.model_name, dtype="auto", device_map="auto"
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(config.model_name)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.engine = GemmaEngine(self.model)

    def _inputs(self, prompt):
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=self.config.enable_thinking,
        ).to(self.model.device)
        if self.config.enable_thinking:
            think = self.tokenizer.convert_tokens_to_ids("<|think|>")
            if think not in inputs["input_ids"][0].tolist():
                raise RuntimeError("enable_thinking is set but the chat template dropped <|think|>")
        return inputs

    def _decode_kwargs(self, max_new_tokens):
        from transformers.models.diffusion_gemma.generation_diffusion_gemma import EntropyBoundSamplerConfig

        cfg = self.config
        self.model.config.canvas_length = cfg.canvas_length
        return {
            "max_new_tokens": max_new_tokens,
            "max_denoising_steps": cfg.max_denoising_steps,
            "t_min": cfg.t_min,
            "t_max": cfg.t_max,
            "confidence_threshold": cfg.confidence_threshold,
            "stability_threshold": cfg.stability_threshold,
            "sampler_config": EntropyBoundSamplerConfig(entropy_bound=cfg.entropy_bound),
        }

    def _answer(self, generated_ids):
        """The text after the thought channel `<|channel>thought ... <channel|>`, if there is one."""
        tok = self.tokenizer
        soc, eoc = (self._token_id(name, literal)
                    for name, literal in (("soc_token", "<|channel>"), ("eoc_token", "<channel|>")))
        ids = generated_ids.tolist()
        if eoc is not None and eoc in ids:
            cut = len(ids) - 1 - ids[::-1].index(eoc)
            return tok.decode(generated_ids[cut + 1:], skip_special_tokens=True).lstrip("\n")
        text = tok.decode(generated_ids, skip_special_tokens=True)
        if soc is not None and soc in ids:
            # The channel never closed: grade the body without its "thought" header line.
            return text.partition("\n")[2]
        return text

    def _token_id(self, name, literal):
        """A special token declared in tokenizer_config.json, or None if the tokenizer lacks it."""
        tok = self.tokenizer
        tid = tok.convert_tokens_to_ids((getattr(tok, "init_kwargs", None) or {}).get(name) or literal)
        return None if tid is None or tid == getattr(tok, "unk_token_id", None) else tid

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        inputs = self._inputs(prompt)
        kwargs = self._decode_kwargs(max_new_tokens)
        start = time.perf_counter()
        with torch.no_grad():
            sequences, nfe = self.engine.generate(**inputs, **kwargs, b3=self.config.b3)
        elapsed = time.perf_counter() - start

        input_len = inputs["input_ids"].shape[1]
        generated_ids = sequences[0, input_len:] if sequences.shape[1] > input_len else sequences[0]
        return Generation(
            text=self._answer(generated_ids),
            num_tokens=generated_ids.shape[0],
            num_nfe=int(nfe.reshape(-1)[0]),
            elapsed_seconds=elapsed,
        )
