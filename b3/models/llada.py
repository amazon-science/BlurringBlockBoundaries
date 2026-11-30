# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""LLaDA2.1 (mini and flash): chat formatting and decoding through `LLaDAEngine` or a baseline."""
import time
from dataclasses import dataclass, field

import torch

from b3.generation import Generation


@dataclass
class LLaDAConfig:
    model_name: str
    block_length: int = 32
    threshold: float = 0.7
    editing_threshold: float = 0.5
    max_post_steps: int = 16
    temperature: float = 0.0
    top_p: float = None
    top_k: int = None
    num_to_transfer: int = 1
    eos_early_stop: bool = True
    eos_id: int = 156892
    mask_id: int = 156895
    gen_length_cap: int = None
    fused_moe: bool = True
    b3: bool = False
    baseline: str = None
    baseline_args: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.baseline not in (None, "flowblock", "mbdlms"):
            raise ValueError(f"baseline must be flowblock or mbdlms, got {self.baseline!r}")
        if self.baseline and self.b3:
            raise ValueError("a baseline replaces the decoder; b3 must be off")


def _engine(config, model):
    if config.baseline == "flowblock":
        from b3.baselines.flowblock import FlowBlockEngine

        return FlowBlockEngine(model)
    if config.baseline == "mbdlms":
        from b3.baselines.mbdlms import MBDLMsEngine

        return MBDLMsEngine(model)
    from b3.models.llada_engine import LLaDAEngine

    return LLaDAEngine(model)


class LLaDA:
    def __init__(self, config: LLaDAConfig):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
        if self.tokenizer.convert_tokens_to_ids("<|mask|>") != config.mask_id:
            raise ValueError("mask_id does not match the tokenizer's <|mask|>")
        if self.tokenizer.eos_token_id != config.eos_id:
            raise ValueError("eos_id does not match the tokenizer's eos token")
        # sdpa: FA2 cannot take an arbitrary 4D mask.
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map="auto",
        )
        self.model.eval()
        if config.fused_moe:
            from b3.models.fused_moe import fuse_moe_

            fuse_moe_(self.model)
        self.engine = _engine(config, self.model)

    def _input_ids(self, prompt):
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        return ids.to(self.model.device)

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        cfg = self.config
        kwargs = dict(
            gen_length=min(max_new_tokens, cfg.gen_length_cap or max_new_tokens),
            block_length=cfg.block_length,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            threshold=cfg.threshold,
            editing_threshold=cfg.editing_threshold,
            max_post_steps=cfg.max_post_steps,
            num_to_transfer=cfg.num_to_transfer,
            eos_early_stop=cfg.eos_early_stop,
            eos_id=cfg.eos_id,
            mask_id=cfg.mask_id,
        )
        if cfg.baseline:
            kwargs.update(cfg.baseline_args)
        else:
            kwargs["b3"] = cfg.b3

        input_ids = self._input_ids(prompt)
        start = time.perf_counter()
        with torch.no_grad():
            generated_ids, nfe = self.engine.generate(input_ids, **kwargs)
        elapsed = time.perf_counter() - start

        row = generated_ids[0]
        return Generation(
            text=self.tokenizer.decode(row, skip_special_tokens=True),
            num_tokens=row.shape[0],
            num_nfe=nfe,
            elapsed_seconds=elapsed,
        )
