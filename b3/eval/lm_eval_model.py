# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""lm-evaluation-harness adapter: `generate_until` through a B3 model wrapper.

One worker process holds one model; its spec (see `b3.eval.run`) carries the config, the
generation ceiling and the doc ids lm-eval was asked to score, which it renumbers from 0.
"""
import json

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

from b3.config import build_model, load_config


@register_model("b3")
class B3LM(LM):
    def __init__(self, spec: str, **kwargs):
        super().__init__()
        with open(spec) as f:
            self.spec = json.load(f)
        self.max_new_tokens = int(self.spec["max_new_tokens"])
        self.model = build_model(load_config(self.spec["config"]))

    def generate_until(self, requests):
        records = []
        outputs = []
        for request in requests:
            context, gen_kwargs = request.args
            pinned = gen_kwargs.get("max_new_tokens", gen_kwargs.get("max_gen_toks"))
            max_new_tokens = self.max_new_tokens if pinned is None else min(int(pinned), self.max_new_tokens)

            gen = self.model.generate(context, max_new_tokens)
            text = gen.text
            for stop in gen_kwargs.get("until", []):
                if stop in text:
                    text = text[:text.index(stop)]
            outputs.append(text)
            records.append({
                "task": request.task_name,
                "doc_id": self.spec["samples"][request.task_name][request.doc_id],
                "num_tokens": gen.num_tokens,
                "num_nfe": gen.num_nfe,
                "elapsed_seconds": gen.elapsed_seconds,
            })
        with open(self.spec["generations"], "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        return outputs

    def loglikelihood(self, requests):
        raise NotImplementedError("diffusion decoders support generate_until only")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("diffusion decoders support generate_until only")

    @property
    def eot_token_id(self):
        return self.model.tokenizer.eos_token_id

    @property
    def max_length(self):
        return int(getattr(self.model.model.config, "max_position_embeddings", 262144))

    @property
    def max_gen_toks(self):
        return self.max_new_tokens

    @property
    def batch_size(self):
        return 1

    @property
    def device(self):
        return next(self.model.model.parameters()).device
