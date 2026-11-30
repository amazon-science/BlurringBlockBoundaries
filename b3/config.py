# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import os

import yaml


def load_config(path: str) -> dict:
    """Load a YAML config. A `_base` path, relative to the file, is loaded first and deep-merged under it."""
    with open(path) as f:
        config = yaml.safe_load(f)
    base = config.pop("_base", None)
    if base is None:
        return config
    return _merge(load_config(os.path.join(os.path.dirname(os.path.abspath(path)), base)), config)


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(out.get(key), dict) and isinstance(value, dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def build_model(config: dict):
    if config["model"] == "gemma":
        from b3.models.gemma import GemmaConfig, GemmaDiffusion

        return GemmaDiffusion(GemmaConfig(**config["model_args"]))
    if config["model"] == "llada":
        from b3.models.llada import LLaDA, LLaDAConfig

        return LLaDA(LLaDAConfig(**config["model_args"]))
    raise ValueError(f"unknown model {config['model']!r}")
