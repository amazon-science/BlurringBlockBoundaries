# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel

RUN rm -f /usr/lib/python*/EXTERNALLY-MANAGED
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir accelerate pyyaml \
    "lm-eval[api,math,hf,ifeval]==0.4.12" "math_verify[antlr4_11_0]==0.9.0" "evalplus==0.3.1"
RUN pip install --no-cache-dir "vllm==0.19.1" "torch==2.10.0" "protobuf<6"
RUN pip install --no-cache-dir \
    "transformers @ git+https://github.com/huggingface/transformers.git@a8609bed2ad1593e7d756006525a10053d4d5bc6"
ENV NLTK_DATA=/opt/nltk_data
RUN python -c "import nltk; nltk.download('punkt_tab', download_dir='/opt/nltk_data'); nltk.download('punkt', download_dir='/opt/nltk_data')"

COPY . /b3
RUN pip install --no-cache-dir --no-deps -e /b3
RUN python -c "\
import torch, transformers, vllm; \
assert torch.__version__.startswith('2.10.0'), torch.__version__; \
assert vllm.__version__ == '0.19.1', vllm.__version__; \
from transformers import DiffusionGemmaForBlockDiffusion; \
from vllm.model_executor.layers.fused_moe import fused_experts; \
import lm_eval, evalplus, math_verify, b3.eval.run, b3.eval.worker, b3.models.gemma, b3.models.llada; \
from b3.eval.worker import task_manager; \
missing = {'gsm8k_cot', 'math500', 'aime26', 'omni_math', 'gpqa_diamond', 'ifeval', 'bbeh'} - set(task_manager().all_tasks); \
assert not missing, missing; \
print('OK torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__)"
WORKDIR /b3
