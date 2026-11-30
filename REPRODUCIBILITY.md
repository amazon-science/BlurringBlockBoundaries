# Reproducing the paper's numbers exactly

The defaults in this repo track the latest model and dataset revisions, which is what we recommend
for any new work. This file lists what the paper ran with.

## Software

| package | version |
|---|---|
| transformers | `a8609bed2ad1593e7d756006525a10053d4d5bc6` |
| torch | 2.10.0+cu128 |
| vLLM | 0.19.1 |
| lm-eval | 0.4.12 |
| math-verify | 0.9.0 |
| evalplus | 0.3.1 |

The DiffusionGemma decoder calls private helpers of transformers' `DiffusionGemmaForBlockDiffusion`,
so a transformers upgrade is the change most likely to need code changes.

## Models

| model | revision |
|---|---|
| `google/diffusiongemma-26B-A4B-it` | `52de6b914ee1749a7d4933202505ddf5b414ec43` |
| `inclusionAI/LLaDA2.1-mini` | `20e64e2ad21644d0e5248586ed9c942cdd45de0f` |
| `inclusionAI/LLaDA2.1-flash` | `2bf95e86ade33c1adb5c1e223b7db2a76dc3bdd6` |

Download a revision and point `model_args.model_name` at it:

```bash
hf download inclusionAI/LLaDA2.1-mini \
  --revision 20e64e2ad21644d0e5248586ed9c942cdd45de0f \
  --local-dir models/llada_mini
```

## Datasets

| dataset | revision |
|---|---|
| `openai/gsm8k` (main) | `740312add88f781978c0658806c59bc2815b9866` |
| `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` |
| `math-ai/aime26` | `79037aebdb6580008fb960d17cb21fd3099083e3` |
| `KbsdJames/Omni-MATH` | `40ba231d8f16e29ecd40e6407e2c8640145a8f62` |
| `Idavidrein/gpqa` (gpqa_diamond) | `633f5ee89ab8ad4522a9f850766b73f62147ffdd` |
| `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` |
| `BBEH/bbeh` | `08e07a803851822c04399782ece3c4a07ce419f9` |

To pin one, add to its task yaml in `b3/eval/tasks/`:

```yaml
dataset_kwargs:
  revision: <revision>
```

| file | sha256 |
|---|---|
| evalplus `HumanEvalPlus-v0.1.10.jsonl` | `42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f` |
| evalplus `MbppPlus-v0.2.0.jsonl` | `b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad` |
| LiveCodeBench `test5.jsonl` | `7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214` |
| LiveCodeBench `test6.jsonl` | `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5` |

## Run layout

LLaDA decodes greedily, so its outputs do not depend on how documents are split across workers.
DiffusionGemma samples, and the lm-eval tasks share one random stream per worker, so a Gemma
generation depends on which documents precede it in its worker. The paper's Gemma runs used
4 workers × 2 GPUs and these `--shard` splits:

| task | shards |
|---|---|
| omni_math | 13 |
| bbeh | 12 |
| gsm8k_cot, math500, gpqa_diamond | 2 |
| ifeval | 1 |
