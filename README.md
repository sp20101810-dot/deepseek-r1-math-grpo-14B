# DeepSeek-R1-Distill-Qwen-14B — Competition Math (SFT + GRPO)

Iterative 7-round SFT + GRPO fine-tuning pipeline for **DeepSeek-R1-Distill-Qwen-14B (4-bit)** targeting competition mathematics, designed to run stably on **Kaggle 2x NVIDIA Tesla T4 (2x 15 GB VRAM)** without `bf16` Tensor Cores.

## Hardware & Stability Recipe (2x T4)
- **Base Model:** `unsloth/DeepSeek-R1-Distill-Qwen-14B-unsloth-bnb-4bit`
- **Precision:** 4-bit NF4 weights (`bnb_4bit_compute_dtype=fp16`) with an `fp32` outer training loop (`fp16=False, bf16=False`) to prevent `GradScaler` overflow and `grad_norm: nan` on Qwen-14B.
- **Multi-GPU Split:** `device_map="auto"` with `max_memory={0: "13GiB", 1: "9.5GiB"}` to leave headroom on GPU 1 for `fp32` `lm_head` and logit backward buffers.
- **Safety Gate:** Pre-flight check verifies non-empty `<think>...</think>` + `\boxed{}` unmasked labels, finite initial loss, and finite gradient norm before training starts.

## Training Roadmap
| Round | Stage | Dataset / Reward | Status | Hugging Face Checkpoint |
| :--- | :--- | :--- | :--- | :--- |
| **Round 1** | SFT | `OpenR1-Math-220k` (verified `<think>` + `\boxed{}`) | In Progress | `sp20101810-dot/deepseek-r1-math-sft-r1-14B` |
| **Round 2+** | GRPO | `math-verify` + strict `\boxed{}` format reward | Planned | TBD |

## Benchmarks (Pass@1)
| Model | MATH-500 | AIME 2024 |
| :--- | :---: | :---: |
| Base `DeepSeek-R1-Distill-Qwen-14B` | — | — |
| Round 1 (SFT) | — | — |
| Round 2 (GRPO) | — | — |
