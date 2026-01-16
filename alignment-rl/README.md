# Alignment & Reasoning RL

SFT (Supervised Fine-Tuning) and GRPO (Group Relative Policy Optimization) implementation for improving mathematical reasoning capabilities.

## Overview

- **Model:** Qwen2.5-Math-1.5B
- **Benchmark:** MATH dataset (5000 competition-level problems)
- **Goal:** Improve model's ability to solve math problems and format answers correctly

## Results

| Stage | MATH Accuracy | Format Rate | vs Baseline |
|-------|---------------|-------------|-------------|
| Baseline (Zero-Shot) | 2.66% | 16.64% | — |
| SFT (3496 samples) | 20.36% | 63.14% | **7.7X** |
| **GRPO (RL)** | **33.68%** | **83.64%** | **12.7X** |

```
Baseline (2.66%) ──▶ SFT (20.36%) ──▶ GRPO (33.68%)
                       7.7X              12.7X total
```

## Experiments

### 1. Data Scaling (SFT)

How does training data size affect SFT performance?

| Training Samples | Accuracy | Format Rate | vs Baseline |
|------------------|----------|-------------|-------------|
| 128 | 7.56% | 33.64% | 2.8X |
| 256 | 10.68% | 42.84% | 4.0X |
| 512 | 10.54% | 41.86% | 4.0X |
| 1024 | 17.04% | 51.76% | 6.4X |
| 3496 (full) | 20.36% | 63.14% | 7.7X |

**Observations:**
- Clear scaling trend: more data → better performance
- Notable jump at 512→1024 samples
- Format rate scales alongside accuracy

### 2. GRPO vs SFT

Can RL improve upon supervised fine-tuning?

| Metric | SFT | GRPO | Improvement |
|--------|-----|------|-------------|
| Accuracy | 20.36% | 33.68% | **+65%** |
| Format Rate | 63.14% | 83.64% | **+32%** |

**Why GRPO works:**
- Learns from its own reasoning traces
- Verified rewards provide clear signal
- Group normalization eliminates need for value network

## Implementation

### SFT Module (`sft_utils.py`)

```python
# Core functions implemented:
- tokenize_prompt_and_output()  # Prepare training data
- compute_entropy()              # Measure prediction uncertainty
- get_response_log_probs()       # Extract token probabilities
- masked_normalize()             # Masked loss computation
- sft_microbatch_train_step()    # Training step with gradient accumulation
```

### GRPO Module (`grpo_utils.py`)

```python
# Core functions implemented:
- compute_group_normalized_rewards()  # Advantage estimation
- compute_grpo_clip_loss()            # PPO-style clipping
- grpo_microbatch_train_step()        # RL training step
```

### Key Concepts

**SFT Loss:**
```
L_SFT = -E[log P(response | prompt)]
```

**GRPO Loss (PPO-style clipping):**
```
ratio = exp(log_prob_new - log_prob_old)
L_GRPO = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
```

Where A = group-normalized advantages (no value network needed)

## Usage

```bash
# Run SFT training
python scripts/train_sft.py --n_samples 3496 --output checkpoints/sft/

# Evaluate SFT model
python scripts/eval_model.py --checkpoint checkpoints/sft/ --output results/sft.json

# Run GRPO training (from SFT checkpoint)
python scripts/train_grpo.py --init_checkpoint checkpoints/sft/ --output checkpoints/grpo/
```

## Tech Stack

- **PyTorch** - Model training
- **Transformers** - Model loading (Qwen2.5-Math-1.5B)
- **vLLM** - Fast inference for RL rollouts
- **Flash Attention 2** - Memory-efficient attention

## File Structure

```
alignment-rl/
├── cs336_alignment/
│   ├── sft_utils.py      # SFT training utilities
│   ├── grpo_utils.py     # GRPO training utilities
│   ├── data_utils.py     # Dataset loading
│   └── metrics_utils.py  # Evaluation metrics
├── scripts/
│   ├── train_sft.py      # SFT training script
│   ├── train_grpo.py     # GRPO training script
│   └── eval_model.py     # Evaluation script
└── results/
    ├── section3_baseline/    # Zero-shot results
    ├── section4_sft/         # SFT experiment results
    └── section7_grpo/        # GRPO results
```
