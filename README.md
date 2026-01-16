# LLM Systems from Scratch

A hands-on repo implementing LLM data pipelines and alignment from first principles. Built as part of Stanford CS336, with production-grade monitoring and comprehensive experiments.

## Data Pipeline

Production-grade data filtering pipeline for LLM pretraining, processing Common Crawl WARC files into clean training data.

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Throughput | 45 docs/sec | **324 docs/sec** | **7.2X** |
| NSFW Classifier | 358 ms | 0.34 ms | **1043X** |
| Toxic Classifier | 327 ms | 0.35 ms | **948X** |
| Quality Classifier | 245 ms | 0.43 ms | **570X** |

**The Story:**

> The assignment didn't require monitoring. But I believe: *"If you can't measure it, you can't improve it."*
>
> I built a Prometheus + Grafana observability stack. The dashboard immediately revealed three ML classifiers were reloading models on every document — taking 930ms combined.
>
> **The Fix:** Implemented model caching.
> **The Result:** 7X faster throughput.

<p align="center">
  <img src="assets/dashboard-before.png" width="45%" alt="Before optimization"/>
  <img src="assets/dashboard-after.png" width="45%" alt="After optimization"/>
</p>

**Pipeline Architecture:**
```
WARC Input → HTML Extraction → Language ID → PII Masking → Harmful Filter → Quality Filter → Dedup → Output
  37,437        (-5.2%)         (-12.7%)      (masked)       (-1.6%)         (-50.7%)       ...     8,909
```

[Read more →](./data-pipeline/)

---

## Alignment & Reasoning RL

SFT and GRPO implementation for mathematical reasoning on Qwen2.5-Math-1.5B, evaluated on the MATH benchmark (5000 problems).

### Results Summary

| Stage | MATH Accuracy | Format Rate | vs Baseline |
|-------|---------------|-------------|-------------|
| Baseline (Zero-Shot) | 2.66% | 16.64% | — |
| SFT (3496 samples) | 20.36% | 63.14% | **7.7X** |
| **GRPO (RL)** | **33.68%** | **83.64%** | **12.7X** |

```
Baseline (2.66%) → SFT (20.36%) → GRPO (33.68%)
                     7.7X            12.7X total
```

### Story 1: Data Scaling Experiment

> "How much training data do we need for effective SFT?"

| Training Samples | Accuracy | vs Baseline |
|------------------|----------|-------------|
| 128 | 7.56% | 2.8X |
| 256 | 10.68% | 4.0X |
| 512 | 10.54% | 4.0X |
| 1024 | 17.04% | 6.4X |
| 3496 (full) | 20.36% | 7.7X |

**Insight:** Clear scaling law with a notable jump at 512→1024 samples, suggesting a phase transition in model capability.

### Story 2: RL Outperforms SFT

> "Can reinforcement learning improve upon supervised fine-tuning?"

GRPO achieved **+65% relative improvement** over SFT (20.36% → 33.68%) by learning from its own reasoning traces with verified rewards.

The format rate also improved significantly (63% → 84%), showing the model learned to follow the expected output structure.

[Read more →](./alignment-rl/)

---

## Tech Stack

| Component | Technologies |
|-----------|--------------|
| **Data Pipeline** | Python, FastText, Prometheus, Grafana, Docker Compose |
| **Alignment** | PyTorch, Transformers, vLLM, Flash Attention 2 |
| **Evaluation** | MATH benchmark, custom reward functions |

---

## Repo Structure

```
llm-from-scratch/
├── README.md                    # This file
├── assets/                      # Screenshots and diagrams
│   ├── dashboard-before.png
│   ├── dashboard-after.png
│   └── filter-performance.png
├── data-pipeline/               # Data filtering pipeline
│   ├── README.md
│   ├── cs336_data/             # Core filtering modules
│   ├── monitoring/             # Grafana dashboards
│   └── scripts/
└── alignment-rl/                # SFT + GRPO implementation
    ├── README.md
    ├── cs336_alignment/        # Core training modules
    ├── scripts/
    └── results/                # Experiment results
```

---

## About

These projects were built for [Stanford CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/). The monitoring infrastructure and optimization work are my own additions beyond the course requirements.

**Author:** [Your Name]
**Course:** CS336, 2025
