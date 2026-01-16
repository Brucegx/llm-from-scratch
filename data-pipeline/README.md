# Data Pipeline for LLM Pretraining

Production-grade data filtering pipeline processing Common Crawl WARC files into clean training data.

## The Story

> The CS336 assignment required building a data pipeline. It didn't require monitoring.
>
> But I believe: **"If you can't measure it, you can't improve it."**
>
> So I built a complete Prometheus + Grafana observability stack. The dashboard immediately revealed a bottleneck — three ML classifiers were reloading models on every single document.

### Before vs After

| Filter | Before | After | Speedup |
|--------|--------|-------|---------|
| NSFW Classifier | 358 ms | 0.34 ms | **1043X** |
| Toxic Classifier | 327 ms | 0.35 ms | **948X** |
| Quality Classifier | 245 ms | 0.43 ms | **570X** |
| **Total Throughput** | 45 docs/sec | **324 docs/sec** | **7.2X** |

**The Fix:** Model caching — load once, reuse for all documents.

<p align="center">
  <img src="../assets/dashboard-before.png" width="45%" alt="Before: Classifier bottleneck visible"/>
  <img src="../assets/dashboard-after.png" width="45%" alt="After: Balanced filter times"/>
</p>

## Pipeline Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│    WARC     │────▶│    HTML     │────▶│  Language   │────▶│     PII     │
│   Input     │     │ Extraction  │     │     ID      │     │   Masking   │
│   37,437    │     │   -5.2%     │     │   -12.7%    │     │  (masked)   │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                                                                   │
                    ┌─────────────┐     ┌─────────────┐            │
                    │   Output    │◀────│   Quality   │◀───────────┘
                    │    8,909    │     │   Filter    │     ┌─────────────┐
                    │   (24%)     │     │   -50.7%    │◀────│   Harmful   │
                    └─────────────┘     └─────────────┘     │   Filter    │
                                                            │   -1.6%     │
                                                            └─────────────┘
```

**Retention Rate:** 24% (8,909 / 37,437 documents)

## Filter Modules

| Module | Description | Method |
|--------|-------------|--------|
| `extraction.py` | HTML to text extraction | resiliparse |
| `language.py` | Language identification | fastText lid.176.bin |
| `pii.py` | PII detection and masking | Regex patterns |
| `harmful.py` | NSFW + Toxic content filtering | fastText classifiers |
| `quality.py` | Quality filtering | Gopher heuristics + fastText |
| `deduplication.py` | Near-duplicate removal | MinHash LSH |

## Monitoring Stack

Built with Docker Compose:

```yaml
services:
  prometheus:    # Metrics collection
  grafana:       # Visualization dashboards
  pipeline:      # Data processing with metrics export
```

### Dashboards

1. **Jobs Overview** - Total docs, throughput, success rate
2. **Filter Performance** - Per-filter latency breakdown
3. **Data Quality Insights** - Filter rates, document statistics

## Usage

```bash
# Start monitoring stack
docker-compose up -d

# Run pipeline
python scripts/run_pipeline.py --input data/sample.warc.gz --output data/output/

# View dashboards
open http://localhost:3000  # Grafana
```

## Key Learnings

1. **Monitoring reveals bottlenecks** — Without metrics, I would never have found the classifier issue
2. **Model loading is expensive** — FastText models take 100-300ms to load
3. **Caching is crucial** — Simple module-level caching gave 7X speedup
4. **Quality filtering is aggressive** — 50% of documents fail quality checks

## Tech Stack

- **Python** - Core pipeline logic
- **FastText** - Language ID and quality classification
- **Prometheus** - Metrics collection
- **Grafana** - Dashboard visualization
- **Docker Compose** - Service orchestration
