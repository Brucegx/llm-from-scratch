# Pipeline Monitoring Stack

Production-grade monitoring for the data filtering pipeline using Prometheus + Grafana.

## Quick Start

### Start the Monitoring Stack

```bash
cd monitoring/
./start_demo.sh
```

This starts:
- **Prometheus** (http://localhost:9090) - Time-series database
- **Pushgateway** (http://localhost:9091) - Batch job metrics
- **Grafana** (http://localhost:3000) - Visualization dashboards

### Run Pipeline with Monitoring

**Option 1: HTTP Server Mode (Interactive)**

```bash
cd ..
uv run python scripts/filter_warc_prometheus.py \
    --input-warc test.warc.gz \
    --output-dir demo_output/ \
    --job-name "live_demo" \
    --http-server
```

Prometheus scrapes metrics from http://localhost:8000 while pipeline runs.

**Option 2: Pushgateway Mode (Batch)**

```bash
uv run python scripts/filter_warc_prometheus.py \
    --input-warc test.warc.gz \
    --output-dir demo_output/ \
    --job-name "batch_job" \
    --pushgateway localhost:9091
```

Pipeline pushes metrics to Pushgateway when complete.

### View Dashboards

Open http://localhost:3000 and explore:

1. **Jobs Overview** - All pipeline runs summary
2. **Real-Time Progress** - Live job monitoring
3. **Job Analysis** - Completed job deep-dive
4. **Filter Performance** - Bottleneck identification
5. **Data Quality** - Content analysis

## Dashboard Guide

### 1. Jobs Overview
Entry point showing all pipeline jobs. See total jobs, active jobs, success rate.

### 2. Real-Time Job Progress
Watch live metrics for running job. Shows throughput, current file, filter funnel.

**Usage:** Select your job_id from dropdown to track progress.

### 3. Job Completion Analysis
Deep-dive into completed job. See filter effectiveness, failure reasons, timeline.

**Usage:** Select completed job to analyze what happened.

### 4. Filter Performance
Performance optimization view. Identify bottlenecks, latency percentiles.

**Usage:** Find which filters are slow, optimize accordingly.

### 5. Data Quality Insights
Content analysis. Language distribution, quality metrics, trends.

**Usage:** Understand what's being filtered and why.

## Stopping the Stack

```bash
cd monitoring/
docker-compose down
```

To remove all data:

```bash
docker-compose down -v
```

## Troubleshooting

### Port Already in Use

If port 3000, 9090, or 9091 is in use:

```bash
# Check what's using the port
lsof -i :3000

# Kill the process or change ports in docker-compose.yml
```

### No Metrics Appearing

1. Check pipeline is running: `docker-compose ps`
2. Check Prometheus targets: http://localhost:9090/targets
3. Verify pipeline is exporting metrics: `curl localhost:8000/metrics`

### Dashboards Not Loading

1. Check Grafana logs: `docker-compose logs grafana`
2. Verify dashboard files exist: `ls grafana/dashboards/`
3. Restart Grafana: `docker-compose restart grafana`

## Architecture

```
Pipeline → Prometheus Client (Python)
              ↓
    ┌─────────┴──────────┐
    ↓                     ↓
HTTP :8000         Pushgateway :9091
(live jobs)        (batch jobs)
    ↓                     ↓
    └─────────┬──────────┘
              ↓
       Prometheus :9090
       (time-series DB)
              ↓
        Grafana :3000
        (dashboards)
```
