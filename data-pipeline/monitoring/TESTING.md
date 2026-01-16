# Monitoring Stack Testing Checklist

## Pre-Testing Setup

- [ ] Docker Desktop is running
- [ ] No existing services on ports 3000, 9090, 9091
- [ ] Have at least one WARC file for testing

## Test 1: Stack Startup

```bash
cd monitoring/
./start_demo.sh
```

**Verify:**
- [ ] All 3 services start (prometheus, pushgateway, grafana)
- [ ] No error messages in output
- [ ] Can access http://localhost:3000 (Grafana)
- [ ] Can access http://localhost:9090 (Prometheus)
- [ ] Can access http://localhost:9091 (Pushgateway)

## Test 2: Grafana Provisioning

Open http://localhost:3000

**Verify:**
- [ ] Grafana loads without login (anonymous auth)
- [ ] Prometheus datasource is configured (check Connections → Data Sources)
- [ ] All 5 dashboards are loaded (check Dashboards menu):
  - [ ] Jobs Overview
  - [ ] Real-Time Job Progress
  - [ ] Job Completion Analysis
  - [ ] Filter Performance Analysis
  - [ ] Data Quality Insights

## Test 3: HTTP Server Mode

```bash
cd ../
uv run python scripts/filter_warc_prometheus.py \
    --input-warc /path/to/test.warc.gz \
    --output-dir test_output/ \
    --job-name "http_test" \
    --http-server
```

**Verify:**
- [ ] Pipeline starts processing
- [ ] Metrics endpoint accessible: `curl localhost:8000/metrics`
- [ ] Metrics appear in Prometheus: http://localhost:9090/graph
  - Query: `pipeline_documents_processed`
- [ ] Grafana Real-Time dashboard shows data
  - [ ] Select "http_test" job from dropdown
  - [ ] Throughput updates every 5 seconds
  - [ ] Document count increases
  - [ ] Filter funnel shows progression

## Test 4: Pushgateway Mode

```bash
uv run python scripts/filter_warc_prometheus.py \
    --input-warc /path/to/test.warc.gz \
    --output-dir test_output/ \
    --job-name "push_test" \
    --pushgateway localhost:9091
```

**Verify:**
- [ ] Pipeline completes successfully
- [ ] Metrics pushed to Pushgateway: http://localhost:9091
- [ ] Metrics appear in Prometheus after scrape (~15s)
- [ ] Grafana Job Analysis dashboard shows completed job
  - [ ] Select "push_test" job
  - [ ] Overall statistics populated
  - [ ] Filter breakdown visible

## Test 5: Dashboard Functionality

**Jobs Overview Dashboard:**
- [ ] Total jobs counter shows correct count
- [ ] Active jobs gauge shows 0 (after jobs complete)
- [ ] Success rate percentage calculated
- [ ] Job status pie chart shows distribution

**Real-Time Progress Dashboard:**
- [ ] Job selector dropdown lists all jobs
- [ ] Selecting job shows its metrics
- [ ] Throughput graph displays
- [ ] Filter funnel shows all filters

**Job Analysis Dashboard:**
- [ ] Overall stats show totals
- [ ] Filter effectiveness bar chart visible
- [ ] Failure reasons heatmap populated
- [ ] Files processed table shows data

**Filter Performance Dashboard:**
- [ ] Average time per filter displayed
- [ ] Time distribution pie chart shows percentages
- [ ] Latency percentiles graph works
- [ ] Bottleneck table identifies slowest filters

**Data Quality Dashboard:**
- [ ] Pass rates graph shows trends
- [ ] Failure reasons breakdown visible
- [ ] Language distribution chart populated
- [ ] Quality metrics calculated

## Test 6: Multiple Jobs

Run 2-3 jobs with different names:

```bash
for i in 1 2 3; do
  uv run python scripts/filter_warc_prometheus.py \
      --input-warc test.warc.gz \
      --output-dir test_output/ \
      --job-name "test_job_$i" \
      --pushgateway localhost:9091
done
```

**Verify:**
- [ ] All jobs appear in job selector dropdowns
- [ ] Metrics don't overwrite each other
- [ ] Jobs Overview shows total of 3 jobs
- [ ] Can switch between jobs in dashboards

## Test 7: Cleanup

```bash
cd monitoring/
docker-compose down
```

**Verify:**
- [ ] All containers stopped
- [ ] Ports released (3000, 9090, 9091)
- [ ] Can restart stack without errors

## Test 8: Data Persistence

```bash
# Start, run job, stop
./start_demo.sh
uv run python ../scripts/filter_warc_prometheus.py --input-warc test.warc.gz --output-dir out/ --job-name "persist_test" --pushgateway localhost:9091
docker-compose down

# Restart and check
./start_demo.sh
```

**Verify:**
- [ ] Previous job metrics still visible in Grafana
- [ ] Prometheus retained historical data
- [ ] Can query old metrics

## Troubleshooting

If tests fail, check:

1. **Ports in use:**
   ```bash
   lsof -i :3000
   lsof -i :9090
   lsof -i :9091
   ```

2. **Docker logs:**
   ```bash
   docker-compose logs prometheus
   docker-compose logs grafana
   docker-compose logs pushgateway
   ```

3. **Prometheus targets:**
   http://localhost:9090/targets
   - Should show pushgateway as UP

4. **Grafana datasource:**
   http://localhost:3000/connections/datasources
   - Test Prometheus connection

5. **Pipeline metrics:**
   ```bash
   curl localhost:8000/metrics  # If using HTTP mode
   ```
