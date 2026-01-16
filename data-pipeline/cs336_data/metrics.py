"""
Prometheus metrics definitions for data pipeline monitoring.
"""

from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry

# Use custom registry to avoid conflicts
REGISTRY = CollectorRegistry()

# Job-level metrics
jobs_total = Counter(
    'pipeline_jobs_total',
    'Total pipeline jobs by status',
    ['status'],
    registry=REGISTRY
)

jobs_active = Gauge(
    'pipeline_jobs_active',
    'Currently running pipeline jobs',
    registry=REGISTRY
)

job_duration = Histogram(
    'pipeline_job_duration_seconds',
    'Job duration in seconds',
    ['job_name'],
    registry=REGISTRY
)

# Document-level metrics
documents_total = Counter(
    'pipeline_documents_total',
    'Documents processed through pipeline',
    ['job_id', 'job_name', 'filter', 'result'],
    registry=REGISTRY
)

documents_processed = Gauge(
    'pipeline_documents_processed',
    'Current document count for job',
    ['job_id', 'job_name'],
    registry=REGISTRY
)

documents_kept = Gauge(
    'pipeline_documents_kept',
    'Documents that passed all filters',
    ['job_id', 'job_name'],
    registry=REGISTRY
)

documents_filtered = Gauge(
    'pipeline_documents_filtered',
    'Documents that were filtered out',
    ['job_id', 'job_name'],
    registry=REGISTRY
)

# Counter for rate calculation (increments on each document)
document_count_total = Counter(
    'pipeline_document_count_total',
    'Total documents processed (for rate calculation)',
    ['job_id', 'job_name'],
    registry=REGISTRY
)

filter_failures = Counter(
    'pipeline_filter_failures_total',
    'Filter failures by reason',
    ['job_id', 'job_name', 'filter', 'reason'],
    registry=REGISTRY
)

# Performance metrics
filter_duration = Histogram(
    'pipeline_filter_duration_seconds',
    'Filter processing time distribution',
    ['job_id', 'job_name', 'filter'],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
    registry=REGISTRY
)

filter_total_time = Gauge(
    'pipeline_filter_total_time_seconds',
    'Total time spent in filter',
    ['job_id', 'job_name', 'filter'],
    registry=REGISTRY
)

filter_avg_duration = Gauge(
    'pipeline_filter_avg_duration_ms',
    'Average filter processing time in ms',
    ['job_id', 'job_name', 'filter'],
    registry=REGISTRY
)

throughput = Gauge(
    'pipeline_throughput_docs_per_second',
    'Current throughput',
    ['job_id', 'job_name'],
    registry=REGISTRY
)

# File-level metrics
files_total = Counter(
    'pipeline_files_total',
    'WARC files processed',
    ['job_id', 'job_name', 'status'],
    registry=REGISTRY
)

current_file = Gauge(
    'pipeline_current_file',
    'Current file being processed',
    ['job_id', 'job_name', 'filename'],
    registry=REGISTRY
)
