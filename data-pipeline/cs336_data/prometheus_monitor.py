"""
Prometheus-based pipeline monitoring.

Replaces the JSON-based PipelineMonitor with production-grade metrics.
"""

import time
import uuid
from contextlib import contextmanager
from typing import Optional

from .metrics import (
    REGISTRY,
    jobs_total,
    jobs_active,
    job_duration,
    documents_total,
    documents_processed,
    document_count_total,
    documents_kept,
    documents_filtered,
    filter_failures,
    filter_duration,
    filter_total_time,
    filter_avg_duration,
    throughput,
    files_total,
    current_file,
)


class PrometheusMonitor:
    """
    Context manager for monitoring pipeline execution with Prometheus.

    Usage:
        with PrometheusMonitor(job_name="my_job") as monitor:
            for doc in documents:
                with monitor.track_filter("language_id"):
                    if not is_english(doc):
                        monitor.record_filter_fail("language_id", "non_english")
                        monitor.record_document_filtered()
                        continue
                    monitor.record_filter_pass("language_id")

                # ... more filters ...

                monitor.record_document_kept()
    """

    def __init__(self, job_name: str, job_id: Optional[str] = None):
        """
        Initialize monitor.

        Args:
            job_name: Human-readable job name (e.g., "production_500_warcs")
            job_id: Unique job ID (auto-generated if not provided)
        """
        self.job_name = job_name
        self.job_id = job_id or str(uuid.uuid4())
        self.start_time = None
        self.total_docs = 0
        self.docs_kept = 0

        # Per-filter tracking for average calculations
        self._filter_times = {}  # filter -> list of times
        self._filter_counts = {}  # filter -> count

    def __enter__(self):
        """Start monitoring."""
        self.start_time = time.time()
        # Don't increment jobs_total here - only count on completion to avoid double-counting
        jobs_active.inc()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Finish monitoring."""
        duration = time.time() - self.start_time

        if exc_type is None:
            jobs_total.labels(status='completed').inc()
            job_duration.labels(job_name=self.job_name).observe(duration)
        else:
            jobs_total.labels(status='failed').inc()

        jobs_active.dec()

        # Keep final throughput value for historical reference
        # (Don't reset to 0 - useful for dashboard max() queries)

    @contextmanager
    def track_filter(self, filter_name: str):
        """
        Context manager for tracking filter execution time.

        Args:
            filter_name: Name of the filter being tracked

        Usage:
            with monitor.track_filter("nsfw_classifier"):
                result = classify_nsfw(text)
        """
        start_time = time.time()

        try:
            yield
        finally:
            elapsed = time.time() - start_time

            # Record histogram
            filter_duration.labels(
                job_id=self.job_id,
                job_name=self.job_name,
                filter=filter_name
            ).observe(elapsed)

            # Track for average and total calculation
            if filter_name not in self._filter_times:
                self._filter_times[filter_name] = []
                self._filter_counts[filter_name] = 0

            self._filter_times[filter_name].append(elapsed)
            self._filter_counts[filter_name] += 1

            # Update total time (sum of all filter executions)
            total_time = sum(self._filter_times[filter_name])
            filter_total_time.labels(
                job_id=self.job_id,
                job_name=self.job_name,
                filter=filter_name
            ).set(total_time)

            # Update average (in milliseconds)
            avg_ms = (total_time / len(self._filter_times[filter_name])) * 1000
            filter_avg_duration.labels(
                job_id=self.job_id,
                job_name=self.job_name,
                filter=filter_name
            ).set(avg_ms)

    def record_filter_pass(self, filter_name: str):
        """Record that a document passed a filter."""
        documents_total.labels(
            job_id=self.job_id,
            job_name=self.job_name,
            filter=filter_name,
            result='passed'
        ).inc()

    def record_filter_fail(self, filter_name: str, reason: Optional[str] = None):
        """
        Record that a document failed a filter.

        Args:
            filter_name: Name of the filter
            reason: Specific failure reason (e.g., "non_english", "low_confidence")
        """
        documents_total.labels(
            job_id=self.job_id,
            job_name=self.job_name,
            filter=filter_name,
            result='failed'
        ).inc()

        if reason:
            filter_failures.labels(
                job_id=self.job_id,
                job_name=self.job_name,
                filter=filter_name,
                reason=reason
            ).inc()

    def record_document_kept(self):
        """Record that a document passed all filters and was kept."""
        self.total_docs += 1
        self.docs_kept += 1

        # Increment counter for rate calculation
        document_count_total.labels(job_id=self.job_id, job_name=self.job_name).inc()

        # Update gauges for current counts
        documents_processed.labels(job_id=self.job_id, job_name=self.job_name).set(self.total_docs)
        documents_kept.labels(job_id=self.job_id, job_name=self.job_name).set(self.docs_kept)
        documents_filtered.labels(job_id=self.job_id, job_name=self.job_name).set(self.total_docs - self.docs_kept)
        self._update_throughput()

    def record_document_filtered(self):
        """Record that a document was filtered out."""
        self.total_docs += 1

        # Increment counter for rate calculation
        document_count_total.labels(job_id=self.job_id, job_name=self.job_name).inc()

        # Update gauges for current counts
        documents_processed.labels(job_id=self.job_id, job_name=self.job_name).set(self.total_docs)
        documents_kept.labels(job_id=self.job_id, job_name=self.job_name).set(self.docs_kept)
        documents_filtered.labels(job_id=self.job_id, job_name=self.job_name).set(self.total_docs - self.docs_kept)
        self._update_throughput()

    def record_file_success(self, filename: str):
        """Record successful processing of a file."""
        files_total.labels(
            job_id=self.job_id,
            job_name=self.job_name,
            status='success'
        ).inc()

        # Clear current file gauge
        current_file.labels(
            job_id=self.job_id,
            job_name=self.job_name,
            filename=filename
        ).set(0)

    def record_file_failure(self, filename: str):
        """Record failed processing of a file."""
        files_total.labels(
            job_id=self.job_id,
            job_name=self.job_name,
            status='failed'
        ).inc()

        # Clear current file gauge
        current_file.labels(
            job_id=self.job_id,
            job_name=self.job_name,
            filename=filename
        ).set(0)

    def set_current_file(self, filename: str):
        """Set the current file being processed."""
        current_file.labels(
            job_id=self.job_id,
            job_name=self.job_name,
            filename=filename
        ).set(1)

    def _update_throughput(self):
        """Update throughput gauge."""
        if self.start_time:
            elapsed = time.time() - self.start_time
            if elapsed > 0:
                docs_per_sec = self.total_docs / elapsed
                throughput.labels(job_id=self.job_id, job_name=self.job_name).set(docs_per_sec)

    def get_stats(self) -> dict:
        """
        Get current statistics for this job.

        Returns:
            Dictionary with keys:
            - total_documents: Total documents processed
            - documents_kept: Documents that passed all filters
            - documents_filtered: Documents that were filtered out
            - overall_pass_rate: Percentage of documents kept
            - throughput_docs_per_sec: Current throughput
            - runtime_seconds: Time elapsed since start
        """
        docs_filtered = self.total_docs - self.docs_kept
        pass_rate = (self.docs_kept / self.total_docs * 100) if self.total_docs > 0 else 0.0

        runtime = 0.0
        docs_per_sec = 0.0
        if self.start_time:
            runtime = time.time() - self.start_time
            if runtime > 0:
                docs_per_sec = self.total_docs / runtime

        return {
            'total_documents': self.total_docs,
            'documents_kept': self.docs_kept,
            'documents_filtered': docs_filtered,
            'overall_pass_rate': pass_rate,
            'throughput_docs_per_sec': docs_per_sec,
            'runtime_seconds': runtime,
        }
