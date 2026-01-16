"""
Monitoring and metrics tracking for the data filtering pipeline.

This module provides tools for:
- Tracking filtering statistics at each stage
- Generating reports and visualizations
- Logging pipeline progress
- Analyzing filter effectiveness
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import time


logger = logging.getLogger(__name__)


@dataclass
class FilterMetrics:
    """Metrics for a single filter stage."""

    name: str
    total_processed: int = 0
    passed: int = 0
    failed: int = 0

    # Timing information
    total_time_seconds: float = 0.0

    # Detailed failure reasons (optional)
    failure_reasons: Dict[str, int] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        """Calculate pass rate percentage."""
        if self.total_processed == 0:
            return 0.0
        return 100 * self.passed / self.total_processed

    @property
    def fail_rate(self) -> float:
        """Calculate fail rate percentage."""
        return 100 - self.pass_rate

    @property
    def avg_time_ms(self) -> float:
        """Average processing time in milliseconds."""
        if self.total_processed == 0:
            return 0.0
        return 1000 * self.total_time_seconds / self.total_processed

    def record_pass(self, processing_time: float = 0.0):
        """Record a document that passed this filter."""
        self.total_processed += 1
        self.passed += 1
        self.total_time_seconds += processing_time

    def record_fail(self, processing_time: float = 0.0, reason: Optional[str] = None):
        """Record a document that failed this filter."""
        self.total_processed += 1
        self.failed += 1
        self.total_time_seconds += processing_time

        if reason:
            self.failure_reasons[reason] = self.failure_reasons.get(reason, 0) + 1

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            'name': self.name,
            'total_processed': self.total_processed,
            'passed': self.passed,
            'failed': self.failed,
            'pass_rate': round(self.pass_rate, 2),
            'fail_rate': round(self.fail_rate, 2),
            'total_time_seconds': round(self.total_time_seconds, 3),
            'avg_time_ms': round(self.avg_time_ms, 3),
            'failure_reasons': self.failure_reasons,
        }


@dataclass
class PipelineMetrics:
    """Comprehensive metrics for the entire pipeline."""

    pipeline_name: str = "data_filtering"
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    # Filter stages (in order)
    filters: Dict[str, FilterMetrics] = field(default_factory=dict)

    # Overall document counts
    total_documents: int = 0
    documents_kept: int = 0

    # File-level tracking
    files_processed: int = 0
    files_failed: int = 0

    def __post_init__(self):
        if self.start_time is None:
            self.start_time = datetime.now()

    def add_filter(self, filter_name: str) -> FilterMetrics:
        """Add a new filter to track."""
        if filter_name not in self.filters:
            self.filters[filter_name] = FilterMetrics(name=filter_name)
        return self.filters[filter_name]

    def get_filter(self, filter_name: str) -> FilterMetrics:
        """Get metrics for a specific filter."""
        return self.filters.get(filter_name, FilterMetrics(name=filter_name))

    def record_document(self, kept: bool):
        """Record processing of a document."""
        self.total_documents += 1
        if kept:
            self.documents_kept += 1

    def record_file(self, success: bool):
        """Record processing of a file."""
        self.files_processed += 1
        if not success:
            self.files_failed += 1

    def finalize(self):
        """Mark pipeline as complete."""
        self.end_time = datetime.now()

    @property
    def documents_filtered(self) -> int:
        """Total documents filtered out."""
        return self.total_documents - self.documents_kept

    @property
    def overall_pass_rate(self) -> float:
        """Overall pass rate percentage."""
        if self.total_documents == 0:
            return 0.0
        return 100 * self.documents_kept / self.total_documents

    @property
    def total_runtime_seconds(self) -> float:
        """Total pipeline runtime in seconds."""
        if self.start_time is None:
            return 0.0
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    @property
    def throughput_docs_per_sec(self) -> float:
        """Documents processed per second."""
        if self.total_runtime_seconds == 0:
            return 0.0
        return self.total_documents / self.total_runtime_seconds

    def generate_report(self, detailed: bool = True) -> str:
        """Generate a human-readable report."""
        lines = [
            "=" * 80,
            f"Pipeline Report: {self.pipeline_name}",
            "=" * 80,
            f"Started:  {self.start_time.strftime('%Y-%m-%d %H:%M:%S') if self.start_time else 'N/A'}",
            f"Finished: {self.end_time.strftime('%Y-%m-%d %H:%M:%S') if self.end_time else 'In Progress'}",
            f"Runtime:  {self._format_duration(self.total_runtime_seconds)}",
            "",
            "=" * 80,
            "Overall Statistics",
            "=" * 80,
            f"Total documents processed:    {self.total_documents:,}",
            f"Documents kept:               {self.documents_kept:,} ({self.overall_pass_rate:.1f}%)",
            f"Documents filtered:           {self.documents_filtered:,} ({100 - self.overall_pass_rate:.1f}%)",
            f"Throughput:                   {self.throughput_docs_per_sec:.1f} docs/sec",
            "",
            f"Files processed:              {self.files_processed:,}",
            f"Files failed:                 {self.files_failed:,}",
            "",
        ]

        if detailed and self.filters:
            lines.extend([
                "=" * 80,
                "Filter Breakdown",
                "=" * 80,
                "",
            ])

            for filter_name, metrics in self.filters.items():
                lines.extend([
                    f"{filter_name}:",
                    f"  Processed:     {metrics.total_processed:,}",
                    f"  Passed:        {metrics.passed:,} ({metrics.pass_rate:.1f}%)",
                    f"  Filtered:      {metrics.failed:,} ({metrics.fail_rate:.1f}%)",
                    f"  Avg time:      {metrics.avg_time_ms:.2f} ms/doc",
                    f"  Total time:    {self._format_duration(metrics.total_time_seconds)}",
                ])

                if metrics.failure_reasons:
                    lines.append("  Failure reasons:")
                    for reason, count in sorted(metrics.failure_reasons.items(), key=lambda x: -x[1]):
                        pct = 100 * count / metrics.failed if metrics.failed > 0 else 0
                        lines.append(f"    - {reason}: {count:,} ({pct:.1f}%)")

                lines.append("")

        lines.extend([
            "=" * 80,
        ])

        return "\n".join(lines)

    def _format_duration(self, seconds: float) -> str:
        """Format duration in human-readable format."""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.2f}h"

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            'pipeline_name': self.pipeline_name,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'total_runtime_seconds': round(self.total_runtime_seconds, 3),
            'overall_statistics': {
                'total_documents': self.total_documents,
                'documents_kept': self.documents_kept,
                'documents_filtered': self.documents_filtered,
                'overall_pass_rate': round(self.overall_pass_rate, 2),
                'throughput_docs_per_sec': round(self.throughput_docs_per_sec, 2),
            },
            'file_statistics': {
                'files_processed': self.files_processed,
                'files_failed': self.files_failed,
            },
            'filters': {
                name: metrics.to_dict()
                for name, metrics in self.filters.items()
            }
        }

    def save(self, output_path: Path):
        """Save metrics to JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

        logger.info(f"Saved metrics to {output_path}")

    @classmethod
    def load(cls, input_path: Path) -> 'PipelineMetrics':
        """Load metrics from JSON file."""
        with open(input_path) as f:
            data = json.load(f)

        metrics = cls(pipeline_name=data.get('pipeline_name', 'loaded'))

        if data.get('start_time'):
            metrics.start_time = datetime.fromisoformat(data['start_time'])
        if data.get('end_time'):
            metrics.end_time = datetime.fromisoformat(data['end_time'])

        overall = data.get('overall_statistics', {})
        metrics.total_documents = overall.get('total_documents', 0)
        metrics.documents_kept = overall.get('documents_kept', 0)

        file_stats = data.get('file_statistics', {})
        metrics.files_processed = file_stats.get('files_processed', 0)
        metrics.files_failed = file_stats.get('files_failed', 0)

        for filter_name, filter_data in data.get('filters', {}).items():
            filter_metrics = FilterMetrics(name=filter_name)
            filter_metrics.total_processed = filter_data.get('total_processed', 0)
            filter_metrics.passed = filter_data.get('passed', 0)
            filter_metrics.failed = filter_data.get('failed', 0)
            filter_metrics.total_time_seconds = filter_data.get('total_time_seconds', 0.0)
            filter_metrics.failure_reasons = filter_data.get('failure_reasons', {})
            metrics.filters[filter_name] = filter_metrics

        return metrics


class PipelineMonitor:
    """
    Context manager for monitoring pipeline execution.

    Usage:
        with PipelineMonitor("my_pipeline") as monitor:
            for doc in documents:
                with monitor.track_filter("language_id"):
                    if not is_english(doc):
                        monitor.record_filter_fail("language_id", "non_english")
                        continue
                    monitor.record_filter_pass("language_id")

                # ... more filters

                if doc_passes_all_filters:
                    monitor.record_document_kept()
    """

    def __init__(self, pipeline_name: str = "data_filtering"):
        self.metrics = PipelineMetrics(pipeline_name=pipeline_name)
        self._current_filter: Optional[str] = None
        self._filter_start_time: Optional[float] = None

    def __enter__(self):
        """Start monitoring."""
        self.metrics.start_time = datetime.now()
        logger.info(f"Started pipeline monitoring: {self.metrics.pipeline_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Finish monitoring."""
        self.metrics.finalize()
        logger.info(f"Finished pipeline monitoring: {self.metrics.pipeline_name}")
        logger.info(f"Total runtime: {self.metrics.total_runtime_seconds:.1f}s")
        logger.info(f"Documents kept: {self.metrics.documents_kept:,}/{self.metrics.total_documents:,}")

    def track_filter(self, filter_name: str):
        """Context manager for tracking a specific filter."""
        class FilterTracker:
            def __init__(self, monitor, name):
                self.monitor = monitor
                self.name = name
                self.start_time = None

            def __enter__(self):
                self.monitor._current_filter = self.name
                self.start_time = time.time()
                self.monitor.metrics.add_filter(self.name)
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.monitor._current_filter = None
                self.monitor._filter_start_time = None

        return FilterTracker(self, filter_name)

    def record_filter_pass(self, filter_name: str):
        """Record that a document passed a filter."""
        elapsed = time.time() - self._filter_start_time if self._filter_start_time else 0.0
        self.metrics.get_filter(filter_name).record_pass(elapsed)

    def record_filter_fail(self, filter_name: str, reason: Optional[str] = None):
        """Record that a document failed a filter."""
        elapsed = time.time() - self._filter_start_time if self._filter_start_time else 0.0
        self.metrics.get_filter(filter_name).record_fail(elapsed, reason)

    def record_document_kept(self):
        """Record that a document passed all filters and was kept."""
        self.metrics.record_document(kept=True)

    def record_document_filtered(self):
        """Record that a document was filtered out."""
        self.metrics.record_document(kept=False)

    def record_file_success(self):
        """Record successful processing of a file."""
        self.metrics.record_file(success=True)

    def record_file_failure(self):
        """Record failed processing of a file."""
        self.metrics.record_file(success=False)

    def print_progress(self, interval_docs: int = 1000):
        """Print progress update if enough documents have been processed."""
        if self.metrics.total_documents % interval_docs == 0:
            logger.info(
                f"Progress: {self.metrics.total_documents:,} docs, "
                f"{self.metrics.documents_kept:,} kept ({self.metrics.overall_pass_rate:.1f}%), "
                f"{self.metrics.throughput_docs_per_sec:.1f} docs/sec"
            )

    def generate_report(self, detailed: bool = True) -> str:
        """Generate a report."""
        return self.metrics.generate_report(detailed=detailed)

    def save_metrics(self, output_path: Path):
        """Save metrics to file."""
        self.metrics.save(output_path)


def aggregate_metrics(metrics_files: List[Path]) -> PipelineMetrics:
    """
    Aggregate metrics from multiple pipeline runs.

    Args:
        metrics_files: List of paths to metrics JSON files

    Returns:
        Aggregated metrics
    """
    if not metrics_files:
        return PipelineMetrics(pipeline_name="aggregated")

    # Load all metrics
    all_metrics = [PipelineMetrics.load(f) for f in metrics_files]

    # Create aggregated metrics
    aggregated = PipelineMetrics(pipeline_name="aggregated")

    # Aggregate timestamps
    start_times = [m.start_time for m in all_metrics if m.start_time]
    end_times = [m.end_time for m in all_metrics if m.end_time]

    if start_times:
        aggregated.start_time = min(start_times)
    if end_times:
        aggregated.end_time = max(end_times)

    # Aggregate counts
    aggregated.total_documents = sum(m.total_documents for m in all_metrics)
    aggregated.documents_kept = sum(m.documents_kept for m in all_metrics)
    aggregated.files_processed = sum(m.files_processed for m in all_metrics)
    aggregated.files_failed = sum(m.files_failed for m in all_metrics)

    # Aggregate filter metrics
    all_filter_names = set()
    for m in all_metrics:
        all_filter_names.update(m.filters.keys())

    for filter_name in all_filter_names:
        agg_filter = aggregated.add_filter(filter_name)

        for m in all_metrics:
            if filter_name in m.filters:
                fm = m.filters[filter_name]
                agg_filter.total_processed += fm.total_processed
                agg_filter.passed += fm.passed
                agg_filter.failed += fm.failed
                agg_filter.total_time_seconds += fm.total_time_seconds

                # Merge failure reasons
                for reason, count in fm.failure_reasons.items():
                    agg_filter.failure_reasons[reason] = \
                        agg_filter.failure_reasons.get(reason, 0) + count

    return aggregated
