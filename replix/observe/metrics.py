"""
Metrics - metrics collection for agent observability.

Provides counters, histograms, and gauges for monitoring.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean, median, stdev
from typing import Optional, Any, Callable


@dataclass
class MetricValue:
    """A single metric measurement."""
    value: float
    timestamp: float = field(default_factory=time.time)
    labels: dict[str, str] = field(default_factory=dict)


class Counter:
    """
    A monotonically increasing counter.
    
    Use for counting events, requests, errors, etc.
    """
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self._values: dict[tuple[tuple[str, str], ...], float] = defaultdict(float)
    
    def inc(self, value: float = 1.0, labels: Optional[dict[str, str]] = None) -> None:
        """Increment the counter."""
        key = tuple(sorted((labels or {}).items()))
        self._values[key] += value
    
    def get(self, labels: Optional[dict[str, str]] = None) -> float:
        """Get current value."""
        key = tuple(sorted((labels or {}).items()))
        return self._values[key]
    
    def get_all(self) -> dict[dict[str, str], float]:
        """Get all values with labels."""
        return {dict(k): v for k, v in self._values.items()}


class Gauge:
    """
    A gauge that can go up or down.
    
    Use for current values like memory usage, queue size, etc.
    """
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self._values: dict[tuple[tuple[str, str], ...], float] = defaultdict(float)
    
    def set(self, value: float, labels: Optional[dict[str, str]] = None) -> None:
        """Set the gauge value."""
        key = tuple(sorted((labels or {}).items()))
        self._values[key] = value
    
    def inc(self, value: float = 1.0, labels: Optional[dict[str, str]] = None) -> None:
        """Increment the gauge."""
        key = tuple(sorted((labels or {}).items()))
        self._values[key] += value
    
    def dec(self, value: float = 1.0, labels: Optional[dict[str, str]] = None) -> None:
        """Decrement the gauge."""
        key = tuple(sorted((labels or {}).items()))
        self._values[key] -= value
    
    def get(self, labels: Optional[dict[str, str]] = None) -> float:
        """Get current value."""
        key = tuple(sorted((labels or {}).items()))
        return self._values[key]


class Histogram:
    """
    A histogram for measuring distributions.
    
    Use for latencies, sizes, etc.
    """
    
    def __init__(
        self,
        name: str,
        description: str = "",
        buckets: Optional[list[float]] = None,
    ):
        self.name = name
        self.description = description
        self.buckets = buckets or [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
        self._observations: dict[tuple[tuple[str, str], ...], list[float]] = defaultdict(list)
    
    def observe(self, value: float, labels: Optional[dict[str, str]] = None) -> None:
        """Record an observation."""
        key = tuple(sorted((labels or {}).items()))
        self._observations[key].append(value)
    
    def get_stats(self, labels: Optional[dict[str, str]] = None) -> dict[str, float]:
        """Get statistics for observations."""
        key = tuple(sorted((labels or {}).items()))
        values = self._observations[key]
        
        if not values:
            return {
                "count": 0,
                "sum": 0.0,
                "mean": 0.0,
                "median": 0.0,
                "min": 0.0,
                "max": 0.0,
            }
        
        return {
            "count": len(values),
            "sum": sum(values),
            "mean": mean(values),
            "median": median(values),
            "min": min(values),
            "max": max(values),
            "stddev": stdev(values) if len(values) > 1 else 0.0,
        }
    
    def get_bucket_counts(self, labels: Optional[dict[str, str]] = None) -> dict[str, int]:
        """Get counts per bucket."""
        key = tuple(sorted((labels or {}).items()))
        values = self._observations[key]
        
        counts: dict[str, int] = {}
        for bucket in self.buckets:
            counts[f"le_{bucket}"] = sum(1 for v in values if v <= bucket)
        counts["le_inf"] = len(values)
        
        return counts


class MetricsCollector:
    """
    Central collector for all metrics.
    
    Provides a registry for metrics and export capabilities.
    """
    
    _instance: Optional["MetricsCollector"] = None
    
    def __init__(self, prefix: str = "replix"):
        self.prefix = prefix
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}
    
    @classmethod
    def get_instance(cls) -> "MetricsCollector":
        """Get or create the singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        """Reset the singleton."""
        cls._instance = None
    
    def counter(
        self,
        name: str,
        description: str = "",
    ) -> Counter:
        """Get or create a counter."""
        full_name = f"{self.prefix}_{name}"
        if full_name not in self._counters:
            self._counters[full_name] = Counter(full_name, description)
        return self._counters[full_name]
    
    def gauge(
        self,
        name: str,
        description: str = "",
    ) -> Gauge:
        """Get or create a gauge."""
        full_name = f"{self.prefix}_{name}"
        if full_name not in self._gauges:
            self._gauges[full_name] = Gauge(full_name, description)
        return self._gauges[full_name]
    
    def histogram(
        self,
        name: str,
        description: str = "",
        buckets: Optional[list[float]] = None,
    ) -> Histogram:
        """Get or create a histogram."""
        full_name = f"{self.prefix}_{name}"
        if full_name not in self._histograms:
            self._histograms[full_name] = Histogram(full_name, description, buckets)
        return self._histograms[full_name]
    
    def get_all_metrics(self) -> dict[str, Any]:
        """Get all metrics as a dictionary."""
        metrics: dict[str, Any] = {
            "counters": {},
            "gauges": {},
            "histograms": {},
        }
        
        for name, counter in self._counters.items():
            metrics["counters"][name] = counter.get_all()
        
        for name, gauge in self._gauges.items():
            metrics["gauges"][name] = gauge.get()
        
        for name, histogram in self._histograms.items():
            metrics["histograms"][name] = histogram.get_stats()
        
        return metrics
    
    def export_prometheus(self) -> str:
        """Export metrics in Prometheus format."""
        lines: list[str] = []
        
        for name, counter in self._counters.items():
            lines.append(f"# HELP {name} {counter.description}")
            lines.append(f"# TYPE {name} counter")
            for labels, value in counter.get_all().items():
                label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
                if label_str:
                    lines.append(f"{name}{{{label_str}}} {value}")
                else:
                    lines.append(f"{name} {value}")
        
        for name, gauge in self._gauges.items():
            lines.append(f"# HELP {name} {gauge.description}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {gauge.get()}")
        
        for name, histogram in self._histograms.items():
            lines.append(f"# HELP {name} {histogram.description}")
            lines.append(f"# TYPE {name} histogram")
            stats = histogram.get_stats()
            lines.append(f"{name}_sum {stats['sum']}")
            lines.append(f"{name}_count {stats['count']}")
            for bucket, count in histogram.get_bucket_counts().items():
                lines.append(f"{name}_bucket{{{bucket.replace('_', '=')}}} {count}")
        
        return "\n".join(lines)


# =============================================================================
# Standard Agent Metrics
# =============================================================================

def get_agent_metrics() -> dict[str, Any]:
    """Get preconfigured agent metrics."""
    collector = MetricsCollector.get_instance()
    
    return {
        "runs_total": collector.counter("runs_total", "Total agent runs"),
        "runs_success": collector.counter("runs_success", "Successful runs"),
        "runs_failed": collector.counter("runs_failed", "Failed runs"),
        "steps_total": collector.counter("steps_total", "Total steps executed"),
        "effects_total": collector.counter("effects_total", "Total effects executed"),
        "effects_failed": collector.counter("effects_failed", "Failed effects"),
        "tokens_total": collector.counter("tokens_total", "Total tokens used"),
        "cost_total": collector.counter("cost_total", "Total cost in USD"),
        "active_runs": collector.gauge("active_runs", "Currently active runs"),
        "step_duration": collector.histogram(
            "step_duration_seconds",
            "Step execution duration",
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        ),
        "effect_duration": collector.histogram(
            "effect_duration_seconds",
            "Effect execution duration",
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
        ),
    }
