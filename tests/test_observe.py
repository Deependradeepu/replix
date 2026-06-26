"""
Tests for observability components.
"""

import pytest
import time

from replix.observe.tracer import (
    Tracer,
    Span,
    SpanContext,
    SpanStatus,
    ConsoleExporter,
    JSONExporter,
)
from replix.observe.metrics import (
    MetricsCollector,
    Counter,
    Gauge,
    Histogram,
    get_agent_metrics,
)


class TestSpanContext:
    """Tests for SpanContext."""
    
    def test_create_root(self):
        """Test creating root context."""
        ctx = SpanContext.create_root()
        
        assert ctx.trace_id is not None
        assert ctx.span_id is not None
        assert ctx.parent_span_id is None
    
    def test_create_child(self):
        """Test creating child context."""
        parent = SpanContext.create_root()
        child = parent.create_child()
        
        assert child.trace_id == parent.trace_id
        assert child.parent_span_id == parent.span_id
        assert child.span_id != parent.span_id


class TestSpan:
    """Tests for Span."""
    
    def test_create_span(self):
        """Test creating a span."""
        ctx = SpanContext.create_root()
        span = Span(name="test_op", context=ctx)
        
        assert span.name == "test_op"
        assert span.status == SpanStatus.UNSET
        assert not span.is_ended
    
    def test_set_attribute(self):
        """Test setting attributes."""
        ctx = SpanContext.create_root()
        span = Span(name="test", context=ctx)
        
        span.set_attribute("key", "value")
        
        assert span.attributes["key"] == "value"
    
    def test_add_event(self):
        """Test adding events."""
        ctx = SpanContext.create_root()
        span = Span(name="test", context=ctx)
        
        span.add_event("event_name", {"data": "test"})
        
        assert len(span.events) == 1
        assert span.events[0].name == "event_name"
    
    def test_end_span(self):
        """Test ending a span."""
        ctx = SpanContext.create_root()
        span = Span(name="test", context=ctx)
        
        time.sleep(0.01)
        span.end(SpanStatus.OK)
        
        assert span.is_ended
        assert span.status == SpanStatus.OK
        assert span.duration_ms is not None
        assert span.duration_ms > 0
    
    def test_to_dict(self):
        """Test conversion to dict."""
        ctx = SpanContext.create_root()
        span = Span(name="test", context=ctx)
        span.end()
        
        data = span.to_dict()
        
        assert data["name"] == "test"
        assert data["trace_id"] == ctx.trace_id
        assert data["span_id"] == ctx.span_id


class TestTracer:
    """Tests for Tracer."""
    
    def setup_method(self):
        """Set up tracer."""
        self.tracer = Tracer("test_service")
    
    def test_start_span(self):
        """Test starting a span."""
        span = self.tracer.start_span("operation")
        
        assert span.name == "operation"
        assert self.tracer.current_span is span
    
    def test_nested_spans(self):
        """Test nested spans."""
        parent = self.tracer.start_span("parent")
        child = self.tracer.start_span("child")
        
        assert child.context.parent_span_id == parent.context.span_id
        assert child.context.trace_id == parent.context.trace_id
    
    def test_end_span_updates_active(self):
        """Test ending span updates active span."""
        parent = self.tracer.start_span("parent")
        child = self.tracer.start_span("child")
        
        self.tracer.end_span(child)
        
        assert self.tracer.current_span is parent
    
    def test_span_context_manager(self):
        """Test span context manager."""
        with self.tracer.span("operation") as span:
            span.set_attribute("key", "value")
        
        assert span.is_ended
        assert span.status == SpanStatus.OK
    
    def test_span_context_manager_error(self):
        """Test span context manager with error."""
        try:
            with self.tracer.span("operation") as span:
                raise ValueError("Test error")
        except ValueError:
            pass
        
        assert span.status == SpanStatus.ERROR
        assert "error.type" in span.attributes
    
    def test_get_trace(self):
        """Test getting trace spans."""
        span1 = self.tracer.start_span("op1")
        span2 = self.tracer.start_span("op2")
        self.tracer.end_span(span2)
        self.tracer.end_span(span1)
        
        trace = self.tracer.get_trace(span1.context.trace_id)
        
        assert len(trace) == 2
    
    def test_clear(self):
        """Test clearing tracer."""
        self.tracer.start_span("op")
        self.tracer.clear()
        
        assert self.tracer.current_span is None
        assert len(self.tracer.get_all_spans()) == 0


class TestCounter:
    """Tests for Counter metric."""
    
    def test_increment(self):
        """Test incrementing counter."""
        counter = Counter("requests", "Total requests")
        
        counter.inc()
        counter.inc()
        counter.inc(5)
        
        assert counter.get() == 7
    
    def test_labels(self):
        """Test counter with labels."""
        counter = Counter("requests", "Total requests")
        
        counter.inc(labels={"method": "GET"})
        counter.inc(labels={"method": "POST"})
        counter.inc(labels={"method": "GET"})
        
        assert counter.get(labels={"method": "GET"}) == 2
        assert counter.get(labels={"method": "POST"}) == 1


class TestGauge:
    """Tests for Gauge metric."""
    
    def test_set(self):
        """Test setting gauge."""
        gauge = Gauge("memory", "Memory usage")
        
        gauge.set(100)
        assert gauge.get() == 100
        
        gauge.set(200)
        assert gauge.get() == 200
    
    def test_inc_dec(self):
        """Test incrementing and decrementing."""
        gauge = Gauge("active", "Active connections")
        
        gauge.inc()
        gauge.inc()
        gauge.dec()
        
        assert gauge.get() == 1


class TestHistogram:
    """Tests for Histogram metric."""
    
    def test_observe(self):
        """Test observing values."""
        histogram = Histogram("latency", "Request latency")
        
        histogram.observe(0.1)
        histogram.observe(0.2)
        histogram.observe(0.3)
        
        stats = histogram.get_stats()
        
        assert stats["count"] == 3
        assert stats["sum"] == pytest.approx(0.6, rel=0.01)
        assert stats["min"] == pytest.approx(0.1, rel=0.01)
        assert stats["max"] == pytest.approx(0.3, rel=0.01)
    
    def test_bucket_counts(self):
        """Test bucket counts."""
        histogram = Histogram(
            "latency",
            buckets=[0.1, 0.5, 1.0],
        )
        
        histogram.observe(0.05)
        histogram.observe(0.2)
        histogram.observe(0.8)
        histogram.observe(2.0)
        
        buckets = histogram.get_bucket_counts()
        
        assert buckets["le_0.1"] == 1
        assert buckets["le_0.5"] == 2
        assert buckets["le_1.0"] == 3
        assert buckets["le_inf"] == 4


class TestMetricsCollector:
    """Tests for MetricsCollector."""
    
    def setup_method(self):
        """Reset collector."""
        MetricsCollector.reset()
    
    def test_singleton(self):
        """Test singleton pattern."""
        c1 = MetricsCollector.get_instance()
        c2 = MetricsCollector.get_instance()
        
        assert c1 is c2
    
    def test_create_metrics(self):
        """Test creating metrics."""
        collector = MetricsCollector.get_instance()
        
        counter = collector.counter("requests")
        gauge = collector.gauge("active")
        histogram = collector.histogram("latency")
        
        counter.inc()
        gauge.set(5)
        histogram.observe(0.1)
        
        # Just verify metrics were created and can be used
        assert counter.get() == 1
        assert gauge.get() == 5
    
    def test_agent_metrics(self):
        """Test preconfigured agent metrics."""
        metrics = get_agent_metrics()
        
        assert "runs_total" in metrics
        assert "step_duration" in metrics
        assert "active_runs" in metrics
