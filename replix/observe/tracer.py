"""
Tracer - Distributed tracing for agent execution.

Provides tracing compatible with OpenTelemetry standards.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Any, Iterator


class SpanStatus(str, Enum):
    """Status of a span."""
    UNSET = "unset"
    OK = "ok"
    ERROR = "error"


@dataclass
class SpanContext:
    """Context for a span in a trace."""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    
    @classmethod
    def create_root(cls) -> "SpanContext":
        """Create a root span context."""
        return cls(
            trace_id=str(uuid.uuid4()).replace("-", ""),
            span_id=str(uuid.uuid4())[:16],
        )
    
    def create_child(self) -> "SpanContext":
        """Create a child span context."""
        return SpanContext(
            trace_id=self.trace_id,
            span_id=str(uuid.uuid4())[:16],
            parent_span_id=self.span_id,
        )


@dataclass
class SpanEvent:
    """An event within a span."""
    name: str
    timestamp: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Span:
    """
    A span represents a unit of work in a trace.
    
    Spans can be nested to form a tree of operations.
    """
    name: str
    context: SpanContext
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    status: SpanStatus = SpanStatus.UNSET
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)
    
    @property
    def duration_ms(self) -> Optional[float]:
        """Duration in milliseconds."""
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000
    
    @property
    def is_ended(self) -> bool:
        return self.end_time is not None
    
    def set_attribute(self, key: str, value: Any) -> None:
        """Set a span attribute."""
        self.attributes[key] = value
    
    def add_event(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> None:
        """Add an event to the span."""
        self.events.append(SpanEvent(
            name=name,
            timestamp=time.time(),
            attributes=attributes or {},
        ))
    
    def set_status(self, status: SpanStatus, description: str = "") -> None:
        """Set the span status."""
        self.status = status
        if description:
            self.attributes["status_description"] = description
    
    def end(self, status: Optional[SpanStatus] = None) -> None:
        """End the span."""
        self.end_time = time.time()
        if status:
            self.status = status
        elif self.status == SpanStatus.UNSET:
            self.status = SpanStatus.OK
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for export."""
        return {
            "name": self.name,
            "trace_id": self.context.trace_id,
            "span_id": self.context.span_id,
            "parent_span_id": self.context.parent_span_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status.value,
            "attributes": self.attributes,
            "events": [
                {"name": e.name, "timestamp": e.timestamp, "attributes": e.attributes}
                for e in self.events
            ],
        }


class Tracer:
    """
    Tracer for creating and managing spans.
    
    Provides a simple API for distributed tracing.
    """
    
    def __init__(self, service_name: str = "replix"):
        self.service_name = service_name
        self._spans: list[Span] = []
        self._active_span: Span | None = None
        self._exporters: list[Any] = []
    
    @property
    def current_span(self) -> Optional[Span]:
        """Get the currently active span."""
        return self._active_span
    
    @property
    def current_context(self) -> Optional[SpanContext]:
        """Get the current span context."""
        if self._active_span:
            return self._active_span.context
        return None
    
    def start_span(
        self,
        name: str,
        context: Optional[SpanContext] = None,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Span:
        """
        Start a new span.
        
        Args:
            name: Span name
            context: Parent context (creates child if provided)
            attributes: Initial attributes
        
        Returns:
            The new span
        """
        if context:
            span_context = context.create_child()
        elif self._active_span:
            span_context = self._active_span.context.create_child()
        else:
            span_context = SpanContext.create_root()
        
        span = Span(
            name=name,
            context=span_context,
            attributes={
                "service.name": self.service_name,
                **(attributes or {}),
            },
        )
        
        self._spans.append(span)
        self._active_span = span
        
        return span
    
    def end_span(self, span: Span, status: Optional[SpanStatus] = None) -> None:
        """
        End a span.
        
        Args:
            span: The span to end
            status: Final status
        """
        span.end(status)
        
        # Export if configured
        for exporter in self._exporters:
            try:
                exporter.export([span])
            except Exception:
                pass
        
        # Update active span
        if self._active_span == span:
            # Find parent span
            parent_id = span.context.parent_span_id
            if parent_id:
                for s in reversed(self._spans):
                    if s.context.span_id == parent_id and not s.is_ended:
                        self._active_span = s
                        break
                else:
                    self._active_span = None
            else:
                self._active_span = None
    
    @contextmanager
    def span(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Iterator[Span]:
        """
        Context manager for spans.
        
        Example:
            with tracer.span("operation") as span:
                span.set_attribute("key", "value")
                # do work
        """
        span = self.start_span(name, attributes=attributes)
        try:
            yield span
            self.end_span(span, SpanStatus.OK)
        except Exception as e:
            span.set_attribute("error.type", type(e).__name__)
            span.set_attribute("error.message", str(e))
            self.end_span(span, SpanStatus.ERROR)
            raise
    
    def add_exporter(self, exporter: Any) -> None:
        """Add a span exporter."""
        self._exporters.append(exporter)
    
    def get_trace(self, trace_id: str) -> list[Span]:
        """Get all spans for a trace."""
        return [s for s in self._spans if s.context.trace_id == trace_id]
    
    def get_all_spans(self) -> list[Span]:
        """Get all recorded spans."""
        return self._spans.copy()
    
    def clear(self) -> None:
        """Clear all recorded spans."""
        self._spans.clear()
        self._active_span = None


class ConsoleExporter:
    """Export spans to console for debugging."""
    
    def export(self, spans: list[Span]) -> None:
        """Print spans to console."""
        for span in spans:
            duration = f"{span.duration_ms:.2f}ms" if span.duration_ms else "?"
            print(f"[TRACE] {span.name} ({duration}) - {span.status.value}")
            for key, value in span.attributes.items():
                if not key.startswith("service."):
                    print(f"  {key}: {value}")


class JSONExporter:
    """Export spans to a JSON file."""
    
    def __init__(self, path: str = "traces.json"):
        self.path = path
        self._spans: list[dict[str, Any]] = []
    
    def export(self, spans: list[Span]) -> None:
        """Append spans to JSON file."""
        import json
        
        for span in spans:
            self._spans.append(span.to_dict())
        
        with open(self.path, "w") as f:
            json.dump(self._spans, f, indent=2)
