"""
Network Resilience Utilities

Provides retry, backoff, timeout, and circuit breaker decorators
for network calls like LLM API requests.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Optional, Type, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_retries: int = 3
    base_delay: float = 0.5  # seconds - faster retries
    max_delay: float = 30.0  # seconds - cap retry delay
    exponential_base: float = 2.0
    jitter: bool = True  # Add randomness to prevent thundering herd
    jitter_factor: float = 0.1  # 10% jitter
    
    # Retryable exceptions - include httpx network errors
    retry_exceptions: tuple = (
        ConnectionError,
        TimeoutError,
        asyncio.TimeoutError,
        OSError,  # Includes network-related OS errors
    )
    
    # HTTP status codes to retry
    retry_status_codes: tuple = (429, 500, 502, 503, 504)


@dataclass
class CircuitConfig:
    """Configuration for circuit breaker."""
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout_seconds: float = 30.0
    half_open_max_calls: int = 1


class CircuitState(str, Enum):
    """Circuit breaker states."""
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# =============================================================================
# Retry Logic
# =============================================================================

def calculate_backoff(
    attempt: int,
    config: RetryConfig,
) -> float:
    """Calculate backoff delay with exponential backoff and jitter."""
    delay = min(
        config.base_delay * (config.exponential_base ** attempt),
        config.max_delay,
    )
    
    if config.jitter:
        jitter = delay * config.jitter_factor * random.random()
        delay = delay + jitter
    
    return delay


def is_retryable_exception(
    exception: Exception,
    config: RetryConfig,
) -> bool:
    """Check if an exception is retryable."""
    # Check exception type
    if isinstance(exception, config.retry_exceptions):
        return True
    
    # Check for HTTP status codes in various exception formats
    if hasattr(exception, 'status_code'):
        return exception.status_code in config.retry_status_codes
    
    if hasattr(exception, 'response'):
        response = exception.response
        if hasattr(response, 'status_code'):
            return response.status_code in config.retry_status_codes
    
    # Check error message for common retryable patterns
    error_msg = str(exception).lower()
    retryable_patterns = [
        "connection error",
        "connect error",
        "connection refused",
        "connection reset",
        "connection closed",
        "connecterror",
        "timeout",
        "rate limit",
        "too many requests",
        "service unavailable",
        "bad gateway",
        "gateway timeout",
        "internal server error",
        "temporarily unavailable",
        "apiconnectionerror",
        "remotedisconnected",
        "remoteprotocolerror",
        "network is unreachable",
    ]
    
    return any(pattern in error_msg for pattern in retryable_patterns)


async def retry_async(
    func: Callable[..., T],
    config: Optional[RetryConfig] = None,
    on_retry: Optional[Callable[[int, Exception, float], None]] = None,
) -> Callable[..., T]:
    """
    Decorator for async functions with retry logic.
    
    Example:
        @retry_async(config=RetryConfig(max_retries=3))
        async def call_api():
            ...
    """
    if config is None:
        config = RetryConfig()
    
    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> T:
        last_exception: Optional[Exception] = None
        
        for attempt in range(config.max_retries + 1):
            try:
                return await func(*args, **kwargs)
            
            except Exception as e:
                last_exception = e
                
                if not is_retryable_exception(e, config):
                    logger.debug(f"Non-retryable exception: {type(e).__name__}: {e}")
                    raise
                
                if attempt >= config.max_retries:
                    logger.warning(
                        f"Max retries ({config.max_retries}) exceeded for {func.__name__}"
                    )
                    raise
                
                delay = calculate_backoff(attempt, config)
                
                logger.info(
                    f"Retry {attempt + 1}/{config.max_retries} for {func.__name__} "
                    f"after {delay:.2f}s due to: {type(e).__name__}: {e}"
                )
                
                if on_retry:
                    on_retry(attempt + 1, e, delay)
                
                await asyncio.sleep(delay)
        
        # Should never reach here
        if last_exception:
            raise last_exception
        raise RuntimeError("Unexpected retry loop exit")
    
    return wrapper


def with_retry(
    config: Optional[RetryConfig] = None,
    on_retry: Optional[Callable[[int, Exception, float], None]] = None,
):
    """
    Decorator factory for adding retry to async functions.
    
    Example:
        @with_retry(config=RetryConfig(max_retries=5))
        async def call_llm():
            ...
    """
    if config is None:
        config = RetryConfig()
    
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exception: Optional[Exception] = None
            
            for attempt in range(config.max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                
                except Exception as e:
                    last_exception = e
                    
                    if not is_retryable_exception(e, config):
                        raise
                    
                    if attempt >= config.max_retries:
                        raise
                    
                    delay = calculate_backoff(attempt, config)
                    
                    if on_retry:
                        on_retry(attempt + 1, e, delay)
                    
                    await asyncio.sleep(delay)
            
            if last_exception:
                raise last_exception
            raise RuntimeError("Unexpected retry loop exit")
        
        return wrapper
    return decorator


# =============================================================================
# Timeout Wrapper
# =============================================================================

def with_timeout(timeout_seconds: float):
    """
    Decorator for adding timeout to async functions.
    
    Example:
        @with_timeout(30.0)
        async def slow_operation():
            ...
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            return await asyncio.wait_for(
                func(*args, **kwargs),
                timeout=timeout_seconds,
            )
        return wrapper
    return decorator


# =============================================================================
# Circuit Breaker
# =============================================================================

class NetworkCircuitBreaker:
    """
    Circuit breaker for network calls.
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Too many failures, requests fail immediately
    - HALF_OPEN: Testing if service is recovered
    """
    
    def __init__(self, name: str, config: Optional[CircuitConfig] = None):
        self.name = name
        self.config = config or CircuitConfig()
        
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: datetime | None = None
        self._half_open_calls = 0
    
    @property
    def state(self) -> CircuitState:
        """Get current state, with automatic transition from OPEN to HALF_OPEN."""
        if self._state == CircuitState.OPEN:
            if self._should_try_recovery():
                self._state = CircuitState.HALF_OPEN
                self._half_open_calls = 0
        return self._state
    
    def _should_try_recovery(self) -> bool:
        """Check if enough time has passed to try recovery."""
        if self._last_failure_time is None:
            return True
        
        elapsed = datetime.now(timezone.utc) - self._last_failure_time
        return elapsed.total_seconds() >= self.config.timeout_seconds
    
    def can_execute(self) -> bool:
        """Check if a request can be made."""
        state = self.state
        
        if state == CircuitState.CLOSED:
            return True
        
        if state == CircuitState.HALF_OPEN:
            return self._half_open_calls < self.config.half_open_max_calls
        
        return False
    
    def record_success(self) -> None:
        """Record a successful request."""
        if self._state == CircuitState.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.config.success_threshold:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                self._success_count = 0
        else:
            self._failure_count = max(0, self._failure_count - 1)
    
    def record_failure(self) -> None:
        """Record a failed request."""
        self._failure_count += 1
        self._last_failure_time = datetime.now(timezone.utc)
        
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._success_count = 0
        elif self._failure_count >= self.config.failure_threshold:
            self._state = CircuitState.OPEN
    
    def execute_with_circuit(
        self,
    ) -> "CircuitBreakerContext":
        """Context manager for executing with circuit breaker."""
        return CircuitBreakerContext(self)


class CircuitBreakerContext:
    """Context manager for circuit breaker."""
    
    def __init__(self, breaker: NetworkCircuitBreaker):
        self.breaker = breaker
    
    def __enter__(self):
        if not self.breaker.can_execute():
            raise CircuitOpenError(self.breaker.name, self.breaker.config.timeout_seconds)
        
        if self.breaker.state == CircuitState.HALF_OPEN:
            self.breaker._half_open_calls += 1
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.breaker.record_success()
        else:
            self.breaker.record_failure()
        return False


class CircuitOpenError(Exception):
    """Raised when circuit is open."""
    
    def __init__(self, name: str, retry_after: float):
        self.name = name
        self.retry_after = retry_after
        super().__init__(
            f"Circuit '{name}' is open. Retry after {retry_after}s"
        )


# =============================================================================
# Combined Resilient Call
# =============================================================================

async def resilient_call(
    func: Callable[..., T],
    *args: Any,
    retry_config: Optional[RetryConfig] = None,
    timeout_seconds: Optional[float] = None,
    circuit_breaker: Optional[NetworkCircuitBreaker] = None,
    **kwargs: Any,
) -> T:
    """
    Execute a function with full resilience:
    - Circuit breaker
    - Retry with exponential backoff
    - Timeout
    
    Example:
        result = await resilient_call(
            call_api,
            query="hello",
            retry_config=RetryConfig(max_retries=3),
            timeout_seconds=30.0,
            circuit_breaker=breaker,
        )
    """
    retry_config = retry_config or RetryConfig()
    
    # Check circuit breaker
    if circuit_breaker and not circuit_breaker.can_execute():
        raise CircuitOpenError(
            circuit_breaker.name,
            circuit_breaker.config.timeout_seconds,
        )
    
    last_exception: Optional[Exception] = None
    
    for attempt in range(retry_config.max_retries + 1):
        try:
            # Apply timeout
            if timeout_seconds:
                result = await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=timeout_seconds,
                )
            else:
                result = await func(*args, **kwargs)
            
            # Record success
            if circuit_breaker:
                circuit_breaker.record_success()
            
            return result
        
        except Exception as e:
            last_exception = e
            
            # Record failure
            if circuit_breaker:
                circuit_breaker.record_failure()
            
            # Check if retryable
            if not is_retryable_exception(e, retry_config):
                raise
            
            if attempt >= retry_config.max_retries:
                raise
            
            delay = calculate_backoff(attempt, retry_config)
            
            logger.info(
                f"Retry {attempt + 1}/{retry_config.max_retries} "
                f"after {delay:.2f}s due to: {type(e).__name__}"
            )
            
            await asyncio.sleep(delay)
    
    if last_exception:
        raise last_exception
    raise RuntimeError("Unexpected retry loop exit")


# =============================================================================
# LLM Call with Resilience
# =============================================================================

async def llm_call_with_resilience(
    llm_provider,
    messages: list,
    tools: Optional[list] = None,
    max_retries: int = 3,
    timeout_seconds: float = 60.0,
    **kwargs,
):
    """
    Execute LLM call with full network resilience.
    
    Includes:
    - 3 retries with exponential backoff
    - 60 second timeout
    - Jitter to prevent thundering herd
    """
    config = RetryConfig(
        max_retries=max_retries,
        base_delay=1.0,
        max_delay=30.0,
    )
    
    return await resilient_call(
        llm_provider.complete,
        messages,
        tools=tools,
        retry_config=config,
        timeout_seconds=timeout_seconds,
        **kwargs,
    )


async def llm_stream_with_resilience(
    llm_provider,
    messages: list,
    tools: Optional[list] = None,
    max_retries: int = 3,
    timeout_seconds: float = 120.0,
    **kwargs,
):
    """
    Execute LLM streaming call with resilience.
    
    Note: Retry applies only to initial connection,
    not mid-stream failures.
    """
    config = RetryConfig(
        max_retries=max_retries,
        base_delay=1.0,
        max_delay=30.0,
    )
    
    return await resilient_call(
        llm_provider.stream,
        messages,
        tools=tools,
        retry_config=config,
        timeout_seconds=timeout_seconds,
        **kwargs,
    )
