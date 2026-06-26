"""
Core exceptions for the Replix framework.

Provides typed, hierarchical exceptions for precise error handling.
"""

from __future__ import annotations

from typing import Optional, Any


class ReplixError(Exception):
    """Base exception for all Replix errors."""
    
    def __init__(self, message: str, details: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


# =============================================================================
# Provider Errors
# =============================================================================

class ProviderError(ReplixError):
    """Base exception for provider-related errors."""
    pass


class ProviderNotFoundError(ProviderError):
    """Raised when a requested provider is not registered."""
    
    def __init__(self, provider_type: str, provider_name: str):
        super().__init__(
            f"Provider '{provider_name}' of type '{provider_type}' not found",
            {"provider_type": provider_type, "provider_name": provider_name}
        )


class ProviderConfigError(ProviderError):
    """Raised when provider configuration is invalid."""
    pass


class ProviderConnectionError(ProviderError):
    """Raised when connection to a provider fails."""
    pass


# =============================================================================
# LLM Errors
# =============================================================================

class LLMError(ReplixError):
    """Base exception for LLM-related errors."""
    pass


class LLMRateLimitError(LLMError):
    """Raised when LLM rate limit is exceeded."""
    
    def __init__(self, retry_after: Optional[float] = None):
        super().__init__(
            "Rate limit exceeded",
            {"retry_after": retry_after}
        )
        self.retry_after = retry_after


class LLMContextLengthError(LLMError):
    """Raised when context length is exceeded."""
    
    def __init__(self, max_tokens: int, used_tokens: int):
        super().__init__(
            f"Context length exceeded: {used_tokens} > {max_tokens}",
            {"max_tokens": max_tokens, "used_tokens": used_tokens}
        )


class LLMContentFilterError(LLMError):
    """Raised when content is filtered by the LLM provider."""
    pass


class LLMResponseError(LLMError):
    """Raised when LLM response is invalid or unparseable."""
    pass


# =============================================================================
# Tool Errors
# =============================================================================

class ToolError(ReplixError):
    """Base exception for tool-related errors."""
    pass


class ToolNotFoundError(ToolError):
    """Raised when a requested tool is not registered."""
    
    def __init__(self, tool_name: str):
        super().__init__(
            f"Tool '{tool_name}' not found",
            {"tool_name": tool_name}
        )


class ToolValidationError(ToolError):
    """Raised when tool input/output validation fails."""
    
    def __init__(self, tool_name: str, validation_errors: list[str]):
        super().__init__(
            f"Validation failed for tool '{tool_name}': {validation_errors}",
            {"tool_name": tool_name, "validation_errors": validation_errors}
        )


class ToolExecutionError(ToolError):
    """Raised when tool execution fails."""
    
    def __init__(self, tool_name: str, original_error: Exception):
        super().__init__(
            f"Tool '{tool_name}' execution failed: {original_error}",
            {"tool_name": tool_name, "original_error": str(original_error)}
        )
        self.original_error = original_error


class ToolTimeoutError(ToolError):
    """Raised when tool execution times out."""
    
    def __init__(self, tool_name: str, timeout_seconds: float):
        super().__init__(
            f"Tool '{tool_name}' timed out after {timeout_seconds}s",
            {"tool_name": tool_name, "timeout_seconds": timeout_seconds}
        )


class ToolPermissionError(ToolError):
    """Raised when tool access is denied by policy."""
    
    def __init__(self, tool_name: str, required_capability: str):
        super().__init__(
            f"Access denied for tool '{tool_name}': requires '{required_capability}'",
            {"tool_name": tool_name, "required_capability": required_capability}
        )


# =============================================================================
# Memory Errors
# =============================================================================

class MemoryError(ReplixError):
    """Base exception for memory-related errors."""
    pass


class MemoryConnectionError(MemoryError):
    """Raised when connection to memory store fails."""
    pass


class MemoryKeyError(MemoryError):
    """Raised when a memory key is not found."""
    
    def __init__(self, key: str):
        super().__init__(
            f"Memory key '{key}' not found",
            {"key": key}
        )


# =============================================================================
# Policy Errors
# =============================================================================

class PolicyError(ReplixError):
    """Base exception for policy-related errors."""
    pass


class BudgetExceededError(PolicyError):
    """Raised when execution budget is exceeded."""
    
    def __init__(self, budget_type: str, limit: float, used: float):
        super().__init__(
            f"Budget exceeded for {budget_type}: {used} > {limit}",
            {"budget_type": budget_type, "limit": limit, "used": used}
        )


class CapabilityDeniedError(PolicyError):
    """Raised when a required capability is not granted."""
    
    def __init__(self, capability: str):
        super().__init__(
            f"Capability '{capability}' not granted",
            {"capability": capability}
        )


class CircuitBreakerOpenError(PolicyError):
    """Raised when circuit breaker is open."""
    
    def __init__(self, resource: str, reset_at: Optional[float] = None):
        super().__init__(
            f"Circuit breaker open for '{resource}'",
            {"resource": resource, "reset_at": reset_at}
        )


# =============================================================================
# Runtime Errors
# =============================================================================

class RuntimeError(ReplixError):
    """Base exception for runtime errors."""
    pass


class StepError(RuntimeError):
    """Raised when a step execution fails."""
    
    def __init__(self, step_number: int, original_error: Exception):
        super().__init__(
            f"Step {step_number} failed: {original_error}",
            {"step_number": step_number, "original_error": str(original_error)}
        )
        self.original_error = original_error


class MaxStepsExceededError(RuntimeError):
    """Raised when maximum step count is exceeded."""
    
    def __init__(self, max_steps: int):
        super().__init__(
            f"Maximum steps exceeded: {max_steps}",
            {"max_steps": max_steps}
        )


# =============================================================================
# Ledger Errors
# =============================================================================

class LedgerError(ReplixError):
    """Base exception for ledger-related errors."""
    pass


class LedgerWriteError(LedgerError):
    """Raised when writing to ledger fails."""
    pass


class LedgerReadError(LedgerError):
    """Raised when reading from ledger fails."""
    pass


class RunNotFoundError(LedgerError):
    """Raised when a run is not found in the ledger."""
    
    def __init__(self, run_id: str):
        super().__init__(
            f"Run '{run_id}' not found",
            {"run_id": run_id}
        )


# =============================================================================
# MCP Errors
# =============================================================================

class MCPError(ReplixError):
    """Base exception for MCP-related errors."""
    pass


class MCPConnectionError(MCPError):
    """Raised when MCP connection fails."""
    pass


class MCPProtocolError(MCPError):
    """Raised when MCP protocol error occurs."""
    pass
