"""
Permission Manager - capability-based access control.

Manages what tools and resources agents can access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any

from replix.core.primitives import Effect, ExecutionContext


class Permission(str, Enum):
    """Built-in permission types."""
    # Tool permissions
    TOOLS_ALL = "tools:*"
    TOOLS_READ = "tools:read"
    TOOLS_WRITE = "tools:write"
    TOOLS_EXECUTE = "tools:execute"
    
    # LLM permissions
    LLM_ALL = "llm:*"
    LLM_CHAT = "llm:chat"
    LLM_STRUCTURED = "llm:structured"
    
    # Memory permissions
    MEMORY_ALL = "memory:*"
    MEMORY_READ = "memory:read"
    MEMORY_WRITE = "memory:write"
    MEMORY_DELETE = "memory:delete"
    
    # External permissions
    NETWORK_ALL = "network:*"
    NETWORK_HTTP = "network:http"
    NETWORK_WEBSOCKET = "network:websocket"
    
    # Filesystem permissions
    FILESYSTEM_ALL = "filesystem:*"
    FILESYSTEM_READ = "filesystem:read"
    FILESYSTEM_WRITE = "filesystem:write"
    
    # Admin permissions
    ADMIN_ALL = "admin:*"


@dataclass
class PermissionCheckResult:
    """Result of a permission check."""
    allowed: bool
    violations: list[str] = field(default_factory=list)
    granted: list[str] = field(default_factory=list)


@dataclass
class PermissionPolicy:
    """A permission policy for a context."""
    name: str
    granted: set[str] = field(default_factory=set)
    denied: set[str] = field(default_factory=set)
    
    def allows(self, permission: str) -> bool:
        """Check if permission is allowed."""
        # Explicit deny takes precedence
        if permission in self.denied:
            return False
        
        # Check for wildcard denials
        for denied in self.denied:
            if denied.endswith(":*"):
                prefix = denied[:-1]
                if permission.startswith(prefix):
                    return False
        
        # Check for explicit grant
        if permission in self.granted:
            return True
        
        # Check for wildcard grants
        for granted in self.granted:
            if granted == "*":
                return True
            if granted.endswith(":*"):
                prefix = granted[:-1]
                if permission.startswith(prefix):
                    return True
        
        return False


class PermissionManager:
    """
    Manages permissions for agent execution.
    
    Supports:
    - Capability-based access control
    - Policy inheritance
    - Dynamic permission grants
    """
    
    def __init__(self):
        self._policies: dict[str, PermissionPolicy] = {}
        self._default_policy: PermissionPolicy = PermissionPolicy(
            name="default",
            granted={
                Permission.LLM_CHAT.value,
                Permission.TOOLS_READ.value,
            },
        )
        
        # Effect type to required permission mapping
        self._effect_permissions: dict[str, str] = {
            "llm": Permission.LLM_CHAT.value,
            "tool": Permission.TOOLS_EXECUTE.value,
            "memory": Permission.MEMORY_READ.value,
            "human": Permission.TOOLS_READ.value,
            "emit": Permission.TOOLS_READ.value,
        }
    
    def add_policy(self, policy: PermissionPolicy) -> None:
        """Add a permission policy."""
        self._policies[policy.name] = policy
    
    def get_policy(self, name: str) -> Optional[PermissionPolicy]:
        """Get a policy by name."""
        return self._policies.get(name)
    
    def set_default_policy(self, policy: PermissionPolicy) -> None:
        """Set the default policy."""
        self._default_policy = policy
    
    def check_permission(
        self,
        permission: str,
        policy_names: Optional[list[str]] = None,
    ) -> PermissionCheckResult:
        """
        Check if a permission is granted.
        
        Args:
            permission: The permission to check
            policy_names: Policies to evaluate (uses default if None)
        
        Returns:
            PermissionCheckResult
        """
        result = PermissionCheckResult(allowed=False)
        
        # Get policies to check
        policies = []
        if policy_names:
            for name in policy_names:
                policy = self._policies.get(name)
                if policy:
                    policies.append(policy)
        else:
            policies.append(self._default_policy)
        
        # Check each policy
        for policy in policies:
            if policy.allows(permission):
                result.allowed = True
                result.granted.append(f"{policy.name}:{permission}")
            else:
                result.violations.append(
                    f"Permission '{permission}' not granted by policy '{policy.name}'"
                )
        
        # Any policy granting is sufficient
        if result.granted:
            result.allowed = True
            result.violations.clear()
        
        return result
    
    async def check_effect(
        self,
        effect: Effect,
        context: ExecutionContext,
    ) -> PermissionCheckResult:
        """
        Check if an effect is allowed.
        
        Args:
            effect: The effect to check
            context: Execution context with capabilities
        
        Returns:
            PermissionCheckResult
        """
        result = PermissionCheckResult(allowed=True)
        
        # Get required permission for effect type
        effect_type = effect.effect_type.value
        required = self._effect_permissions.get(effect_type)
        
        if required is None:
            # Unknown effect type - allow by default
            return result
        
        # Check context capabilities first
        if context.capabilities:
            if "*" in context.capabilities:
                result.allowed = True
                result.granted.append(f"context:*")
                return result
            
            if required in context.capabilities:
                result.allowed = True
                result.granted.append(f"context:{required}")
                return result
        
        # Check default policy
        if self._default_policy.allows(required):
            result.allowed = True
            result.granted.append(f"default:{required}")
        else:
            result.allowed = False
            result.violations.append(
                f"Effect type '{effect_type}' requires permission '{required}'"
            )
        
        return result
    
    def grant(
        self,
        policy_name: str,
        permissions: list[str],
    ) -> None:
        """Grant permissions to a policy."""
        policy = self._policies.get(policy_name)
        if policy is None:
            policy = PermissionPolicy(name=policy_name)
            self._policies[policy_name] = policy
        
        policy.granted.update(permissions)
    
    def revoke(
        self,
        policy_name: str,
        permissions: list[str],
    ) -> None:
        """Revoke permissions from a policy."""
        policy = self._policies.get(policy_name)
        if policy:
            policy.granted -= set(permissions)
            policy.denied.update(permissions)


# Convenience functions
def create_full_access_policy(name: str = "full_access") -> PermissionPolicy:
    """Create a policy with full access."""
    return PermissionPolicy(name=name, granted={"*"})


def create_readonly_policy(name: str = "readonly") -> PermissionPolicy:
    """Create a read-only policy."""
    return PermissionPolicy(
        name=name,
        granted={
            Permission.TOOLS_READ.value,
            Permission.MEMORY_READ.value,
            Permission.LLM_CHAT.value,
        },
        denied={
            Permission.TOOLS_WRITE.value,
            Permission.MEMORY_WRITE.value,
            Permission.MEMORY_DELETE.value,
            Permission.FILESYSTEM_WRITE.value,
        },
    )
