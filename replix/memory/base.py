"""
Memory Interface.

Defines the interface for conversation memory persistence.
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional
from datetime import datetime
from pydantic import BaseModel

class Conversation(BaseModel):
    """A conversation metadata object."""
    id: str
    title: str
    created_at: str
    updated_at: str
    model: str
    system_prompt: str
    metadata: dict[str, Any] = {}

class Message(BaseModel):
    """A persistent message object."""
    id: Optional[int] = None
    conversation_id: str
    role: str
    content: str
    tool_calls: int = 0
    created_at: str
    metadata: dict[str, Any] = {}

class ConversationMemory(ABC):
    """
    Abstract base class for conversation memory persistence.
    """
    
    @abstractmethod
    def create_conversation(self, model: str, system_prompt: str, title: str = "New Conversation") -> str:
        """Create a new conversation and return its ID."""
        pass
        
    @abstractmethod
    def add_message(self, conversation_id: str, role: str, content: str, tool_calls: int = 0) -> None:
        """Add a message to a conversation."""
        pass
        
    @abstractmethod
    def get_messages(self, conversation_id: str) -> List[dict[str, Any]]:
        """Get all messages for a conversation as dicts."""
        pass
        
    @abstractmethod
    def list_conversations(self, limit: int = 20) -> List[Conversation]:
        """List recent conversations."""
        pass
        
    @abstractmethod
    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Get conversation metadata."""
        pass
        
    @abstractmethod
    def update_conversation(self, conversation_id: str, **kwargs) -> None:
        """Update conversation metadata."""
        pass

    # Optional: Log events
    def add_event(self, conversation_id: str, event_type: str, data: dict) -> None:
        """Log an event for the conversation."""
        pass

    def get_events(self, conversation_id: str) -> List[dict[str, Any]]:
        """Get events for a conversation."""
        return []
