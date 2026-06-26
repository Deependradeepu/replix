"""
Tests for LLM providers - using Mock provider.
"""

import pytest
import asyncio

from replix.providers.llm.base import (
    LLMConfig,
    LLMMessage,
    LLMResponse,
    ToolCall,
    ToolSchema,
    ToolParameter,
    MessageRole,
    Usage,
)
from replix.providers.llm.mock import MockProvider, RecordingProvider
from replix.providers.llm.registry import LLMProviderRegistry, get_llm_provider


class TestLLMMessage:
    """Tests for LLMMessage."""
    
    def test_system_message(self):
        """Test creating system message."""
        msg = LLMMessage.system("You are helpful.")
        
        assert msg.role == MessageRole.SYSTEM
        assert msg.content == "You are helpful."
    
    def test_user_message(self):
        """Test creating user message."""
        msg = LLMMessage.user("Hello")
        
        assert msg.role == MessageRole.USER
        assert msg.content == "Hello"
    
    def test_assistant_message(self):
        """Test creating assistant message."""
        msg = LLMMessage.assistant("Hi there!")
        
        assert msg.role == MessageRole.ASSISTANT
        assert msg.content == "Hi there!"
    
    def test_tool_result(self):
        """Test creating tool result message."""
        msg = LLMMessage.tool_result("call_123", "Result data")
        
        assert msg.role == MessageRole.TOOL
        assert msg.tool_call_id == "call_123"


class TestToolCall:
    """Tests for ToolCall."""
    
    def test_from_openai(self):
        """Test creating from OpenAI format."""
        openai_call = {
            "id": "call_abc",
            "function": {
                "name": "search",
                "arguments": '{"query": "test"}',
            },
        }
        
        call = ToolCall.from_openai(openai_call)
        
        assert call.id == "call_abc"
        assert call.name == "search"
        assert call.arguments == {"query": "test"}


class TestToolSchema:
    """Tests for ToolSchema."""
    
    def test_to_openai_format(self):
        """Test converting to OpenAI format."""
        schema = ToolSchema(
            name="search",
            description="Search for information",
            parameters=[
                ToolParameter(name="query", type="string", description="Search query"),
                ToolParameter(name="limit", type="integer", required=False, default=10),
            ],
        )
        
        openai_format = schema.to_openai_format()
        
        assert openai_format["type"] == "function"
        assert openai_format["function"]["name"] == "search"
        assert "query" in openai_format["function"]["parameters"]["required"]
        assert "limit" not in openai_format["function"]["parameters"]["required"]
    
    def test_to_anthropic_format(self):
        """Test converting to Anthropic format."""
        schema = ToolSchema(
            name="calculate",
            description="Perform calculation",
            parameters=[
                ToolParameter(name="expression", type="string"),
            ],
        )
        
        anthropic_format = schema.to_anthropic_format()
        
        assert anthropic_format["name"] == "calculate"
        assert "input_schema" in anthropic_format


class TestMockProvider:
    """Tests for MockProvider."""
    
    @pytest.fixture
    def provider(self):
        """Create mock provider."""
        config = LLMConfig(
            provider="mock",
            model="mock-model",
        )
        return MockProvider(config)
    
    @pytest.mark.asyncio
    async def test_default_response(self, provider):
        """Test default response when no mock set."""
        await provider.initialize()
        
        messages = [LLMMessage.user("Hi")]
        response = await provider.complete(messages)
        
        assert response.content == "Mock response"
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_sequential_responses(self, provider):
        """Test sequential responses."""
        provider.set_responses(["First", "Second", "Third"])
        await provider.initialize()
        
        messages = [LLMMessage.user("Test")]
        
        r1 = await provider.complete(messages)
        r2 = await provider.complete(messages)
        r3 = await provider.complete(messages)
        
        assert r1.content == "First"
        assert r2.content == "Second"
        assert r3.content == "Third"
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_add_response(self, provider):
        """Test adding responses."""
        provider.add_response("Hello")
        provider.add_response("World")
        await provider.initialize()
        
        messages = [LLMMessage.user("Test")]
        
        r1 = await provider.complete(messages)
        r2 = await provider.complete(messages)
        
        assert r1.content == "Hello"
        assert r2.content == "World"
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_call_history(self, provider):
        """Test that calls are recorded."""
        provider.add_response("Response 1")
        provider.add_response("Response 2")
        await provider.initialize()
        
        await provider.complete([LLMMessage.user("Call 1")])
        await provider.complete([LLMMessage.user("Call 2")])
        
        history = provider.call_history
        
        assert len(history) == 2
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_streaming(self, provider):
        """Test streaming response."""
        provider.add_response("Hello streaming world")
        await provider.initialize()
        
        messages = [LLMMessage.user("Test")]
        chunks = []
        
        async for chunk in provider.stream(messages):
            if chunk.delta:
                chunks.append(chunk.delta)
        
        full_response = "".join(chunks)
        assert "Hello" in full_response
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_simulated_latency(self, provider):
        """Test simulated latency."""
        provider.add_response("Response")
        provider.set_latency(100)  # 100ms
        await provider.initialize()
        
        messages = [LLMMessage.user("Test")]
        
        start = asyncio.get_event_loop().time()
        await provider.complete(messages)
        elapsed = asyncio.get_event_loop().time() - start
        
        assert elapsed >= 0.1
        
        await provider.shutdown()


class TestLLMProviderRegistry:
    """Tests for LLMProviderRegistry."""
    
    def setup_method(self):
        """Reset registry."""
        LLMProviderRegistry.reset()
    
    def test_list_providers(self):
        """Test listing available providers."""
        providers = LLMProviderRegistry.list_providers()
        
        assert "openai" in providers
        assert "anthropic" in providers
        assert "mock" in providers
    
    def test_get_provider_class(self):
        """Test getting provider class."""
        cls = LLMProviderRegistry.get_provider_class("mock")
        
        assert cls is not None
        assert cls.__name__ == "MockProvider"
    
    @pytest.mark.asyncio
    async def test_create_provider(self):
        """Test creating provider instance."""
        registry = LLMProviderRegistry.get_instance()
        
        config = LLMConfig(provider="mock", model="test")
        provider = await registry.create(config)
        
        assert provider is not None
        assert provider.name == "mock"
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_convenience_function(self):
        """Test get_llm_provider convenience function."""
        config = LLMConfig(provider="mock", model="test")
        provider = await get_llm_provider(config)
        
        assert provider is not None
        
        await LLMProviderRegistry.get_instance().shutdown_all()


class TestRecordingProvider:
    """Tests for RecordingProvider."""
    
    @pytest.mark.asyncio
    async def test_record_and_replay(self):
        """Test recording and replaying."""
        # Create mock base provider
        mock_config = LLMConfig(provider="mock", model="test")
        mock_provider = MockProvider(mock_config)
        mock_provider.add_response("Recorded response")
        await mock_provider.initialize()
        
        # Wrap with recording
        recording_config = LLMConfig(provider="recording", model="test")
        recorder = RecordingProvider(recording_config, mock_provider)
        await recorder.initialize()
        
        # Make a call
        messages = [LLMMessage.user("Test")]
        response = await recorder.complete(messages)
        
        assert response.content == "Recorded response"
        
        # Check recording
        recordings = recorder.recordings
        assert len(recordings) == 1
        
        await recorder.shutdown()
