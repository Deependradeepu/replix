"""
Test script for Replix with MegaLLM provider.

Uses the OpenAI-compatible API with custom base URL.
"""

import asyncio
import os

# Set environment variables for MegaLLM
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["OPENAI_BASE_URL"] = "https://ai.megallm.io/v1"

from replix import Agent, tool


async def main():
    """Run all tests with a single agent."""
    print("\n🚀 Replix Framework - MegaLLM Integration Test")
    print("=" * 60)
    print("Model: deepseek-ai/deepseek-v3.1-terminus")
    print("Base URL: https://ai.megallm.io/v1")
    print("=" * 60)
    print()
    
    # Create agent with tools
    agent = Agent(
        name="megallm-test",
        llm_provider="openai",
        llm_model="deepseek-ai/deepseek-v3.1-terminus",
        llm_temperature=0.7,
        system_prompt="You are a helpful AI assistant. Be concise.",
    )
    
    # Define tools
    @agent.tool
    async def calculate(expression: str) -> str:
        """Evaluate a math expression.
        
        Args:
            expression: A mathematical expression like '2 + 2' or '10 * 5'
        
        Returns:
            The result as a string
        """
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return f"The result of {expression} is {result}"
        except Exception as e:
            return f"Error: {e}"
    
    @agent.tool
    async def get_current_time() -> str:
        """Get the current date and time."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        async with agent:
            # Test 1: Basic Chat
            print("=" * 60)
            print("Test 1: Basic Chat")
            print("=" * 60)
            response = await agent.run("What is 2 + 2? Reply in one sentence.")
            print(f"Response: {response}")
            print()
            
            # Clear for next test
            agent.clear_history()
            
            # Test 2: Tool Calling
            print("=" * 60)
            print("Test 2: Tool Calling")
            print("=" * 60)
            response = await agent.run("Use the calculate tool to compute 123 * 456")
            print(f"Response: {response}")
            print()
            
            # Clear for next test
            agent.clear_history()
            
            # Test 3: Streaming
            print("=" * 60)
            print("Test 3: Streaming Response")
            print("=" * 60)
            print("Streaming: ", end="", flush=True)
            async for chunk in agent.stream("Write a haiku about coding."):
                print(chunk, end="", flush=True)
            print("\n")
            
            # Clear for next test
            agent.clear_history()
            
            # Test 4: Multi-turn Conversation
            print("=" * 60)
            print("Test 4: Multi-turn Conversation")
            print("=" * 60)
            r1 = await agent.run("My name is Alice.")
            print(f"Turn 1: {r1}")
            r2 = await agent.run("What is my name?")
            print(f"Turn 2: {r2}")
            print(f"History: {len(agent.get_history())} messages")
            print()
            
        print("=" * 60)
        print("✅ All tests completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
