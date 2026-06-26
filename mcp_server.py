#!/usr/bin/env python3
"""
Replix MCP (Model Context Protocol) Server

Exposes Replix tools via the MCP protocol for integration
with Claude Desktop and other MCP-compatible clients.
"""

import asyncio
import json
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

from replix.tools.registry import ToolRegistry
from replix.tools.executor import ToolExecutor
from replix.tools.contract import tool
from replix.mcp.protocol import (
    MCPRequest,
    MCPResponse,
    MCPError,
    MCPNotification,
)


# Initialize registry and executor
registry = ToolRegistry()
executor = ToolExecutor(registry)


# =============================================================================
# MCP Tools
# =============================================================================

@registry.tool(name="calculate", description="Evaluate a mathematical expression safely")
async def calculate(expression: str) -> str:
    """Calculate a math expression.
    
    Args:
        expression: Mathematical expression like '2 + 2', 'sqrt(16)', '10 * 5'
    """
    import math
    allowed = {
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "log": math.log, "exp": math.exp,
        "pi": math.pi, "e": math.e, "pow": pow, "abs": abs,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


@registry.tool(name="get_time", description="Get current date and time")
async def get_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@registry.tool(name="text_length", description="Count characters and words in text")
async def text_length(text: str) -> str:
    """Get text statistics.
    
    Args:
        text: Text to analyze
    """
    words = len(text.split())
    chars = len(text)
    return f"Characters: {chars}, Words: {words}"


@registry.tool(name="json_validate", description="Check if a string is valid JSON")
async def json_validate(data: str) -> str:
    """Validate JSON string.
    
    Args:
        data: JSON string to validate
    """
    try:
        json.loads(data)
        return "Valid JSON"
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"


@registry.tool(name="echo", description="Echo back the input message")
async def echo(message: str) -> str:
    """Echo a message.
    
    Args:
        message: Message to echo back
    """
    return f"Echo: {message}"


# =============================================================================
# MCP Server Implementation
# =============================================================================

class MCPServer:
    """Simple MCP Server implementation using stdio."""
    
    def __init__(self):
        self.registry = registry
        self.executor = executor
        self.server_info = {
            "name": "replix-mcp-server",
            "version": "0.1.0",
            "description": "Replix MCP Server exposing tools via Model Context Protocol",
        }
    
    async def handle_request(self, request: Dict) -> Dict:
        """Handle an MCP request."""
        method = request.get("method", "")
        params = request.get("params", {})
        req_id = request.get("id")
        
        try:
            if method == "initialize":
                return self._make_response(req_id, {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {},
                    },
                    "serverInfo": self.server_info,
                })
            
            elif method == "initialized":
                # Notification, no response needed
                return None
            
            elif method == "tools/list":
                tools = []
                for name in self.registry.list_names():
                    tool_obj = self.registry.get(name)
                    if tool_obj:
                        schema = tool_obj.to_schema("openai")
                        tools.append({
                            "name": name,
                            "description": tool_obj.description,
                            "inputSchema": schema["function"]["parameters"],
                        })
                return self._make_response(req_id, {"tools": tools})
            
            elif method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments", {})
                
                if not tool_name:
                    return self._make_error(req_id, -32602, "Missing tool name")
                
                result = await self.executor.execute(tool_name, arguments)
                
                if result.is_success:
                    content = [{"type": "text", "text": str(result.output)}]
                else:
                    content = [{"type": "text", "text": f"Error: {result.error}"}]
                
                return self._make_response(req_id, {
                    "content": content,
                    "isError": not result.is_success,
                })
            
            elif method == "ping":
                return self._make_response(req_id, {})
            
            else:
                return self._make_error(req_id, -32601, f"Method not found: {method}")
        
        except Exception as e:
            return self._make_error(req_id, -32603, str(e))
    
    def _make_response(self, req_id: Any, result: Dict) -> Dict:
        """Create a JSON-RPC response."""
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": result,
        }
    
    def _make_error(self, req_id: Any, code: int, message: str) -> Dict:
        """Create a JSON-RPC error response."""
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": code,
                "message": message,
            },
        }
    
    async def run_stdio(self):
        """Run MCP server using stdio transport."""
        print(json.dumps({
            "status": "ready",
            "server": self.server_info,
            "tools": self.registry.list_names(),
        }), file=sys.stderr)
        
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        await asyncio.get_event_loop().connect_read_pipe(lambda: protocol, sys.stdin)
        
        writer_transport, writer_protocol = await asyncio.get_event_loop().connect_write_pipe(
            asyncio.streams.FlowControlMixin, sys.stdout
        )
        writer = asyncio.StreamWriter(writer_transport, writer_protocol, reader, asyncio.get_event_loop())
        
        while True:
            try:
                # Read line from stdin
                line = await reader.readline()
                if not line:
                    break
                
                # Parse JSON-RPC request
                try:
                    request = json.loads(line.decode().strip())
                except json.JSONDecodeError:
                    continue
                
                # Handle request
                response = await self.handle_request(request)
                
                # Send response (if not a notification)
                if response:
                    writer.write((json.dumps(response) + "\n").encode())
                    await writer.drain()
            
            except Exception as e:
                print(f"Error: {e}", file=sys.stderr)
                continue


async def run_test_mode():
    """Run in test mode with sample requests."""
    print("=" * 60)
    print("🔌 REPLIX MCP SERVER - TEST MODE")
    print("=" * 60)
    
    server = MCPServer()
    
    # Test requests
    test_requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "calculate", "arguments": {"expression": "sqrt(144) + 10"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_time", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "echo", "arguments": {"message": "Hello MCP!"}}},
    ]
    
    print("\nRunning test requests...\n")
    
    for req in test_requests:
        print(f"📤 Request: {req['method']}")
        response = await server.handle_request(req)
        print(f"📥 Response: {json.dumps(response, indent=2)}")
        print()
    
    print("=" * 60)
    print("✅ MCP Server test complete!")
    print("=" * 60)


def main():
    """Main entry point."""
    import sys
    
    if "--test" in sys.argv:
        asyncio.run(run_test_mode())
    else:
        print("""
╔══════════════════════════════════════════════════════════════════╗
║                    REPLIX MCP SERVER                             ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  This server implements the Model Context Protocol (MCP)         ║
║  for integration with Claude Desktop and other MCP clients.      ║
║                                                                  ║
║  Usage with Claude Desktop:                                      ║
║    Add to claude_desktop_config.json:                            ║
║    {                                                             ║
║      "mcpServers": {                                             ║
║        "replix": {                                               ║
║          "command": "python",                                    ║
║          "args": ["/path/to/mcp_server.py"]                      ║
║        }                                                         ║
║      }                                                           ║
║    }                                                             ║
║                                                                  ║
║  Run with --test flag to verify server functionality             ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
""")
        print(f"Available tools: {registry.list_names()}")
        print("\nStarting MCP server on stdio...")
        
        try:
            asyncio.run(MCPServer().run_stdio())
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
