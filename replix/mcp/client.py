"""
MCP Client - Connect to external MCP servers.

Discovers and uses tools from other MCP-compatible services.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from dataclasses import dataclass, field
from typing import Optional, Any, AsyncIterator

from replix.mcp.protocol import (
    ErrorCode,
    InitializeResult,
    MCPRequest,
    MCPResponse,
    ToolCallParams,
    ToolInfo,
    create_request,
)
from replix.tools.contract import Tool, ToolMetadata, ToolParameter


@dataclass
class MCPServerConfig:
    """Configuration for connecting to an MCP server."""
    name: str
    command: list[str]  # Command to start the server
    env: dict[str, str] = field(default_factory=dict)
    working_dir: Optional[str] = None
    timeout: float = 30.0


class MCPClient:
    """
    MCP Client for connecting to external MCP servers.
    
    Discovers tools from MCP servers and makes them available
    to the Replix agent.
    """
    
    def __init__(self, config: MCPServerConfig):
        self.config = config
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._request_id = 0
        self._pending: dict[str | int, asyncio.Future[MCPResponse]] = {}
        self._initialized = False
        self._server_info: InitializeResult | None = None
        self._tools: dict[str, ToolInfo] = {}
    
    @property
    def name(self) -> str:
        return self.config.name
    
    @property
    def is_connected(self) -> bool:
        return self._process is not None and self._process.poll() is None
    
    async def connect(self) -> None:
        """Connect to the MCP server."""
        import os
        
        env = os.environ.copy()
        env.update(self.config.env)
        
        self._process = subprocess.Popen(
            self.config.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=self.config.working_dir,
        )
        
        # Create async readers/writers
        loop = asyncio.get_event_loop()
        
        self._reader = asyncio.StreamReader()
        reader_protocol = asyncio.StreamReaderProtocol(self._reader)
        
        await loop.connect_read_pipe(
            lambda: reader_protocol,
            self._process.stdout,
        )
        
        writer_transport, writer_protocol = await loop.connect_write_pipe(
            asyncio.streams.FlowControlMixin,
            self._process.stdin,
        )
        self._writer = asyncio.StreamWriter(
            writer_transport, writer_protocol, self._reader, loop
        )
        
        # Start response handler
        asyncio.create_task(self._handle_responses())
        
        # Initialize
        await self._initialize()
    
    async def disconnect(self) -> None:
        """Disconnect from the MCP server."""
        if self._writer:
            self._writer.close()
            await self._writer.wait_closed()
        
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
        
        self._process = None
        self._reader = None
        self._writer = None
        self._initialized = False
    
    async def _send_request(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Send a request and wait for response."""
        self._request_id += 1
        request = create_request(method, params, self._request_id)
        
        future: asyncio.Future[MCPResponse] = asyncio.Future()
        self._pending[request.id] = future
        
        try:
            data = json.dumps(request.model_dump()).encode() + b"\n"
            self._writer.write(data)
            await self._writer.drain()
            
            response = await asyncio.wait_for(
                future,
                timeout=self.config.timeout,
            )
            
            if response.error:
                raise Exception(f"MCP Error: {response.error.message}")
            
            return response.result
        
        finally:
            self._pending.pop(request.id, None)
    
    async def _handle_responses(self) -> None:
        """Handle incoming responses from the server."""
        while self._reader:
            try:
                line = await self._reader.readline()
                if not line:
                    break
                
                data = json.loads(line.decode())
                
                if "id" in data:
                    # Response
                    response = MCPResponse(**data)
                    future = self._pending.get(response.id)
                    if future and not future.done():
                        future.set_result(response)
            
            except json.JSONDecodeError:
                continue
            except Exception:
                break
    
    async def _initialize(self) -> None:
        """Initialize the connection."""
        result = await self._send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "replix",
                "version": "1.0.0",
            },
        })
        
        self._server_info = InitializeResult(**result)
        
        # Send initialized notification
        notification = create_request("initialized", {})
        data = json.dumps(notification.model_dump()).encode() + b"\n"
        self._writer.write(data)
        await self._writer.drain()
        
        self._initialized = True
        
        # List tools
        if self._server_info.capabilities.tools:
            await self._discover_tools()
    
    async def _discover_tools(self) -> None:
        """Discover available tools from the server."""
        result = await self._send_request("tools/list")
        
        for tool_data in result.get("tools", []):
            tool_info = ToolInfo(**tool_data)
            self._tools[tool_info.name] = tool_info
    
    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """Call a tool on the MCP server."""
        result = await self._send_request("tools/call", {
            "name": name,
            "arguments": arguments,
        })
        
        # Parse result
        content = result.get("content", [])
        if content:
            first = content[0]
            if first.get("type") == "text":
                return first.get("text")
        
        return result
    
    def list_tools(self) -> list[ToolInfo]:
        """List available tools."""
        return list(self._tools.values())
    
    def get_tool(self, name: str) -> Optional[ToolInfo]:
        """Get a specific tool by name."""
        return self._tools.get(name)
    
    def export_as_replix_tools(self) -> list[Tool]:
        """Export MCP tools as Replix Tool instances."""
        tools = []
        
        for tool_info in self._tools.values():
            # Create wrapper function
            tool_name = tool_info.name
            
            async def wrapper(
                _name: str = tool_name,
                **kwargs: Any,
            ) -> Any:
                return await self.call_tool(_name, kwargs)
            
            # Extract parameters from schema
            parameters = []
            schema = tool_info.inputSchema
            if schema:
                properties = schema.get("properties", {})
                required = set(schema.get("required", []))
                
                for param_name, param_schema in properties.items():
                    parameters.append(ToolParameter(
                        name=param_name,
                        type=param_schema.get("type", "string"),
                        description=param_schema.get("description", ""),
                        required=param_name in required,
                    ))
            
            metadata = ToolMetadata(
                name=f"mcp_{self.name}_{tool_info.name}",
                description=tool_info.description,
                parameters=parameters,
                tags=["mcp", self.name],
            )
            
            tools.append(Tool(wrapper, metadata))
        
        return tools


class MCPClientManager:
    """
    Manages multiple MCP client connections.
    
    Provides a unified interface for discovering and using
    tools from multiple MCP servers.
    """
    
    def __init__(self):
        self._clients: dict[str, MCPClient] = {}
    
    async def add_server(self, config: MCPServerConfig) -> MCPClient:
        """Add and connect to an MCP server."""
        client = MCPClient(config)
        await client.connect()
        self._clients[config.name] = client
        return client
    
    async def remove_server(self, name: str) -> bool:
        """Remove and disconnect from an MCP server."""
        client = self._clients.get(name)
        if client:
            await client.disconnect()
            del self._clients[name]
            return True
        return False
    
    def get_client(self, name: str) -> Optional[MCPClient]:
        """Get a client by server name."""
        return self._clients.get(name)
    
    def list_servers(self) -> list[str]:
        """List connected server names."""
        return list(self._clients.keys())
    
    def list_all_tools(self) -> dict[str, list[ToolInfo]]:
        """List all tools from all servers."""
        return {
            name: client.list_tools()
            for name, client in self._clients.items()
        }
    
    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """Call a tool on a specific server."""
        client = self._clients.get(server_name)
        if client is None:
            raise ValueError(f"Server not found: {server_name}")
        
        return await client.call_tool(tool_name, arguments)
    
    def export_all_tools(self) -> list[Tool]:
        """Export all tools from all servers as Replix Tools."""
        tools = []
        for client in self._clients.values():
            tools.extend(client.export_as_replix_tools())
        return tools
    
    async def shutdown(self) -> None:
        """Disconnect from all servers."""
        for client in self._clients.values():
            await client.disconnect()
        self._clients.clear()
