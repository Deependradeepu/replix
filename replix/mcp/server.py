"""
MCP Server - Model Context Protocol server implementation.

Exposes Replix tools and resources via MCP.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Optional, Any, Callable, TextIO

from replix.mcp.protocol import (
    ErrorCode,
    InitializeParams,
    InitializeResult,
    MCPError,
    MCPNotification,
    MCPRequest,
    MCPResponse,
    PromptGetParams,
    PromptGetResult,
    PromptInfo,
    PromptListResult,
    PromptMessage,
    ResourceContent,
    ResourceInfo,
    ResourceListResult,
    ResourceReadParams,
    ResourceReadResult,
    ServerCapabilities,
    ToolCallParams,
    ToolCallResult,
    ToolInfo,
    ToolListResult,
    create_error,
    create_response,
)
from replix.tools.contract import Tool
from replix.tools.registry import ToolRegistry


class MCPServer:
    """
    MCP Server implementation.
    
    Exposes tools and resources via the Model Context Protocol.
    Supports stdio transport by default.
    """
    
    def __init__(
        self,
        name: str = "replix",
        version: str = "1.0.0",
        tool_registry: Optional[ToolRegistry] = None,
    ):
        self.name = name
        self.version = version
        self.registry = tool_registry or ToolRegistry.get_instance()
        
        self._resources: dict[str, Callable[[], str]] = {}
        self._prompts: dict[str, tuple[PromptInfo, Callable[..., list[PromptMessage]]]] = {}
        self._initialized = False
        self._input: TextIO = sys.stdin
        self._output: TextIO = sys.stdout
        
        # Method handlers
        self._handlers: dict[str, Callable[[Any], Any]] = {
            "initialize": self._handle_initialize,
            "initialized": self._handle_initialized,
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call,
            "resources/list": self._handle_resources_list,
            "resources/read": self._handle_resources_read,
            "prompts/list": self._handle_prompts_list,
            "prompts/get": self._handle_prompts_get,
            "ping": self._handle_ping,
        }
    
    def add_resource(
        self,
        uri: str,
        name: str,
        description: str = "",
        mime_type: str = "text/plain",
        getter: Optional[Callable[[], str]] = None,
        content: Optional[str] = None,
    ) -> None:
        """Add a resource to the server."""
        if getter is None and content is not None:
            getter = lambda c=content: c
        elif getter is None:
            raise ValueError("Either getter or content must be provided")
        
        self._resources[uri] = {
            "info": ResourceInfo(
                uri=uri,
                name=name,
                description=description,
                mimeType=mime_type,
            ),
            "getter": getter,
        }
    
    def add_prompt(
        self,
        name: str,
        description: str = "",
        arguments: Optional[list[dict[str, Any]]] = None,
        handler: Callable[..., list[PromptMessage]] | None = None,
    ) -> None:
        """Add a prompt template to the server."""
        from replix.mcp.protocol import PromptArgument
        
        args = [PromptArgument(**a) for a in (arguments or [])]
        info = PromptInfo(name=name, description=description, arguments=args)
        
        if handler is None:
            handler = lambda **kwargs: []
        
        self._prompts[name] = (info, handler)
    
    async def handle_message(self, data: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Handle an incoming MCP message."""
        if "id" in data:
            # Request
            request = MCPRequest(**data)
            response = await self._handle_request(request)
            return response.model_dump()
        else:
            # Notification
            notification = MCPNotification(**data)
            await self._handle_notification(notification)
            return None
    
    async def _handle_request(self, request: MCPRequest) -> MCPResponse:
        """Handle a request and return a response."""
        handler = self._handlers.get(request.method)
        
        if handler is None:
            return create_response(
                request.id,
                error=create_error(
                    ErrorCode.METHOD_NOT_FOUND,
                    f"Method not found: {request.method}",
                ),
            )
        
        try:
            result = await handler(request.params)
            return create_response(request.id, result=result)
        except Exception as e:
            return create_response(
                request.id,
                error=create_error(
                    ErrorCode.INTERNAL_ERROR,
                    str(e),
                ),
            )
    
    async def _handle_notification(self, notification: MCPNotification) -> None:
        """Handle a notification."""
        handler = self._handlers.get(notification.method)
        if handler:
            try:
                await handler(notification.params)
            except Exception:
                pass  # Notifications don't return errors
    
    # =========================================================================
    # Request Handlers
    # =========================================================================
    
    async def _handle_initialize(self, params: Any) -> dict[str, Any]:
        """Handle initialize request."""
        init_params = InitializeParams(**(params or {}))
        
        result = InitializeResult(
            capabilities=ServerCapabilities(
                tools=True,
                resources=len(self._resources) > 0,
                prompts=len(self._prompts) > 0,
            ),
            serverInfo={
                "name": self.name,
                "version": self.version,
            },
        )
        
        return result.model_dump()
    
    async def _handle_initialized(self, params: Any) -> None:
        """Handle initialized notification."""
        self._initialized = True
    
    async def _handle_ping(self, params: Any) -> dict[str, Any]:
        """Handle ping request."""
        return {}
    
    async def _handle_tools_list(self, params: Any) -> dict[str, Any]:
        """Handle tools/list request."""
        tools = []
        
        for tool_instance in self.registry.get_all():
            schema = tool_instance.metadata.to_openai_schema()
            tools.append(ToolInfo(
                name=tool_instance.name,
                description=tool_instance.description,
                inputSchema=schema["function"]["parameters"],
            ))
        
        result = ToolListResult(tools=tools)
        return result.model_dump()
    
    async def _handle_tools_call(self, params: Any) -> dict[str, Any]:
        """Handle tools/call request."""
        call_params = ToolCallParams(**(params or {}))
        
        tool_instance = self.registry.get(call_params.name)
        if tool_instance is None:
            raise ValueError(f"Tool not found: {call_params.name}")
        
        try:
            result = await tool_instance(**call_params.arguments)
            
            # Format result as content
            if isinstance(result, str):
                content = [{"type": "text", "text": result}]
            elif isinstance(result, dict):
                content = [{"type": "text", "text": json.dumps(result)}]
            else:
                content = [{"type": "text", "text": str(result)}]
            
            return ToolCallResult(content=content, isError=False).model_dump()
        
        except Exception as e:
            content = [{"type": "text", "text": f"Error: {e}"}]
            return ToolCallResult(content=content, isError=True).model_dump()
    
    async def _handle_resources_list(self, params: Any) -> dict[str, Any]:
        """Handle resources/list request."""
        resources = [r["info"] for r in self._resources.values()]
        result = ResourceListResult(resources=resources)
        return result.model_dump()
    
    async def _handle_resources_read(self, params: Any) -> dict[str, Any]:
        """Handle resources/read request."""
        read_params = ResourceReadParams(**(params or {}))
        
        resource = self._resources.get(read_params.uri)
        if resource is None:
            raise ValueError(f"Resource not found: {read_params.uri}")
        
        getter = resource["getter"]
        text = getter()
        
        content = ResourceContent(
            uri=read_params.uri,
            mimeType=resource["info"].mimeType,
            text=text,
        )
        
        result = ResourceReadResult(contents=[content])
        return result.model_dump()
    
    async def _handle_prompts_list(self, params: Any) -> dict[str, Any]:
        """Handle prompts/list request."""
        prompts = [p[0] for p in self._prompts.values()]
        result = PromptListResult(prompts=prompts)
        return result.model_dump()
    
    async def _handle_prompts_get(self, params: Any) -> dict[str, Any]:
        """Handle prompts/get request."""
        get_params = PromptGetParams(**(params or {}))
        
        prompt = self._prompts.get(get_params.name)
        if prompt is None:
            raise ValueError(f"Prompt not found: {get_params.name}")
        
        info, handler = prompt
        messages = handler(**get_params.arguments)
        
        result = PromptGetResult(
            description=info.description,
            messages=messages,
        )
        return result.model_dump()
    
    # =========================================================================
    # Transport
    # =========================================================================
    
    async def run_stdio(self) -> None:
        """Run the server using stdio transport."""
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        
        await asyncio.get_event_loop().connect_read_pipe(
            lambda: protocol, sys.stdin
        )
        
        writer_transport, writer_protocol = await asyncio.get_event_loop().connect_write_pipe(
            asyncio.streams.FlowControlMixin, sys.stdout
        )
        writer = asyncio.StreamWriter(
            writer_transport, writer_protocol, reader, asyncio.get_event_loop()
        )
        
        while True:
            try:
                line = await reader.readline()
                if not line:
                    break
                
                data = json.loads(line.decode())
                response = await self.handle_message(data)
                
                if response:
                    writer.write(json.dumps(response).encode() + b"\n")
                    await writer.drain()
            
            except json.JSONDecodeError:
                continue
            except Exception as e:
                error_response = create_response(
                    "error",
                    error=create_error(ErrorCode.INTERNAL_ERROR, str(e)),
                )
                writer.write(json.dumps(error_response.model_dump()).encode() + b"\n")
                await writer.drain()
    
    def run(self) -> None:
        """Run the server (synchronous entry point)."""
        asyncio.run(self.run_stdio())
