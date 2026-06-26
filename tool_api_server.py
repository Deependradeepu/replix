#!/usr/bin/env python3
"""
Replix Tool API Server

A simple REST API exposing Replix tools over HTTP.
"""

import asyncio
import json
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

# Replix imports
from replix.tools.registry import ToolRegistry
from replix.tools.executor import ToolExecutor
from replix.tools.contract import tool


# Initialize registry and executor
registry = ToolRegistry()
executor = ToolExecutor(registry)


# =============================================================================
# Built-in API Tools
# =============================================================================

@registry.tool(name="calculate", description="Evaluate a mathematical expression")
async def calculate(expression: str) -> str:
    """Calculate a math expression safely.
    
    Args:
        expression: Mathematical expression (e.g., '2 + 2', 'sqrt(16)')
    """
    import math
    allowed = {
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "log": math.log, "exp": math.exp,
        "pi": math.pi, "e": math.e, "pow": pow, "abs": abs,
        "floor": math.floor, "ceil": math.ceil, "round": round,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return json.dumps({"result": result, "expression": expression})
    except Exception as e:
        return json.dumps({"error": str(e), "expression": expression})


@registry.tool(name="datetime", description="Get current date and time information")
async def get_datetime(format: str = "%Y-%m-%d %H:%M:%S", timezone: str = "local") -> str:
    """Get current date/time.
    
    Args:
        format: strftime format string
        timezone: 'local' or 'utc'
    """
    from datetime import datetime, timezone as tz
    
    if timezone == "utc":
        now = datetime.now(tz.utc)
    else:
        now = datetime.now()
    
    return json.dumps({
        "formatted": now.strftime(format),
        "timestamp": now.timestamp(),
        "iso": now.isoformat(),
    })


@registry.tool(name="json_parse", description="Parse and validate JSON string")
async def json_parse(data: str) -> str:
    """Parse JSON string.
    
    Args:
        data: JSON string to parse
    """
    try:
        parsed = json.loads(data)
        return json.dumps({
            "valid": True,
            "data": parsed,
            "type": type(parsed).__name__,
        })
    except json.JSONDecodeError as e:
        return json.dumps({
            "valid": False,
            "error": str(e),
            "position": e.pos,
        })


@registry.tool(name="text_stats", description="Get statistics about a text string")
async def text_stats(text: str) -> str:
    """Get text statistics.
    
    Args:
        text: Text to analyze
    """
    import re
    
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return json.dumps({
        "characters": len(text),
        "characters_no_spaces": len(text.replace(" ", "")),
        "words": len(words),
        "sentences": len(sentences),
        "avg_word_length": sum(len(w) for w in words) / len(words) if words else 0,
        "avg_sentence_length": len(words) / len(sentences) if sentences else 0,
    })


@registry.tool(name="hash", description="Generate hash of a string")
async def hash_string(text: str, algorithm: str = "sha256") -> str:
    """Hash a string.
    
    Args:
        text: Text to hash
        algorithm: Hash algorithm (md5, sha1, sha256, sha512)
    """
    import hashlib
    
    algorithms = {
        "md5": hashlib.md5,
        "sha1": hashlib.sha1,
        "sha256": hashlib.sha256,
        "sha512": hashlib.sha512,
    }
    
    if algorithm not in algorithms:
        return json.dumps({"error": f"Unknown algorithm: {algorithm}"})
    
    hash_obj = algorithms[algorithm](text.encode())
    return json.dumps({
        "hash": hash_obj.hexdigest(),
        "algorithm": algorithm,
        "input_length": len(text),
    })


@registry.tool(name="uuid", description="Generate a UUID")
async def generate_uuid(version: int = 4) -> str:
    """Generate UUID.
    
    Args:
        version: UUID version (1, 4)
    """
    import uuid
    
    if version == 1:
        result = uuid.uuid1()
    else:
        result = uuid.uuid4()
    
    return json.dumps({
        "uuid": str(result),
        "version": version,
    })


@registry.tool(name="base64", description="Encode or decode base64")
async def base64_convert(text: str, action: str = "encode") -> str:
    """Base64 encode/decode.
    
    Args:
        text: Text to encode/decode
        action: 'encode' or 'decode'
    """
    import base64
    
    try:
        if action == "encode":
            result = base64.b64encode(text.encode()).decode()
        else:
            result = base64.b64decode(text.encode()).decode()
        
        return json.dumps({
            "result": result,
            "action": action,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# HTTP API Handler
# =============================================================================

class ToolAPIHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Tool API."""
    
    def log_message(self, format, *args):
        """Log HTTP requests."""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {args[0]}")
    
    def send_json_response(self, data: Dict, status: int = 200):
        """Send JSON response."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode())
    
    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
    
    def do_GET(self):
        """Handle GET requests."""
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == "/" or path == "/health":
            self.send_json_response({
                "status": "healthy",
                "service": "replix-tool-api",
                "version": "0.1.0",
                "timestamp": datetime.now().isoformat(),
            })
        
        elif path == "/tools":
            # List all tools
            tools = []
            for name in registry.list_names():
                tool_obj = registry.get(name)
                if tool_obj:
                    tools.append({
                        "name": name,
                        "description": tool_obj.description,
                        "parameters": [p.model_dump() for p in tool_obj.metadata.parameters],
                    })
            self.send_json_response({"tools": tools})
        
        elif path.startswith("/tools/"):
            # Get single tool info
            tool_name = path.split("/")[-1]
            tool_obj = registry.get(tool_name)
            if tool_obj:
                self.send_json_response({
                    "name": tool_name,
                    "description": tool_obj.description,
                    "parameters": [p.model_dump() for p in tool_obj.metadata.parameters],
                    "schema": tool_obj.to_schema("openai"),
                })
            else:
                self.send_json_response({"error": f"Tool not found: {tool_name}"}, 404)
        
        elif path == "/stats":
            # Execution stats
            self.send_json_response(executor.get_stats())
        
        else:
            self.send_json_response({"error": "Not found"}, 404)
    
    def do_POST(self):
        """Handle POST requests."""
        parsed = urlparse(self.path)
        path = parsed.path
        
        # Read body
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode()
        
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self.send_json_response({"error": "Invalid JSON"}, 400)
            return
        
        if path == "/execute":
            # Execute a tool
            tool_name = data.get("tool")
            arguments = data.get("arguments", {})
            
            if not tool_name:
                self.send_json_response({"error": "Missing 'tool' field"}, 400)
                return
            
            # Run async execution in event loop
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(executor.execute(tool_name, arguments))
                self.send_json_response({
                    "tool": tool_name,
                    "success": result.is_success,
                    "output": result.output,
                    "error": result.error,
                })
            finally:
                loop.close()
        
        elif path.startswith("/tools/") and path.endswith("/execute"):
            # Execute specific tool
            parts = path.split("/")
            tool_name = parts[2]
            
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(executor.execute(tool_name, data))
                self.send_json_response({
                    "tool": tool_name,
                    "success": result.is_success,
                    "output": result.output,
                    "error": result.error,
                })
            finally:
                loop.close()
        
        else:
            self.send_json_response({"error": "Not found"}, 404)


def run_server(host: str = "localhost", port: int = 8080):
    """Run the API server."""
    server = HTTPServer((host, port), ToolAPIHandler)
    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║                   REPLIX TOOL API SERVER                         ║
╠══════════════════════════════════════════════════════════════════╣
║  Server running at: http://{host}:{port}                         
║                                                                  ║
║  Endpoints:                                                      ║
║    GET  /              - Health check                            ║
║    GET  /tools         - List all tools                          ║
║    GET  /tools/<name>  - Get tool info                           ║
║    POST /execute       - Execute a tool                          ║
║    GET  /stats         - Execution statistics                    ║
║                                                                  ║
║  Available Tools: {len(registry.list_names())}                                              
║    {', '.join(registry.list_names())}
║                                                                  ║
║  Press Ctrl+C to stop                                            ║
╚══════════════════════════════════════════════════════════════════╝
""")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\nServer stopped.")
        server.shutdown()


if __name__ == "__main__":
    import sys
    
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port=port)
