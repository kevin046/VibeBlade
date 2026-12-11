"""
Built-in tools shipped with VibeBlade.
"""
from .base import ToolResult
from .registry import tool


@tool(
    name="python_repl",
    description="Execute Python code. Returns stdout or error",
    input_schema={
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python code to execute"}
        },
        "required": ["code"]
    }
)
def python_repl(code: str) -> ToolResult:
    namespace = {}
    try:
        exec(code, namespace)
        return ToolResult(value=str(namespace.get('_', 'OK')))
    except Exception as e:
        return ToolResult(value=None, error=str(e))


@tool(
    name="read_file",
    description="Read a file and return contents",
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path"}
        },
        "required": ["path"]
    }
)
def read_file(path: str) -> ToolResult:
    try:
        with open(path, 'r') as f:
            return ToolResult(value=f.read())
    except Exception as e:
        return ToolResult(value=None, error=str(e))


@tool(
    name="write_file",
    description="Write content to a file",
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"}
        },
        "required": ["path", "content"]
    }
)
def write_file(path: str, content: str) -> ToolResult:
    try:
        with open(path, 'w') as f:
            f.write(content)
        return ToolResult(value=f"Wrote {len(content)} bytes")
    except Exception as e:
        return ToolResult(value=None, error=str(e))


@tool(
    name="search",
    description="Web search (requires SERP_API_KEY)",
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"}
        },
        "required": ["query"]
    }
)
def search(query: str) -> ToolResult:
    return ToolResult(value=None, error="SERP_API_KEY not set — implement custom search tool")
