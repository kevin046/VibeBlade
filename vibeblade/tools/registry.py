"""
ToolRegistry — dynamic tool discovery and dispatch.
"""
from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional
import inspect
from .base import BaseTool, ToolResult


class ToolRegistry:
    """Central registry for tools. Enables discovery and execution."""
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        self._functions: Dict[str, Callable] = {}

    def register(self, tool_obj: BaseTool) -> None:
        self._tools[tool_obj.name] = tool_obj

    def register_function(
        self,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
        input_schema: Optional[Dict[str, Any]] = None
    ) -> None:
        name = name or func.__name__
        desc = description or (func.__doc__ or "").strip()
        sig = inspect.signature(func)
        props = {}
        for param in sig.parameters.values():
            ann = param.annotation
            typ = "string"
            if ann is int:
                typ = "integer"
            elif ann is float:
                typ = "number"
            elif ann is bool:
                typ = "boolean"
            props[param.name] = {"type": typ, "description": ""}
        schema = {
            "type": "object",
            "properties": props,
            "required": [p.name for p in sig.parameters.values() if p.default is inspect._empty]
        }
        # Create tool class dynamically — capture name/desc/schema via closure defaults
        class _FunctionTool(BaseTool):
            pass
        _FunctionTool.name = name
        _FunctionTool.description = desc
        _FunctionTool.input_schema = schema
        def _execute(self, **kwargs):
            try:
                return ToolResult(value=func(**kwargs))
            except Exception as e:
                return ToolResult(value=None, error=str(e))
        _FunctionTool.execute = _execute
        self.register(_FunctionTool())

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self._tools.values()
        ]

    def execute(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(value=None, error=f"Tool '{name}' not found")
        tool.validate(arguments)
        return tool.execute(**arguments)


# Global default registry
_default_registry = ToolRegistry()
def get_registry() -> ToolRegistry:
    return _default_registry


def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    input_schema: Optional[Dict[str, Any]] = None
):
    """Global decorator to register functions as tools."""
    def decorator(func: Callable) -> Callable:
        get_registry().register_function(func, name=name, description=description, input_schema=input_schema)
        return func
    return decorator
