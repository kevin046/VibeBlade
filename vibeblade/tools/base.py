"""
Base classes for VibeBlade tools.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
import json


@dataclass
class ToolResult:
    """Return value from tool execution."""
    value: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"value": self.value, "error": self.error, "metadata": self.metadata}


class BaseTool:
    """Base class for all tools."""
    name: str = "base_tool"
    description: str = "Base tool — override"
    input_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": []
    }

    def validate(self, arguments: Dict[str, Any]) -> None:
        required = set(self.input_schema.get("required", []))
        provided = set(arguments.keys())
        missing = required - provided
        if missing:
            raise ValueError(f"Missing required args: {missing}")

    def execute(self, **kwargs) -> ToolResult:
        raise NotImplementedError

    def to_grammar(self) -> str:
        """Generate EBNF snippet for constrained decoding."""
        args = ", ".join(
            f"{k}: {v.get('type', 'string')}"
            for k, v in self.input_schema["properties"].items()
        )
        return f'{{ "tool": "{self.name}", "arguments": {{ {args} }} }}'


def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    input_schema: Optional[Dict[str, Any]] = None
):
    """Decorator: turn any function into a registered tool."""
    def decorator(func: Callable) -> Callable:
        func._is_tool = True
        func._tool_name = name or func.__name__
        func._tool_description = description or (func.__doc__ or "").strip()
        func._input_schema = input_schema or {
            "type": "object",
            "properties": {},
            "required": []
        }
        return func
    return decorator
