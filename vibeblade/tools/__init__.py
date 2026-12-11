"""Tool system for VibeBlade — structured function calling with constrained decoding.

Tool calling workflow:
  1. Prompt asks model to use a tool (JSON format)
  2. Grammar constraint enforces valid JSON + schema
  3. Parse tool call → dispatch to registered tool
  4. Append tool result to conversation
  5. Continue generation
"""
from .base import BaseTool, ToolResult
from .registry import ToolRegistry, tool, get_registry
from .builtins import python_repl, read_file, write_file, search

__all__ = [
    "BaseTool", "ToolResult", "ToolRegistry", "tool", "get_registry",
    "python_repl", "read_file", "write_file", "search",
]

# Auto-register built-in tools on package import
from . import builtins  # noqa: F401
