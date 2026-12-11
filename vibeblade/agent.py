"""
Agent-enhanced chat with tool calling support.

VibeBlade Agent Loop:
  1. User message → accumulate in ChatHistory
  2. Build prompt with available tools + past turns
  3. VibeBlade generates (constrained by tools JSON schema grammar when tool use expected)
  4. Parse output:
     a. If tool call → execute, record result, back to step 3
     b. If text → present to user, record assistant response
  5. Repeat

Usage:
  python -m vibeblade agent --model model.gguf
"""

from __future__ import annotations
import os
import sys
import json
import re
from typing import Optional, List, Dict, Any

# ── Terminal helpers ──────────────────────────────────────────────────────────

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
RESET = "\033[0m"

if os.name == "nt":
    BOLD = DIM = CYAN = GREEN = YELLOW = RED = RESET = ""


# ── Chat History ─────────────────────────────────────────────────────────────

class ChatHistory:
    """Manages conversation context for multi-turn tool-augmented chat."""
    def __init__(self, max_turns: int = 50):
        self.max_turns = max_turns
        self.messages: list[dict[str, str]] = []  # {role, content} or {role, content, tool_call, tool_result}

    def add_user(self, text: str):
        self.messages.append({"role": "user", "content": text})
        self._trim()

    def add_assistant(self, text: str, tool_call: Optional[Dict] = None):
        msg = {"role": "assistant", "content": text}
        if tool_call:
            msg["tool_call"] = tool_call
        self.messages.append(msg)
        self._trim()

    def add_tool_result(self, tool_name: str, result: Any):
        self.messages.append({
            "role": "tool",
            "tool_name": tool_name,
            "content": str(result)
        })
        self._trim()

    def _trim(self):
        while len(self.messages) > self.max_turns * 2:
            self.messages.pop(0)

    def clear(self):
        self.messages.clear()

    def format_context(self) -> str:
        """Format into a single prompt string for VibeBlade."""
        if not self.messages:
            return ""
        parts = []
        for msg in self.messages:
            role = msg["role"]
            content = msg.get("content", "")
            if role == "tool":
                # Tool result as system observation
                tool = msg.get("tool_name", "tool")
                parts.append(f"<tool name=\"{tool}\">\n{content}\n</tool>")
            else:
                parts.append(f"<{role}>\n{content}\n</{role}>")
        parts.append("<assistant>")
        return "\n\n".join(parts)


# ── Tool Registry ─────────────────────────────────────────────────────────────

from vibeblade.tools import get_registry

def _build_tool_prompt(registry: ToolRegistry) -> str:
    """Append available tools to the system prompt."""
    tools = registry.list_tools()
    if not tools:
        return ""
    lines = ["\nAvailable tools:"]
    for t in tools:
        schema = json.dumps(t["input_schema"], indent=2)
        lines.append(
            f"- {t['name']}: {t['description']}\n"
            f"  Schema: {schema}"
        )
    lines.append('\nWhen using a tool, output EXACTLY:')
    lines.append('  {"tool": "tool_name", "arguments": {...}}')
    lines.append('Do NOT add markdown backticks or extra text.')
    return "\n".join(lines)


# ── Agent Loop ────────────────────────────────────────────────────────────────

def run_agent_loop(model_path: str, max_iters: int = 10):
    """
    Tool-augmented agent chat. Max_iters caps tool-use depth.
    """
    from vibeblade import VibeBladeModel
    from vibeblade.config import default_config

    print(f"{CYAN}Loading VibeBlade agent model…{RESET}")
    model = VibeBladeModel(model_path)
    registry = get_registry()
    history = ChatHistory()

    system_prompt = (
        "You are an autonomous agent with access to tools. "
        "Think step-by-step before acting. "
        "When you need to use a tool, output ONLY the JSON tool call."
    )
    system_prompt += _build_tool_prompt(registry)

    # ── REPL ──────────────────────────────────────────────────────────────────
    print(f"{GREEN}VibeBlade Agent ready. Commands:{RESET}")
    print("  /clear   — reset history")
    print("  /tools   — list available tools")
    print("  /exit    — quit")
    print(f"{DIM}---{RESET}")

    while True:
        try:
            user = input(f"{CYAN}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user:
            continue
        if user.startswith("/"):
            cmd = user.lower()
            if cmd == "/exit":
                break
            if cmd == "/clear":
                history.clear()
                print(f"{YELLOW}History cleared.{RESET}")
                continue
            if cmd == "/tools":
                for t in registry.list_tools():
                    print(f"  {t['name']}: {t['description']}")
                continue
            print(f"Unknown command: {user}")
            continue

        history.add_user(user)

        # Generation loop (handle tool use recursively, depth-limited)
        for step in range(max_iters):
            prompt = system_prompt + "\n\n" + history.format_context()
            text, _ = model.generate(
                prompt,
                max_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                top_k=50,
            )

            # Check if output is a tool call (JSON object with "tool")
            tool_call = _try_parse_tool_call(text)
            if tool_call:
                name = tool_call["tool"]
                args = tool_call.get("arguments", {})
                print(f"{YELLOW}[tool: {name}]{RESET} args={args}")
                result = registry.execute(name, args)
                print(f"{DIM}→ {result.value if result.value else result.error}{RESET}")
                history.add_assistant(text, tool_call=tool_call)
                history.add_tool_result(name, result.to_dict())
                continue  # back to model with tool result in context
            else:
                # Normal text reply
                history.add_assistant(text)
                print(f"{GREEN}Assistant:{RESET} {text}")
                break
        else:
            print(f"{RED}Max iterations reached — stopping.{RESET}")


# ── Helpers ──────────────────────────────────────────────────────────────────

TOOL_CALL_RE = re.compile(r'\{[\s\S]*"tool"\s*:\s*"([^"]+)"[\s\S]*\}')
JSON_RE = re.compile(r'\{(?:[^{}]|\{[^{}]*\})*\}')


def _try_parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Extract first JSON object that contains a 'tool' key."""
    # Strip markdown fences if present
    text = re.sub(r'```json\n?|```', '', text).strip()
    # Find plausible JSON blobs
    for match in JSON_RE.finditer(text):
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    return None


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VibeBlade Agent — tool-augmented chat")
    parser.add_argument("--model", required=True, help="Path to .gguf model")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Model not found: {args.model}")
        sys.exit(1)

    run_agent_loop(args.model)
