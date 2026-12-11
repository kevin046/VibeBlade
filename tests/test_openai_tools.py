"""Unit tests for the server-side tool-calling helpers.

``vibeblade.openai_server`` is imported through the package — no fastapi is
needed, because fastapi is imported lazily inside ``create_app``.

The previous version of this file loaded the module from a hard-coded absolute
path on the author's machine (FileNotFoundError everywhere else) and injected a
fake ``fastapi`` into ``sys.modules``, which made every later test module that
needed the real fastapi fail to collect.
"""

import json

import pytest

from vibeblade import openai_server as srv

TOOLS = [
    {"type": "function", "function": {
        "name": "create_file", "description": "Create a file",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "content": {"type": "string"}},
                       "required": ["path", "content"]}}}
]
USER_MSG = [{"role": "user", "content": "Create result.txt with hi"}]
TOOL_CALL = (
    '<tool_call>\n{"name": "create_file", "arguments": '
    '{"path": "result.txt", "content": "hi"}}\n</tool_call>'
)


@pytest.fixture
def parsed():
    calls = srv._parse_tool_calls(TOOL_CALL)
    assert calls, "no calls parsed"
    return calls


def test_prompt_renders_tools_block():
    req = srv.ChatCompletionRequest(
        model="qwen", messages=USER_MSG, tools=TOOLS, tool_choice="auto"
    )
    prompt = srv._format_chat_prompt(req.messages, tools=req.tools)
    assert "<tools>" in prompt and "create_file" in prompt
    assert "<|im_start|>system" in prompt
    assert "<tool_call>" not in prompt


def test_prompt_without_tools_stays_plain_chatml():
    req = srv.ChatCompletionRequest(model="qwen", messages=USER_MSG)
    prompt = srv._format_chat_prompt(req.messages, tools=req.tools)
    assert "<tools>" not in prompt
    assert "Create result.txt with hi" in prompt


def test_parse_tool_call_to_openai_shape(parsed):
    assert parsed[0]["function"]["name"] == "create_file"
    assert json.loads(parsed[0]["function"]["arguments"]) == {
        "path": "result.txt", "content": "hi"
    }
    assert parsed[0]["id"].startswith("call_")
    assert parsed[0]["type"] == "function"


def test_tool_call_inside_prose_is_found():
    text = "Sure, I'll do that.\n" + TOOL_CALL + "\nAnything else?"
    calls = srv._parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "create_file"


def test_malformed_tool_call_is_ignored():
    assert srv._parse_tool_calls("<tool_call>{broken json}</tool_call>") == []
    assert srv._parse_tool_calls("no tool call here") == []


def test_strip_tool_and_think_blocks():
    assert srv._strip_tool_blocks(TOOL_CALL) == ""
    assert srv._strip_tool_blocks("<think>hmm</think>done") == "done"
    assert srv._strip_tool_blocks("plain answer") == "plain answer"


def test_multi_round_history(parsed):
    req = srv.ChatCompletionRequest(messages=[
        {"role": "user", "content": "Create result.txt"},
        {"role": "assistant", "content": None, "tool_calls": parsed},
        {"role": "tool", "tool_call_id": parsed[0]["id"], "content": "file created"},
    ], tools=TOOLS)
    prompt = srv._format_chat_prompt(req.messages, tools=req.tools)
    assert "<tool_response>" in prompt
    assert '"name": "create_file"' in prompt
    assert "file created" in prompt
