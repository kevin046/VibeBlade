"""HTTP-level tests for OpenAI tool calling on the server.

Needs fastapi + httpx (skipped otherwise, e.g. in the base CI job). The
unit-level behaviour of the helpers is covered by tests/test_openai_tools.py.
"""

import json

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("httpx", reason="httpx not installed (needed by fastapi.testclient)")

from fastapi.testclient import TestClient

from vibeblade.openai_server import create_app
from vibeblade.speculative_decoding import GenerateResult

TOOLS = [
    {"type": "function", "function": {
        "name": "create_file", "description": "Create a file",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "content": {"type": "string"}},
                       "required": ["path", "content"]}}}
]
TOOL_CALL_TEXT = (
    "Let me create that.\n"
    '<tool_call>\n{"name": "create_file", "arguments": '
    '{"path": "result.txt", "content": "hi"}}\n</tool_call>'
)


class _ToolEngine:
    """Stands in for SpeculativeDecodingEngine (same generate() contract)."""

    def __init__(self, text: str):
        self.text = text
        self.prompts = []

    def generate(self, prompt, max_tokens=256, temperature=None, top_k=None,
                 top_p=None, speculative=True, stop_tokens=None):
        self.prompts.append(prompt)
        return GenerateResult(
            text=self.text,
            tokens=[1, 2, 3, 4, 5, 6, 7, 8],
            tokens_per_second=25.0,
            prompt_tokens=max(1, len(prompt) // 4),
            stop_reason="eos",
            time_prefill=0.01,
            time_decode=0.2,
            time_total=0.21,
        )


def _client(text: str = TOOL_CALL_TEXT, **kwargs) -> tuple[TestClient, _ToolEngine]:
    engine = _ToolEngine(text)
    app = create_app(engine=engine, model_id="m", **kwargs)
    return TestClient(app), engine


def _sse_chunks(body: str) -> list:
    return [json.loads(line[6:]) for line in body.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"]


def test_tool_call_non_streaming():
    client, engine = _client()
    r = client.post("/v1/chat/completions", json={
        "model": "m",
        "messages": [{"role": "user", "content": "Create result.txt with hi"}],
        "tools": TOOLS,
        "tool_choice": "auto",
    })
    assert r.status_code == 200, r.text
    data = r.json()
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["id"].startswith("call_")
    assert calls[0]["function"]["name"] == "create_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "result.txt", "content": "hi"}
    # The raw <tool_call> block never leaks into content
    assert "<tool_call>" not in (choice["message"]["content"] or "")
    assert data["object"] == "chat.completion"
    assert data["usage"]["completion_tokens"] == 8
    # The engine was given the tool schema in Qwen3 ChatML form
    assert "<tools>" in engine.prompts[0] and "create_file" in engine.prompts[0]


def test_tool_call_content_is_null_when_model_emitted_only_the_call():
    client, _ = _client('<tool_call>\n{"name": "create_file", "arguments": {"path": "a", "content": "b"}}\n</tool_call>')
    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "go"}], "tools": TOOLS,
    })
    message = r.json()["choices"][0]["message"]
    assert message["content"] is None
    assert message["tool_calls"][0]["function"]["name"] == "create_file"


def test_think_block_is_stripped_with_the_tool_call():
    client, _ = _client("<think>internal reasoning</think>" + TOOL_CALL_TEXT)
    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "go"}], "tools": TOOLS,
    })
    content = r.json()["choices"][0]["message"]["content"]
    assert "internal reasoning" not in content
    assert "<think>" not in content


def test_tool_call_streaming_emits_tool_calls_deltas():
    client, _ = _client()
    r = client.post("/v1/chat/completions", json={
        "model": "m",
        "messages": [{"role": "user", "content": "Create result.txt with hi"}],
        "tools": TOOLS,
        "stream": True,
    })
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert "data: [DONE]" in r.text
    chunks = _sse_chunks(r.text)
    deltas = [c["choices"][0]["delta"] for c in chunks]
    tool_deltas = [d["tool_calls"] for d in deltas if "tool_calls" in d]
    assert len(tool_deltas) == 1
    assert tool_deltas[0][0]["function"]["name"] == "create_file"
    assert json.loads(tool_deltas[0][0]["function"]["arguments"])["path"] == "result.txt"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    # No raw tool-call markup is streamed as content
    assert "<tool_call>" not in "".join(d.get("content", "") for d in deltas)


def test_plain_answer_with_tools_offered_has_no_tool_calls():
    client, _ = _client("Just a plain answer.")
    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS,
    })
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == "Just a plain answer."
    assert "tool_calls" not in choice["message"]


def test_tool_choice_none_does_not_render_tools():
    client, engine = _client()
    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "tools": TOOLS, "tool_choice": "none",
    })
    assert r.status_code == 200
    assert "<tools>" not in engine.prompts[0]
    assert "tool_calls" not in r.json()["choices"][0]["message"]


def test_multi_round_tool_history_is_replayed():
    client, engine = _client()
    r = client.post("/v1/chat/completions", json={
        "model": "m",
        "messages": [
            {"role": "user", "content": "Create result.txt"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_abc", "type": "function",
                "function": {"name": "create_file",
                             "arguments": "{\"path\": \"result.txt\", \"content\": \"hi\"}"},
            }]},
            {"role": "tool", "tool_call_id": "call_abc", "content": "file created"},
        ],
        "tools": TOOLS,
    })
    assert r.status_code == 200, r.text
    prompt = engine.prompts[0]
    assert "<tool_call>" in prompt and '"name": "create_file"' in prompt
    assert "<tool_response>" in prompt and "file created" in prompt


def test_auth_still_applies_to_tool_requests():
    client, _ = _client(api_keys={"secret-key"})
    body = {"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": TOOLS}
    assert client.post("/v1/chat/completions", json=body).status_code == 401
    ok = client.post("/v1/chat/completions", json=body,
                     headers={"Authorization": "Bearer secret-key"})
    assert ok.status_code == 200
    assert ok.json()["choices"][0]["finish_reason"] == "tool_calls"
