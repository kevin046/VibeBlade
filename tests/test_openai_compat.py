"""Tests for the OpenAI-compatible client backend (vibeblade.openai_compat)."""

import pytest

import vibeblade
from vibeblade import OpenAIBackend, VibeBladeOpenAI
from vibeblade.openai_compat import client as client_mod


class _FakeModel:
    """Stands in for VibeBladeModel so no GGUF file is needed."""

    instances = []

    def __init__(self, model_path, **kwargs):
        self.model_path = model_path
        self.kwargs = kwargs
        self.calls = []
        _FakeModel.instances.append(self)

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return "<assistant>Hello!", 12.5


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(client_mod, "VibeBladeModel", _FakeModel)
    return OpenAIBackend("/models/fake.gguf", temperature=0.3)


def test_alias_and_export():
    assert VibeBladeOpenAI is OpenAIBackend
    assert vibeblade.OpenAIBackend is OpenAIBackend
    assert "OpenAIBackend" in vibeblade.__all__


def test_constructor_loads_model(backend):
    model = _FakeModel.instances[-1]
    assert model.model_path == "/models/fake.gguf"
    assert model.kwargs == {"hot_budget": 0.1, "use_sparse": True}
    assert backend.model is model
    assert backend.model_name == "vibeblade"


def test_create_returns_chat_completion_shape(backend):
    resp = backend.chat.completions.create(
        model="qwen", messages=[{"role": "user", "content": "What is 2+2?"}]
    )
    assert resp.object == "chat.completion"
    assert resp.id.startswith("chatcmpl-")
    assert resp.model == "qwen"
    assert len(resp.choices) == 1
    assert resp.choices[0].message.role == "assistant"
    assert resp.choices[0].message.content == "Hello!"      # <assistant> tag stripped
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage.total_tokens >= 0


def test_messages_become_prompt_with_assistant_marker(backend):
    backend.chat.completions.create(messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ])
    prompt, kwargs = backend.model.calls[-1]
    assert "<system>\nBe brief.\n</system>" in prompt
    assert "<user>\nHi\n</user>" in prompt
    assert prompt.rstrip().endswith("<assistant>")


def test_sampling_parameters_are_forwarded(backend):
    backend.chat.completions.create(
        messages=[{"role": "user", "content": "Hi"}], temperature=0.0, max_tokens=7
    )
    _, kwargs = backend.model.calls[-1]
    assert kwargs["max_tokens"] == 7
    assert kwargs["temperature"] == 0.0
    assert kwargs["top_p"] == 0.9
    assert kwargs["top_k"] == 50
    assert kwargs["stream"] is False


def test_default_temperature_and_max_tokens(backend):
    backend.chat.completions.create(messages=[{"role": "user", "content": "Hi"}])
    _, kwargs = backend.model.calls[-1]
    assert kwargs["temperature"] == 0.3
    assert kwargs["max_tokens"] == 32


def test_messages_are_required(backend):
    with pytest.raises(ValueError, match="messages required"):
        backend.chat.completions.create(messages=[])
