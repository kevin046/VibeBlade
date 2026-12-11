"""OpenAI-compatible backend for VibeBlade.

Exposes OpenAI-style client for integration with agent frameworks
(OpenManus-RL, LangChain, etc.) that expect chat.completions.create().
"""
from .client import OpenAIBackend, VibeBladeOpenAI

__all__ = ["OpenAIBackend", "VibeBladeOpenAI"]
