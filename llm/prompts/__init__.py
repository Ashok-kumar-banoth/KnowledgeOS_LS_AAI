"""
Prompt management for KnowledgeOS.

Provides access to prompt templates for agents and tasks.
"""

from llm.prompts.base_prompts import (
    GENERAL_ASSISTANT_PROMPT,
    REASONING_PROMPT,
    SUPERVISOR_PROMPT,
    EXTRACTION_PROMPT,
    EVALUATION_PROMPT,
    SYNTHESIS_PROMPT,
    get_prompt,
    list_available_prompts,
)

__all__ = [
    "GENERAL_ASSISTANT_PROMPT",
    "REASONING_PROMPT",
    "SUPERVISOR_PROMPT",
    "EXTRACTION_PROMPT",
    "EVALUATION_PROMPT",
    "SYNTHESIS_PROMPT",
    "get_prompt",
    "list_available_prompts",
]
