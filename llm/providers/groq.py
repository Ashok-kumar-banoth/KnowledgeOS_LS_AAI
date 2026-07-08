"""Groq provider implementation for KnowledgeOS."""

from __future__ import annotations

import logging
from typing import Optional, Type, TypeVar

from groq import Groq

from llm.providers.base import BaseLLMProvider
from llm.schemas import LLMResponse, StructuredLLMResponse

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=StructuredLLMResponse)


class GroqProvider(BaseLLMProvider):
    """Provider implementation for Groq inference engine."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        super().__init__(api_key=api_key, model_name=model_name)

    def initialize(self) -> None:
        try:
            if not self.api_key:
                logger.warning("GROQ_API_KEY not set - Groq provider will remain uninitialized")
                self.initialized = False
                return

            logger.info("Initializing Groq provider")
            self.client = Groq(api_key=self.api_key)
            self.initialized = True
            logger.info("Groq provider initialized successfully")
        except Exception as exc:
            logger.error("Failed to initialize Groq provider: %s", exc)
            self.initialized = False
            raise

    def generate(self, prompt: str) -> LLMResponse:
        if self.client is None:
            return LLMResponse(content="", model=self.model_name or "groq", success=False, error="Groq provider not initialized")

        try:
            logger.debug("Generating Groq response")
            response = self.client.chat.completions.create(
                model=self.model_name or "llama-3.1-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=2048,
            )
            content = response.choices[0].message.content
            return LLMResponse(content=content, model=self.model_name or "groq", success=True)
        except Exception as exc:
            logger.error("Groq generation failed: %s", exc)
            return LLMResponse(content="", model=self.model_name or "groq", success=False, error=str(exc))

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: Optional[str] = None,
    ) -> T:
        try:
            schema_instructions = f"""
            Generate a response in JSON format matching this schema:
            {response_schema.model_json_schema()}

            Ensure all required fields are present.
            """
            full_prompt = (
                f"{system_prompt}\n\n{schema_instructions}\n\nQuery: {prompt}"
                if system_prompt
                else f"{schema_instructions}\n\nQuery: {prompt}"
            )
            response = self.generate(full_prompt)
            if not response.success:
                raise ValueError(response.error or "Generation failed")

            import json
            import re

            json_match = re.search(r"\{.*\}", response.content, re.DOTALL)
            if not json_match:
                raise ValueError("No JSON found in response")

            json_data = json.loads(json_match.group(0))
            return response_schema(**json_data)
        except Exception as exc:
            logger.error("Groq structured generation failed: %s", exc)
            raise
