"""Gemini provider implementation for KnowledgeOS."""

from __future__ import annotations

import importlib
import logging
from typing import Optional, Type, TypeVar

from llm.providers.base import BaseLLMProvider
from llm.schemas import LLMResponse, StructuredLLMResponse


genai = importlib.import_module("google.generativeai")

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=StructuredLLMResponse)


class GeminiProvider(BaseLLMProvider):
    """Provider implementation for Google Gemini."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        super().__init__(api_key=api_key, model_name=model_name)

    def initialize(self) -> None:
        try:
            if not self.api_key:
                logger.warning("GEMINI_API_KEY not set - Gemini provider will remain uninitialized")
                self.initialized = False
                return

            logger.info("Initializing Gemini provider")
            from llm.client import genai as client_genai

            target_genai = client_genai if hasattr(client_genai, "configure") else genai
            if hasattr(target_genai, "configure"):
                target_genai.configure(api_key=self.api_key)

            model_name = self.model_name or "gemini-3.5-flash-lite"
            if hasattr(target_genai, "GenerativeModel"):
                self.client = target_genai.GenerativeModel(
                    model_name=model_name,
                    generation_config={"temperature": 0.7, "max_output_tokens": 2048},
                )
            else:
                self.client = None
            self.initialized = True
            logger.info("Gemini provider initialized successfully")
        except Exception as exc:
            logger.error("Failed to initialize Gemini provider: %s", exc)
            self.initialized = False
            raise

    def generate(self, prompt: str) -> LLMResponse:
        if self.client is None:
            return LLMResponse(content="", model=self.model_name or "gemini", success=False, error="Gemini provider not initialized")

        try:
            logger.debug("Generating Gemini response")
            response = self.client.generate_content(prompt)
            return LLMResponse(content=response.text, model=self.model_name or "gemini", success=True)
        except Exception as exc:
            logger.error("Gemini generation failed: %s", exc)
            return LLMResponse(content="", model=self.model_name or "gemini", success=False, error=str(exc))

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
            logger.error("Gemini structured generation failed: %s", exc)
            raise
