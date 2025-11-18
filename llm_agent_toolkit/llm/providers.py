"""LLM provider implementations."""

import logging
from typing import Any, Dict, List, Optional

from llm_agent_toolkit.llm.base import BaseLLM, LLMConfig, LLMResponse

logger = logging.getLogger(__name__)


class OllamaProvider(BaseLLM):
    """Ollama local LLM provider."""

    def __init__(
        self,
        model: str = "llama2",
        base_url: str = "http://localhost:11434",
        **kwargs: Any,
    ):
        """
        Initialize Ollama provider.

        Args:
            model: Model name (e.g., "llama2", "codellama", "mistral")
            base_url: Ollama API base URL
            **kwargs: Additional configuration
        """
        config = LLMConfig(model=model, api_base=base_url, **kwargs)
        super().__init__(config=config)

    def _generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate using Ollama."""
        try:
            import httpx

            url = f"{self.config.api_base}/api/generate"

            payload = {
                "model": self.config.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature or self.config.temperature,
                    "num_predict": max_tokens or self.config.max_tokens,
                },
            }

            if stop:
                payload["options"]["stop"] = stop

            response = httpx.post(url, json=payload, timeout=self.config.timeout)
            response.raise_for_status()

            data = response.json()

            return LLMResponse(
                text=data.get("response", ""),
                tokens_used=data.get("eval_count", 0),
                model=self.config.model,
                metadata=data,
            )

        except ImportError:
            raise ImportError("httpx is required for Ollama. Install with: pip install httpx")
        except Exception as e:
            logger.exception("Ollama generation failed")
            raise RuntimeError(f"Ollama generation failed: {str(e)}") from e

    async def _agenerate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Async generate using Ollama."""
        try:
            import httpx

            url = f"{self.config.api_base}/api/generate"

            payload = {
                "model": self.config.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature or self.config.temperature,
                    "num_predict": max_tokens or self.config.max_tokens,
                },
            }

            if stop:
                payload["options"]["stop"] = stop

            async with httpx.AsyncClient() as client:
                response = await client.post(url, json=payload, timeout=self.config.timeout)
                response.raise_for_status()

                data = response.json()

                return LLMResponse(
                    text=data.get("response", ""),
                    tokens_used=data.get("eval_count", 0),
                    model=self.config.model,
                    metadata=data,
                )

        except Exception as e:
            logger.exception("Async Ollama generation failed")
            raise RuntimeError(f"Async Ollama generation failed: {str(e)}") from e


class VLLMProvider(BaseLLM):
    """vLLM local server provider."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000",
        **kwargs: Any,
    ):
        """
        Initialize vLLM provider.

        Args:
            model: Model name
            base_url: vLLM API base URL
            **kwargs: Additional configuration
        """
        config = LLMConfig(model=model, api_base=base_url, **kwargs)
        super().__init__(config=config)

    def _generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate using vLLM."""
        try:
            import httpx

            url = f"{self.config.api_base}/v1/completions"

            payload = {
                "model": self.config.model,
                "prompt": prompt,
                "temperature": temperature or self.config.temperature,
                "max_tokens": max_tokens or self.config.max_tokens,
            }

            if stop:
                payload["stop"] = stop

            response = httpx.post(url, json=payload, timeout=self.config.timeout)
            response.raise_for_status()

            data = response.json()
            choice = data["choices"][0]

            return LLMResponse(
                text=choice["text"],
                tokens_used=data.get("usage", {}).get("total_tokens", 0),
                model=self.config.model,
                finish_reason=choice.get("finish_reason"),
                metadata=data,
            )

        except Exception as e:
            logger.exception("vLLM generation failed")
            raise RuntimeError(f"vLLM generation failed: {str(e)}") from e

    async def _agenerate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Async generate using vLLM."""
        try:
            import httpx

            url = f"{self.config.api_base}/v1/completions"

            payload = {
                "model": self.config.model,
                "prompt": prompt,
                "temperature": temperature or self.config.temperature,
                "max_tokens": max_tokens or self.config.max_tokens,
            }

            if stop:
                payload["stop"] = stop

            async with httpx.AsyncClient() as client:
                response = await client.post(url, json=payload, timeout=self.config.timeout)
                response.raise_for_status()

                data = response.json()
                choice = data["choices"][0]

                return LLMResponse(
                    text=choice["text"],
                    tokens_used=data.get("usage", {}).get("total_tokens", 0),
                    model=self.config.model,
                    finish_reason=choice.get("finish_reason"),
                    metadata=data,
                )

        except Exception as e:
            logger.exception("Async vLLM generation failed")
            raise RuntimeError(f"Async vLLM generation failed: {str(e)}") from e


class OpenAIProvider(BaseLLM):
    """OpenAI API provider (optional, for comparison)."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo-instruct",
        api_key: Optional[str] = None,
        **kwargs: Any,
    ):
        """
        Initialize OpenAI provider.

        Args:
            model: Model name
            api_key: OpenAI API key
            **kwargs: Additional configuration
        """
        config = LLMConfig(model=model, api_key=api_key, **kwargs)
        super().__init__(config=config)

    def _generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate using OpenAI."""
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.config.api_key)

            response = client.completions.create(
                model=self.config.model,
                prompt=prompt,
                temperature=temperature or self.config.temperature,
                max_tokens=max_tokens or self.config.max_tokens,
                stop=stop,
            )

            choice = response.choices[0]

            return LLMResponse(
                text=choice.text,
                tokens_used=response.usage.total_tokens,
                model=response.model,
                finish_reason=choice.finish_reason,
            )

        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")
        except Exception as e:
            logger.exception("OpenAI generation failed")
            raise RuntimeError(f"OpenAI generation failed: {str(e)}") from e

    async def _agenerate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Async generate using OpenAI."""
        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=self.config.api_key)

            response = await client.completions.create(
                model=self.config.model,
                prompt=prompt,
                temperature=temperature or self.config.temperature,
                max_tokens=max_tokens or self.config.max_tokens,
                stop=stop,
            )

            choice = response.choices[0]

            return LLMResponse(
                text=choice.text,
                tokens_used=response.usage.total_tokens,
                model=response.model,
                finish_reason=choice.finish_reason,
            )

        except Exception as e:
            logger.exception("Async OpenAI generation failed")
            raise RuntimeError(f"Async OpenAI generation failed: {str(e)}") from e


class AnthropicProvider(BaseLLM):
    """Anthropic Claude API provider (optional)."""

    def __init__(
        self,
        model: str = "claude-3-haiku-20240307",
        api_key: Optional[str] = None,
        **kwargs: Any,
    ):
        """
        Initialize Anthropic provider.

        Args:
            model: Model name
            api_key: Anthropic API key
            **kwargs: Additional configuration
        """
        config = LLMConfig(model=model, api_key=api_key, **kwargs)
        super().__init__(config=config)

    def _generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate using Anthropic."""
        try:
            from anthropic import Anthropic

            client = Anthropic(api_key=self.config.api_key)

            response = client.messages.create(
                model=self.config.model,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature or self.config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )

            text = response.content[0].text

            return LLMResponse(
                text=text,
                tokens_used=response.usage.input_tokens + response.usage.output_tokens,
                model=response.model,
                finish_reason=response.stop_reason,
            )

        except ImportError:
            raise ImportError("anthropic package required. Install with: pip install anthropic")
        except Exception as e:
            logger.exception("Anthropic generation failed")
            raise RuntimeError(f"Anthropic generation failed: {str(e)}") from e

    async def _agenerate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Async generate using Anthropic."""
        try:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(api_key=self.config.api_key)

            response = await client.messages.create(
                model=self.config.model,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature or self.config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )

            text = response.content[0].text

            return LLMResponse(
                text=text,
                tokens_used=response.usage.input_tokens + response.usage.output_tokens,
                model=response.model,
                finish_reason=response.stop_reason,
            )

        except Exception as e:
            logger.exception("Async Anthropic generation failed")
            raise RuntimeError(f"Async Anthropic generation failed: {str(e)}") from e
