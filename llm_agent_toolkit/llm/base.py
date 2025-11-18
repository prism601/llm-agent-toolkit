"""Base LLM interface."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class LLMResponse(BaseModel):
    """Response from LLM."""

    text: str
    tokens_used: int = 0
    model: str = ""
    finish_reason: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


@dataclass
class LLMConfig:
    """Configuration for LLM."""

    model: str
    temperature: float = 0.7
    max_tokens: int = 2000
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[List[str]] = None
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    timeout: int = 60
    max_retries: int = 3


class BaseLLM(ABC):
    """Base class for LLM providers."""

    def __init__(self, config: Optional[LLMConfig] = None, **kwargs: Any):
        """
        Initialize LLM.

        Args:
            config: LLM configuration
            **kwargs: Additional configuration options
        """
        if config:
            self.config = config
        else:
            # Build config from kwargs
            model = kwargs.pop("model", "default")
            self.config = LLMConfig(model=model, **kwargs)

        self.last_token_count = 0
        self.total_tokens = 0

    @abstractmethod
    def _generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """
        Generate completion from prompt.

        Must be implemented by subclasses.

        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stop: Stop sequences
            **kwargs: Additional provider-specific arguments

        Returns:
            LLMResponse with generated text
        """
        pass

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate completion and return text.

        Args:
            prompt: Input prompt
            temperature: Sampling temperature (uses config default if None)
            max_tokens: Maximum tokens (uses config default if None)
            stop: Stop sequences (uses config default if None)
            **kwargs: Additional arguments

        Returns:
            Generated text
        """
        # Use config defaults if not specified
        temperature = temperature if temperature is not None else self.config.temperature
        max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        stop = stop if stop is not None else self.config.stop

        try:
            response = self._generate(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop,
                **kwargs,
            )

            # Track tokens
            self.last_token_count = response.tokens_used
            self.total_tokens += response.tokens_used

            return response.text

        except Exception as e:
            logger.exception("LLM generation failed")
            raise RuntimeError(f"LLM generation failed: {str(e)}") from e

    @abstractmethod
    async def _agenerate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Async version of _generate."""
        pass

    async def agenerate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        """Async version of generate."""
        temperature = temperature if temperature is not None else self.config.temperature
        max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        stop = stop if stop is not None else self.config.stop

        try:
            response = await self._agenerate(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop,
                **kwargs,
            )

            self.last_token_count = response.tokens_used
            self.total_tokens += response.tokens_used

            return response.text

        except Exception as e:
            logger.exception("Async LLM generation failed")
            raise RuntimeError(f"Async LLM generation failed: {str(e)}") from e

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.

        Default implementation uses simple approximation.
        Override for accurate counting.
        """
        # Simple approximation: ~4 characters per token
        return len(text) // 4

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model."""
        return {
            "model": self.config.model,
            "provider": self.__class__.__name__,
            "total_tokens": self.total_tokens,
        }

    def reset_token_count(self) -> None:
        """Reset token counters."""
        self.last_token_count = 0
        self.total_tokens = 0
