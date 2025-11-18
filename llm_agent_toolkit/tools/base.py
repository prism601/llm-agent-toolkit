"""Base tool implementation."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ToolResult(BaseModel):
    """Result from a tool execution."""

    success: bool
    output: str
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def __str__(self) -> str:
        """String representation."""
        if self.success:
            return self.output
        else:
            return f"Error: {self.error}"


class BaseTool(ABC):
    """Base class for all tools."""

    name: str = "base_tool"
    description: str = "Base tool description"
    parameters: Dict[str, Any] = {}

    def __init__(self, **kwargs: Any):
        """Initialize tool with configuration."""
        for key, value in kwargs.items():
            setattr(self, key, value)

    @abstractmethod
    def _run(self, **kwargs: Any) -> str:
        """
        Run the tool synchronously.

        Must be implemented by subclasses.

        Returns:
            String result of the tool execution
        """
        pass

    async def _arun(self, **kwargs: Any) -> str:
        """
        Run the tool asynchronously.

        Default implementation calls _run in a thread pool.
        Override for true async support.
        """
        import asyncio

        return await asyncio.to_thread(self._run, **kwargs)

    def run(self, **kwargs: Any) -> ToolResult:
        """
        Execute the tool and return a ToolResult.

        Args:
            **kwargs: Tool-specific arguments

        Returns:
            ToolResult with output or error
        """
        try:
            logger.info(f"Running tool: {self.name} with args: {kwargs}")
            output = self._run(**kwargs)
            return ToolResult(success=True, output=output)

        except Exception as e:
            error_msg = f"Tool {self.name} failed: {str(e)}"
            logger.exception(error_msg)
            return ToolResult(success=False, output="", error=error_msg)

    async def arun(self, **kwargs: Any) -> ToolResult:
        """
        Execute the tool asynchronously.

        Args:
            **kwargs: Tool-specific arguments

        Returns:
            ToolResult with output or error
        """
        try:
            logger.info(f"Running tool (async): {self.name} with args: {kwargs}")
            output = await self._arun(**kwargs)
            return ToolResult(success=True, output=output)

        except Exception as e:
            error_msg = f"Tool {self.name} failed: {str(e)}"
            logger.exception(error_msg)
            return ToolResult(success=False, output="", error=error_msg)

    def validate_input(self, **kwargs: Any) -> bool:
        """
        Validate input parameters.

        Args:
            **kwargs: Parameters to validate

        Returns:
            True if valid, raises ValueError if not
        """
        if not self.parameters:
            return True

        for param_name, param_info in self.parameters.items():
            required = param_info.get("required", False)

            if required and param_name not in kwargs:
                raise ValueError(f"Required parameter '{param_name}' missing")

        return True

    def get_schema(self) -> Dict[str, Any]:
        """Get JSON schema for the tool."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(name={self.name})"
