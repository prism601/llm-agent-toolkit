"""Base agent implementation."""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from llm_agent_toolkit.llm.base import BaseLLM
from llm_agent_toolkit.tools.base import BaseTool

logger = logging.getLogger(__name__)


class AgentStrategy(str, Enum):
    """Agent reasoning strategies."""

    REACT = "react"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    ROUTER = "router"


class StepType(str, Enum):
    """Types of agent steps."""

    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    ANSWER = "answer"
    ERROR = "error"


class AgentStep(BaseModel):
    """Single step in agent execution."""

    step_type: StepType
    content: str
    tool_name: Optional[str] = None
    tool_input: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """Result of agent execution."""

    success: bool
    answer: str
    steps: List[AgentStep] = Field(default_factory=list)
    total_tokens: int = 0
    total_cost: float = 0.0
    execution_time: float = 0.0
    iterations: int = 0
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def get_steps_by_type(self, step_type: StepType) -> List[AgentStep]:
        """Get all steps of a specific type."""
        return [step for step in self.steps if step.step_type == step_type]

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return self.model_dump()


@dataclass
class AgentConfig:
    """Configuration for agent."""

    max_iterations: int = 10
    max_execution_time: float = 300.0  # 5 minutes
    verbose: bool = False
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int = 2000
    stop_sequences: List[str] = field(default_factory=lambda: ["\nObservation:"])
    allow_code_execution: bool = True
    enable_memory: bool = True
    memory_window: int = 10  # Number of recent steps to keep in context


class Agent(ABC):
    """Base agent class."""

    def __init__(
        self,
        llm: BaseLLM,
        tools: List[BaseTool],
        config: Optional[AgentConfig] = None,
        strategy: Optional[Union[AgentStrategy, str]] = None,
    ):
        """
        Initialize agent.

        Args:
            llm: Language model to use
            tools: List of tools available to the agent
            config: Agent configuration
            strategy: Agent strategy (react, chain_of_thought, router)
        """
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.config = config or AgentConfig()
        self.strategy = AgentStrategy(strategy) if strategy else AgentStrategy.REACT

        # State
        self.steps: List[AgentStep] = []
        self.iteration = 0
        self.total_tokens = 0

    def add_tool(self, tool: BaseTool) -> None:
        """Add a tool to the agent."""
        self.tools[tool.name] = tool

    def remove_tool(self, tool_name: str) -> None:
        """Remove a tool from the agent."""
        if tool_name in self.tools:
            del self.tools[tool_name]

    def get_tool(self, tool_name: str) -> Optional[BaseTool]:
        """Get a tool by name."""
        return self.tools.get(tool_name)

    def reset(self) -> None:
        """Reset agent state."""
        self.steps = []
        self.iteration = 0
        self.total_tokens = 0

    def add_step(
        self,
        step_type: StepType,
        content: str,
        tool_name: Optional[str] = None,
        tool_input: Optional[Dict[str, Any]] = None,
        **metadata: Any,
    ) -> None:
        """Add a step to the execution trace."""
        step = AgentStep(
            step_type=step_type,
            content=content,
            tool_name=tool_name,
            tool_input=tool_input,
            metadata=metadata,
        )
        self.steps.append(step)

        if self.config.verbose:
            self._log_step(step)

    def _log_step(self, step: AgentStep) -> None:
        """Log a step."""
        prefix = f"[{step.step_type.value.upper()}]"
        if step.tool_name:
            prefix += f" [{step.tool_name}]"

        logger.info(f"{prefix} {step.content[:200]}")

    def _get_tools_description(self) -> str:
        """Get description of all available tools."""
        if not self.tools:
            return "No tools available."

        descriptions = []
        for tool in self.tools.values():
            desc = f"- {tool.name}: {tool.description}"
            if tool.parameters:
                params = ", ".join(
                    f"{name}({info.get('type', 'any')})"
                    for name, info in tool.parameters.items()
                )
                desc += f"\n  Parameters: {params}"
            descriptions.append(desc)

        return "\n".join(descriptions)

    def _execute_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> str:
        """Execute a tool and return the result."""
        tool = self.get_tool(tool_name)
        if not tool:
            error_msg = f"Tool '{tool_name}' not found. Available tools: {list(self.tools.keys())}"
            self.add_step(StepType.ERROR, error_msg)
            return error_msg

        try:
            # Validate and convert input
            if isinstance(tool_input, str):
                try:
                    tool_input = json.loads(tool_input)
                except json.JSONDecodeError:
                    # Treat as single parameter
                    tool_input = {"query": tool_input}

            result = tool.run(**tool_input)
            return str(result)

        except Exception as e:
            error_msg = f"Error executing tool '{tool_name}': {str(e)}"
            logger.exception(error_msg)
            self.add_step(StepType.ERROR, error_msg, tool_name=tool_name, error=str(e))
            return error_msg

    @abstractmethod
    def _create_prompt(self, task: str) -> str:
        """Create prompt for the agent. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def _parse_response(self, response: str) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        """
        Parse LLM response to extract thought, action, and action input.

        Returns:
            Tuple of (thought, action_name, action_input)
        """
        pass

    @abstractmethod
    def _should_continue(self, response: str) -> bool:
        """Determine if agent should continue iterating."""
        pass

    def run(self, task: str, **kwargs: Any) -> AgentResult:
        """
        Run the agent on a task.

        Args:
            task: Task description
            **kwargs: Additional arguments

        Returns:
            AgentResult with the execution trace and final answer
        """
        import time

        start_time = time.time()
        self.reset()

        try:
            return self._run_loop(task, **kwargs)

        except Exception as e:
            error_msg = f"Agent execution failed: {str(e)}"
            logger.exception(error_msg)
            self.add_step(StepType.ERROR, error_msg)

            return AgentResult(
                success=False,
                answer="",
                steps=self.steps,
                total_tokens=self.total_tokens,
                execution_time=time.time() - start_time,
                iterations=self.iteration,
                error=error_msg,
            )

    @abstractmethod
    def _run_loop(self, task: str, **kwargs: Any) -> AgentResult:
        """Execute the main agent loop. Must be implemented by subclasses."""
        pass

    async def arun(self, task: str, **kwargs: Any) -> AgentResult:
        """Async version of run."""
        import asyncio

        return await asyncio.to_thread(self.run, task, **kwargs)


def create_agent(
    llm: BaseLLM,
    tools: List[BaseTool],
    strategy: Union[AgentStrategy, str] = AgentStrategy.REACT,
    config: Optional[AgentConfig] = None,
) -> Agent:
    """
    Factory function to create an agent.

    Args:
        llm: Language model
        tools: List of tools
        strategy: Agent strategy
        config: Agent configuration

    Returns:
        Agent instance
    """
    from llm_agent_toolkit.agents.chain_of_thought import ChainOfThoughtAgent
    from llm_agent_toolkit.agents.react import ReActAgent
    from llm_agent_toolkit.agents.router import RouterAgent

    strategy = AgentStrategy(strategy)

    if strategy == AgentStrategy.REACT:
        return ReActAgent(llm=llm, tools=tools, config=config)
    elif strategy == AgentStrategy.CHAIN_OF_THOUGHT:
        return ChainOfThoughtAgent(llm=llm, tools=tools, config=config)
    elif strategy == AgentStrategy.ROUTER:
        return RouterAgent(llm=llm, tools=tools, config=config)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
