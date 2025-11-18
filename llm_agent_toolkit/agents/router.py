"""Router agent that intelligently selects and routes to specialized agents."""

import time
from typing import Any, Dict, List, Optional

from llm_agent_toolkit.agents.base import Agent, AgentConfig, AgentResult, StepType
from llm_agent_toolkit.agents.chain_of_thought import ChainOfThoughtAgent
from llm_agent_toolkit.agents.react import ReActAgent


class RouterAgent(Agent):
    """
    Router agent that selects the best strategy based on the task.

    Analyzes the task and routes to either:
    - ReAct: For exploratory, iterative tasks
    - Chain-of-Thought: For planning-heavy, sequential tasks
    """

    def __init__(self, *args: Any, **kwargs: Any):
        """Initialize router agent."""
        super().__init__(*args, **kwargs)

        # Create sub-agents
        self.react_agent = ReActAgent(
            llm=self.llm, tools=list(self.tools.values()), config=self.config
        )
        self.cot_agent = ChainOfThoughtAgent(
            llm=self.llm, tools=list(self.tools.values()), config=self.config
        )

    def _create_routing_prompt(self, task: str) -> str:
        """Create prompt for routing decision."""
        return f"""You are a routing agent that selects the best problem-solving strategy.

Task: {task}

Available strategies:
1. ReAct (Reasoning and Acting): Best for exploratory tasks that require iterative problem-solving,
   trial and error, or gathering information through multiple tool calls.
   Examples: web research, debugging, data exploration

2. Chain-of-Thought: Best for tasks that benefit from upfront planning, have clear sequential steps,
   or require careful reasoning before action.
   Examples: multi-step calculations, structured data processing, complex workflows

Analyze the task and respond with ONLY ONE of:
- REACT
- CHAIN_OF_THOUGHT

Response:"""

    def _select_strategy(self, task: str) -> str:
        """Select the best strategy for the task."""
        prompt = self._create_routing_prompt(task)
        response = self.llm.generate(prompt, temperature=0.3, max_tokens=50)

        response = response.strip().upper()

        if "CHAIN_OF_THOUGHT" in response or "COT" in response:
            return "chain_of_thought"
        else:
            return "react"  # Default to ReAct

    def _create_prompt(self, task: str) -> str:
        """Not used in router agent."""
        return ""

    def _parse_response(
        self, response: str
    ) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        """Not used in router agent."""
        return None, None, None

    def _should_continue(self, response: str) -> bool:
        """Not used in router agent."""
        return False

    def _run_loop(self, task: str, **kwargs: Any) -> AgentResult:
        """Execute routing and delegation."""
        start_time = time.time()

        # Select strategy
        selected_strategy = self._select_strategy(task)
        self.add_step(
            StepType.THOUGHT,
            f"Selected strategy: {selected_strategy}",
            strategy=selected_strategy,
        )

        # Delegate to appropriate agent
        if selected_strategy == "chain_of_thought":
            result = self.cot_agent.run(task, **kwargs)
        else:
            result = self.react_agent.run(task, **kwargs)

        # Merge steps
        self.steps.extend(result.steps)
        self.total_tokens = result.total_tokens
        self.iteration = result.iterations

        # Update execution time
        execution_time = time.time() - start_time
        result.execution_time = execution_time

        return result
