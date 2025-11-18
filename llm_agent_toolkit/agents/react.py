"""ReAct (Reasoning and Acting) agent implementation."""

import re
import time
from typing import Any, Dict, Optional

from llm_agent_toolkit.agents.base import Agent, AgentConfig, AgentResult, StepType
from llm_agent_toolkit.prompts.templates import REACT_SYSTEM_PROMPT, REACT_USER_PROMPT


class ReActAgent(Agent):
    """
    ReAct agent that interleaves reasoning (thoughts) and actions.

    Based on the ReAct paper: https://arxiv.org/abs/2210.03629

    The agent follows this loop:
    1. Thought: Reason about what to do next
    2. Action: Execute a tool
    3. Observation: Observe the result
    4. Repeat until the task is complete
    """

    def _create_prompt(self, task: str) -> str:
        """Create ReAct-style prompt."""
        tools_desc = self._get_tools_description()

        # Build conversation history from steps
        history = []
        for step in self.steps[-self.config.memory_window :]:
            if step.step_type == StepType.THOUGHT:
                history.append(f"Thought: {step.content}")
            elif step.step_type == StepType.ACTION:
                history.append(f"Action: {step.tool_name}")
                if step.tool_input:
                    history.append(f"Action Input: {step.tool_input}")
            elif step.step_type == StepType.OBSERVATION:
                history.append(f"Observation: {step.content}")

        history_str = "\n".join(history) if history else ""

        system_prompt = REACT_SYSTEM_PROMPT.format(
            tools=tools_desc,
            max_iterations=self.config.max_iterations,
        )

        user_prompt = REACT_USER_PROMPT.format(
            task=task,
            history=history_str,
        )

        # Combine for single-turn models
        return f"{system_prompt}\n\n{user_prompt}"

    def _parse_response(
        self, response: str
    ) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        """
        Parse ReAct response format.

        Expected format:
        Thought: [reasoning]
        Action: [tool_name]
        Action Input: {"param": "value"}

        Or:
        Thought: [reasoning]
        Final Answer: [answer]
        """
        thought = None
        action = None
        action_input = None

        # Extract thought
        thought_match = re.search(r"Thought:\s*(.+?)(?=\n(?:Action|Final Answer):|$)", response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()

        # Check for final answer
        final_answer_match = re.search(r"Final Answer:\s*(.+)", response, re.DOTALL)
        if final_answer_match:
            return thought, "final_answer", {"answer": final_answer_match.group(1).strip()}

        # Extract action
        action_match = re.search(r"Action:\s*(\w+)", response)
        if action_match:
            action = action_match.group(1).strip()

        # Extract action input
        action_input_match = re.search(
            r"Action Input:\s*(\{.+?\}|\[.+?\]|.+?)(?=\n\w+:|$)", response, re.DOTALL
        )
        if action_input_match:
            action_input_str = action_input_match.group(1).strip()
            try:
                import json

                action_input = json.loads(action_input_str)
            except json.JSONDecodeError:
                # If not JSON, treat as simple string query
                action_input = {"query": action_input_str}

        return thought, action, action_input

    def _should_continue(self, response: str) -> bool:
        """Check if response contains 'Final Answer'."""
        return "Final Answer:" not in response

    def _run_loop(self, task: str, **kwargs: Any) -> AgentResult:
        """Execute the ReAct loop."""
        start_time = time.time()
        final_answer = None

        for iteration in range(self.config.max_iterations):
            self.iteration = iteration + 1

            # Check timeout
            if time.time() - start_time > self.config.max_execution_time:
                self.add_step(
                    StepType.ERROR,
                    f"Execution timeout after {self.config.max_execution_time}s",
                )
                break

            # Generate response
            prompt = self._create_prompt(task)
            response = self.llm.generate(
                prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stop=self.config.stop_sequences,
            )

            # Track tokens (if available)
            if hasattr(self.llm, "last_token_count"):
                self.total_tokens += self.llm.last_token_count

            # Parse response
            thought, action, action_input = self._parse_response(response)

            # Add thought step
            if thought:
                self.add_step(StepType.THOUGHT, thought)

            # Check for final answer
            if action == "final_answer" and action_input:
                final_answer = action_input.get("answer", "")
                self.add_step(StepType.ANSWER, final_answer)
                break

            # Execute action
            if action and action_input:
                self.add_step(
                    StepType.ACTION,
                    f"Executing {action}",
                    tool_name=action,
                    tool_input=action_input,
                )

                observation = self._execute_tool(action, action_input)
                self.add_step(StepType.OBSERVATION, observation)

            # Check if should continue
            if not self._should_continue(response):
                break

        # Build result
        execution_time = time.time() - start_time

        if final_answer is None:
            # No final answer found - extract from last observation or thought
            answer_steps = [s for s in self.steps if s.step_type == StepType.ANSWER]
            if answer_steps:
                final_answer = answer_steps[-1].content
            else:
                final_answer = "Agent reached max iterations without providing a final answer."
                self.add_step(StepType.ERROR, final_answer)

        return AgentResult(
            success=final_answer is not None and "error" not in final_answer.lower(),
            answer=final_answer or "",
            steps=self.steps,
            total_tokens=self.total_tokens,
            execution_time=execution_time,
            iterations=self.iteration,
        )
