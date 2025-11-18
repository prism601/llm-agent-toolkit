"""Chain-of-Thought agent implementation."""

import json
import re
import time
from typing import Any, Dict, List, Optional

from llm_agent_toolkit.agents.base import Agent, AgentConfig, AgentResult, StepType
from llm_agent_toolkit.prompts.templates import COT_SYSTEM_PROMPT, COT_USER_PROMPT


class ChainOfThoughtAgent(Agent):
    """
    Chain-of-Thought agent that plans before acting.

    The agent:
    1. Breaks down the problem into steps
    2. Reasons through each step
    3. Creates a plan
    4. Executes the plan using available tools
    """

    def _create_planning_prompt(self, task: str) -> str:
        """Create prompt for planning phase."""
        tools_desc = self._get_tools_description()

        return f"""You are a helpful AI agent. Your task is to break down the following problem into clear, actionable steps.

Available Tools:
{tools_desc}

Task: {task}

Please provide:
1. A step-by-step plan to accomplish this task
2. For each step, specify which tool (if any) to use

Format your response as:
Plan:
1. [Step 1 description] - Tool: [tool_name or "none"]
2. [Step 2 description] - Tool: [tool_name or "none"]
...

After creating the plan, you will execute it step by step.
"""

    def _create_execution_prompt(self, task: str, plan: List[Dict[str, str]], current_step: int) -> str:
        """Create prompt for execution phase."""
        tools_desc = self._get_tools_description()

        # Get current step details
        step_info = plan[current_step] if current_step < len(plan) else None
        if not step_info:
            return ""

        # Build context from previous steps
        previous_results = []
        for i, step in enumerate(self.steps[-10:]):  # Last 10 steps
            if step.step_type == StepType.OBSERVATION:
                previous_results.append(f"Step {i + 1} Result: {step.content[:200]}")

        context = "\n".join(previous_results) if previous_results else "No previous results."

        return f"""You are executing a plan to complete a task.

Task: {task}

Current Step ({current_step + 1}/{len(plan)}): {step_info['description']}
Required Tool: {step_info['tool']}

Previous Results:
{context}

Available Tools:
{tools_desc}

Execute the current step. If using a tool, provide the input in JSON format:
Action: [tool_name]
Action Input: {{"param": "value"}}

If this is the final step, provide:
Final Answer: [your answer]
"""

    def _parse_plan(self, response: str) -> List[Dict[str, str]]:
        """Parse the planning response into structured steps."""
        plan = []

        # Find the plan section
        plan_match = re.search(r"Plan:\s*\n(.+?)(?=\n\n|\Z)", response, re.DOTALL)
        if not plan_match:
            return plan

        plan_text = plan_match.group(1)

        # Parse each step
        step_pattern = r"(\d+)\.\s*(.+?)\s*-\s*Tool:\s*(\w+|none)"
        for match in re.finditer(step_pattern, plan_text, re.IGNORECASE):
            step_num, description, tool = match.groups()
            plan.append(
                {
                    "step": int(step_num),
                    "description": description.strip(),
                    "tool": tool.strip() if tool.lower() != "none" else None,
                }
            )

        return plan

    def _parse_response(
        self, response: str
    ) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        """Parse execution response."""
        thought = None
        action = None
        action_input = None

        # Check for final answer
        final_answer_match = re.search(r"Final Answer:\s*(.+)", response, re.DOTALL)
        if final_answer_match:
            return None, "final_answer", {"answer": final_answer_match.group(1).strip()}

        # Extract action
        action_match = re.search(r"Action:\s*(\w+)", response)
        if action_match:
            action = action_match.group(1).strip()

        # Extract action input
        action_input_match = re.search(
            r"Action Input:\s*(\{.+?\}|\[.+?\])", response, re.DOTALL
        )
        if action_input_match:
            try:
                action_input = json.loads(action_input_match.group(1).strip())
            except json.JSONDecodeError:
                action_input = {"query": action_input_match.group(1).strip()}

        return thought, action, action_input

    def _should_continue(self, response: str) -> bool:
        """Check if should continue execution."""
        return "Final Answer:" not in response

    def _run_loop(self, task: str, **kwargs: Any) -> AgentResult:
        """Execute the Chain-of-Thought loop."""
        start_time = time.time()

        # Phase 1: Planning
        planning_prompt = self._create_planning_prompt(task)
        planning_response = self.llm.generate(
            planning_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        self.add_step(StepType.THOUGHT, f"Planning:\n{planning_response}")

        # Parse plan
        plan = self._parse_plan(planning_response)
        if not plan:
            # Fallback: treat as single-step task
            plan = [{"step": 1, "description": task, "tool": None}]

        self.add_step(
            StepType.THOUGHT,
            f"Created plan with {len(plan)} steps",
            plan=plan,
        )

        # Phase 2: Execution
        final_answer = None

        for step_idx in range(len(plan)):
            self.iteration = step_idx + 1

            # Check timeout
            if time.time() - start_time > self.config.max_execution_time:
                self.add_step(
                    StepType.ERROR,
                    f"Execution timeout after {self.config.max_execution_time}s",
                )
                break

            # Generate execution prompt
            execution_prompt = self._create_execution_prompt(task, plan, step_idx)
            response = self.llm.generate(
                execution_prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )

            # Parse response
            thought, action, action_input = self._parse_response(response)

            # Check for final answer
            if action == "final_answer" and action_input:
                final_answer = action_input.get("answer", "")
                self.add_step(StepType.ANSWER, final_answer)
                break

            # Execute action if specified
            if action and action_input:
                self.add_step(
                    StepType.ACTION,
                    f"Step {step_idx + 1}: {plan[step_idx]['description']}",
                    tool_name=action,
                    tool_input=action_input,
                )

                observation = self._execute_tool(action, action_input)
                self.add_step(StepType.OBSERVATION, observation)

        # Build result
        execution_time = time.time() - start_time

        if final_answer is None:
            # Try to construct answer from observations
            observations = [s.content for s in self.steps if s.step_type == StepType.OBSERVATION]
            if observations:
                final_answer = f"Task completed. Results:\n" + "\n".join(observations[-3:])
            else:
                final_answer = "Task completed but no final answer was provided."

        return AgentResult(
            success=True,
            answer=final_answer,
            steps=self.steps,
            total_tokens=self.total_tokens,
            execution_time=execution_time,
            iterations=self.iteration,
        )
