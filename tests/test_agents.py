"""Tests for agents."""

import pytest

from llm_agent_toolkit.agents import AgentConfig, ReActAgent, ChainOfThoughtAgent, RouterAgent
from llm_agent_toolkit.llm.base import BaseLLM, LLMResponse
from llm_agent_toolkit.tools import BaseTool


class MockLLM(BaseLLM):
    """Mock LLM for testing."""

    def __init__(self, responses=None):
        super().__init__(model="mock")
        self.responses = responses or []
        self.call_count = 0

    def _generate(self, prompt, **kwargs):
        """Return mock response."""
        if self.call_count < len(self.responses):
            response = self.responses[self.call_count]
        else:
            response = "Final Answer: Test complete"

        self.call_count += 1

        return LLMResponse(
            text=response,
            tokens_used=10,
            model="mock"
        )

    async def _agenerate(self, prompt, **kwargs):
        """Async version."""
        return self._generate(prompt, **kwargs)


class MockTool(BaseTool):
    """Mock tool for testing."""

    name = "mock_tool"
    description = "A mock tool for testing"
    parameters = {
        "query": {
            "type": "string",
            "description": "Test query",
            "required": True,
        }
    }

    def _run(self, query, **kwargs):
        """Return mock result."""
        return f"Mock result for: {query}"


class TestReActAgent:
    """Test ReAct agent."""

    def test_agent_initialization(self):
        """Test agent initialization."""
        llm = MockLLM()
        tools = [MockTool()]
        agent = ReActAgent(llm=llm, tools=tools)

        assert agent.llm == llm
        assert len(agent.tools) == 1
        assert "mock_tool" in agent.tools

    def test_simple_task(self):
        """Test simple task execution."""
        responses = [
            "Thought: I need to use the mock tool\nAction: mock_tool\nAction Input: {\"query\": \"test\"}",
            "Thought: I have the result\nFinal Answer: Task completed successfully"
        ]

        llm = MockLLM(responses=responses)
        tools = [MockTool()]
        agent = ReActAgent(llm=llm, tools=tools)

        result = agent.run("Test task")

        assert result.success
        assert "Task completed" in result.answer
        assert result.iterations > 0

    def test_max_iterations(self):
        """Test max iterations limit."""
        # LLM that never provides final answer
        llm = MockLLM(responses=[
            "Thought: Still thinking\nAction: mock_tool\nAction Input: {\"query\": \"test\"}"
        ] * 20)

        tools = [MockTool()]
        config = AgentConfig(max_iterations=5)
        agent = ReActAgent(llm=llm, tools=tools, config=config)

        result = agent.run("Test task")

        assert result.iterations == 5

    def test_invalid_tool(self):
        """Test handling of invalid tool calls."""
        responses = [
            "Thought: Using invalid tool\nAction: invalid_tool\nAction Input: {\"query\": \"test\"}",
            "Final Answer: Handled error"
        ]

        llm = MockLLM(responses=responses)
        tools = [MockTool()]
        agent = ReActAgent(llm=llm, tools=tools)

        result = agent.run("Test task")

        # Should handle error gracefully
        assert result.iterations > 0


class TestChainOfThoughtAgent:
    """Test Chain-of-Thought agent."""

    def test_agent_initialization(self):
        """Test agent initialization."""
        llm = MockLLM()
        tools = [MockTool()]
        agent = ChainOfThoughtAgent(llm=llm, tools=tools)

        assert agent.llm == llm
        assert len(agent.tools) == 1

    def test_planning_phase(self):
        """Test planning phase."""
        responses = [
            "Plan:\n1. Use mock tool - Tool: mock_tool\n2. Finish - Tool: none",
            "Action: mock_tool\nAction Input: {\"query\": \"test\"}",
            "Final Answer: Plan executed"
        ]

        llm = MockLLM(responses=responses)
        tools = [MockTool()]
        agent = ChainOfThoughtAgent(llm=llm, tools=tools)

        result = agent.run("Test task")

        assert result.success
        assert result.iterations > 0


class TestRouterAgent:
    """Test Router agent."""

    def test_strategy_selection(self):
        """Test automatic strategy selection."""
        llm = MockLLM(responses=[
            "REACT",  # Strategy selection
            "Final Answer: Done"
        ])
        tools = [MockTool()]
        agent = RouterAgent(llm=llm, tools=tools)

        result = agent.run("Exploratory task")

        assert result.iterations > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
