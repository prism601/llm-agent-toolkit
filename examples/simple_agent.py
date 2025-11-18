"""
Simple agent example.

Demonstrates basic agent usage with ReAct strategy.
"""

from llm_agent_toolkit.agents import ReActAgent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import CodeExecutor, FileOperations, WebSearch
from llm_agent_toolkit.utils import setup_logging


def main():
    """Run simple agent example."""
    # Setup logging
    setup_logging(level="INFO")

    # Initialize LLM (using Ollama with llama2)
    # Make sure Ollama is running: ollama serve
    # And model is pulled: ollama pull llama2
    llm = OllamaProvider(model="llama2", temperature=0.7)

    # Create tools
    tools = [
        WebSearch(max_results=3),
        CodeExecutor(use_sandbox=True),
        FileOperations(allowed_paths=["/tmp/agent_workspace"]),
    ]

    # Create agent
    agent = ReActAgent(llm=llm, tools=tools)

    # Simple task
    print("\n" + "=" * 80)
    print("SIMPLE CALCULATION TASK")
    print("=" * 80 + "\n")

    result = agent.run("Calculate the sum of squares from 1 to 10 using Python")

    print(f"\nAnswer: {result.answer}")
    print(f"Iterations: {result.iterations}")
    print(f"Success: {result.success}")

    # More complex task
    print("\n" + "=" * 80)
    print("INFORMATION GATHERING TASK")
    print("=" * 80 + "\n")

    result = agent.run(
        "Search for information about Python's asyncio library and save a brief summary to /tmp/agent_workspace/asyncio_summary.txt"
    )

    print(f"\nAnswer: {result.answer}")
    print(f"Iterations: {result.iterations}")
    print(f"Success: {result.success}")

    # Print execution steps
    print("\n" + "=" * 80)
    print("EXECUTION TRACE")
    print("=" * 80 + "\n")

    for i, step in enumerate(result.steps, 1):
        print(f"{i}. [{step.step_type.value.upper()}] {step.content[:100]}")
        if step.tool_name:
            print(f"   Tool: {step.tool_name}")


if __name__ == "__main__":
    main()
