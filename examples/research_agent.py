"""
Research agent example.

Demonstrates web research and report generation.
"""

from llm_agent_toolkit.agents import ChainOfThoughtAgent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import FileOperations, WebSearch
from llm_agent_toolkit.utils import setup_logging


def main():
    """Run research agent example."""
    setup_logging(level="INFO")

    # Initialize LLM
    llm = OllamaProvider(model="llama2", temperature=0.7, max_tokens=3000)

    # Create tools (research-focused)
    tools = [
        WebSearch(max_results=5),
        FileOperations(allowed_paths=["/tmp/research_output"]),
    ]

    # Create Chain-of-Thought agent (better for research tasks)
    agent = ChainOfThoughtAgent(llm=llm, tools=tools)

    # Research task
    task = """
    Research the latest developments in Large Language Models (LLMs) in 2024.
    Focus on:
    1. New model architectures
    2. Training techniques
    3. Applications

    Create a comprehensive report and save it to /tmp/research_output/llm_research_2024.md
    """

    print("\n" + "=" * 80)
    print("RESEARCH TASK")
    print("=" * 80)
    print(f"\nTask: {task}\n")

    result = agent.run(task)

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\nAnswer: {result.answer}")
    print(f"\nIterations: {result.iterations}")
    print(f"Execution time: {result.execution_time:.2f}s")
    print(f"Success: {result.success}")

    # Show the plan
    print("\n" + "=" * 80)
    print("EXECUTION PLAN")
    print("=" * 80 + "\n")

    for step in result.steps:
        if step.step_type.value == "thought" and "plan" in step.metadata:
            plan = step.metadata["plan"]
            for item in plan:
                print(f"{item['step']}. {item['description']}")
                if item["tool"]:
                    print(f"   Tool: {item['tool']}")
            break


if __name__ == "__main__":
    main()
