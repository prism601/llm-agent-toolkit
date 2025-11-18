"""
Coding agent example.

Demonstrates code generation, execution, and testing.
"""

from llm_agent_toolkit.agents import ReActAgent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.safety import Sandbox
from llm_agent_toolkit.tools import CodeExecutor, FileOperations
from llm_agent_toolkit.utils import setup_logging


def main():
    """Run coding agent example."""
    setup_logging(level="INFO")

    # Initialize LLM (CodeLlama is better for coding tasks)
    llm = OllamaProvider(model="codellama", temperature=0.3, max_tokens=2000)

    # Create sandbox for safe code execution
    sandbox = Sandbox(
        timeout=30,
        allowed_imports=["math", "json", "datetime", "random", "re", "statistics"],
    )

    # Create tools
    tools = [
        CodeExecutor(
            use_sandbox=True,
            allowed_imports=["math", "json", "datetime", "random", "re", "statistics"],
        ),
        FileOperations(allowed_paths=["/tmp/code_output"]),
    ]

    # Create agent
    agent = ReActAgent(llm=llm, tools=tools)

    # Coding task
    task = """
    Write a Python function that finds all prime numbers up to n using the Sieve of Eratosthenes algorithm.
    Then test it with n=100 and save the results to /tmp/code_output/primes.txt.
    """

    print("\n" + "=" * 80)
    print("CODING TASK")
    print("=" * 80)
    print(f"\nTask: {task}\n")

    result = agent.run(task)

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\nAnswer: {result.answer}")
    print(f"\nIterations: {result.iterations}")
    print(f"Success: {result.success}")

    # Show code executions
    print("\n" + "=" * 80)
    print("CODE EXECUTIONS")
    print("=" * 80 + "\n")

    for step in result.steps:
        if step.step_type.value == "action" and step.tool_name == "code_executor":
            print(f"Code executed:")
            if step.tool_input and "code" in step.tool_input:
                print(step.tool_input["code"])
                print("\n")


if __name__ == "__main__":
    main()
