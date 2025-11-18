"""
Data analysis agent example.

Demonstrates data processing and analysis tasks.
"""

import os

from llm_agent_toolkit.agents import RouterAgent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import CodeExecutor, FileOperations
from llm_agent_toolkit.utils import setup_logging


def create_sample_data():
    """Create sample CSV data for analysis."""
    os.makedirs("/tmp/data_analysis", exist_ok=True)

    sample_data = """date,product,sales,revenue
2024-01-01,Widget A,10,100.00
2024-01-01,Widget B,15,225.00
2024-01-02,Widget A,12,120.00
2024-01-02,Widget B,8,120.00
2024-01-03,Widget A,20,200.00
2024-01-03,Widget B,18,270.00
2024-01-04,Widget A,15,150.00
2024-01-04,Widget B,22,330.00
2024-01-05,Widget A,25,250.00
2024-01-05,Widget B,30,450.00"""

    with open("/tmp/data_analysis/sales_data.csv", "w") as f:
        f.write(sample_data)

    print("Sample data created at /tmp/data_analysis/sales_data.csv")


def main():
    """Run data analysis agent example."""
    setup_logging(level="INFO")

    # Create sample data
    create_sample_data()

    # Initialize LLM
    llm = OllamaProvider(model="llama2", temperature=0.5, max_tokens=2000)

    # Create tools
    tools = [
        CodeExecutor(use_sandbox=True, allowed_imports=["math", "json", "statistics", "csv"]),
        FileOperations(allowed_paths=["/tmp/data_analysis"]),
    ]

    # Create router agent (automatically selects best strategy)
    agent = RouterAgent(llm=llm, tools=tools)

    # Analysis task
    task = """
    Analyze the sales data in /tmp/data_analysis/sales_data.csv.

    Calculate:
    1. Total revenue for each product
    2. Average daily sales for each product
    3. Which product performed better overall

    Save a summary report to /tmp/data_analysis/analysis_report.txt
    """

    print("\n" + "=" * 80)
    print("DATA ANALYSIS TASK")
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

    # Read the generated report
    if os.path.exists("/tmp/data_analysis/analysis_report.txt"):
        print("\n" + "=" * 80)
        print("GENERATED REPORT")
        print("=" * 80 + "\n")

        with open("/tmp/data_analysis/analysis_report.txt", "r") as f:
            print(f.read())


if __name__ == "__main__":
    main()
