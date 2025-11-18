"""Few-shot examples for different tasks and domains."""

from typing import Dict, List


class PromptExample:
    """Container for a prompt example."""

    def __init__(self, task: str, steps: List[str], answer: str, domain: str = "general"):
        self.task = task
        self.steps = steps
        self.answer = answer
        self.domain = domain

    def format_react(self) -> str:
        """Format as ReAct example."""
        formatted_steps = "\n".join(self.steps)
        return f"Task: {self.task}\n\n{formatted_steps}\n\nFinal Answer: {self.answer}"

    def format_cot(self) -> str:
        """Format as Chain-of-Thought example."""
        return self.format_react()  # Same format for now


# Research Examples
RESEARCH_EXAMPLES = [
    PromptExample(
        task="Find the current stock price of Apple and compare it to last month",
        steps=[
            "Thought: I need to find Apple's current stock price first.",
            'Action: web_search',
            'Action Input: {"query": "AAPL stock price today"}',
            "Observation: Apple (AAPL) is trading at $183.45",
            "Thought: Now I need to find the price from last month.",
            'Action: web_search',
            'Action Input: {"query": "AAPL stock price October 2024"}',
            "Observation: Apple was trading around $175.20 in October 2024",
            "Thought: I can now compare these prices.",
        ],
        answer="Apple's current stock price is $183.45, which is up from $175.20 last month - an increase of about $8.25 or 4.7%.",
        domain="research",
    ),
]

# Coding Examples
CODING_EXAMPLES = [
    PromptExample(
        task="Write a Python function to check if a number is prime and test it with 17",
        steps=[
            "Thought: I'll create a prime checking function and test it.",
            'Action: code_executor',
            'Action Input: {"code": "def is_prime(n):\\n    if n < 2:\\n        return False\\n    for i in range(2, int(n**0.5) + 1):\\n        if n % i == 0:\\n            return False\\n    return True\\n\\nprint(is_prime(17))", "language": "python"}',
            "Observation: True",
            "Thought: The function works correctly - 17 is indeed prime.",
        ],
        answer="I've created a prime checking function and tested it with 17. The function correctly identifies 17 as a prime number (returns True).",
        domain="coding",
    ),
]

# Data Analysis Examples
DATA_ANALYSIS_EXAMPLES = [
    PromptExample(
        task="Read a CSV file with sales data and calculate the average",
        steps=[
            "Thought: I need to read the CSV file first.",
            'Action: file_read',
            'Action Input: {"path": "sales.csv"}',
            "Observation: date,amount\\n2024-01-01,100\\n2024-01-02,150\\n2024-01-03,200",
            "Thought: Now I'll calculate the average using Python.",
            'Action: code_executor',
            'Action Input: {"code": "data = [100, 150, 200]\\navg = sum(data) / len(data)\\nprint(f\'Average: {avg}\')", "language": "python"}',
            "Observation: Average: 150.0",
        ],
        answer="I've analyzed the sales data from sales.csv. The average sales amount is $150.00.",
        domain="data_analysis",
    ),
]

# File Operations Examples
FILE_OPS_EXAMPLES = [
    PromptExample(
        task="Create a markdown file with a list of the top 5 programming languages",
        steps=[
            "Thought: I'll research the top programming languages and create a markdown file.",
            'Action: web_search',
            'Action Input: {"query": "top programming languages 2024"}',
            "Observation: Top languages include Python, JavaScript, Java, C++, and Go",
            "Thought: Now I'll create a markdown file with this information.",
            'Action: file_write',
            'Action Input: {"path": "top_languages.md", "content": "# Top 5 Programming Languages 2024\\n\\n1. Python\\n2. JavaScript\\n3. Java\\n4. C++\\n5. Go"}',
            "Observation: File written successfully to top_languages.md",
        ],
        answer="I've created a markdown file (top_languages.md) with the top 5 programming languages for 2024: Python, JavaScript, Java, C++, and Go.",
        domain="file_operations",
    ),
]

# All examples combined
ALL_EXAMPLES = (
    RESEARCH_EXAMPLES + CODING_EXAMPLES + DATA_ANALYSIS_EXAMPLES + FILE_OPS_EXAMPLES
)


def get_examples_by_domain(domain: str) -> List[PromptExample]:
    """Get examples for a specific domain."""
    return [ex for ex in ALL_EXAMPLES if ex.domain == domain]


def get_formatted_examples(
    domain: str = "general", strategy: str = "react", limit: int = 3
) -> str:
    """
    Get formatted examples for a specific domain and strategy.

    Args:
        domain: Domain to filter by (general, research, coding, data_analysis, file_operations)
        strategy: Formatting strategy (react or cot)
        limit: Maximum number of examples to return

    Returns:
        Formatted examples string
    """
    if domain == "general":
        examples = ALL_EXAMPLES[:limit]
    else:
        examples = get_examples_by_domain(domain)[:limit]

    if strategy == "react":
        return "\n\n---\n\n".join(ex.format_react() for ex in examples)
    else:
        return "\n\n---\n\n".join(ex.format_cot() for ex in examples)
