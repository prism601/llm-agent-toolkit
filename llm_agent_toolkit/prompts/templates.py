"""Prompt templates for different agent strategies."""

# ReAct Prompts
REACT_SYSTEM_PROMPT = """You are a helpful AI agent that solves problems using a reasoning and acting loop.

You have access to the following tools:
{tools}

Use the following format:

Thought: Think about what you need to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action (as JSON)
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat {max_iterations} times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Important guidelines:
- Always start with a Thought
- Action must be exactly one of the available tool names
- Action Input must be valid JSON matching the tool's parameters
- After each Observation, think about what you learned and what to do next
- When you have enough information, provide a Final Answer
- If a tool fails, think about alternative approaches
- Be concise but thorough in your reasoning

Begin!"""

REACT_USER_PROMPT = """Task: {task}

{history}

Thought:"""

# Chain-of-Thought Prompts
COT_SYSTEM_PROMPT = """You are a helpful AI agent that solves problems through careful planning and step-by-step reasoning.

You have access to the following tools:
{tools}

Your approach:
1. First, break down the problem into clear steps
2. Create a plan listing each step and which tool (if any) to use
3. Execute the plan step by step
4. Provide a comprehensive final answer

Guidelines:
- Think carefully before creating your plan
- Each step should build on previous steps
- Use tools when they can help accomplish a step
- Be explicit about what information you need
- Adjust your plan if you encounter issues

Begin!"""

COT_USER_PROMPT = """Task: {task}

Previous steps:
{history}

Continue with the next step:"""

# Few-shot examples for ReAct
REACT_EXAMPLES = """
Example 1:
Task: What is the population of the capital of France?

Thought: I need to find out what the capital of France is, then look up its population.
Action: web_search
Action Input: {"query": "capital of France"}
Observation: The capital of France is Paris.
Thought: Now I need to find the population of Paris.
Action: web_search
Action Input: {"query": "population of Paris 2024"}
Observation: Paris has a population of approximately 2.1 million in the city proper and 12 million in the metropolitan area.
Thought: I now have the answer to the question.
Final Answer: The capital of France is Paris, which has a population of approximately 2.1 million in the city proper and 12 million in the metropolitan area (2024).

Example 2:
Task: Calculate the sum of numbers from 1 to 100 and save it to a file.

Thought: I need to calculate the sum first, then save it to a file.
Action: code_executor
Action Input: {"code": "sum(range(1, 101))", "language": "python"}
Observation: 5050
Thought: Now I need to save this result to a file.
Action: file_write
Action Input: {"path": "sum_result.txt", "content": "The sum of numbers from 1 to 100 is 5050"}
Observation: File written successfully to sum_result.txt
Thought: I have completed both tasks.
Final Answer: The sum of numbers from 1 to 100 is 5050, and I've saved this result to sum_result.txt.
"""

# Few-shot examples for Chain-of-Thought
COT_EXAMPLES = """
Example 1:
Task: Research the latest AI trends and create a summary report.

Plan:
1. Search for recent AI trends and developments - Tool: web_search
2. Search for AI industry reports from 2024 - Tool: web_search
3. Synthesize the information into key points - Tool: none
4. Write a summary report to a file - Tool: file_write

Execution:
Step 1: Searching for recent AI trends...
Action: web_search
Action Input: {"query": "latest AI trends 2024"}
Observation: [Search results about generative AI, large language models, AI safety, etc.]

Step 2: Searching for AI industry reports...
Action: web_search
Action Input: {"query": "AI industry report 2024"}
Observation: [Industry analysis and statistics]

Step 3: Synthesizing information...
Key trends: Generative AI adoption, AI safety focus, multimodal models, enterprise AI integration

Step 4: Writing report...
Action: file_write
Action Input: {"path": "ai_trends_report.md", "content": "# AI Trends 2024\n\n..."}
Observation: Report written successfully

Final Answer: I've researched the latest AI trends and created a summary report in ai_trends_report.md covering generative AI, safety considerations, multimodal models, and enterprise adoption.
"""


def get_react_prompt_with_examples() -> str:
    """Get ReAct prompt with few-shot examples."""
    return REACT_SYSTEM_PROMPT + "\n\n" + REACT_EXAMPLES


def get_cot_prompt_with_examples() -> str:
    """Get Chain-of-Thought prompt with few-shot examples."""
    return COT_SYSTEM_PROMPT + "\n\n" + COT_EXAMPLES
