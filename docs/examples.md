# Examples

Comprehensive examples demonstrating different use cases.

## Table of Contents

1. [Basic Examples](#basic-examples)
2. [Research & Information Gathering](#research--information-gathering)
3. [Code Generation & Execution](#code-generation--execution)
4. [Data Analysis](#data-analysis)
5. [Custom Tools](#custom-tools)
6. [Advanced Patterns](#advanced-patterns)

## Basic Examples

### Simple Calculation

```python
from llm_agent_toolkit.agents import ReActAgent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import CodeExecutor

llm = OllamaProvider(model="llama2")
agent = ReActAgent(llm=llm, tools=[CodeExecutor()])

result = agent.run("What is 123 * 456 + 789?")
print(result.answer)
```

### File Operations

```python
from llm_agent_toolkit.tools import FileOperations

tools = [FileOperations(allowed_paths=["/tmp"])]
agent = ReActAgent(llm=llm, tools=tools)

result = agent.run(
    "Create a file called hello.txt with the content 'Hello, World!' "
    "in /tmp directory"
)
```

## Research & Information Gathering

### Web Research

```python
from llm_agent_toolkit.agents import ChainOfThoughtAgent
from llm_agent_toolkit.tools import WebSearch, FileOperations

llm = OllamaProvider(model="llama2")
tools = [
    WebSearch(max_results=5),
    FileOperations(allowed_paths=["/tmp/research"])
]

agent = ChainOfThoughtAgent(llm=llm, tools=tools)

task = """
Research the history of artificial intelligence.
Focus on:
1. Key milestones (1950s - 2024)
2. Important researchers
3. Major breakthroughs

Create a markdown report and save to /tmp/research/ai_history.md
"""

result = agent.run(task)
```

### Comparative Analysis

```python
task = """
Compare Python vs JavaScript for web development.
Research:
1. Performance characteristics
2. Popular frameworks
3. Learning curve
4. Job market demand

Create a comparison table and save to comparison.md
"""

result = agent.run(task)
```

## Code Generation & Execution

### Algorithm Implementation

```python
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import CodeExecutor, FileOperations

# Use CodeLlama for better code generation
llm = OllamaProvider(model="codellama", temperature=0.3)

tools = [
    CodeExecutor(use_sandbox=True),
    FileOperations(allowed_paths=["/tmp/code"])
]

agent = ReActAgent(llm=llm, tools=tools)

task = """
Implement the quicksort algorithm in Python.
Test it with the array [64, 34, 25, 12, 22, 11, 90].
Save the implementation to /tmp/code/quicksort.py
"""

result = agent.run(task)
```

### Unit Test Generation

```python
task = """
Given this function:

def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

Generate comprehensive unit tests using pytest.
Test edge cases and save to test_fibonacci.py
"""

result = agent.run(task)
```

### Code Review

```python
task = """
Review this code for potential issues:

def process_data(data):
    result = []
    for item in data:
        if item > 0:
            result.append(item * 2)
    return result

Suggest improvements for:
1. Performance
2. Error handling
3. Code style
4. Documentation
"""

result = agent.run(task)
```

## Data Analysis

### CSV Analysis

```python
from llm_agent_toolkit.tools import CodeExecutor, FileOperations

tools = [
    CodeExecutor(allowed_imports=["csv", "statistics", "json"]),
    FileOperations(allowed_paths=["/tmp/data"])
]

agent = ReActAgent(llm=llm, tools=tools)

task = """
Analyze the sales data in /tmp/data/sales.csv.

Calculate:
1. Total revenue per product
2. Average daily sales
3. Best performing day
4. Growth trend

Save a JSON report with the analysis results.
"""

result = agent.run(task)
```

### Statistical Analysis

```python
task = """
Given this dataset: [23, 45, 67, 89, 12, 34, 56, 78, 90, 43, 21, 65]

Calculate and report:
1. Mean, median, mode
2. Standard deviation
3. Min, max, range
4. Quartiles

Create a summary report in /tmp/data/stats_report.txt
"""

result = agent.run(task)
```

## Custom Tools

### Creating a Custom Tool

```python
from llm_agent_toolkit.tools import BaseTool
import requests

class WeatherTool(BaseTool):
    """Get weather information."""

    name = "weather"
    description = "Get current weather for a city"
    parameters = {
        "city": {
            "type": "string",
            "description": "City name",
            "required": True,
        }
    }

    def _run(self, city: str, **kwargs) -> str:
        # Use a weather API (example)
        api_key = "your_api_key"
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}"

        try:
            response = requests.get(url)
            data = response.json()

            temp = data['main']['temp'] - 273.15  # Convert to Celsius
            description = data['weather'][0]['description']

            return f"Weather in {city}: {description}, {temp:.1f}°C"

        except Exception as e:
            return f"Error getting weather: {e}"

# Use the custom tool
tools = [WeatherTool(), FileOperations()]
agent = ReActAgent(llm=llm, tools=tools)

result = agent.run(
    "Get the weather for San Francisco and London, "
    "compare them, and save to weather_comparison.txt"
)
```

### Database Tool

```python
import sqlite3

class SQLiteTool(BaseTool):
    """Execute SQLite queries."""

    name = "database"
    description = "Execute SQL queries on SQLite database"
    parameters = {
        "query": {
            "type": "string",
            "description": "SQL query to execute",
            "required": True,
        },
        "db_path": {
            "type": "string",
            "description": "Path to SQLite database",
            "required": True,
        }
    }

    def _run(self, query: str, db_path: str, **kwargs) -> str:
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute(query)

            if query.strip().upper().startswith('SELECT'):
                results = cursor.fetchall()
                conn.close()
                return str(results)
            else:
                conn.commit()
                conn.close()
                return f"Query executed successfully"

        except Exception as e:
            return f"Database error: {e}"
```

## Advanced Patterns

### Multi-Step Workflow

```python
from llm_agent_toolkit.agents import ChainOfThoughtAgent

task = """
Complete this workflow:

1. Search for "Python best practices 2024"
2. Extract the top 5 practices from search results
3. For each practice, write a code example demonstrating it
4. Create a markdown tutorial with all examples
5. Save to /tmp/python_best_practices_tutorial.md

Make sure the tutorial is well-formatted and educational.
"""

agent = ChainOfThoughtAgent(llm=llm, tools=tools)
result = agent.run(task)
```

### Iterative Refinement

```python
task = """
Write a Python function to validate email addresses.

Then:
1. Test it with various email formats
2. If tests fail, fix the function
3. Repeat until all tests pass
4. Save the final, tested function

Test cases:
- valid@example.com (should be valid)
- invalid.email (should be invalid)
- test@domain.co.uk (should be valid)
- @example.com (should be invalid)
"""

result = agent.run(task)
```

### Error Recovery

```python
from llm_agent_toolkit.agents import AgentConfig

# Configure agent to retry on errors
config = AgentConfig(
    max_iterations=15,
    verbose=True
)

agent = ReActAgent(llm=llm, tools=tools, config=config)

task = """
Try to fetch data from https://api.example.com/data
If it fails, try the backup URL: https://backup.example.com/data
If both fail, create sample data and use that instead.
Save the data to /tmp/data.json
"""

result = agent.run(task)
```

### Parallel Information Gathering

```python
task = """
Research these topics simultaneously and create a report:

1. Current Bitcoin price
2. Current Ethereum price
3. Current stock price of Tesla
4. Latest tech news headlines

Combine all information into a single markdown report with sections.
Save to /tmp/market_report.md
"""

result = agent.run(task)
```

### Agent Chaining

```python
# First agent: Research
research_agent = ChainOfThoughtAgent(
    llm=llm,
    tools=[WebSearch(), FileOperations()]
)

research_result = research_agent.run(
    "Research the top 3 Python web frameworks and save to frameworks.txt"
)

# Second agent: Code generation
code_agent = ReActAgent(
    llm=OllamaProvider(model="codellama"),
    tools=[CodeExecutor(), FileOperations()]
)

code_result = code_agent.run(
    "Read frameworks.txt and create a simple 'Hello World' example "
    "for each framework mentioned"
)
```

### Rate-Limited API Calls

```python
from llm_agent_toolkit.safety import RateLimiter

# Limit API calls
rate_limiter = RateLimiter(max_calls=10, time_window=60)

search = WebSearch(rate_limiter=rate_limiter)
agent = ReActAgent(llm=llm, tools=[search])

# This will respect rate limits
task = """
Search for information about these 15 topics:
[list of 15 topics]

For each, save a brief summary.
"""

result = agent.run(task)
```

## Tips for Better Results

### 1. Be Specific

```python
# Vague
task = "Research AI"

# Specific
task = """
Research Large Language Models released in 2024.
Focus on: model size, training data, capabilities.
Create a comparison table.
Save to llm_comparison.md
"""
```

### 2. Break Down Complex Tasks

```python
# Instead of one huge task, use Chain-of-Thought
agent = ChainOfThoughtAgent(llm=llm, tools=tools)

# The agent will automatically break it down
task = "Create a full analysis of..."
```

### 3. Provide Examples

```python
task = """
Extract names from this text format:
"Hello, my name is John Doe"

Similar to this example:
Input: "Hi, I'm Jane Smith"
Output: "Jane Smith"

Process the file names.txt and save results.
"""
```

### 4. Use Appropriate Models

```python
# For coding
llm = OllamaProvider(model="codellama")

# For general tasks
llm = OllamaProvider(model="llama2")

# For speed
llm = OllamaProvider(model="mistral")
```

## Running the Examples

All examples are in the `examples/` directory:

```bash
# Simple agent
python examples/simple_agent.py

# Research agent
python examples/research_agent.py

# Coding agent
python examples/coding_agent.py

# Data analysis agent
python examples/data_analysis_agent.py
```

Make sure Ollama is running and models are downloaded before running examples.
