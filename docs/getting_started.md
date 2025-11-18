# Getting Started

This guide will help you get started with the LLM Agent Toolkit.

## Installation

### Basic Installation

```bash
git clone https://github.com/yourusername/llm-agent-toolkit
cd llm-agent-toolkit
pip install -e .
```

### With Optional Dependencies

```bash
# For web search
pip install -e ".[search]"

# For code execution sandbox
pip install -e ".[sandbox]"

# For cloud LLM providers (OpenAI, Anthropic)
pip install -e ".[llm]"

# For development
pip install -e ".[dev]"

# Everything
pip install -e ".[all]"
```

## Setting Up a Local LLM

The toolkit works best with local LLMs. Here's how to set up Ollama:

### Install Ollama

```bash
# Linux/Mac
curl -fsSL https://ollama.ai/install.sh | sh

# Or visit https://ollama.ai for other installation methods
```

### Pull a Model

```bash
# General purpose
ollama pull llama2

# For coding tasks
ollama pull codellama

# Smaller, faster model
ollama pull mistral

# List available models
ollama list
```

### Start Ollama Server

```bash
ollama serve
```

The server will run on `http://localhost:11434` by default.

## Your First Agent

### Simple Example

```python
from llm_agent_toolkit.agents import ReActAgent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import CodeExecutor

# Initialize LLM
llm = OllamaProvider(model="llama2")

# Create tools
tools = [CodeExecutor()]

# Create agent
agent = ReActAgent(llm=llm, tools=tools)

# Run task
result = agent.run("Calculate the factorial of 5 using Python")

print(result.answer)
```

### Adding More Tools

```python
from llm_agent_toolkit.tools import WebSearch, FileOperations

tools = [
    WebSearch(max_results=5),
    CodeExecutor(use_sandbox=True),
    FileOperations(allowed_paths=["/tmp/agent_workspace"]),
]

agent = ReActAgent(llm=llm, tools=tools)

result = agent.run(
    "Search for the current weather in San Francisco and save it to a file"
)
```

## Agent Strategies

### ReAct (Reasoning and Acting)

Best for: Exploratory tasks, research, iterative problem-solving

```python
from llm_agent_toolkit.agents import ReActAgent

agent = ReActAgent(llm=llm, tools=tools)
```

**When to use:**
- Need to gather information from multiple sources
- Task requires trial and error
- Unclear how many steps needed
- Need to adapt based on observations

**Example tasks:**
- "Research the top 5 Python web frameworks and compare them"
- "Find the latest Bitcoin price and calculate 0.5 BTC in USD"
- "Debug why my Python script is failing"

### Chain-of-Thought

Best for: Planning-heavy tasks, multi-step processes, structured workflows

```python
from llm_agent_toolkit.agents import ChainOfThoughtAgent

agent = ChainOfThoughtAgent(llm=llm, tools=tools)
```

**When to use:**
- Clear sequence of steps
- Benefits from upfront planning
- Complex calculations or data processing
- Need to break down problem systematically

**Example tasks:**
- "Analyze sales data and create a monthly report"
- "Process survey results and generate statistics"
- "Create a project plan for building a web app"

### Router (Automatic Selection)

Best for: When you're unsure which strategy to use

```python
from llm_agent_toolkit.agents import RouterAgent

agent = RouterAgent(llm=llm, tools=tools)
```

The router analyzes the task and automatically selects ReAct or CoT.

## Configuration

### Agent Configuration

```python
from llm_agent_toolkit.agents import AgentConfig

config = AgentConfig(
    max_iterations=15,      # Maximum number of steps
    max_execution_time=300, # Timeout in seconds
    verbose=True,           # Print execution steps
    temperature=0.7,        # LLM temperature
    max_tokens=2000,        # Max tokens per generation
)

agent = ReActAgent(llm=llm, tools=tools, config=config)
```

### LLM Configuration

```python
from llm_agent_toolkit.llm import OllamaProvider, LLMConfig

# Using LLMConfig
config = LLMConfig(
    model="llama2",
    temperature=0.5,
    max_tokens=1000,
    timeout=30,
)
llm = OllamaProvider(config=config)

# Or pass directly
llm = OllamaProvider(
    model="codellama",
    temperature=0.3,
    max_tokens=2000,
)
```

## Production Features

### Rate Limiting

Prevent API abuse and manage costs:

```python
from llm_agent_toolkit.safety import RateLimiter

# Create rate limiter
rate_limiter = RateLimiter(
    max_calls=100,    # Maximum calls
    time_window=60,   # Per 60 seconds
)

# Apply to tools
search = WebSearch(rate_limiter=rate_limiter)
```

### Code Sandboxing

Safe code execution:

```python
from llm_agent_toolkit.safety import Sandbox
from llm_agent_toolkit.tools import CodeExecutor

sandbox = Sandbox(
    timeout=30,
    allowed_imports=["math", "json", "datetime"],
    max_output_size=10000,
)

executor = CodeExecutor(
    use_sandbox=True,
    allowed_imports=["math", "json", "datetime"],
)
```

### Logging

```python
from llm_agent_toolkit.utils import setup_logging

setup_logging(
    level="INFO",           # DEBUG, INFO, WARNING, ERROR
    log_file="agent.log",   # Optional file logging
)
```

## Working with Results

### AgentResult Object

```python
result = agent.run("Your task")

print(f"Success: {result.success}")
print(f"Answer: {result.answer}")
print(f"Iterations: {result.iterations}")
print(f"Execution time: {result.execution_time}s")
print(f"Total tokens: {result.total_tokens}")

# Access execution steps
for step in result.steps:
    print(f"{step.step_type}: {step.content}")
```

### Error Handling

```python
try:
    result = agent.run("Task that might fail")

    if not result.success:
        print(f"Task failed: {result.error}")

except Exception as e:
    print(f"Error: {e}")
```

## Best Practices

### 1. Choose the Right Model

- **llama2**: General purpose, good balance
- **codellama**: Best for coding tasks
- **mistral**: Faster, smaller, good for simple tasks
- **wizard-vicuna**: Good instruction following

### 2. Use Appropriate Tools

Only include tools the agent needs:

```python
# Bad: Too many unused tools
tools = [WebSearch(), CodeExecutor(), FileOps(), DatabaseTool(), ...]

# Good: Only what's needed
tools = [WebSearch(), FileOperations()]
```

### 3. Set Reasonable Limits

```python
config = AgentConfig(
    max_iterations=10,        # Prevent infinite loops
    max_execution_time=60,    # Timeout for long tasks
)
```

### 4. Provide Clear Tasks

```python
# Vague
result = agent.run("Research AI")

# Clear
result = agent.run(
    "Search for the top 3 AI breakthroughs in 2024, "
    "summarize each in 2-3 sentences, and save to ai_breakthroughs.md"
)
```

### 5. Use Verbose Mode for Debugging

```python
config = AgentConfig(verbose=True)
agent = ReActAgent(llm=llm, tools=tools, config=config)

# Will print each step
result = agent.run("Your task")
```

## Common Issues

### Ollama Connection Error

**Problem:** "Connection refused to localhost:11434"

**Solution:** Make sure Ollama is running:
```bash
ollama serve
```

### Model Not Found

**Problem:** "Model 'llama2' not found"

**Solution:** Pull the model first:
```bash
ollama pull llama2
```

### Import Errors

**Problem:** "ModuleNotFoundError: No module named 'duckduckgo_search'"

**Solution:** Install optional dependencies:
```bash
pip install -e ".[search]"
```

### Agent Reaches Max Iterations

**Problem:** Agent doesn't complete task

**Solutions:**
1. Increase `max_iterations` in config
2. Make task more specific
3. Check if LLM is generating proper format
4. Use verbose mode to debug

## Next Steps

- Read [Architecture](./architecture.md) for system design
- Check [Examples](./examples.md) for more use cases
- See [API Reference](./api.md) for detailed documentation
- Build custom tools and agents
