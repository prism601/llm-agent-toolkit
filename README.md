# LLM Agent Toolkit

A production-ready agent system that uses multiple tools (web search, code execution, file operations) to accomplish complex tasks autonomously. Runs entirely locally with open-source LLM models.

## Features

### Agent Architectures
- **ReAct (Reasoning and Acting)**: Interleaves reasoning and action steps for complex problem-solving
- **Chain-of-Thought (CoT)**: Step-by-step reasoning before taking actions
- **Tool Routing**: Intelligent selection and routing of tools based on task requirements

### Tools
- **Web Search**: Search the internet for information
- **Code Execution**: Safely execute code in sandboxed environments
- **File Operations**: Read, write, and manipulate files
- **Extensible**: Easy to add custom tools

### Production Features
- **Error Handling**: Robust error handling and recovery mechanisms
- **Rate Limiting**: Configurable rate limiting for API calls
- **Sandboxing**: Secure code execution in isolated environments
- **Logging**: Comprehensive logging for debugging and monitoring
- **Async Support**: Asynchronous execution for better performance

### LLM Support
- **Local Models**: Ollama, llama.cpp, vLLM
- **Cloud APIs**: OpenAI, Anthropic, Together, Groq (optional)
- **Custom Providers**: Easy integration of custom LLM providers

## Installation

```bash
pip install -e .
```

### Optional Dependencies

```bash
# For web search
pip install -e ".[search]"

# For code execution sandbox
pip install -e ".[sandbox]"

# For all features
pip install -e ".[all]"
```

## Quick Start

### 1. Set up a local LLM (Ollama example)

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull a model
ollama pull llama2
```

### 2. Create a simple agent

```python
from llm_agent_toolkit import Agent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import WebSearch, FileOperations

# Initialize LLM provider
llm = OllamaProvider(model="llama2")

# Create agent with tools
agent = Agent(
    llm=llm,
    tools=[WebSearch(), FileOperations()],
    strategy="react",  # or "chain_of_thought"
    max_iterations=10
)

# Run the agent
result = agent.run("Research the latest trends in AI and save a summary to trends.md")
print(result)
```

### 3. Advanced Usage

```python
from llm_agent_toolkit import Agent
from llm_agent_toolkit.llm import OllamaProvider
from llm_agent_toolkit.tools import WebSearch, CodeExecutor, FileOperations
from llm_agent_toolkit.safety import Sandbox, RateLimiter

# Configure safety features
sandbox = Sandbox(
    allowed_imports=["math", "json", "datetime"],
    timeout=30
)

rate_limiter = RateLimiter(
    max_calls=100,
    time_window=60  # 100 calls per minute
)

# Initialize agent
agent = Agent(
    llm=OllamaProvider(model="codellama"),
    tools=[
        WebSearch(rate_limiter=rate_limiter),
        CodeExecutor(sandbox=sandbox),
        FileOperations(allowed_paths=["/tmp/agent_workspace"])
    ],
    strategy="react",
    max_iterations=15,
    verbose=True
)

# Run complex task
result = agent.run("""
    Find the current price of Bitcoin, calculate what 0.5 BTC would be worth,
    write a Python script that tracks the price, and save it to bitcoin_tracker.py
""")
```

## Agent Strategies

### ReAct (Reasoning and Acting)

Best for: Complex tasks requiring iterative problem-solving

```python
agent = Agent(llm=llm, tools=tools, strategy="react")
```

The agent follows this loop:
1. **Thought**: Reason about what to do next
2. **Action**: Execute a tool
3. **Observation**: Observe the result
4. Repeat until task is complete

### Chain-of-Thought

Best for: Tasks requiring careful planning before execution

```python
agent = Agent(llm=llm, tools=tools, strategy="chain_of_thought")
```

The agent:
1. Breaks down the problem into steps
2. Reasons through each step
3. Executes actions based on the plan

## Tools

### Built-in Tools

#### Web Search
```python
from llm_agent_toolkit.tools import WebSearch

search = WebSearch(
    provider="duckduckgo",  # or "searxng"
    max_results=5
)
```

#### Code Executor
```python
from llm_agent_toolkit.tools import CodeExecutor

executor = CodeExecutor(
    languages=["python", "javascript"],
    timeout=30,
    sandbox=True
)
```

#### File Operations
```python
from llm_agent_toolkit.tools import FileOperations

file_ops = FileOperations(
    allowed_paths=["/workspace"],
    max_file_size=10_000_000  # 10MB
)
```

### Creating Custom Tools

```python
from llm_agent_toolkit.tools import BaseTool

class CustomTool(BaseTool):
    name = "custom_tool"
    description = "Description of what the tool does"

    def _run(self, query: str) -> str:
        # Tool implementation
        return result

    async def _arun(self, query: str) -> str:
        # Async implementation
        return result
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                       Agent                              │
│  ┌─────────────────────────────────────────────────┐   │
│  │           Strategy (ReAct/CoT/Router)            │   │
│  └─────────────────────────────────────────────────┘   │
│                         │                               │
│         ┌───────────────┴───────────────┐              │
│         ▼                               ▼              │
│  ┌─────────────┐                 ┌─────────────┐      │
│  │ LLM Provider │                 │   Tools     │      │
│  │             │                 │             │      │
│  │ • Ollama    │                 │ • Search    │      │
│  │ • llama.cpp │                 │ • Code Exec │      │
│  │ • vLLM      │                 │ • Files     │      │
│  │ • Custom    │                 │ • Custom    │      │
│  └─────────────┘                 └─────────────┘      │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │              Safety & Production                 │   │
│  │  • Sandboxing  • Rate Limiting  • Error Handling │  │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

## Examples

See the [examples](./examples) directory for:
- `simple_agent.py`: Basic agent usage
- `research_agent.py`: Web research and report generation
- `coding_agent.py`: Code analysis and generation
- `data_analysis_agent.py`: Data processing and analysis

## Testing

```bash
pytest tests/
```

## Documentation

- [Architecture](./docs/architecture.md): Detailed system architecture
- [Getting Started](./docs/getting_started.md): Step-by-step guide
- [Examples](./docs/examples.md): More usage examples
- [API Reference](./docs/api.md): Complete API documentation

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](./CONTRIBUTING.md) for guidelines.

## License

MIT License - see [LICENSE](./LICENSE) for details.

## Acknowledgments

Inspired by:
- OpenAI's Assistants API
- Anthropic's Claude Computer Use
- LangChain and LlamaIndex
- ReAct paper: [Yao et al., 2023](https://arxiv.org/abs/2210.03629)
