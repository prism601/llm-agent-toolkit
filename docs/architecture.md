# Architecture

## Overview

The LLM Agent Toolkit is designed with modularity, extensibility, and production readiness in mind. The architecture follows clean separation of concerns with well-defined interfaces.

## Core Components

### 1. Agent Layer

The agent layer implements different reasoning strategies for task completion.

```
llm_agent_toolkit/agents/
├── base.py              # Base agent class and interfaces
├── react.py             # ReAct (Reasoning + Acting) strategy
├── chain_of_thought.py  # Chain-of-Thought strategy
└── router.py            # Automatic strategy selection
```

**Base Agent (`base.py`)**
- Defines the `Agent` abstract base class
- Manages agent state (steps, iterations, tokens)
- Provides common functionality (tool execution, step logging)
- Enforces agent contract through abstract methods

**ReAct Agent (`react.py`)**
- Implements the ReAct pattern: Thought → Action → Observation loop
- Best for exploratory, iterative tasks
- Interleaves reasoning and tool usage
- Handles parsing of ReAct-formatted responses

**Chain-of-Thought Agent (`chain_of_thought.py`)**
- Two-phase approach: Planning → Execution
- Creates explicit step-by-step plans
- Better for tasks requiring upfront planning
- More structured than ReAct

**Router Agent (`router.py`)**
- Automatically selects best strategy for the task
- Analyzes task characteristics
- Delegates to specialized agents
- Simplifies API for end users

### 2. LLM Provider Layer

Abstraction over different LLM backends.

```
llm_agent_toolkit/llm/
├── base.py      # BaseLLM interface
└── providers.py # Concrete implementations
```

**Supported Providers:**
- **Ollama**: Local models (llama2, codellama, mistral, etc.)
- **vLLM**: High-performance local inference server
- **OpenAI**: Cloud API (optional)
- **Anthropic**: Claude API (optional)

**Design Principles:**
- Unified interface across providers
- Automatic retry logic
- Token counting and tracking
- Async support
- Configuration via `LLMConfig`

### 3. Tool Layer

Extensible tool system for agent capabilities.

```
llm_agent_toolkit/tools/
├── base.py           # BaseTool interface
├── web_search.py     # Web search functionality
├── code_executor.py  # Safe code execution
└── file_operations.py# File system operations
```

**Tool Interface:**
```python
class BaseTool(ABC):
    name: str
    description: str
    parameters: Dict[str, Any]

    @abstractmethod
    def _run(self, **kwargs) -> str:
        pass

    async def _arun(self, **kwargs) -> str:
        pass
```

**Built-in Tools:**
1. **WebSearch**: Search the web (DuckDuckGo, SearXNG)
2. **CodeExecutor**: Execute code safely (Python, JavaScript, Bash)
3. **FileOperations**: File I/O with path restrictions

**Tool Features:**
- Input validation
- Error handling
- Sync and async execution
- Schema generation for LLM
- Metadata and result tracking

### 4. Safety Layer

Production-grade safety features.

```
llm_agent_toolkit/safety/
├── rate_limiter.py  # Token bucket rate limiting
└── sandbox.py       # Code execution sandboxing
```

**Rate Limiter:**
- Token bucket algorithm
- Configurable windows and limits
- Burst support
- Multi-resource limiting
- Thread-safe

**Sandbox:**
- RestrictedPython integration
- Timeout enforcement
- Memory limits (Linux)
- Import restrictions
- Builtin blocking
- Output size limits

### 5. Prompt Engineering

Structured prompts and examples.

```
llm_agent_toolkit/prompts/
├── templates.py  # System and user prompts
└── examples.py   # Few-shot examples
```

**Prompt Templates:**
- ReAct system/user prompts
- Chain-of-Thought prompts
- Tool description formatting
- History management

**Few-Shot Examples:**
- Domain-specific examples
- Research, coding, data analysis
- Formatted for different strategies
- Reusable prompt components

### 6. Utilities

Helper functions and utilities.

```
llm_agent_toolkit/utils/
├── parsers.py  # Output parsing
└── logging.py  # Logging setup
```

## Data Flow

### ReAct Agent Flow

```
User Task
    ↓
┌─────────────────────────────────────┐
│ ReActAgent.run(task)                │
│                                     │
│ 1. Create prompt with:              │
│    - System prompt                  │
│    - Tool descriptions              │
│    - Task                           │
│    - History (recent steps)         │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ LLM.generate(prompt)                │
│                                     │
│ Returns:                            │
│ "Thought: [reasoning]               │
│  Action: [tool_name]                │
│  Action Input: {...}"               │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Parse Response                      │
│                                     │
│ Extract:                            │
│ - Thought                           │
│ - Action                            │
│ - Action Input                      │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Execute Tool                        │
│                                     │
│ tool.run(**action_input)            │
│ → Returns observation               │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Add to History                      │
│                                     │
│ - Thought step                      │
│ - Action step                       │
│ - Observation step                  │
└─────────────────────────────────────┘
    ↓
    └──→ Repeat until Final Answer or max iterations
    ↓
┌─────────────────────────────────────┐
│ Return AgentResult                  │
│                                     │
│ - success                           │
│ - answer                            │
│ - steps (execution trace)           │
│ - metadata                          │
└─────────────────────────────────────┘
```

### Chain-of-Thought Flow

```
User Task
    ↓
Planning Phase:
┌─────────────────────────────────────┐
│ Create Planning Prompt              │
│ → LLM generates plan                │
│ → Parse plan into steps             │
└─────────────────────────────────────┘
    ↓
Execution Phase:
┌─────────────────────────────────────┐
│ For each step in plan:              │
│                                     │
│ 1. Create execution prompt          │
│ 2. LLM decides action               │
│ 3. Execute tool if needed           │
│ 4. Record observation               │
│ 5. Continue to next step            │
└─────────────────────────────────────┘
    ↓
Return Result
```

## Extension Points

### Adding a New Agent Strategy

```python
from llm_agent_toolkit.agents.base import Agent

class MyCustomAgent(Agent):
    def _create_prompt(self, task: str) -> str:
        # Custom prompt generation
        pass

    def _parse_response(self, response: str) -> tuple:
        # Custom response parsing
        pass

    def _should_continue(self, response: str) -> bool:
        # Custom continuation logic
        pass

    def _run_loop(self, task: str, **kwargs) -> AgentResult:
        # Custom execution loop
        pass
```

### Adding a New Tool

```python
from llm_agent_toolkit.tools import BaseTool

class MyCustomTool(BaseTool):
    name = "my_tool"
    description = "What the tool does"
    parameters = {
        "param1": {
            "type": "string",
            "description": "Parameter description",
            "required": True,
        }
    }

    def _run(self, param1: str, **kwargs) -> str:
        # Tool implementation
        return result
```

### Adding a New LLM Provider

```python
from llm_agent_toolkit.llm.base import BaseLLM, LLMResponse

class MyLLMProvider(BaseLLM):
    def _generate(self, prompt: str, **kwargs) -> LLMResponse:
        # Call your LLM API
        response = my_llm_api.generate(prompt)

        return LLMResponse(
            text=response.text,
            tokens_used=response.tokens,
            model=self.config.model,
        )

    async def _agenerate(self, prompt: str, **kwargs) -> LLMResponse:
        # Async version
        pass
```

## Design Patterns

### 1. Strategy Pattern
Used for agent strategies (ReAct, CoT, Router). Allows swapping reasoning approaches without changing client code.

### 2. Template Method Pattern
Base agent defines the skeleton (`run()`, `_run_loop()`), subclasses implement specific steps.

### 3. Factory Pattern
`create_agent()` factory function creates appropriate agent based on strategy.

### 4. Decorator Pattern
Rate limiter and sandbox can be used as decorators.

### 5. Observer Pattern
Step logging allows monitoring of agent execution in real-time.

## Performance Considerations

### Token Efficiency
- Memory window limits context size
- Truncate long observations
- Reuse system prompts

### Latency
- Async support throughout
- Parallel tool execution (planned)
- Connection pooling for HTTP

### Scalability
- Stateless agent design
- Thread-safe rate limiting
- Resource limits via sandbox

## Security Considerations

### Code Execution
- RestrictedPython for sandboxing
- Import restrictions
- Timeout enforcement
- Memory limits
- Dangerous command blocking

### File Operations
- Path allowlist
- File size limits
- No deletion by default
- Resolved path checking

### Rate Limiting
- Prevent API abuse
- Configurable per resource
- Burst protection

### Input Validation
- Tool parameter validation
- Type checking
- Schema enforcement
