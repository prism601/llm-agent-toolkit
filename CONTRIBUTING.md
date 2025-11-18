# Contributing to LLM Agent Toolkit

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/llm-agent-toolkit`
3. Create a branch: `git checkout -b feature/your-feature-name`
4. Install in development mode: `pip install -e ".[dev]"`

## Development Setup

### Install Dependencies

```bash
pip install -e ".[all]"
```

### Run Tests

```bash
pytest tests/ -v
```

### Run with Coverage

```bash
pytest tests/ --cov=llm_agent_toolkit --cov-report=html
```

### Code Formatting

We use Black and Ruff for code formatting:

```bash
# Format code
black llm_agent_toolkit/ tests/ examples/

# Check with ruff
ruff check llm_agent_toolkit/ tests/ examples/
```

### Type Checking

```bash
mypy llm_agent_toolkit/
```

## Contribution Guidelines

### Code Style

- Follow PEP 8
- Use Black for formatting (line length: 100)
- Add type hints to all functions
- Write docstrings for all public APIs
- Keep functions focused and small

### Documentation

- Add docstrings to all public classes and methods
- Update README.md if adding new features
- Add examples for new functionality
- Update architecture.md for significant changes

### Testing

- Write tests for all new features
- Maintain test coverage above 80%
- Include both unit and integration tests
- Test edge cases and error conditions

### Commit Messages

Use clear, descriptive commit messages:

```
feat: Add router agent for automatic strategy selection
fix: Handle timeout in code executor properly
docs: Update getting started guide with examples
test: Add tests for rate limiter
refactor: Simplify prompt template handling
```

Prefixes:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions or changes
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `chore`: Maintenance tasks

## Adding New Features

### Adding a New Agent Strategy

1. Create a new file in `llm_agent_toolkit/agents/`
2. Inherit from `Agent` base class
3. Implement required methods:
   - `_create_prompt()`
   - `_parse_response()`
   - `_should_continue()`
   - `_run_loop()`
4. Add tests in `tests/test_agents.py`
5. Add documentation and examples
6. Update `__init__.py` to export the new agent

### Adding a New Tool

1. Create a new file in `llm_agent_toolkit/tools/`
2. Inherit from `BaseTool`
3. Define `name`, `description`, and `parameters`
4. Implement `_run()` method
5. Optionally implement `_arun()` for async support
6. Add tests in `tests/test_tools.py`
7. Add usage examples

### Adding a New LLM Provider

1. Add implementation in `llm_agent_toolkit/llm/providers.py`
2. Inherit from `BaseLLM`
3. Implement `_generate()` and `_agenerate()`
4. Add configuration options
5. Document setup and usage
6. Add integration tests

## Pull Request Process

1. Update documentation
2. Add tests for new functionality
3. Ensure all tests pass
4. Update CHANGELOG.md
5. Create pull request with clear description
6. Link related issues
7. Wait for review

### PR Description Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
Description of testing done

## Checklist
- [ ] Tests added/updated
- [ ] Documentation updated
- [ ] Code formatted with Black
- [ ] Type hints added
- [ ] All tests pass
```

## Code Review Guidelines

When reviewing code:

1. Check for correctness
2. Verify tests cover the changes
3. Ensure documentation is clear
4. Look for edge cases
5. Verify error handling
6. Check for performance issues
7. Ensure code follows style guide

## Release Process

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md
3. Create release tag
4. Build and publish to PyPI (maintainers only)

## Questions?

- Open an issue for bugs or feature requests
- Start a discussion for questions
- Check existing documentation first

## Code of Conduct

Be respectful and professional. We aim to foster an inclusive and welcoming community.

### Our Standards

- Use welcoming and inclusive language
- Be respectful of differing viewpoints
- Accept constructive criticism gracefully
- Focus on what's best for the community
- Show empathy towards others

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
