"""Code execution tool with sandboxing."""

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_agent_toolkit.tools.base import BaseTool

logger = logging.getLogger(__name__)


class CodeExecutor(BaseTool):
    """Tool for executing code in a sandboxed environment."""

    name = "code_executor"
    description = "Execute code safely. Supports Python, JavaScript, and Bash. Use for calculations, data processing, or running scripts."
    parameters = {
        "code": {
            "type": "string",
            "description": "The code to execute",
            "required": True,
        },
        "language": {
            "type": "string",
            "description": "Programming language (python, javascript, bash)",
            "required": False,
        },
    }

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        timeout: int = 30,
        max_output_size: int = 10000,
        use_sandbox: bool = True,
        allowed_imports: Optional[List[str]] = None,
        **kwargs: Any,
    ):
        """
        Initialize code executor.

        Args:
            languages: Supported languages (default: ["python", "javascript", "bash"])
            timeout: Execution timeout in seconds
            max_output_size: Maximum output size in characters
            use_sandbox: Use restricted execution (Python only)
            allowed_imports: Allowed Python imports (if using sandbox)
        """
        super().__init__(**kwargs)
        self.languages = languages or ["python", "javascript", "bash"]
        self.timeout = timeout
        self.max_output_size = max_output_size
        self.use_sandbox = use_sandbox
        self.allowed_imports = allowed_imports or [
            "math",
            "json",
            "datetime",
            "random",
            "re",
            "itertools",
            "collections",
        ]

    def _run(self, code: str, language: str = "python", **kwargs: Any) -> str:
        """
        Execute code.

        Args:
            code: Code to execute
            language: Programming language

        Returns:
            Execution output
        """
        if language not in self.languages:
            return f"Unsupported language: {language}. Supported: {self.languages}"

        try:
            if language == "python":
                if self.use_sandbox:
                    return self._execute_python_sandbox(code)
                else:
                    return self._execute_python(code)
            elif language == "javascript":
                return self._execute_javascript(code)
            elif language == "bash":
                return self._execute_bash(code)
            else:
                return f"Language {language} not implemented"

        except Exception as e:
            logger.exception("Code execution failed")
            return f"Execution error: {str(e)}"

    def _execute_python(self, code: str) -> str:
        """Execute Python code using subprocess."""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                f.write(code)
                temp_file = f.name

            # Execute
            result = subprocess.run(
                ["python3", temp_file],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            # Cleanup
            Path(temp_file).unlink()

            # Combine stdout and stderr
            output = result.stdout
            if result.stderr:
                output += f"\nErrors:\n{result.stderr}"

            # Truncate if too long
            if len(output) > self.max_output_size:
                output = output[: self.max_output_size] + "\n... (output truncated)"

            return output or "Code executed successfully (no output)"

        except subprocess.TimeoutExpired:
            return f"Execution timeout after {self.timeout} seconds"
        except Exception as e:
            return f"Execution failed: {str(e)}"

    def _execute_python_sandbox(self, code: str) -> str:
        """Execute Python code in a restricted environment."""
        try:
            from RestrictedPython import compile_restricted, safe_globals
            from RestrictedPython.Eval import default_guarded_getitem
            from RestrictedPython.Guards import guarded_iter_unpack_sequence, safer_getattr

            # Compile code
            byte_code = compile_restricted(
                code,
                filename="<inline>",
                mode="exec",
            )

            if byte_code.errors:
                return f"Compilation errors:\n" + "\n".join(byte_code.errors)

            # Prepare restricted globals
            restricted_globals = {
                "__builtins__": safe_globals,
                "_getattr_": safer_getattr,
                "_getitem_": default_guarded_getitem,
                "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
                "_print_": lambda *args: print(*args),
                "print": print,
            }

            # Add allowed imports
            for module_name in self.allowed_imports:
                try:
                    module = __import__(module_name)
                    restricted_globals[module_name] = module
                except ImportError:
                    pass

            # Capture output
            import io
            import sys

            old_stdout = sys.stdout
            sys.stdout = output_buffer = io.StringIO()

            try:
                # Execute
                exec(byte_code.code, restricted_globals)

                # Get output
                output = output_buffer.getvalue()

                return output or "Code executed successfully (no output)"

            finally:
                sys.stdout = old_stdout

        except ImportError:
            # Fallback to regular execution if RestrictedPython not available
            logger.warning("RestrictedPython not available, using regular execution")
            return self._execute_python(code)
        except Exception as e:
            return f"Execution error: {str(e)}"

    def _execute_javascript(self, code: str) -> str:
        """Execute JavaScript code using Node.js."""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode="w", suffix=".js", delete=False) as f:
                f.write(code)
                temp_file = f.name

            # Execute
            result = subprocess.run(
                ["node", temp_file],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            # Cleanup
            Path(temp_file).unlink()

            # Combine stdout and stderr
            output = result.stdout
            if result.stderr:
                output += f"\nErrors:\n{result.stderr}"

            # Truncate if too long
            if len(output) > self.max_output_size:
                output = output[: self.max_output_size] + "\n... (output truncated)"

            return output or "Code executed successfully (no output)"

        except FileNotFoundError:
            return "Node.js not found. Please install Node.js to execute JavaScript code."
        except subprocess.TimeoutExpired:
            return f"Execution timeout after {self.timeout} seconds"
        except Exception as e:
            return f"Execution failed: {str(e)}"

    def _execute_bash(self, code: str) -> str:
        """Execute Bash commands."""
        try:
            # Security check - block dangerous commands
            dangerous_patterns = ["rm -rf", "dd if=", "mkfs", "> /dev/", ":(){ :|:& };:"]
            for pattern in dangerous_patterns:
                if pattern in code:
                    return f"Blocked potentially dangerous command: {pattern}"

            result = subprocess.run(
                code,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            # Combine stdout and stderr
            output = result.stdout
            if result.stderr:
                output += f"\nErrors:\n{result.stderr}"

            # Truncate if too long
            if len(output) > self.max_output_size:
                output = output[: self.max_output_size] + "\n... (output truncated)"

            return output or "Command executed successfully (no output)"

        except subprocess.TimeoutExpired:
            return f"Execution timeout after {self.timeout} seconds"
        except Exception as e:
            return f"Execution failed: {str(e)}"
