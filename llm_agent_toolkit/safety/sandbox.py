"""Code execution sandboxing."""

import logging
import resource
import signal
import sys
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class TimeoutError(Exception):
    """Execution timeout error."""

    pass


class Sandbox:
    """
    Sandbox for safe code execution.

    Provides:
    - Time limits
    - Memory limits
    - Restricted imports
    - Restricted builtins
    """

    def __init__(
        self,
        timeout: int = 30,
        memory_limit: Optional[int] = None,  # MB
        allowed_imports: Optional[List[str]] = None,
        blocked_builtins: Optional[Set[str]] = None,
        max_output_size: int = 10000,
    ):
        """
        Initialize sandbox.

        Args:
            timeout: Maximum execution time in seconds
            memory_limit: Maximum memory in MB (None = no limit)
            allowed_imports: List of allowed module names
            blocked_builtins: Set of blocked builtin names
            max_output_size: Maximum output size in characters
        """
        self.timeout = timeout
        self.memory_limit = memory_limit
        self.allowed_imports = set(allowed_imports or [
            "math",
            "json",
            "datetime",
            "random",
            "re",
            "itertools",
            "collections",
            "functools",
            "operator",
        ])
        self.blocked_builtins = blocked_builtins or {
            "eval",
            "exec",
            "compile",
            "__import__",
            "open",
            "input",
            "breakpoint",
        }
        self.max_output_size = max_output_size

    @contextmanager
    def _timeout_context(self, seconds: int):
        """Context manager for timeout."""

        def timeout_handler(signum, frame):
            raise TimeoutError(f"Execution exceeded {seconds} second timeout")

        # Set the signal handler
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(seconds)

        try:
            yield
        finally:
            # Restore the old signal handler
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    @contextmanager
    def _memory_limit_context(self):
        """Context manager for memory limit."""
        if self.memory_limit is None:
            yield
            return

        if sys.platform == "win32":
            logger.warning("Memory limits not supported on Windows")
            yield
            return

        try:
            # Set memory limit (in bytes)
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            memory_bytes = self.memory_limit * 1024 * 1024

            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, hard))

            try:
                yield
            finally:
                # Restore original limit
                resource.setrlimit(resource.RLIMIT_AS, (soft, hard))

        except Exception as e:
            logger.warning(f"Could not set memory limit: {e}")
            yield

    def _create_restricted_globals(self) -> Dict[str, Any]:
        """Create restricted global namespace."""
        from RestrictedPython import safe_builtins
        from RestrictedPython.Guards import guarded_iter_unpack_sequence, safer_getattr

        # Start with safe builtins
        restricted_globals = {
            "__builtins__": safe_builtins,
            "_getattr_": safer_getattr,
            "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        }

        # Add allowed modules
        for module_name in self.allowed_imports:
            try:
                module = __import__(module_name)
                restricted_globals[module_name] = module
            except ImportError:
                logger.warning(f"Could not import allowed module: {module_name}")

        return restricted_globals

    def execute(
        self,
        code: str,
        globals_dict: Optional[Dict[str, Any]] = None,
        locals_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute code in sandbox.

        Args:
            code: Python code to execute
            globals_dict: Global namespace (None = use restricted)
            locals_dict: Local namespace

        Returns:
            Dictionary with execution results and locals
        """
        try:
            from RestrictedPython import compile_restricted

            # Use provided globals or create restricted ones
            if globals_dict is None:
                globals_dict = self._create_restricted_globals()

            locals_dict = locals_dict or {}

            # Compile code
            byte_code = compile_restricted(
                code,
                filename="<sandbox>",
                mode="exec",
            )

            if byte_code.errors:
                return {
                    "success": False,
                    "error": "Compilation errors:\n" + "\n".join(byte_code.errors),
                    "output": "",
                }

            # Capture output
            import io

            output_buffer = io.StringIO()
            old_stdout = sys.stdout
            sys.stdout = output_buffer

            try:
                # Execute with timeout and memory limits
                with self._timeout_context(self.timeout):
                    with self._memory_limit_context():
                        exec(byte_code.code, globals_dict, locals_dict)

                output = output_buffer.getvalue()

                # Truncate output if needed
                if len(output) > self.max_output_size:
                    output = output[: self.max_output_size] + "\n... (output truncated)"

                return {
                    "success": True,
                    "output": output,
                    "locals": locals_dict,
                    "error": None,
                }

            finally:
                sys.stdout = old_stdout

        except TimeoutError as e:
            return {
                "success": False,
                "error": str(e),
                "output": output_buffer.getvalue() if 'output_buffer' in locals() else "",
            }

        except MemoryError as e:
            return {
                "success": False,
                "error": f"Memory limit exceeded: {e}",
                "output": "",
            }

        except Exception as e:
            logger.exception("Sandbox execution failed")
            return {
                "success": False,
                "error": f"Execution error: {str(e)}",
                "output": output_buffer.getvalue() if 'output_buffer' in locals() else "",
            }

    def validate_code(self, code: str) -> tuple[bool, Optional[str]]:
        """
        Validate code for safety issues.

        Args:
            code: Code to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check for blocked builtins
        for builtin in self.blocked_builtins:
            if builtin in code:
                return False, f"Blocked builtin detected: {builtin}"

        # Check for dangerous imports
        import re

        import_pattern = r"(?:from|import)\s+(\w+)"
        imports = re.findall(import_pattern, code)

        for module in imports:
            if module not in self.allowed_imports:
                return False, f"Import not allowed: {module}"

        # Check for dangerous patterns
        dangerous_patterns = [
            (r"__.*__", "Dunder methods not allowed"),
            (r"subprocess", "Subprocess not allowed"),
            (r"os\.system", "OS commands not allowed"),
        ]

        for pattern, message in dangerous_patterns:
            if re.search(pattern, code):
                return False, message

        return True, None

    def __call__(self, func: Callable) -> Callable:
        """Decorator to sandbox a function."""

        def wrapper(*args, **kwargs):
            import inspect

            # Get function source
            source = inspect.getsource(func)

            # Execute in sandbox
            result = self.execute(source)

            if not result["success"]:
                raise RuntimeError(f"Sandboxed execution failed: {result['error']}")

            # Call the function from sandboxed locals
            return result["locals"][func.__name__](*args, **kwargs)

        return wrapper
