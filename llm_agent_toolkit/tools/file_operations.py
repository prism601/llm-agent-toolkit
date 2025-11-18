"""File operations tool."""

import logging
import os
from pathlib import Path
from typing import Any, List, Optional

from llm_agent_toolkit.tools.base import BaseTool

logger = logging.getLogger(__name__)


class FileOperations(BaseTool):
    """Tool for file system operations."""

    name = "file_operations"
    description = "Read, write, list, and manipulate files. Use for saving data, reading files, or managing the file system."
    parameters = {
        "operation": {
            "type": "string",
            "description": "Operation to perform: read, write, append, list, delete, exists",
            "required": True,
        },
        "path": {
            "type": "string",
            "description": "File or directory path",
            "required": True,
        },
        "content": {
            "type": "string",
            "description": "Content to write (for write/append operations)",
            "required": False,
        },
    }

    def __init__(
        self,
        allowed_paths: Optional[List[str]] = None,
        max_file_size: int = 10_000_000,  # 10MB
        allow_delete: bool = False,
        **kwargs: Any,
    ):
        """
        Initialize file operations tool.

        Args:
            allowed_paths: List of allowed directory paths (None = allow all)
            max_file_size: Maximum file size in bytes
            allow_delete: Allow file deletion
        """
        super().__init__(**kwargs)
        self.allowed_paths = [Path(p).resolve() for p in allowed_paths] if allowed_paths else None
        self.max_file_size = max_file_size
        self.allow_delete = allow_delete

    def _run(
        self,
        operation: str,
        path: str,
        content: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """
        Execute file operation.

        Args:
            operation: Operation to perform
            path: File path
            content: Content for write operations

        Returns:
            Operation result
        """
        try:
            path_obj = Path(path).resolve()

            # Security check
            if not self._is_path_allowed(path_obj):
                return f"Access denied: Path {path} is not in allowed directories"

            # Route to appropriate operation
            if operation == "read":
                return self._read_file(path_obj)
            elif operation == "write":
                return self._write_file(path_obj, content or "", mode="w")
            elif operation == "append":
                return self._write_file(path_obj, content or "", mode="a")
            elif operation == "list":
                return self._list_directory(path_obj)
            elif operation == "delete":
                return self._delete_file(path_obj)
            elif operation == "exists":
                return self._check_exists(path_obj)
            else:
                return f"Unknown operation: {operation}. Supported: read, write, append, list, delete, exists"

        except Exception as e:
            logger.exception("File operation failed")
            return f"File operation error: {str(e)}"

    def _is_path_allowed(self, path: Path) -> bool:
        """Check if path is in allowed directories."""
        if self.allowed_paths is None:
            return True

        path = path.resolve()
        return any(
            path == allowed or allowed in path.parents
            for allowed in self.allowed_paths
        )

    def _read_file(self, path: Path) -> str:
        """Read file contents."""
        if not path.exists():
            return f"File not found: {path}"

        if not path.is_file():
            return f"Not a file: {path}"

        # Check file size
        if path.stat().st_size > self.max_file_size:
            return f"File too large: {path.stat().st_size} bytes (max: {self.max_file_size})"

        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            return content

        except UnicodeDecodeError:
            # Try reading as binary
            with open(path, "rb") as f:
                content = f.read()
            return f"Binary file, size: {len(content)} bytes"

    def _write_file(self, path: Path, content: str, mode: str = "w") -> str:
        """Write content to file."""
        # Create parent directories if needed
        path.parent.mkdir(parents=True, exist_ok=True)

        # Check content size
        if len(content) > self.max_file_size:
            return f"Content too large: {len(content)} bytes (max: {self.max_file_size})"

        with open(path, mode, encoding="utf-8") as f:
            f.write(content)

        action = "Appended to" if mode == "a" else "Written to"
        return f"{action} {path} ({len(content)} bytes)"

    def _list_directory(self, path: Path) -> str:
        """List directory contents."""
        if not path.exists():
            return f"Directory not found: {path}"

        if not path.is_dir():
            return f"Not a directory: {path}"

        try:
            items = []
            for item in sorted(path.iterdir()):
                if item.is_file():
                    size = item.stat().st_size
                    items.append(f"  {item.name} ({size} bytes)")
                elif item.is_dir():
                    items.append(f"  {item.name}/ (directory)")
                else:
                    items.append(f"  {item.name} (other)")

            if not items:
                return f"Directory is empty: {path}"

            return f"Contents of {path}:\n" + "\n".join(items)

        except PermissionError:
            return f"Permission denied: {path}"

    def _delete_file(self, path: Path) -> str:
        """Delete a file."""
        if not self.allow_delete:
            return "File deletion is disabled for safety"

        if not path.exists():
            return f"File not found: {path}"

        if path.is_file():
            path.unlink()
            return f"Deleted file: {path}"
        elif path.is_dir():
            return f"Cannot delete directory: {path}. Use a directory-specific operation."
        else:
            return f"Cannot delete: {path}"

    def _check_exists(self, path: Path) -> str:
        """Check if file exists."""
        if path.exists():
            if path.is_file():
                size = path.stat().st_size
                return f"File exists: {path} ({size} bytes)"
            elif path.is_dir():
                return f"Directory exists: {path}"
            else:
                return f"Path exists: {path} (other type)"
        else:
            return f"Path does not exist: {path}"


# Convenience functions for specific operations
class FileReader(FileOperations):
    """Read-only file operations."""

    name = "file_reader"
    description = "Read file contents. Use to read text files, configuration files, or data files."

    def _run(self, path: str, **kwargs: Any) -> str:
        """Read file."""
        return super()._run(operation="read", path=path)


class FileWriter(FileOperations):
    """Write-only file operations."""

    name = "file_writer"
    description = "Write content to files. Use to save data, create reports, or store results."

    def _run(self, path: str, content: str, **kwargs: Any) -> str:
        """Write file."""
        return super()._run(operation="write", path=path, content=content)


class DirectoryLister(FileOperations):
    """List directory contents."""

    name = "directory_lister"
    description = "List files in a directory. Use to explore file structures or find specific files."

    def _run(self, path: str, **kwargs: Any) -> str:
        """List directory."""
        return super()._run(operation="list", path=path)
