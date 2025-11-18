"""Tests for tools."""

import os
import tempfile
from pathlib import Path

import pytest

from llm_agent_toolkit.tools import CodeExecutor, FileOperations, WebSearch


class TestCodeExecutor:
    """Test code executor tool."""

    def test_python_execution(self):
        """Test Python code execution."""
        executor = CodeExecutor(use_sandbox=False)
        result = executor.run(code="print('Hello, World!')", language="python")

        assert result.success
        assert "Hello, World!" in result.output

    def test_python_calculation(self):
        """Test Python calculation."""
        executor = CodeExecutor(use_sandbox=False)
        result = executor.run(code="print(2 + 2)", language="python")

        assert result.success
        assert "4" in result.output

    def test_timeout(self):
        """Test execution timeout."""
        executor = CodeExecutor(use_sandbox=False, timeout=1)
        result = executor.run(
            code="import time; time.sleep(5); print('done')",
            language="python"
        )

        assert not result.success
        assert "timeout" in result.error.lower()

    def test_invalid_code(self):
        """Test invalid code handling."""
        executor = CodeExecutor(use_sandbox=False)
        result = executor.run(code="print(undefined_variable)", language="python")

        assert not result.success


class TestFileOperations:
    """Test file operations tool."""

    def test_write_and_read(self):
        """Test file write and read."""
        with tempfile.TemporaryDirectory() as tmpdir:
            file_ops = FileOperations(allowed_paths=[tmpdir])
            test_file = os.path.join(tmpdir, "test.txt")
            content = "Hello, World!"

            # Write
            write_result = file_ops.run(
                operation="write",
                path=test_file,
                content=content
            )
            assert "Written to" in write_result

            # Read
            read_result = file_ops.run(operation="read", path=test_file)
            assert content in read_result

    def test_list_directory(self):
        """Test directory listing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create some files
            Path(tmpdir, "file1.txt").touch()
            Path(tmpdir, "file2.txt").touch()

            file_ops = FileOperations(allowed_paths=[tmpdir])
            result = file_ops.run(operation="list", path=tmpdir)

            assert "file1.txt" in result
            assert "file2.txt" in result

    def test_path_restriction(self):
        """Test path access restrictions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            file_ops = FileOperations(allowed_paths=[tmpdir])

            # Try to access outside allowed path
            result = file_ops.run(operation="read", path="/etc/passwd")

            assert "Access denied" in result

    def test_file_exists(self):
        """Test file existence check."""
        with tempfile.TemporaryDirectory() as tmpdir:
            file_ops = FileOperations(allowed_paths=[tmpdir])
            test_file = os.path.join(tmpdir, "test.txt")

            # File doesn't exist
            result = file_ops.run(operation="exists", path=test_file)
            assert "does not exist" in result

            # Create file
            Path(test_file).touch()

            # File exists
            result = file_ops.run(operation="exists", path=test_file)
            assert "exists" in result


class TestWebSearch:
    """Test web search tool."""

    @pytest.mark.skip(reason="Requires internet connection and may be flaky")
    def test_search_duckduckgo(self):
        """Test DuckDuckGo search."""
        search = WebSearch(provider="duckduckgo", max_results=3)
        result = search.run(query="Python programming language")

        assert result.success
        assert "python" in result.output.lower()

    def test_search_with_results_limit(self):
        """Test search with results limit."""
        search = WebSearch(max_results=2)
        result = search.run(query="test query", num_results=2)

        # Should not raise an error
        assert isinstance(result.output, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
