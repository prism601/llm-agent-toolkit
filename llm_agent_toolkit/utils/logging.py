"""Logging configuration."""

import logging
import sys
from typing import Optional


def setup_logging(
    level: str = "INFO",
    format_string: Optional[str] = None,
    log_file: Optional[str] = None,
) -> None:
    """
    Set up logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_string: Custom format string
        log_file: Optional log file path
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=handlers,
    )

    # Set third-party loggers to WARNING
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


class AgentLogger:
    """Logger for agent execution with rich formatting."""

    def __init__(self, name: str = "agent", verbose: bool = True):
        """
        Initialize agent logger.

        Args:
            name: Logger name
            verbose: Enable verbose logging
        """
        self.logger = logging.getLogger(name)
        self.verbose = verbose

    def log_step(
        self,
        step_type: str,
        content: str,
        tool_name: Optional[str] = None,
        **metadata,
    ) -> None:
        """Log an agent step."""
        if not self.verbose:
            return

        prefix = f"[{step_type.upper()}]"
        if tool_name:
            prefix += f" [{tool_name}]"

        # Truncate long content
        if len(content) > 200:
            content = content[:200] + "..."

        self.logger.info(f"{prefix} {content}")

    def log_iteration(self, iteration: int, total: int) -> None:
        """Log iteration progress."""
        if self.verbose:
            self.logger.info(f"Iteration {iteration}/{total}")

    def log_result(self, success: bool, message: str) -> None:
        """Log final result."""
        if success:
            self.logger.info(f"✓ Success: {message}")
        else:
            self.logger.error(f"✗ Failed: {message}")
