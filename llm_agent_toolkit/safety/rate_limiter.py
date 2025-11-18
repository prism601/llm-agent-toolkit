"""Rate limiting implementation."""

import logging
import time
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class RateLimitConfig:
    """Rate limit configuration."""

    max_calls: int  # Maximum number of calls
    time_window: float  # Time window in seconds
    burst_size: Optional[int] = None  # Allow burst up to this size


class RateLimiter:
    """
    Token bucket rate limiter.

    Allows configurable rate limiting with burst support.
    """

    def __init__(
        self,
        max_calls: int = 100,
        time_window: float = 60.0,
        burst_size: Optional[int] = None,
    ):
        """
        Initialize rate limiter.

        Args:
            max_calls: Maximum number of calls allowed in time window
            time_window: Time window in seconds
            burst_size: Maximum burst size (defaults to max_calls)
        """
        self.max_calls = max_calls
        self.time_window = time_window
        self.burst_size = burst_size or max_calls

        self.calls: deque = deque()
        self.lock = Lock()

    def __call__(self, func: Callable) -> Callable:
        """Decorator to apply rate limiting to a function."""

        def wrapper(*args, **kwargs):
            self.wait_if_needed()
            return func(*args, **kwargs)

        return wrapper

    def check(self) -> bool:
        """
        Check if a call is allowed.

        Returns:
            True if call is allowed, False otherwise
        """
        with self.lock:
            now = time.time()

            # Remove old calls outside the window
            while self.calls and self.calls[0] < now - self.time_window:
                self.calls.popleft()

            # Check if we're under the limit
            if len(self.calls) < self.max_calls:
                self.calls.append(now)
                return True

            return False

    def wait_if_needed(self, timeout: Optional[float] = None) -> bool:
        """
        Wait if rate limit is exceeded.

        Args:
            timeout: Maximum time to wait (None = wait indefinitely)

        Returns:
            True if call is allowed, False if timeout

        Raises:
            TimeoutError: If timeout is exceeded
        """
        start_time = time.time()

        while not self.check():
            if timeout and (time.time() - start_time) > timeout:
                raise TimeoutError("Rate limit wait timeout exceeded")

            # Calculate wait time until next slot
            with self.lock:
                if self.calls:
                    oldest_call = self.calls[0]
                    wait_time = max(0.0, (oldest_call + self.time_window) - time.time())
                    time.sleep(min(wait_time, 0.1))  # Sleep in small increments
                else:
                    time.sleep(0.1)

        return True

    def reset(self) -> None:
        """Reset the rate limiter."""
        with self.lock:
            self.calls.clear()

    def get_stats(self) -> Dict[str, float]:
        """Get current rate limiter statistics."""
        with self.lock:
            now = time.time()

            # Remove old calls
            while self.calls and self.calls[0] < now - self.time_window:
                self.calls.popleft()

            calls_in_window = len(self.calls)
            remaining_calls = max(0, self.max_calls - calls_in_window)

            return {
                "calls_in_window": calls_in_window,
                "remaining_calls": remaining_calls,
                "max_calls": self.max_calls,
                "time_window": self.time_window,
                "utilization": calls_in_window / self.max_calls if self.max_calls > 0 else 0,
            }


class MultiRateLimiter:
    """
    Manage multiple rate limiters.

    Useful for different rate limits per resource or endpoint.
    """

    def __init__(self):
        """Initialize multi-rate limiter."""
        self.limiters: Dict[str, RateLimiter] = {}

    def add_limiter(self, name: str, limiter: RateLimiter) -> None:
        """Add a rate limiter."""
        self.limiters[name] = limiter

    def create_limiter(
        self,
        name: str,
        max_calls: int,
        time_window: float,
        burst_size: Optional[int] = None,
    ) -> RateLimiter:
        """Create and add a rate limiter."""
        limiter = RateLimiter(max_calls=max_calls, time_window=time_window, burst_size=burst_size)
        self.limiters[name] = limiter
        return limiter

    def check(self, name: str) -> bool:
        """Check if a call is allowed for the named limiter."""
        if name not in self.limiters:
            raise ValueError(f"Rate limiter '{name}' not found")

        return self.limiters[name].check()

    def wait_if_needed(self, name: str, timeout: Optional[float] = None) -> bool:
        """Wait if needed for the named limiter."""
        if name not in self.limiters:
            raise ValueError(f"Rate limiter '{name}' not found")

        return self.limiters[name].wait_if_needed(timeout)

    def get_limiter(self, name: str) -> RateLimiter:
        """Get a rate limiter by name."""
        if name not in self.limiters:
            raise ValueError(f"Rate limiter '{name}' not found")

        return self.limiters[name]

    def reset(self, name: Optional[str] = None) -> None:
        """Reset rate limiter(s)."""
        if name:
            if name in self.limiters:
                self.limiters[name].reset()
        else:
            for limiter in self.limiters.values():
                limiter.reset()

    def get_all_stats(self) -> Dict[str, Dict[str, float]]:
        """Get statistics for all rate limiters."""
        return {name: limiter.get_stats() for name, limiter in self.limiters.items()}
