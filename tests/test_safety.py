"""Tests for safety features."""

import time

import pytest

from llm_agent_toolkit.safety import RateLimiter, Sandbox


class TestRateLimiter:
    """Test rate limiter."""

    def test_basic_rate_limiting(self):
        """Test basic rate limiting."""
        limiter = RateLimiter(max_calls=3, time_window=1.0)

        # First 3 calls should succeed
        assert limiter.check() is True
        assert limiter.check() is True
        assert limiter.check() is True

        # 4th call should fail
        assert limiter.check() is False

    def test_window_reset(self):
        """Test that rate limit resets after time window."""
        limiter = RateLimiter(max_calls=2, time_window=0.5)

        # Use up quota
        assert limiter.check() is True
        assert limiter.check() is True
        assert limiter.check() is False

        # Wait for window to pass
        time.sleep(0.6)

        # Should be allowed again
        assert limiter.check() is True

    def test_wait_if_needed(self):
        """Test wait_if_needed method."""
        limiter = RateLimiter(max_calls=2, time_window=0.5)

        # Use up quota
        limiter.check()
        limiter.check()

        # This should wait
        start = time.time()
        limiter.wait_if_needed()
        elapsed = time.time() - start

        # Should have waited approximately the time window
        assert elapsed >= 0.4  # Allow some tolerance

    def test_rate_limiter_stats(self):
        """Test rate limiter statistics."""
        limiter = RateLimiter(max_calls=5, time_window=1.0)

        limiter.check()
        limiter.check()

        stats = limiter.get_stats()

        assert stats["calls_in_window"] == 2
        assert stats["remaining_calls"] == 3
        assert stats["max_calls"] == 5

    def test_rate_limiter_reset(self):
        """Test rate limiter reset."""
        limiter = RateLimiter(max_calls=2, time_window=1.0)

        limiter.check()
        limiter.check()
        assert limiter.check() is False

        limiter.reset()

        assert limiter.check() is True


class TestSandbox:
    """Test code sandbox."""

    def test_simple_execution(self):
        """Test simple code execution."""
        sandbox = Sandbox(timeout=5)
        result = sandbox.execute("x = 2 + 2\nprint(x)")

        assert result["success"]
        assert "4" in result["output"]

    def test_timeout_enforcement(self):
        """Test timeout is enforced."""
        sandbox = Sandbox(timeout=1)
        result = sandbox.execute("import time\ntime.sleep(5)")

        assert not result["success"]
        assert "timeout" in result["error"].lower()

    def test_import_restriction(self):
        """Test import restrictions."""
        sandbox = Sandbox(allowed_imports=["math"])

        # Allowed import should work
        result = sandbox.execute("import math\nprint(math.pi)")
        assert result["success"]

    def test_blocked_builtins(self):
        """Test blocked builtins."""
        sandbox = Sandbox()

        # eval should be blocked
        is_valid, error = sandbox.validate_code("eval('2+2')")
        assert not is_valid
        assert "eval" in error.lower()

    def test_output_truncation(self):
        """Test output size limit."""
        sandbox = Sandbox(max_output_size=100)

        # Generate large output
        result = sandbox.execute("print('x' * 1000)")

        assert result["success"]
        assert len(result["output"]) <= 150  # 100 + truncation message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
