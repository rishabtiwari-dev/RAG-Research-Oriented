"""Thread-safe attempt budget tracker for enforcing outbound HTTP request ceilings.

Enforces a strict upper bound on the number of actual outbound HTTP attempts
(initial calls and retries) dispatched across a batch or run.
"""

import threading
from typing import Any, Dict, Optional


class AttemptBudget:
    """Thread-safe counter and ceiling enforcer for outbound HTTP attempts.

    Args:
        max_attempts: Maximum number of outbound HTTP attempts allowed.
                      None implies no ceiling (unlimited attempts).
    """

    def __init__(self, max_attempts: Optional[int] = None) -> None:
        if max_attempts is not None and max_attempts < 0:
            raise ValueError(f"max_attempts must be non-negative or None, got {max_attempts}")
        self._max_attempts: Optional[int] = max_attempts
        self._attempts_count: int = 0
        self._lock = threading.Lock()

    @property
    def max_attempts(self) -> Optional[int]:
        """Maximum number of outbound attempts allowed, or None if unlimited."""
        return self._max_attempts

    @property
    def attempts_count(self) -> int:
        """Current number of outbound attempts successfully acquired/dispatched."""
        with self._lock:
            return self._attempts_count

    @property
    def remaining_budget(self) -> Optional[int]:
        """Remaining attempts allowed before the ceiling is reached, or None if unlimited."""
        with self._lock:
            if self._max_attempts is None:
                return None
            return max(0, self._max_attempts - self._attempts_count)

    def can_attempt(self) -> bool:
        """Checks whether another outbound attempt can be dispatched without acquiring it."""
        with self._lock:
            if self._max_attempts is None:
                return True
            return self._attempts_count < self._max_attempts

    def acquire(self) -> bool:
        """Attempts to acquire budget for one outbound HTTP request atomically.

        Returns:
            True if budget was available and successfully acquired (counter incremented).
            False if ceiling has been reached (counter unchanged).
        """
        with self._lock:
            if self._max_attempts is None:
                self._attempts_count += 1
                return True
            if self._attempts_count < self._max_attempts:
                self._attempts_count += 1
                return True
            return False

    def reset(self, new_max_attempts: Optional[int] = None) -> None:
        """Resets the attempt counter to 0 and optionally updates the ceiling."""
        with self._lock:
            self._attempts_count = 0
            if new_max_attempts is not None:
                if new_max_attempts < 0:
                    raise ValueError(f"new_max_attempts must be non-negative, got {new_max_attempts}")
                self._max_attempts = new_max_attempts

    def to_dict(self) -> Dict[str, Any]:
        """Returns a snapshot dictionary of the budget state."""
        with self._lock:
            rem = None if self._max_attempts is None else max(0, self._max_attempts - self._attempts_count)
            return {
                "max_attempts": self._max_attempts,
                "attempts_count": self._attempts_count,
                "remaining_budget": rem,
                "is_exhausted": False if self._max_attempts is None else (self._attempts_count >= self._max_attempts),
            }

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"AttemptBudget(max_attempts={self._max_attempts}, "
                f"attempts_count={self._attempts_count}, "
                f"remaining={self.remaining_budget})"
            )
