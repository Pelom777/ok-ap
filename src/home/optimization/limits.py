# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/util/time_limit.h (TimeLimit::CurrentState).
"""Cooperative monotonic deadline shared across nested searches."""

from collections import deque
from collections.abc import Callable
from math import isfinite
from time import perf_counter_ns


class TimeLimit:
    def __init__(self, milliseconds: float | None = None, cancel: Callable[[], bool] | None = None):
        if milliseconds is not None and (not isfinite(milliseconds) or milliseconds < 0):
            raise ValueError("invalid time limit")
        self.last = perf_counter_ns()
        self.deadline = None if milliseconds is None else self.last + int(milliseconds * 1_000_000)
        self.gaps: deque[int] = deque(maxlen=16)
        self.cancel = cancel
        self.stopped = False

    def remaining_ms(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, (self.deadline - perf_counter_ns()) / 1_000_000)

    def reached(self) -> bool:
        if self.stopped or (self.cancel is not None and self.cancel()):
            self.stopped = True
        elif self.deadline is not None:
            now = perf_counter_ns()
            self.gaps.append(now - self.last)
            self.last = now
            self.stopped = now + max(self.gaps) >= self.deadline
        return self.stopped
