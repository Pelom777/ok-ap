"""Integer time intervals are half-open. Task IDs are positions in the input sequence."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, slots=True)
class Mode:
    machine: str
    duration: int


@dataclass(frozen=True, slots=True)
class Task:
    modes: tuple[Mode, ...]
    predecessors: tuple[int, ...] = ()
    release: int = 0
    deadline: int | None = None
    optional: bool = False
    reward: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Interval:
    machine: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Result:
    status: Literal["optimal", "feasible", "infeasible", "unknown"]
    intervals: tuple[Interval, ...]
    nodes: int

    @property
    def makespan(self) -> int | None:
        if self.status in ("unknown", "infeasible"):
            return None
        return max((i.end for i in self.intervals), default=0)


@dataclass(frozen=True, slots=True)
class Cumulative:
    """Renewable capacity and nonnegative demand per task index."""

    capacity: int
    demands: Mapping[int, int]


@dataclass(frozen=True, slots=True)
class Reservoir:
    """Signed changes at matching timestamps are summed before checking bounds."""

    initial: int
    minimum: int = 0
    maximum: int | None = None
    starts: Mapping[int, int] = field(default_factory=dict)
    ends: Mapping[int, int] = field(default_factory=dict)
    arrivals: Mapping[int, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Problem:
    """Present tasks require all predecessors. Reward vectors are summed by column.

    Maximize columns left to right, padding missing columns with zeros, then
    minimize makespan. A reward of (1, 0) beats any number of (0, 1) rewards.
    """

    tasks: tuple[Task, ...]
    resources: tuple[Cumulative, ...] = ()
    reservoirs: tuple[Reservoir, ...] = ()


@dataclass(frozen=True, slots=True)
class Solution:
    """None denotes absence. Optimality is relative to any supplied fixed decisions."""

    status: Literal["optimal", "feasible", "infeasible", "unknown"]
    intervals: tuple[Interval | None, ...]
    reward: tuple[int, ...]
    nodes: int

    @property
    def makespan(self) -> int | None:
        if self.status in ("unknown", "infeasible"):
            return None
        return max((j.end for j in self.intervals if j is not None), default=0)

    @property
    def score(self):
        span = self.makespan
        if span is None:
            raise ValueError("no feasible assignment")
        return (*self.reward, -span)
