# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/sat/disjunctive.cc (DisjunctiveWithTwoItems::Propagate)
# and scheduling_helpers.cc (TaskIsBeforeOrIsOverlapping). Fixed-duration Python
# specialization with independent branch-and-bound search, no SAT reason tracking.
"""Flexible job shop: choose exactly one mode per task and minimize makespan."""

from collections import defaultdict
from collections.abc import Sequence
from graphlib import CycleError, TopologicalSorter
from itertools import product

from .limits import TimeLimit
from .model import Interval, Mode, Result, Task


def _validate(tasks: Sequence[Task], *, allow_optional: bool = False):
    for task in tasks:
        if task.optional and not allow_optional:
            raise ValueError("use solve(Problem(...)) for optional tasks")
        if not task.modes or any(not m.machine or type(m.duration) is not int or m.duration <= 0 for m in task.modes):
            raise ValueError("each task requires a machine and a positive integer duration per mode")
        if (
            type(task.release) is not int
            or task.release < 0
            or (task.deadline is not None and (type(task.deadline) is not int or task.deadline < 0))
        ):
            raise ValueError("time bounds must be nonnegative integers")
        if any(type(p) is not int or not 0 <= p < len(tasks) for p in task.predecessors):
            raise ValueError("invalid predecessor index")


def _bounds(
    tasks: Sequence[Task],
    modes: tuple[Mode, ...],
    edges: tuple[tuple[int, int], ...],
    horizon: int,
    floors: Sequence[int] = (),
):
    parents = [set(t.predecessors) for t in tasks]
    for before, after in edges:
        parents[after].add(before)
    try:
        order = tuple(TopologicalSorter(dict(enumerate(parents))).static_order())
    except CycleError:
        return None

    starts = list(floors) if floors else [t.release for t in tasks]
    latest = [
        min(horizon, t.deadline if t.deadline is not None else horizon) - m.duration
        for t, m in zip(tasks, modes, strict=True)
    ]
    for i in order:
        for p in parents[i]:
            starts[i] = max(starts[i], starts[p] + modes[p].duration)
        if starts[i] > latest[i]:
            return None
    for i in reversed(order):
        for p in parents[i]:
            latest[p] = min(latest[p], latest[i] - modes[p].duration)
    return starts, latest


def _conflict(modes: tuple[Mode, ...], starts: list[int], latest: list[int]):
    # On a unary machine, some adjacent pair must overlap if any pair overlaps.
    previous: dict[str, int] = {}
    branch = None
    for j in sorted(range(len(modes)), key=starts.__getitem__):
        machine = modes[j].machine
        i = previous.get(machine)
        previous[machine] = j
        if i is None or starts[i] + modes[i].duration <= starts[j]:
            continue
        # A before B is impossible if even A's earliest end exceeds B's latest start.
        forward = starts[i] + modes[i].duration <= latest[j]
        backward = starts[j] + modes[j].duration <= latest[i]
        if not forward and not backward:
            return ()
        if not backward:
            return ((i, j),)
        if not forward:
            return ((j, i),)
        branch = ((i, j), (j, i))
    return branch


def _seed(tasks: Sequence[Task], order: tuple[int, ...], limit: TimeLimit | None = None):
    free = defaultdict(int)
    result = {}
    for count, i in enumerate(order):
        if not count % 128 and limit is not None and limit.reached():
            return ()
        task = tasks[i]
        ready = max((result[p].end for p in task.predecessors), default=0)
        options = []
        for m in task.modes:
            start = max(ready, task.release, free[m.machine])
            options.append((start + m.duration, start, m.machine))
        end, start, machine = min(options)
        if task.deadline is not None and end > task.deadline:
            return ()
        free[machine] = end
        result[i] = Interval(machine, start, end)
    return tuple(result[i] for i in range(len(tasks)))


def schedule(tasks: Sequence[Task], *, node_limit: int | None = 10000, limit: TimeLimit | None = None) -> Result:
    """Return intervals in input order. None removes the node budget (exponential worst case).

    Each machine processes one interval at a time. Deadlines constrain completion.
    A feasible result is an incumbent without an optimality proof. Unknown means
    the budget was exhausted before finding a solution or proving infeasibility.
    """
    if limit is not None and limit.reached():
        return Result("unknown", (), 0)
    _validate(tasks)
    if node_limit is not None and (type(node_limit) is not int or node_limit <= 0):
        raise ValueError("node_limit must be positive or None")
    if not tasks:
        return Result("optimal", (), 0)
    if limit is not None and limit.reached():
        return Result("unknown", (), 0)
    try:
        order = tuple(TopologicalSorter({i: t.predecessors for i, t in enumerate(tasks)}).static_order())
    except CycleError:
        return Result("infeasible", (), 0)

    if limit is not None and limit.reached():
        return Result("unknown", (), 0)
    minimum = [min(m.duration for m in t.modes) for t in tasks]
    machines = {m.machine for t in tasks for m in t.modes}
    lower = (sum(minimum) + len(machines) - 1) // len(machines)
    earliest = [t.release for t in tasks]
    for i in order:
        for p in tasks[i].predecessors:
            earliest[i] = max(earliest[i], earliest[p] + minimum[p])
        lower = max(lower, earliest[i] + minimum[i])

    best = _seed(tasks, order, limit)
    if limit is not None and limit.reached():
        return Result("feasible" if best else "unknown", best, 0)
    horizon = max(t.release for t in tasks) + sum(max(m.duration for m in t.modes) for t in tasks)
    if best:
        horizon = max(j.end for j in best) - 1
    if horizon < lower:
        return Result("optimal", best, 0)

    nodes = 0
    choices = [sorted(set(t.modes), key=lambda m: (m.duration, m.machine)) for t in tasks]
    for modes in product(*choices):
        loads = defaultdict(int)
        for mode in modes:
            loads[mode.machine] += mode.duration
        load = max(loads.values())
        stack: list[tuple[tuple[int, int], ...]] = [()]
        while stack:
            if (node_limit is not None and nodes >= node_limit) or (limit is not None and limit.reached()):
                return Result("feasible" if best else "unknown", best, nodes)
            nodes += 1
            if load > horizon:
                break
            edges = stack.pop()
            bounds = _bounds(tasks, modes, edges, horizon)
            if bounds is None:
                continue
            starts, latest = bounds
            alternatives = _conflict(modes, starts, latest)
            if alternatives is not None:
                stack.extend((*edges, edge) for edge in reversed(alternatives))
                continue
            best = tuple(Interval(m.machine, s, s + m.duration) for m, s in zip(modes, starts, strict=True))
            horizon = max(j.end for j in best) - 1
            if horizon < lower:
                return Result("optimal", best, nodes)
    return Result("optimal" if best else "infeasible", best, nodes)
