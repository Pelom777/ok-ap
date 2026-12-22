# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/algorithms/knapsack_solver.cc:
# KnapsackGenericSolver::Solve and KnapsackCapacityPropagator::ComputeProfitBounds.
"""Best-bound selection. Relax each final reservoir balance separately.

Positive supplies from undecided tasks are granted for free. This weakens the
bound but keeps it valid for alternative producers and signed reward columns.
"""

from collections.abc import Callable, Mapping
from fractions import Fraction
from heapq import heappop, heappush
from itertools import product

from .limits import TimeLimit
from .model import Interval, Mode, Problem, Solution


class Budget:
    def __init__(self, limit: TimeLimit, nodes: int | None):
        self.limit = limit
        self.maximum = nodes
        self.nodes = 0
        self.exhausted = False

    def take(self):
        if self.nodes == self.maximum or self.limit.reached():
            self.exhausted = True
            return False
        self.nodes += 1
        return True


def _balances(problem: Problem):
    for r in problem.reservoirs:
        weights = {i: -r.starts.get(i, 0) - r.ends.get(i, 0) for i in r.starts.keys() | r.ends.keys()}
        level = r.initial + sum(r.arrivals.values())
        yield level - r.minimum, weights
        if r.maximum is not None:
            yield r.maximum - level, {i: -w for i, w in weights.items()}


def assignments(
    problem: Problem,
    options: list[tuple[Mode | None, ...]],
    budget: Budget,
    incumbent: Callable[[], Solution | None],
    hint: Mapping[int, Interval | None],
):
    if not all(options):
        return
    tasks = problem.tasks
    width = max((len(t.reward) for t in tasks), default=0)
    profits = [tuple(t.reward) + (0,) * (width - len(t.reward)) for t in tasks]
    balances = list(_balances(problem))
    required = {i for i, opts in enumerate(options) if None not in opts}
    optional = [i for i, opts in enumerate(options) if len(opts) > 1 and None in opts]

    # Prefer high profit per unit of the first constrained resource.
    def efficiency(i: int):
        weight = max(1, balances[0][1].get(i, 0)) if balances else 1
        return tuple(Fraction(v, weight) for v in profits[i])

    optional.sort(key=efficiency, reverse=True)
    if budget.limit.reached():
        budget.exhausted = True
        return

    # CopyCurrentStateToSolutionPropagator: try a density-ordered fill first.
    # It is a candidate only; no presence decisions are fixed by this pass.
    if balances and optional and budget.take():
        free = [cap - sum(weights.get(i, 0) for i in required) for cap, weights in balances]
        chosen = required.copy()
        for i in optional:
            if profits[i] <= (0,) * width:
                continue
            if all(weights.get(i, 0) <= free[k] for k, (_, weights) in enumerate(balances)):
                chosen.add(i)
                for k, (_, weights) in enumerate(balances):
                    free[k] -= weights.get(i, 0)
        yield (
            tuple(next(m for m in opts if m is not None) if i in chosen else None for i, opts in enumerate(options)),
            True,
        )

    def upper(active: set[int], depth: int):
        rest = optional[depth:]
        remaining = set(rest)
        if any(p not in active and p not in remaining for i in active for p in tasks[i].predecessors):
            return None
        base = [sum(profits[i][k] for i in active) for k in range(width)]
        bound = [base[k] + sum(max(0, profits[i][k]) for i in rest) for k in range(width)]
        for capacity, weights in balances:
            free = capacity - sum(weights.get(i, 0) for i in active) - sum(min(0, weights.get(i, 0)) for i in rest)
            if free < 0:
                return None
            for k in range(width):
                value = base[k]
                left = free
                items = []
                for i in rest:
                    profit, weight = profits[i][k], weights.get(i, 0)
                    if profit <= 0:
                        continue
                    if weight <= 0:
                        value += profit
                    else:
                        items.append((Fraction(profit, weight), weight, profit))
                for _, weight, profit in sorted(items, reverse=True):
                    if weight > left:
                        value += left * profit // weight
                        break
                    left -= weight
                    value += profit
                bound[k] = min(bound[k], value)
        return tuple(bound)

    queue = []

    def push(depth: int, mask: int, active: set[int], misses: int):
        bound = upper(active, depth)
        best = incumbent()
        if bound is not None and (best is None or bound >= best.reward):
            heappush(queue, (tuple(-v for v in bound), misses, -depth, -mask))

    if budget.exhausted or budget.limit.reached():
        budget.exhausted = True
        return
    push(0, 0, required, 0)
    while queue:
        if not budget.take():
            return
        priority, misses, negative_depth, negative_mask = heappop(queue)
        depth, mask = -negative_depth, -negative_mask
        best = incumbent()
        if best is not None and tuple(-v for v in priority) < best.reward:
            return
        active = required | {optional[j] for j in range(depth) if mask & (1 << j)}
        if depth < len(optional):
            i = optional[depth]
            push(depth + 1, mask | (1 << depth), active | {i}, misses + int(i in hint and hint[i] is None))
            push(depth + 1, mask, active, misses + int(hint.get(i) is not None))
            continue
        domains: list[tuple[Mode | None, ...]] = []
        for i, opts in enumerate(options):
            if i not in active:
                domains.append((None,))
                continue
            job = hint.get(i)
            modes = [m for m in opts if m is not None]
            if job is not None:
                preferred = Mode(job.machine, job.end - job.start)
                modes.sort(key=lambda m: m != preferred)
            domains.append(tuple(modes))
        for index, assignment in enumerate(product(*domains)):
            if index and not budget.take():
                return
            yield assignment, False
