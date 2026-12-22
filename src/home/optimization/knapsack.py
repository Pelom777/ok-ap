# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Modified Python port of ortools/algorithms/knapsack_solver.cc:
# KnapsackDynamicProgrammingSolver::SolveSubProblem and Solve.
"""Exact bounded integer knapsack via binary grouping and descending 0/1 updates."""

from collections.abc import Sequence
from math import gcd


def knapsack(
    weights: Sequence[int], profits: Sequence[int], capacity: int, limits: Sequence[int] | None = None
) -> tuple[int, tuple[int, ...]]:
    """Return maximum profit and counts in input order. Each item defaults to one copy."""
    if limits is None:
        limits = (1,) * len(weights)
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative integer")
    counts = [0] * len(weights)
    groups = []
    scale = 0
    total = 0
    for i, (weight, profit, limit) in enumerate(zip(weights, profits, limits, strict=True)):
        if any(type(x) is not int for x in (weight, profit, limit)) or weight < 0 or limit < 0:
            raise ValueError("integer profits and nonnegative integer weights and limits required")
        if profit <= 0:
            continue
        if not weight:
            counts[i] = limit
            continue
        left = min(limit, capacity // weight)
        size = 1
        while left:
            n = min(left, size)
            groups.append((i, n, n * weight, n * profit))
            total += n * weight
            scale = gcd(scale, weight)
            left -= n
            size *= 2

    budget = min(total, capacity) // (scale or 1)
    values = [0] * (budget + 1)
    # Store one decision bit per capacity per group instead of re-solving each prefix.
    history = []
    for i, n, weight, profit in groups:
        cost = weight // scale
        chosen = bytearray(budget // 8 + 1)
        for used in range(budget, cost - 1, -1):
            candidate = values[used - cost] + profit
            if candidate > values[used]:
                values[used] = candidate
                chosen[used // 8] |= 1 << (used % 8)
        history.append((i, n, cost, chosen))
    for i, n, cost, chosen in reversed(history):
        if chosen[budget // 8] & (1 << (budget % 8)):
            counts[i] += n
            budget -= cost
    return sum(p * n for p, n in zip(profits, counts, strict=True)), tuple(counts)
