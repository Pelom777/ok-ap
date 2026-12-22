# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Adapted from ortools/sat/scheduling_local_search.cc. Restricted neighborhood:
# adjacent critical swaps and alternative machine insertions; recompute exact
# start times instead of using cached estimates. Keep presence decisions fixed.
"""Critical-path tabu search for makespan with explicit feasibility checks."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from random import Random

from .limits import TimeLimit
from .model import Interval, Mode, Problem, Solution
from .profiles import delays
from .solver import _bounds


def _moves(problem: Problem, jobs: dict[int, Interval], locked: set[int]) -> Iterator[tuple[int, Mode, int]]:
    lines = defaultdict(list)
    previous = {}
    for i in sorted(jobs, key=lambda i: jobs[i].start):
        line = lines[jobs[i].machine]
        if line:
            previous[i] = line[-1]
        line.append(i)
    current = max(jobs, key=lambda i: jobs[i].end)
    while True:
        job = jobs[current]
        t = problem.tasks[current]
        if current not in locked:
            for mode in t.modes:
                if mode.machine != job.machine:
                    for pos in range(len(lines[mode.machine]) + 1):
                        yield current, mode, pos
                elif mode.duration != job.end - job.start:
                    yield current, mode, lines[job.machine].index(current)
        if job.start == t.release:
            return
        parent = next((p for p in t.predecessors if jobs[p].end == job.start), None)
        if parent is None:
            parent = previous.get(current)
            if parent is None or jobs[parent].end != job.start:
                return
            if current not in locked and parent not in locked:
                yield current, Mode(job.machine, job.end - job.start), lines[job.machine].index(parent)
        current = parent


def _insert(problem: Problem, jobs: dict[int, Interval], locked: set[int], i: int, mode: Mode, pos: int):
    lines = defaultdict(list)
    for k in sorted(jobs, key=lambda k: jobs[k].start):
        lines[jobs[k].machine].append(k)
    old = lines[jobs[i].machine]
    old_pos = old.index(i)
    old.pop(old_pos)
    target = lines[mode.machine]
    target.insert(pos, i)
    local = {k: index for index, k in enumerate(jobs)}
    edges = tuple((local[a], local[b]) for line in lines.values() for a, b in pairwise(line))
    tasks = []
    modes = []
    for k, j in jobs.items():
        task = problem.tasks[k]
        tasks.append(
            replace(
                task,
                predecessors=tuple(local[p] for p in task.predecessors),
                release=j.start if k in locked else task.release,
                deadline=j.end if k in locked else task.deadline,
            )
        )
        modes.append(mode if k == i else Mode(j.machine, j.end - j.start))
    horizon = max(t.release for t in tasks) + sum(m.duration for m in modes)
    bounds = _bounds(tasks, tuple(modes), edges, horizon)
    if bounds is None:
        return None
    starts, _ = bounds
    result = {
        k: Interval(m.machine, start, start + m.duration) for k, m, start in zip(jobs, modes, starts, strict=True)
    }
    if delays(problem, result) is not None:
        return None
    if jobs[i].machine != mode.machine:
        return result, (i, mode.machine), (i, jobs[i].machine)
    key = (min(i, target[pos + 1]), max(i, target[pos + 1])) if old_pos != pos else (i, i)
    return result, key, key


def tabu(
    problem: Problem, initial: Solution, locked: set[int], rng: Random, limit: TimeLimit, rounds: int, budget: int
):
    jobs = {i: j for i, j in enumerate(initial.intervals) if j is not None}
    if not jobs:
        return initial
    best = initial
    expiry = {}
    nodes = 0
    baseline = 10 + sum(not problem.tasks[i].predecessors for i in jobs) // len({j.machine for j in jobs.values()})
    tenure = rng.randint(max(5, baseline // 2), baseline * 3 // 2)
    for step in range(rounds):
        if nodes >= budget or limit.reached():
            break
        choice = None
        for i, mode, pos in _moves(problem, jobs, locked):
            if nodes >= budget or limit.reached():
                break
            nodes += 1
            move = _insert(problem, jobs, locked, i, mode, pos)
            if move is None:
                continue
            candidate, key, reverse = move
            span = max(j.end for j in candidate.values())
            # Aspiration overrides tabu for a new global best. If boxed in,
            # take the best tabu fallback. Random ties diversify equal moves.
            forbidden = expiry.get(key, 0) > step and span >= (best.makespan or 0)
            rank = forbidden, span, rng.random()
            if choice is None or rank < choice[0]:
                choice = rank, candidate, reverse
        if choice is None:
            break
        _, jobs, reverse = choice
        expiry[reverse] = step + rng.randint(tenure, tenure + tenure // 2)
        if max(j.end for j in jobs.values()) < (best.makespan or 0):
            best = replace(best, intervals=tuple(jobs.get(k) for k in range(len(problem.tasks))), status="feasible")
    return replace(best, nodes=initial.nodes + nodes)
