"""Lexicographic branch and bound with optional modes and pinned intervals."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush

from .limits import TimeLimit
from .model import Interval, Mode, Problem, Solution
from .profiles import delays, impossible
from .selection import Budget, assignments
from .solver import _bounds, _conflict, _seed, _validate, schedule


def _check(problem: Problem, fixed: Mapping[int, Interval | None]):
    tasks = problem.tasks
    _validate(tasks, allow_optional=True)
    if any(type(t.optional) is not bool or any(type(v) is not int for v in t.reward) for t in tasks):
        raise ValueError("invalid presence flag or integer reward")
    maps = []
    for c in problem.resources:
        if (
            type(c.capacity) is not int
            or c.capacity < 0
            or any(type(v) is not int or v < 0 for v in c.demands.values())
        ):
            raise ValueError("invalid cumulative capacity or demand")
        maps.append(c.demands)
    for r in problem.reservoirs:
        if (
            type(r.initial) is not int
            or type(r.minimum) is not int
            or r.initial < r.minimum
            or (r.maximum is not None and (type(r.maximum) is not int or r.initial > r.maximum))
        ):
            raise ValueError("invalid initial reservoir level or bounds")
        if any(type(t) is not int or t < 0 or type(n) is not int or n < 0 for t, n in r.arrivals.items()):
            raise ValueError("invalid fixed arrival")
        maps.extend((r.starts, r.ends))
    if any(type(v) is not int for m in maps for v in m.values()):
        raise ValueError("non-integer reservoir delta")
    if any(type(i) is not int or not 0 <= i < len(tasks) for m in [*maps, fixed] for i in m):
        raise ValueError("invalid task index")
    for j in fixed.values():
        if j is not None and (type(j.start) is not int or type(j.end) is not int or not 0 <= j.start < j.end):
            raise ValueError("invalid fixed interval")


def _choices(problem: Problem, fixed: Mapping[int, Interval | None]):
    for i, t in enumerate(problem.tasks):
        if i in fixed:
            job = fixed[i]
            if job is None:
                yield (None,) if t.optional else ()
            else:
                mode = Mode(job.machine, job.end - job.start)
                yield (
                    (mode,)
                    if mode in t.modes and job.start >= t.release and (t.deadline is None or job.end <= t.deadline)
                    else ()
                )
        else:
            options = sorted(set(t.modes), key=lambda m: (m.duration, m.machine))
            if t.optional:
                if next((v for v in t.reward if v), 0) > 0:
                    yield (*options, None)
                else:
                    yield (None, *options)
            else:
                yield tuple(options)


def _reward(problem: Problem, ids: Iterable[int]) -> tuple[int, ...]:
    totals = [0] * max((len(t.reward) for t in problem.tasks), default=0)
    for i in ids:
        for k, value in enumerate(problem.tasks[i].reward):
            totals[k] += value
    return tuple(totals)


def _level(problem: Problem, jobs: dict[int, Interval], limit: TimeLimit) -> dict[int, Interval] | None:
    """Delay a machine-feasible seed in start order until capacity is available."""
    free = defaultdict(int)
    remaining = [r.capacity for r in problem.resources]
    running: list[tuple[int, int]] = []
    result: dict[int, Interval] = {}
    time = 0
    for count, i in enumerate(sorted(jobs, key=lambda k: jobs[k].start)):
        if not count % 128 and limit.reached():
            return None
        job = jobs[i]
        task = problem.tasks[i]
        time = max(time, job.start, free[job.machine], *(result[p].end for p in task.predecessors))
        while any(r.demands.get(i, 0) > remaining[k] for k, r in enumerate(problem.resources)):
            if not running:
                return None
            end, done = heappop(running)
            time = max(time, end)
            for k, r in enumerate(problem.resources):
                remaining[k] += r.demands.get(done, 0)
        end = time + job.end - job.start
        if task.deadline is not None and end > task.deadline:
            return None
        for k, r in enumerate(problem.resources):
            remaining[k] -= r.demands.get(i, 0)
        heappush(running, (end, i))
        free[job.machine] = end
        result[i] = Interval(job.machine, time, end)
    return result


def _initial(problem: Problem, limit: TimeLimit) -> Solution | None:
    """Try all tasks and the mandatory closure before branching on individual modes."""
    tasks = problem.tasks
    required = {i for i, t in enumerate(tasks) if not t.optional}
    todo = list(required)
    while todo:
        for p in tasks[todo.pop()].predecessors:
            if p not in required:
                required.add(p)
                todo.append(p)
    best = None
    for count in (len(tasks), len(required)):
        indices = [i for i in range(len(tasks)) if count == len(tasks) or i in required]
        if limit.reached():
            break
        local = {i: k for k, i in enumerate(indices)}
        subset = [
            replace(tasks[i], optional=False, predecessors=tuple(local[p] for p in tasks[i].predecessors))
            for i in indices
        ]
        if limit.reached():
            break
        plan = schedule(subset, node_limit=1, limit=limit)
        if limit.reached():
            break
        if plan.makespan is not None:
            seed = dict(zip(indices, plan.intervals, strict=True))
            jobs = _level(problem, seed, limit) if problem.resources else seed
            if jobs is not None and delays(problem, jobs) is None:
                span = max((j.end for j in jobs.values()), default=0)
                # A saturated resource also certifies a lower bound on makespan.
                tight = any(
                    r.capacity
                    and sum(r.demands.get(i, 0) * min(m.duration for m in tasks[i].modes) for i in indices)
                    > (span - 1) * r.capacity
                    for r in problem.resources
                )
                proven = (
                    (tight or (plan.status == "optimal" and span == plan.makespan))
                    and count == len(tasks)
                    and all(i in required or next((v for v in t.reward if v), 0) > 0 for i, t in enumerate(tasks))
                )
                candidate = Solution(
                    "optimal" if proven else "feasible",
                    tuple(jobs.get(i) for i in range(len(tasks))),
                    _reward(problem, jobs),
                    0,
                )
                if best is None or candidate.score > best.score:
                    best = candidate
                if proven:
                    return candidate
        if len(required) == len(tasks):
            break
    return best


def _validate_hint(problem: Problem, hint: Mapping[int, Interval | None], pins: Mapping[int, Interval | None]):
    """Validate a complete incumbent. Partial or stale hints only order decisions."""
    tasks = problem.tasks
    if len(hint) != len(tasks) or any(hint[i] != j for i, j in pins.items()):
        return None
    jobs = {i: j for i, j in hint.items() if j is not None}
    for i, t in enumerate(tasks):
        job = hint[i]
        if job is None:
            if not t.optional:
                return None
            continue
        if (
            Mode(job.machine, job.end - job.start) not in t.modes
            or job.start < t.release
            or (t.deadline is not None and job.end > t.deadline)
            or any(p not in jobs or jobs[p].end > job.start for p in t.predecessors)
        ):
            return None
    free = defaultdict(int)
    for j in sorted(jobs.values(), key=lambda j: j.start):
        if free[j.machine] > j.start:
            return None
        free[j.machine] = j.end
    if delays(problem, jobs) is not None:
        return None
    return Solution("feasible", tuple(hint[i] for i in range(len(tasks))), _reward(problem, jobs), 0)


def solve(
    problem: Problem,
    *,
    fixed: Mapping[int, Interval | None] | None = None,
    node_limit: int | None = 10000,
    limit: TimeLimit | None = None,
    hint: Mapping[int, Interval | None] | None = None,
) -> Solution:
    """Pin fixed decisions and prefer hinted ones. Pass TimeLimit(milliseconds, cancel) for cooperative stopping.

    A complete valid hint is retained as an incumbent. A node is a selection branch,
    machine assignment or scheduling branch. Initialization is outside the node count.
    """
    limit = limit or TimeLimit()
    pins = {} if fixed is None else fixed
    hints = {} if hint is None else hint
    _check(problem, pins)
    if hints:
        _check(problem, hints)
    if node_limit is not None and (type(node_limit) is not int or node_limit <= 0):
        raise ValueError("invalid node budget")
    tasks = problem.tasks
    budget = Budget(limit, node_limit)
    best = _validate_hint(problem, hints, pins) if hints else None
    if limit.reached():
        return best or Solution("unknown", (), (), 0)
    if not pins:
        candidate = _initial(problem, limit)
        if candidate and (best is None or candidate.score >= best.score):
            best = candidate
            if best.status == "optimal":
                return best

    if limit.reached():
        return best or Solution("unknown", (), (), 0)

    def incumbent():
        return best

    choices = list(_choices(problem, pins))
    if limit.reached():
        return best or Solution("unknown", (), (), 0)
    last_arrival = max((max(r.arrivals, default=0) for r in problem.reservoirs), default=0)
    for assignment, probe in assignments(problem, choices, budget, incumbent, hints):
        active = {i: m for i, m in enumerate(assignment) if m is not None}
        local = {i: k for k, i in enumerate(active)}
        if any(p not in active for i in active for p in tasks[i].predecessors):
            continue
        reward = _reward(problem, active)
        if best and reward < best.reward:
            continue
        subset = []
        for i in active:
            t = tasks[i]
            pin = pins.get(i)
            subset.append(
                replace(
                    t,
                    predecessors=tuple(local[p] for p in t.predecessors),
                    release=pin.start if pin else t.release,
                    deadline=pin.end if pin else t.deadline,
                )
            )
        modes = tuple(active.values())
        # A feasible greedy completion supplies a lower bound, never a forced selection.
        if best is None or reward > best.reward:
            try:
                order = tuple(TopologicalSorter({k: t.predecessors for k, t in enumerate(subset)}).static_order())
            except CycleError:
                continue
            placed = _seed([replace(t, modes=(m,)) for t, m in zip(subset, modes, strict=True)], order, limit)
            if placed or not active:
                seed = dict(zip(active, placed, strict=True))
                if delays(problem, seed) is None:
                    best = Solution("feasible", tuple(seed.get(i) for i in range(len(tasks))), reward, budget.nodes)
        if limit.reached():
            return replace(best, nodes=budget.nodes) if best else Solution("unknown", (), (), budget.nodes)
        if probe:
            continue
        loads = defaultdict(int)
        for m in modes:
            loads[m.machine] += m.duration
        lower = max(loads.values(), default=0)
        horizon = last_arrival + max((t.release for t in subset), default=0) + sum(m.duration for m in modes)
        stack: list[tuple[tuple[tuple[int, int], ...], tuple[int, ...]]] = [((), tuple(t.release for t in subset))]
        seen = set()
        first = True
        while stack:
            if not first and not budget.take():
                return replace(best, nodes=budget.nodes) if best else Solution("unknown", (), (), budget.nodes)
            first = False
            if best and reward == best.reward:
                horizon = (best.makespan or 0) - 1
                if horizon < lower:
                    break
            edges, floors = stack.pop()
            if (edges, floors) in seen:
                continue
            seen.add((edges, floors))
            bounds = _bounds(subset, modes, edges, horizon, floors)
            if bounds is None:
                continue
            starts, latest = bounds
            if impossible(problem, local, modes, starts, latest):
                continue
            conflict = _conflict(modes, starts, latest)
            if conflict is not None:
                stack.extend(((*edges, edge), floors) for edge in reversed(conflict))
                continue
            jobs = {i: Interval(m.machine, starts[local[i]], starts[local[i]] + m.duration) for i, m in active.items()}
            alternatives = delays(problem, jobs)
            if alternatives is not None:
                for i, bound in reversed(alternatives):
                    k = local[i]
                    if bound <= latest[k]:
                        stack.append((edges, (*starts[:k], bound, *starts[k + 1 :])))
                continue
            best = Solution("feasible", tuple(jobs.get(i) for i in range(len(tasks))), reward, budget.nodes)
    if budget.exhausted:
        return replace(best, nodes=budget.nodes) if best else Solution("unknown", (), (), budget.nodes)
    return replace(best, status="optimal", nodes=budget.nodes) if best else Solution("infeasible", (), (), budget.nodes)
