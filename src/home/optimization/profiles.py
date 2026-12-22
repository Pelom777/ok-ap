# Copyright 2010-2025 Google LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Python adaptation of ortools/sat/timetable.cc, TimeTablingPerTask and
# ReservoirTimeTabling. Uses earliest schedules and explicit delay branches.
"""Return alternative lower bounds, an empty list for contradiction, or None."""

from itertools import groupby

from .model import Interval, Mode, Problem


def delays(problem: Problem, jobs: dict[int, Interval]) -> list[tuple[int, int]] | None:
    for resource in problem.resources:
        changes = []
        for i, demand in resource.demands.items():
            if demand and i in jobs:
                if demand > resource.capacity:
                    return []
                changes.extend(((jobs[i].start, demand, i), (jobs[i].end, -demand, i)))
        active = set()
        load = 0
        # Negative deltas first: touching half-open intervals do not overlap.
        for _, delta, i in sorted(changes):
            load += delta
            if delta < 0:
                active.remove(i)
            else:
                active.add(i)
            if load > resource.capacity:
                # Ends can only move later. Someone must wait for the first release.
                until = min(jobs[k].end for k in active)
                return [(k, until) for k in sorted(active, reverse=True)]

    for reservoir in problem.reservoirs:
        events = [(t, n, -1) for t, n in reservoir.arrivals.items()]
        for mapping, at_end in ((reservoir.starts, False), (reservoir.ends, True)):
            for i, delta in mapping.items():
                if delta and i in jobs:
                    time = jobs[i].end if at_end else jobs[i].start
                    events.append((time, delta, i))
        level = reservoir.initial
        events.sort()
        for time, group in groupby(events, key=lambda e: e[0]):
            level += sum(delta for _, delta, _ in group)
            if level < reservoir.minimum:
                sign = -1
            elif reservoir.maximum is not None and level > reservoir.maximum:
                sign = 1
            else:
                continue
            # Until the next compensating event, delaying only opposite-sign
            # changes cannot repair this prefix. Enumerate every possible culprit.
            next_time = next((t for t, d, _ in events if t > time and d * sign < 0), None)
            if next_time is None:
                return []
            floors: dict[int, int] = {}
            for t, delta, i in events:
                if i >= 0 and t <= time and delta * sign > 0:
                    bound = jobs[i].start + next_time - t
                    floors[i] = min(floors.get(i, bound), bound)
            return list(floors.items())
    return None


# ReservoirTimeTabling::BuildProfile, applied once per polarity. An optimistic
# upper envelope must reach the minimum, even before a machine order is fixed.
def impossible(
    problem: Problem, local: dict[int, int], modes: tuple[Mode, ...], starts: list[int], latest: list[int]
) -> bool:
    for r in problem.reservoirs:
        for sign, bound in ((1, r.minimum), (-1, r.maximum)):
            if bound is None:
                continue
            changes = {t: sign * n for t, n in r.arrivals.items()}
            for mapping, at_end in ((r.starts, False), (r.ends, True)):
                for i, delta in mapping.items():
                    if i not in local or not delta:
                        continue
                    k = local[i]
                    amount = sign * delta
                    time = (starts[k] if amount > 0 else latest[k]) + (modes[k].duration if at_end else 0)
                    changes[time] = changes.get(time, 0) + amount
            level = sign * r.initial
            for time in sorted(changes):
                level += changes[time]
                if level < sign * bound:
                    return True
    return False
