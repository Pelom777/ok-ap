"""Bounded integer production on an acyclic network of terminal balances."""

import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from .limits import TimeLimit


@dataclass(frozen=True)
class BalanceGroup:
    # Groups are in consumer-before-supplier order. A target is a minimum
    # production count, independent of the balance of the same product.
    # When fill_to > 0, the group uses a single variant per visit and fills up
    # to max(target, fill_to) runs without increasing deficits.
    item: int | str
    target: int
    variants: tuple[Counter, ...]
    restricted: bool = False
    exclusive: tuple[frozenset, ...] = ()
    fill_to: int = 0


def _split_components(groups):
    """Partition groups into disjoint connected components, preserving local order."""
    n = len(groups)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for idx, group in enumerate(groups):
        root = find(idx)
        keys = [group.item]
        for costs in group.variants:
            keys.extend(costs)
        for lock in group.exclusive:
            keys.extend(lock)
        for key in keys:
            other = owner.get(key)
            if other is None:
                owner[key] = root
            else:
                other_root = find(other)
                if other_root != root:
                    parent[other_root] = root
    buckets = defaultdict(list)
    for idx in range(n):
        buckets[find(idx)].append(idx)
    return sorted(buckets.values(), key=len)


@dataclass
class BalanceResult:
    counts: dict
    missing: Counter
    selected: tuple
    status: str


def _blocks(low, high, limit):
    """Descending binary subdivision. A successful upper block skips its siblings."""
    if low > high or limit.reached():
        return
    if low == high:
        yield low
        return
    # Include or exclude the highest power of two. Truncate the high
    # branch at the original bound instead of duplicating remainder sums.
    bit = 1 << ((high - low).bit_length() - 1)
    yield from _blocks(low + bit, high, limit)
    yield from _blocks(low, low + bit - 1, limit)


def _splits(options, need, free, limit):
    """Branch on a scarce column when a partition of the inputs is tight."""
    if not need:
        yield ()
        return
    if not options or limit.reached():
        return
    caps = {i: min([need, *(free[k] // n for k, n in costs.items())]) for i, costs in options}
    options = [(i, c) for i, c in options if caps[i]]
    total = sum(caps.values())
    if total < need:
        return
    index = options[0][0]
    lower = max(0, need - total + caps[index])
    # A disjoint column family with exactly one input per variant is a
    # capacity cut. This is useful even when every individual row is optional.
    if len(options) > 2 and need > 1:
        partitions = defaultdict(list)
        for i, costs in options:
            for pos, pair in enumerate(costs.items()):
                partitions[pos, pair].append(i)
        rank = None
        for pos in range(min(len(c) for _, c in options)):
            family = {pair: ids for (p, pair), ids in partitions.items() if p == pos}
            spare = sum(free[k] // n for k, n in family) - need
            if spare < 0:
                return
            for (k, n), ids in family.items():
                required = free[k] // n - spare
                if required <= 0:
                    continue
                slack = sum(caps[i] for i in ids) - required
                if slack < 0:
                    return
                if rank is None or (len(ids), slack) < rank:
                    rank = len(ids), slack
                    index = ids[0]
                    lower = max(0, caps[index] - slack)
    costs = dict(options)[index]
    rest = [(i, c) for i, c in options if i != index]
    for n in _blocks(lower, caps[index], limit):
        remaining = free.copy()
        for k, amount in costs.items():
            remaining[k] -= amount * n
        for tail in _splits(rest, need - n, remaining, limit):
            yield (((index, n),) if n else ()) + tail


def _fill_families(group, locks, rank_by_lock):
    options = list(enumerate(group.variants))
    if not group.exclusive:
        return [(0, options)]
    options = [(i, c) for i, c in options if not locks.intersection(group.exclusive[i])]
    if not options:
        return []
    return [
        (rank_by_lock[key], [p for p in options if group.exclusive[p[0]] == key])
        for key in dict.fromkeys(group.exclusive[i] for i, _ in options)
    ]


def solve_balance(
    groups, stock, limit, *, cards=(), licensed=False, balance_only=True, exact_only=False, first_feasible=False
):
    """Minimize deficits, then maximize whole selections in board order.

    Break ties by catalog family priority and single-variant fill count, then
    minimize runs. Capacity probes may stop at the first exact fit. A
    restricted balance is settled before its unrestricted peer. Only surplus
    passes forward. Each production unit simultaneously satisfies a target
    floor and credits the shared product reservoir.
    """
    if not balance_only:
        raise ValueError("use solve for timed problems")
    if len(groups) > 1 and not cards:
        components = _split_components(groups)
        if len(components) > 1:
            return _solve_components(
                groups,
                components,
                stock,
                limit,
                licensed=licensed,
                exact_only=exact_only,
                first_feasible=first_feasible,
            )
    return _solve_component(
        groups,
        stock,
        limit,
        cards=cards,
        licensed=licensed,
        exact_only=exact_only,
        first_feasible=first_feasible,
    )


def _solve_components(groups, components, stock, limit, *, licensed, exact_only, first_feasible):
    counts = {}
    missing = Counter()
    statuses = []
    for idx, comp in enumerate(components):
        sub = [groups[i] for i in comp]
        comp_limit = limit
        left = len(components) - idx
        if limit.deadline is not None and left > 1:
            comp_limit = TimeLimit(
                max(0, limit.deadline - time.monotonic_ns()) / 1_000_000 / left,
                cancel=limit.reached,
            )
        res = _solve_component(
            sub,
            stock,
            comp_limit,
            cards=(),
            licensed=licensed,
            exact_only=exact_only,
            first_feasible=first_feasible,
        )
        if res is None:
            return None
        for (pos, variant), qty in res.counts.items():
            counts[comp[pos], variant] = qty
        missing.update(res.missing)
        statuses.append((res.status, bool(res.missing)))
    if any(status != "optimal" and has_missing for status, has_missing in statuses) or (
        not missing and any(status != "optimal" for status, _ in statuses)
    ):
        status = "feasible"
    else:
        status = "optimal"
    return BalanceResult(counts, missing, (), status)


def _solve_component(groups, stock, limit, *, cards, licensed, exact_only, first_feasible):
    best = None
    score = None
    possible = Counter(stock)
    for group in reversed(groups):
        if limit.reached():
            return None
        possible[group.item] += sum(
            min((possible[k] // n for k, n in costs.items()), default=group.target) for costs in group.variants
        )

    producers = {g.item for g in groups if g.variants}
    last_use = {k: p for p, g in enumerate(groups) for costs in g.variants for k in costs}
    shared = Counter(g.item for g in groups)
    floors = Counter()
    for group in groups:
        floors[group.item] += group.target
    family_ranks = [
        {key: rank for rank, key in enumerate(dict.fromkeys(g.exclusive))} if g.fill_to > 0 and g.exclusive else {}
        for g in groups
    ]
    max_future_fill = [0] * (len(groups) + 1)
    for pos in range(len(groups) - 1, -1, -1):
        max_future_fill[pos] = max_future_fill[pos + 1] + groups[pos].fill_to

    def search(pos, pool, demand, missing, counts, locks, priority, filled, runs):
        nonlocal score, best
        if limit.reached():
            return
        prefix = missing.total(), -len(selected), selected
        bound = (*prefix, priority, -(filled + max_future_fill[pos]))
        if score and bound > score[:5]:
            return
        if pos == len(groups):
            value = (*prefix, priority, -filled, runs)
            if score is None or value < score:
                score = value
                best = BalanceResult(counts.copy(), missing, selected, "optimal")
            return
        g = groups[pos]
        item = g.item
        needed = demand[g.restricted][item]
        # The pool below settles this demand. Keep only pending reservations
        # for later capacity bounds, without changing sibling branches.
        if needed:
            demand = list(demand)
            demand[g.restricted] = demand[g.restricted].copy()
            del demand[g.restricted][item]
        amount = max(g.target, needed - pool[item])
        if not amount:
            pool = pool.copy()
            pool[item] -= needed
            search(pos + 1, pool, demand, missing, counts, locks, priority, filled, runs)
            return
        if not g.variants:
            if exact:
                return
            pool = pool.copy()
            pool[item] = 0
            search(pos + 1, pool, demand, missing + Counter({item: amount}), counts, locks, priority, filled, runs)
            return
        # Even a perfect split must cover the remaining production floors.
        lower = runs + (0 if g.exclusive else amount)
        for future in groups[pos + 1 :]:
            if future.variants and not future.exclusive:
                # A restricted peer can credit surplus to the same product.
                needed_later = 0 if shared[future.item] > 1 else demand[future.restricted][future.item]
                lower += max(future.target, needed_later - pool[future.item])
        if score and bound == score[:5] and lower >= score[5]:
            return
        if g.fill_to > 0:
            families = _fill_families(g, locks, family_ranks[pos])
            if not families:
                search(pos + 1, pool, demand, missing, counts, locks, priority, filled, runs)
                return
            max_fill = max(amount, g.fill_to)
            for rank, family in families:
                if score and (*prefix, priority + rank, -(filled + max_fill + max_future_fill[pos + 1])) > score[:5]:
                    break
                caps = {
                    i: min(
                        [
                            max_fill,
                            *(max(0, possible[k] - demand[0][k] - demand[1][k]) // c for k, c in costs.items()),
                        ]
                    )
                    for i, costs in family
                }
                high = max(caps.values(), default=0)
                if exact and high < amount:
                    continue
                for n in range(high if exact else max(amount, high), amount - 1, -1):
                    next_bound = (*prefix, priority + rank, -(filled + n + max_future_fill[pos + 1]))
                    if score and next_bound > score[:5]:
                        break
                    ordered = sorted(family, key=lambda pair: any(pool[k] < n * c for k, c in pair[1].items()))
                    for i, costs in ordered:
                        if limit.reached():
                            return
                        if (exact or n > amount) and caps[i] < n:
                            continue
                        updated = list(demand)
                        req = updated[g.restricted] = demand[g.restricted].copy()
                        for k, c in costs.items():
                            req[k] += n * c
                        counts[pos, i] = n
                        after = pool.copy()
                        after[item] += n - needed
                        next_locks = locks | g.exclusive[i] if g.exclusive else locks
                        search(
                            pos + 1,
                            after,
                            updated,
                            missing,
                            counts,
                            next_locks,
                            priority + rank,
                            filled + n,
                            runs + n,
                        )
                        del counts[pos, i]
                        if score and prefix == score[:3] and exact and first_feasible:
                            return
                        if score and bound == score[:5] and lower >= score[5]:
                            return
            return
        options = list(enumerate(g.variants))
        if g.exclusive:
            options = [(i, c) for i, c in options if not locks.intersection(g.exclusive[i])]
        free = Counter()
        for _, costs in options:
            for k, n in costs.items():
                free[k] = max(0, possible[k] - demand[0][k] - demand[1][k]) if exact else max(free[k], n * amount)
        # Try ready inputs first, retaining catalog priority among ties.
        options.sort(key=lambda pair: any(pool[k] < n for k, n in pair[1].items()))
        ready = Counter({k: max(0, pool[k] - demand[0][k] - demand[1][k]) for k in free})
        # Independent interchangeable raw stacks form a single linear
        # capacity cut. No other unsettled input can compete for these
        # units. Bound total slack exactly, even for very large requests.
        if (
            not exact
            and len(options) > 1
            and all(len(c) == 1 and next(iter(c.values())) == 1 for _, c in options)
            and all(k not in producers and not floors[k] and last_use[k] == pos for k in free)
        ):
            free = ready.copy()
            first = next(iter(options[0][1]))
            free[first] += max(0, amount - free.total())
        families = [options]
        if g.exclusive:
            families = [
                [p for p in options if g.exclusive[p[0]] == key]
                for key in dict.fromkeys(g.exclusive[i] for i, _ in options)
            ]
            if not families:
                search(pos + 1, pool, demand, missing, counts, locks, priority, filled, runs)
                return
        for direct in [True, False] if exact and len(options) > 1 and ready != free else [False]:
            for family in families:
                for split in _splits(family, amount, ready if direct else free, limit):
                    updated = list(demand)
                    costs = updated[g.restricted] = demand[g.restricted].copy()
                    for i, n in split:
                        counts[pos, i] = n
                        for k, c in g.variants[i].items():
                            costs[k] += n * c
                    after = pool.copy()
                    after[item] += amount - needed
                    next_locks = locks | g.exclusive[family[0][0]] if g.exclusive else locks
                    search(pos + 1, after, updated, missing, counts, next_locks, priority, filled, runs + amount)
                    for i, _ in split:
                        del counts[pos, i]
                    if score and prefix == score[:3] and exact and first_feasible:
                        return
                    if score and bound == score[:5] and lower >= score[5]:
                        return

    for exact in (True,) if exact_only else (True, False):
        for size in range(len(cards), -1, -1):
            for selected in combinations(range(len(cards)), size):
                if limit.reached():
                    if best:
                        best.status = "feasible"
                    return best
                demand = [Counter(), Counter()]
                for i in selected:
                    k, n = cards[i]
                    demand[not licensed][k] += n
                search(0, stock, demand, Counter(), {}, frozenset(), 0, 0, 0)
                if exact and best:
                    if first_feasible or limit.reached():
                        best.status = "feasible"
                    return best
    if best and limit.reached():
        best.status = "feasible"
    return best
