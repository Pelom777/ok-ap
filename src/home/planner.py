"""Translate ledger requests into production and selection problems."""

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cache
from graphlib import TopologicalSorter
from itertools import groupby, pairwise, product
from math import ceil

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_RECIPES,
    TERMINAL_RECIPES,
    output_ids,
)
from src.data.home_recipes import ForgingRecipe, HomeRecipe
from src.home import optimization as opt
from src.home.terminal import (
    CONSUMERS,
    MAX_EQUIP_QUANTITY,
    MAX_QUANTITY,
    VirtualRecipe,
    allocate_batches,
    available_stock,
    batch_outputs,
    remaining_inputs,
    request_row,
)

FORGE_VISIT_LIMIT = 4
_CAPACITY_PREFIX = "capacity:"
_FORGE_UPGRADE_CAP_MS = 50.0


@dataclass(frozen=True, slots=True)
class Step:
    item: int | str
    recipe: HomeRecipe | ForgingRecipe | dict
    runs: int
    inputs: tuple[tuple[int, int], ...]
    first_request: int
    building: HomeBuilding | None = None
    number: int | None = None
    start: int = 0
    end: int = 0

    @property
    def key(self):
        return self.item if isinstance(self.recipe, dict) else self.recipe.recipe_id

    def costs(self):
        costs = Counter()
        for key, cost in self.inputs:
            costs[key] += cost
        return costs


def _key_order(key):
    return isinstance(key, str), key


_food_cache = {}


def _food_choices(item, limit=None):
    """A slot selects one stack for the entire batch. Unstarred sides have no weight."""
    if item in _food_cache:
        return _food_cache[item]
    recipe = TERMINAL_RECIPES[item]
    priority = FOOD_PRIORITIES.get(item)
    target = None if priority else BACKPACK_ITEMS[item].grade
    groups = [
        tuple(reversed(s.options)) if priority == "high" else s.options for s in recipe.ingredients if s.affects_quality
    ]
    choices = []
    for ingredients in product(*groups):
        _check_limit(limit)
        if target and sum((o.grade - target) * o.count for o in ingredients):
            continue  # A fractional average can promote the output to another backpack ID.
        choices.append(ingredients)
    if target:
        choices.sort(key=lambda row: sum(abs(o.grade - target) * o.count for o in row))
    _check_limit(limit)
    _food_cache[item] = tuple(choices)
    return _food_cache[item]


@cache
def _mill_input(item):
    recipe = ITEM_RECIPES.get(item)
    if recipe and HomeBuilding.MILL in recipe.buildings:
        grade = BACKPACK_ITEMS[item].grade
        return next(o for o in recipe.ingredients[0].options if o.grade == grade)
    return None


class _BudgetExpired(Exception):
    pass


def _check_limit(limit):
    if limit is not None and limit.reached():
        raise _BudgetExpired


def _forge_parts(recipe, limit=None):
    for opts in product(*(s.options for s in recipe.ingredients)):
        _check_limit(limit)
        yield tuple((o.item.item_id, o.count) for o in opts)


def _requests(snapshot, include_equipment):
    return [
        r
        for r in snapshot["requests"]
        if (include_equipment or r["item"] not in EQUIPMENT_TARGETS_BY_ID)
        and ("recipe" not in r or r["recipe"]["consumer"] in CONSUMERS)
    ]


@cache
def _item_closure(item, kiln=False, *, target=False):
    """All real/virtual keys and same-pool equipment IDs reachable from ``item``."""
    found = set()
    visited = set()

    def visit(key, allow_kiln, *, is_target=False):
        found.add(key)
        found.update(output_ids(key))
        state = (key, allow_kiln, is_target)
        if state in visited:
            return
        visited.add(state)
        if key in TERMINAL_RECIPES:
            recipe = TERMINAL_RECIPES[key]
            if not is_target and not allow_kiln and HomeBuilding.ELEMENTAL_KILN in recipe.buildings:
                return
            recipes = (recipe,)
        elif key in EQUIPMENT_TARGETS_BY_ID:
            candidates = EQUIPMENT_TARGETS_BY_ID[key].candidates
            for candidate in candidates:
                for prod in candidate.recipe.possible_products:
                    found.add(prod.item.item_id)
            recipes = tuple(candidate.recipe for candidate in candidates)
            allow_kiln = False
        else:
            return
        for recipe in recipes:
            for slot in recipe.ingredients:
                for option in slot.options:
                    visit(option.item.item_id, allow_kiln)

    visit(item, kiln, is_target=target)
    return frozenset(found)


def _row_closure(row):
    kiln = row.get("kiln", False)
    if "recipe" in row:
        items = {row["item"]}
        for key, _ in remaining_inputs(row).values():
            items.update(_item_closure(key, kiln, target=False))
        return items
    return set(_item_closure(row["item"], kiln, target=True))


def isolated_snapshot(snapshot, item, *, kiln=False):
    """Return the connected component of ``snapshot`` that can interact with ``item``."""
    rows = _requests(snapshot, True)
    if isinstance(item, VirtualRecipe):
        frontier = set()
        for key, _ in item.ingredients:
            frontier.update(_item_closure(key, kiln, target=False))
    else:
        frontier = set(_item_closure(item, kiln, target=True))
    closures = [(row, _row_closure(row)) for row in rows]
    included = set()
    changed = True
    while changed:
        changed = False
        for i, (_, items) in enumerate(closures):
            if i not in included and not frontier.isdisjoint(items):
                included.add(i)
                frontier.update(items)
                changed = True
    comp_rows = [row for i, (row, _) in enumerate(closures) if i in included]
    comp_batches = [
        batch
        for batch in snapshot["batches"]
        if batch["item"] in frontier or not frontier.isdisjoint(batch_outputs(batch))
    ]
    return {
        "revision": snapshot["revision"],
        "requests": comp_rows,
        "batches": comp_batches,
        "stock": snapshot["stock"],
    }


def _binary_max(feasible, limit, *, budget=None):
    if limit <= 0 or (budget is not None and budget.stopped) or not feasible(1):
        return 0
    low = high = 1
    while high < limit and (budget is None or not budget.stopped):
        probe = min(limit, high * 2)
        if feasible(probe):
            low = high = probe
        else:
            high = probe
            break
    else:
        return low
    while low + 1 < high and (budget is None or not budget.stopped):
        mid = (low + high) // 2
        if feasible(mid):
            low = mid
        else:
            high = mid
    return low


def _sub_limit(limit, cap_ms, *, share=1.0):
    if limit is None:
        return opt.TimeLimit(cap_ms)
    remaining = limit.remaining_ms()
    return opt.TimeLimit(cap_ms if remaining is None else min(cap_ms, remaining * share), cancel=limit.reached)


def _upgrade_forging_balance(snapshot, rows, unavailable, graph, result, counts, limit, *, lightweight):
    """Top up single-combo forging waves up to 4 slots without increasing deficits or switching variants."""
    if result.incomplete or (limit is not None and limit.stopped):
        return graph, result, counts
    forge_steps = defaultdict(list)
    for step in result.steps:
        if isinstance(step.recipe, ForgingRecipe):
            forge_steps[step.item].append(step)
    candidates = [steps[0] for steps in forge_steps.values() if len(steps) == 1 and steps[0].runs < FORGE_VISIT_LIMIT]
    if not candidates:
        return graph, result, counts

    free = available_stock(snapshot)
    for step in result.steps:
        for key, cost in step.inputs:
            free[key] -= cost * step.runs

    fixed: dict[int | str, list[Step]] = {item: list(steps) for item, steps in forge_steps.items()}
    scoped = {**snapshot, "requests": rows}
    upgraded = False
    pure_ready = True
    probe_limit = None

    for step in candidates:
        costs = step.costs()
        ready_extra = (
            min(FORGE_VISIT_LIMIT - step.runs, *(max(0, free[k]) // cost for k, cost in costs.items()))
            if pure_ready
            else 0
        )
        best_runs = step.runs + ready_extra
        if best_runs < FORGE_VISIT_LIMIT and not any(k in result.missing for k in costs):
            if probe_limit is None:
                probe_limit = _sub_limit(limit, _FORGE_UPGRADE_CAP_MS)
            if not probe_limit.reached():
                sub = isolated_snapshot(scoped, step.item)
                sub_rows = _requests(sub, True)
                for target_runs in range(FORGE_VISIT_LIMIT, best_runs, -1):
                    if probe_limit.reached():
                        break
                    trial_fixed = {**fixed, step.item: [replace(step, runs=target_runs)]}
                    try:
                        p_graph = _graph(sub, sub_rows, unavailable, probe_limit, fixed_forge=trial_fixed)
                        probe = _settle_balance(sub, p_graph, probe_limit, allowance=result.missing)
                    except _BudgetExpired:
                        break
                    if probe is not None:
                        best_runs = target_runs
                        pure_ready = False
                        break
        if best_runs > step.runs:
            extra = best_runs - step.runs
            fixed[step.item] = [replace(step, runs=best_runs)]
            if pure_ready:
                for key, cost in step.inputs:
                    free[key] -= cost * extra
            upgraded = True

    if not upgraded:
        return graph, result, counts
    if lightweight and pure_ready:
        steps = tuple(
            fixed[step.item][0]
            if isinstance(step.recipe, ForgingRecipe) and len(fixed.get(step.item, ())) == 1
            else step
            for step in result.steps
        )
        return graph, replace(result, steps=steps), counts

    rebuild_limit = _sub_limit(limit, _FORGE_UPGRADE_CAP_MS)
    try:
        new_graph = _graph(snapshot, rows, unavailable, rebuild_limit, fixed_forge=fixed)
        new_balance = _settle_balance(snapshot, new_graph, rebuild_limit, allowance=result.missing)
    except _BudgetExpired:
        return graph, result, counts
    if new_balance is None:
        return graph, result, counts
    new_steps = [
        replace(new_graph.variants[p][i], runs=new_balance.counts[p, i]) for p, i in sorted(new_balance.counts)
    ]
    new_steps.sort(key=lambda s: (s.first_request, _key_order(s.key)))
    return new_graph, Plan(tuple(new_steps), result.missing, result.status, None), new_balance.counts


def _baseline_balance(snapshot, unavailable=(), *, limit=None):
    """Run lightweight baseline balance without opportunistic forge-slot filling."""
    budget = limit or opt.TimeLimit(150)
    try:
        graph = _graph(snapshot, _requests(snapshot, True), unavailable, budget)
        result, _ = _balance(snapshot, graph, budget)
    except _BudgetExpired:
        return None
    return result


def ready_forging(snapshot, locked, *, limit=None):
    """Yield immediately affordable single-combo batches in request and candidate order, filling surplus up to 4 slots."""
    if limit is not None and limit.reached():
        return
    available = available_stock(snapshot)
    active = {key for b in snapshot["batches"] if "attempts" in b for key in batch_outputs(b)}
    # Combining non-adjacent orders would let later runs jump the queue.
    requests = sorted(snapshot["requests"], key=lambda r: r["id"])
    global_plans = {}
    for item, rows in groupby(requests, key=lambda r: r["item"]):
        if item not in EQUIPMENT_TARGETS_BY_ID or item in active:
            continue
        orders = list(rows)
        first_id = orders[0]["id"]
        quantity = sum(r["remaining"] for r in orders)
        sub = isolated_snapshot(snapshot, item)
        stock = available.copy()
        earlier = [r for r in sub["requests"] if r["id"] < first_id]
        if earlier:
            prefix = _baseline_balance({**sub, "requests": earlier}, locked, limit=limit)
            if not prefix or prefix.incomplete:
                return
            # Reserve even inputs of steps blocked on slots or other materials.
            for pending in prefix.steps:
                for key, cost in pending.inputs:
                    stock[key] -= cost * pending.runs
        if any(r["item"] != item for r in sub["requests"]):
            comp_key = tuple(r["id"] for r in sub["requests"])
            if comp_key not in global_plans:
                fill_limit = _sub_limit(limit, _FORGE_UPGRADE_CAP_MS, share=0.5)
                global_plans[comp_key] = plan(sub, unavailable=locked, lightweight=True, limit=fill_limit)
            global_plan = global_plans[comp_key]
            if global_plan.incomplete:
                fill_stock = Counter()
            else:
                surplus = available.copy()
                for pending in global_plan.steps:
                    if isinstance(pending.recipe, ForgingRecipe) and pending.item == item:
                        continue
                    for key, cost in pending.inputs:
                        surplus[key] -= cost * pending.runs
                fill_stock = Counter({k: min(stock[k], surplus[k]) for k in stock.keys() | surplus.keys()})
        else:
            fill_stock = stock
        for candidate in EQUIPMENT_TARGETS_BY_ID[item].candidates:
            recipe = candidate.recipe
            if limit is not None and limit.reached():
                return
            if recipe.recipe_id in locked or any(p.item.item_id in active for p in recipe.possible_products):
                continue
            best = None
            for inputs in _forge_parts(recipe):
                if limit is not None and limit.reached():
                    return
                step = Step(item, recipe, 1, inputs, first_id)
                costs = step.costs()
                base_runs = min(quantity, FORGE_VISIT_LIMIT, *(max(0, stock[k]) // cost for k, cost in costs.items()))
                fill_runs = min(FORGE_VISIT_LIMIT, *(max(0, fill_stock[k]) // cost for k, cost in costs.items()))
                runs = max(base_runs, fill_runs)
                if runs > 0 and (best is None or runs > best.runs):
                    best = replace(step, runs=runs)
            if best:
                yield best


def plan_crafting(snapshot, *, include_equipment=True):
    """Return outstanding runs keyed by game recipe ID (or virtual ID), and missing material counts."""
    result = plan(snapshot, include_equipment, lightweight=True)
    return result.recipe_runs(), result.missing


@dataclass(frozen=True, slots=True)
class MaterialNeed:
    item: int
    covered: int
    craft: int
    missing: int


def _plan_inputs(planned) -> Counter[int]:
    inputs: Counter[int] = Counter()
    for step in planned.steps:
        for item_id, cost in step.inputs:
            inputs[item_id] += cost * step.runs
    return inputs


def _plan_production(planned) -> Counter[int]:
    outputs: Counter[int] = Counter()
    for step in planned.steps:
        if isinstance(step.recipe, HomeRecipe):
            outputs[step.item] += step.recipe.products[0].count * step.runs
    return outputs


def preview_materials(result, baseline) -> tuple[MaterialNeed, ...]:
    """Incremental material breakdown (covered by stock/in-flight supply, intermediate craft, missing)."""
    inputs = _plan_inputs(result) - _plan_inputs(baseline)
    production = _plan_production(result) - _plan_production(baseline)
    missing = result.missing - baseline.missing
    covered: Counter[int] = Counter()
    for key, need in inputs.items():
        amount = need - production[key] - missing[key]
        if amount > 0:
            covered[key] = amount
    craft = Counter({key: count for key, count in production.items() if key in inputs})
    return tuple(
        MaterialNeed(key, covered[key], craft[key], missing[key]) for key in dict.fromkeys((*missing, *craft, *covered))
    )


def preview_request(snapshot, item, quantity, *, kiln=False):
    row = request_row(snapshot["revision"] + 1, item, quantity, kiln=kiln)
    return {**snapshot, "requests": [*snapshot["requests"], row]}


def preview_equipment_plan(snapshot, item, quantity, *, baseline=None, kiln=False, limit=None):
    """Preview material requirements for ``quantity`` forging attempts without active-pool suppression or 4-slot cap."""
    budget = limit or opt.TimeLimit(150)
    if baseline is None:
        baseline = plan(snapshot, lightweight=True, limit=budget)
    if baseline.incomplete:
        return Plan((), baseline.missing, baseline.status, None, baseline.degradation)
    fixed_forge: dict[int | str, list[Step]] = defaultdict(list)
    for step in baseline.steps:
        if isinstance(step.recipe, ForgingRecipe):
            fixed_forge[step.item].append(step)
    try:
        graph = _graph(
            snapshot,
            _requests(snapshot, True),
            (),
            budget,
            kiln=kiln,
            capacity_probe=(item, quantity),
            fixed_forge=fixed_forge,
        )
        result, _ = _balance(snapshot, graph, budget)
    except _BudgetExpired:
        return Plan((), Counter(), "unknown", None, 2)
    return result or Plan((), Counter(), "unknown", None, 2)


def max_craftable(snapshot, item, *, kiln=False):
    """Additional units or attempts without increasing an existing shortfall."""
    equip = item in EQUIPMENT_TARGETS_BY_ID
    sub = isolated_snapshot(snapshot, item, kiln=kiln)
    # Share one deadline across all binary-search probes. A single difficult
    # ingot split may need more time than a routine preview.
    budget = opt.TimeLimit(500)
    baseline = plan(sub, lightweight=True, limit=budget)
    before = baseline.missing
    fixed_forge: dict[int | str, list[Step]] | None = None
    if equip:
        fixed_forge = defaultdict(list)
        for step in baseline.steps:
            if isinstance(step.recipe, ForgingRecipe):
                fixed_forge[step.item].append(step)
    probe_key = f"{_CAPACITY_PREFIX}{item}"

    def fits(n):
        if budget.reached():
            return False
        trial = sub if equip else preview_request(sub, item, n, kiln=kiln)
        try:
            graph = _graph(
                trial,
                _requests(trial, True),
                (),
                budget,
                capacity_probe=(item, n) if equip else None,
                fixed_forge=fixed_forge,
            )
            result = _settle_balance(trial, graph, budget, allowance=before)
            return result is not None and (
                not equip or any(graph.groups[p].item == probe_key for p, _ in result.counts)
            )
        except _BudgetExpired:
            return False

    return _binary_max(fits, MAX_EQUIP_QUANTITY if equip else MAX_QUANTITY, budget=budget)


@dataclass(frozen=True, slots=True)
class Plan:
    steps: tuple[Step, ...]
    missing: Counter
    status: str
    next_ready_at: float | None
    degradation: int = 0

    @property
    def degraded(self):
        return bool(self.degradation)

    @property
    def incomplete(self):
        return self.status == "unknown" or self.degraded or (self.status == "feasible" and bool(self.missing))

    def recipe_runs(self):
        runs = Counter()
        for step in self.steps:
            runs[step.key] += step.runs
        return runs


def _direct_fallback(snapshot, rows):
    # After cancellation do not restart recursive expansion. Only try the
    # first request, with fixed costs and no unconfirmed intermediate goods.
    if not rows:
        return []
    row = rows[0]
    item = row["item"]
    recipe = TERMINAL_RECIPES.get(item)
    if not recipe or any(len(slot.options) != 1 for slot in recipe.ingredients):
        return []
    remaining = allocate_batches([row], snapshot["batches"])[1].get(row["id"])
    if not remaining:
        return []
    inputs = tuple((s.options[0].item.item_id, s.options[0].count) for s in recipe.ingredients)
    return [Step(item, recipe, remaining, inputs, row["id"])]


def _locations(step, observations, excluded):
    if isinstance(step.recipe, dict):
        return [(None, None)]
    if observations is None:
        return [(step.recipe.buildings[0], None)]
    return [
        (o.building, o.number)
        for o in observations
        if o.building in step.recipe.buildings and o.free_slots > 0 and (step.key, o.building, o.number) not in excluded
    ]


def plan(
    snapshot,
    include_equipment=True,
    unavailable=(),
    *,
    observations=None,
    excluded=(),
    now=None,
    limit=None,
    lightweight=False,
    executing=False,
    keep_dependencies=False,
):
    """Times are seconds relative to now, except next_ready_at (ledger wall clock)."""
    now = time.time() if now is None else now
    if observations is not None:
        observations = tuple(observations.values())
    rows = _requests(snapshot, include_equipment)
    budget = limit or opt.TimeLimit(150)
    shortage = Counter()
    steps = []
    status = "unknown"
    for level in range(2):
        if level and (lightweight or len(rows) < 2 or budget.reached()):
            break
        if level and executing and steps and not shortage:
            # A separately balanced prefix can consume another request's inputs.
            break
        primary = budget
        if not level and len(rows) > 1 and not lightweight and (remaining := budget.remaining_ms()) is not None:
            primary = opt.TimeLimit(remaining * 0.8, cancel=budget.reached)
        try:
            current = rows[: min(3, len(rows) // 2)] if level else rows
            graph = _graph(snapshot, current, unavailable, primary)
            accounting = primary
            if not lightweight and (remaining := primary.remaining_ms()) is not None:
                accounting = opt.TimeLimit(remaining / 2, cancel=primary.reached)
            result, counts = _balance(snapshot, graph, accounting)
            if not result:
                continue
            graph, result, counts = _upgrade_forging_balance(
                snapshot, current, unavailable, graph, result, counts, accounting, lightweight=lightweight
            )
            if not level:
                shortage = result.missing
                steps = result.steps
            if lightweight:
                return result
            scheduled, status = _schedule(
                snapshot, graph, result, counts, observations, now, primary, excluded, executing
            )
            if scheduled and (not level or scheduled.steps):
                return replace(scheduled, degradation=level, missing=shortage)
        except _BudgetExpired:
            continue
    if lightweight:
        return Plan((), shortage, status, None, 2)
    if executing:
        steps = [step for step in steps if isinstance(step.recipe, HomeRecipe)]
        if keep_dependencies and steps and not shortage:
            # 建筑探测和回访还需要尚未到料的下游工序，不能只保留此刻可开工的批次。
            return Plan(tuple(steps), shortage, status, None, 2)
    return ready_batches(
        snapshot,
        steps or _direct_fallback(snapshot, rows),
        observations,
        excluded,
        shortage,
        status,
        now,
        balanced=executing and bool(steps) and not shortage,
    )


def ready_batches(snapshot, steps, observations, excluded, shortage, status, now, *, balanced=False):
    """排程未完成时保留已算出的批量。只有全量配平成功才同时派发多个批次。"""
    stock = available_stock(snapshot)
    free = {(o.building, o.number): o.free_slots for o in observations or ()}
    tails = Counter()
    ready = []
    for step in steps:
        locations = _locations(step, observations, excluded)
        costs = step.costs()
        remaining = min([step.runs, *(stock[k] // n for k, n in costs.items())])
        batch_limit = (step.recipe.batch_limit or remaining) if isinstance(step.recipe, HomeRecipe) else 1
        # 探测前只需列出候选建筑。探测后，每一批都必须占用一个实际空位。
        while remaining > 0 and locations:
            location = min(locations, key=tails.__getitem__)
            if not free.get(location, 1):
                locations.remove(location)
                continue
            building, number = location
            runs = min(remaining, batch_limit)
            start = tails[location]
            end = start + (1 if building is None else max(1, step.recipe.seconds) * runs)
            ready.append(replace(step, runs=runs, building=building, number=number, start=start, end=end))
            if not balanced:
                return Plan(tuple(ready), shortage, status, now, 2)
            remaining -= runs
            tails[location] = end
            # 不能把本次拟开工的产物或尚未入包的在制品当作下一批现货。
            for key, cost in costs.items():
                stock[key] -= cost * runs
            if observations is None:
                break
            free[location] -= 1
    return Plan(tuple(ready), shortage, status, now if ready else None, 2)


def _variants(item, recipe, limit):
    mill = _mill_input(item)
    if mill:
        yield ((mill.item.item_id, mill.count),)
    elif len(recipe.products) > 1:
        for row in _food_choices(item, limit):
            _check_limit(limit)
            selected = iter(row)
            options = [next(selected) if s.affects_quality else s.options[0] for s in recipe.ingredients]
            yield tuple((o.item.item_id, o.count) for o in options)
    else:
        for options in product(*(s.options for s in recipe.ingredients)):
            _check_limit(limit)
            yield tuple((o.item.item_id, o.count) for o in options)


@dataclass
class _Graph:
    groups: list[opt.BalanceGroup]
    variants: list[tuple[Step, ...]]


def _graph(
    snapshot,
    rows,
    unavailable,
    limit,
    *,
    cards=(),
    kiln=False,
    capacity_probe=None,
    fixed_forge=None,
):
    """Collect legal variants and their dependencies without consulting inventory."""
    _, outstanding = allocate_batches(rows, snapshot["batches"])
    active = {key for b in snapshot["batches"] if "attempts" in b for key in batch_outputs(b)}
    targets = Counter()
    virtual = {}
    edges = TopologicalSorter()
    variants = {}
    locks: dict[tuple[int | str, bool], tuple[frozenset[int | str], ...]] = {}

    def visit(item, restricted, rid):
        _check_limit(limit)
        node = item, restricted
        if node in variants:
            return
        edges.add(node)
        choices = []
        if item in virtual:
            row = virtual[item]
            choices.append(Step(item, row["recipe"], 1, tuple(remaining_inputs(row).values()), rid))
        elif item in EQUIPMENT_TARGETS_BY_ID:
            pools: list[frozenset[int | str]] = []
            if fixed_forge is not None and item in fixed_forge:
                for planned in fixed_forge[item]:
                    choices.append(replace(planned, runs=1))
                    pools.append(frozenset(p.item.item_id for p in planned.recipe.possible_products))
            else:
                for candidate in EQUIPMENT_TARGETS_BY_ID[item].candidates:
                    recipe = candidate.recipe
                    pool = frozenset(p.item.item_id for p in recipe.possible_products)
                    if recipe.recipe_id in unavailable or pool & active:
                        continue
                    for inputs in _forge_parts(recipe, limit):
                        choices.append(Step(item, recipe, 1, inputs, rid))
                        pools.append(pool)
            locks[node] = tuple(pools)
        elif home := TERMINAL_RECIPES.get(item):
            if not restricted or HomeBuilding.ELEMENTAL_KILN not in home.buildings:
                choices.extend(Step(item, home, 1, inputs, rid) for inputs in _variants(item, home, limit))
        variants[node] = tuple(choices)
        for key in dict.fromkeys(k for step in choices for k, _ in step.inputs):
            edges.add((key, restricted), node)
            visit(key, restricted, rid)

    for row in rows:
        _check_limit(limit)
        item = row["item"]
        equip = item in EQUIPMENT_TARGETS_BY_ID
        n = row["remaining"] if equip else outstanding.get(row["id"], 0)
        if not n or item in active:
            continue
        if equip and fixed_forge is not None and item not in fixed_forge:
            continue
        if "recipe" in row:
            virtual[item] = row
        recipe = TERMINAL_RECIPES.get(item)
        restricted = not row.get("kiln") and not (recipe and HomeBuilding.ELEMENTAL_KILN in recipe.buildings)
        node = item, restricted
        if equip and fixed_forge is not None:
            targets[node] = sum(step.runs for step in fixed_forge[item])
        else:
            targets[node] += n
            if equip:
                targets[node] = min(targets[node], FORGE_VISIT_LIMIT)
        visit(item, restricted, row["id"])
    probe_node: tuple[str, bool] | None = None
    if capacity_probe is not None:
        probe_item, probe_runs = capacity_probe
        probe_key = f"{_CAPACITY_PREFIX}{probe_item}"
        probe_restricted = not kiln
        probe_node = probe_key, probe_restricted
        rid = snapshot["revision"] + 1
        edges.add(probe_node)
        choices = []
        probe_pools: list[frozenset[int | str]] = []
        for candidate in EQUIPMENT_TARGETS_BY_ID[probe_item].candidates:
            recipe = candidate.recipe
            if recipe.recipe_id in unavailable:
                continue
            pool = frozenset((f"{_CAPACITY_PREFIX}{recipe.recipe_id}",))
            for inputs in _forge_parts(recipe, limit):
                choices.append(Step(probe_key, recipe, 1, inputs, rid))
                probe_pools.append(pool)
        targets[probe_node] = probe_runs
        locks[probe_node] = tuple(probe_pools)
        variants[probe_node] = tuple(choices)
        for key in dict.fromkeys(k for step in choices for k, _ in step.inputs):
            edges.add((key, probe_restricted), probe_node)
            visit(key, probe_restricted, rid)
    for key, _ in cards:
        visit(key, not kiln, snapshot["revision"] + 1)
    for item, restricted in variants:
        if not restricted and (item, True) in variants:
            edges.add((item, False), (item, True))
    graph = _Graph([], [])
    for node in edges.static_order():
        _check_limit(limit)
        item, restricted = node
        choices = variants[node]
        if (item in EQUIPMENT_TARGETS_BY_ID or node == probe_node) and not choices:
            continue
        graph.groups.append(
            opt.BalanceGroup(
                item,
                targets[node],
                tuple(s.costs() for s in choices),
                restricted,
                locks.get(node, ()),
            )
        )
        graph.variants.append(choices)
    return graph


def _settle_balance(snapshot, graph, limit, cards=(), kiln=False, allowance=None):
    stock = available_stock(snapshot)
    for batch in snapshot["batches"]:
        _check_limit(limit)
        if "remaining" in batch:
            stock[batch["item"]] += batch["remaining"]
    if allowance is not None:
        stock.update(allowance)
    return opt.solve_balance(
        graph.groups,
        stock,
        limit,
        cards=cards,
        licensed=kiln,
        balance_only=True,
        exact_only=allowance is not None,
        first_feasible=allowance is not None,
    )


def _balance(snapshot, graph, limit):
    result = _settle_balance(snapshot, graph, limit)
    if result is None:
        return None, {}
    steps = [replace(graph.variants[p][i], runs=result.counts[p, i]) for p, i in sorted(result.counts)]
    steps.sort(key=lambda s: (s.first_request, _key_order(s.key)))
    return Plan(tuple(steps), result.missing, result.status, None), result.counts


def select_orders(snapshot, cards, kiln):
    lines = tuple((card.item, card.quantity) for card in cards)
    if not lines:
        return None
    limit = opt.TimeLimit(500)
    try:
        graph = _graph(snapshot, _requests(snapshot, False), (), limit, cards=lines, kiln=kiln)
        result = _settle_balance(snapshot, graph, limit, lines, kiln)
    except _BudgetExpired as exc:
        raise TimeoutError("Order selection timed out") from exc
    if limit.stopped and (result is None or not result.selected or result.missing):
        raise TimeoutError("Order selection timed out")
    if result and result.selected and (not result.missing or result.status == "optimal"):
        return VirtualRecipe(tuple(lines[i] for i in result.selected), "home.submit_orders")
    return None


def production_steps(snapshot, include_equipment, unavailable, *, limit=None):
    result = plan(snapshot, include_equipment, unavailable, executing=True, keep_dependencies=True, limit=limit)
    return [step for step in result.steps if isinstance(step.recipe, HomeRecipe)]


def _resize(problem, index, old, new):
    def scaled(changes):
        if index not in changes:
            return changes
        return {**changes, index: changes[index] // old * new}

    reservoirs = tuple(replace(r, starts=scaled(r.starts), ends=scaled(r.ends)) for r in problem.reservoirs)
    task = problem.tasks[index]
    modes = tuple(replace(m, duration=m.duration // old * new) for m in task.modes)
    tasks = list(problem.tasks)
    tasks[index] = replace(task, modes=modes)
    return replace(problem, tasks=tuple(tasks), reservoirs=reservoirs)


def _close_gaps(problem, intervals, limit):
    # Keep machine order. The earliest feasible start is a release, an
    # arrival or a producer completion. Check all consumers after each move.
    free = Counter()
    events = {t for r in problem.reservoirs for t in r.arrivals}
    for i, job in sorted(intervals.items(), key=lambda pair: pair[1].start):
        _check_limit(limit)
        ready = free[job.machine]
        for start in sorted({ready} | {t for t in events if ready < t < job.start}):
            if start >= job.start:
                break
            _check_limit(limit)
            earlier = replace(job, start=start, end=start + job.end - job.start)
            if opt.delays(problem, intervals | {i: earlier}) is None:
                intervals[i] = earlier
                break
        free[job.machine] = intervals[i].end
        events.add(intervals[i].end)


def _schedule(snapshot, graph, balance, chosen, observations, now, limit, excluded, executing):
    stock = available_stock(snapshot)
    arrivals = defaultdict(Counter)
    for batch in snapshot["batches"]:
        _check_limit(limit)
        if "remaining" not in batch:
            continue
        delay = ceil(batch.get("eta_at", now) - now)
        item = batch["item"]
        if delay > 0:
            arrivals[item][delay] += batch["remaining"]
        else:
            stock[item] += batch["remaining"]
    tasks = []
    certified = []
    starts = defaultdict(dict)
    ends = defaultdict(dict)
    jobs = {}
    machines = {}
    caps = []
    restricted_items = {g.item for g in graph.groups if g.restricted}
    dual = restricted_items & {g.item for g in graph.groups if not g.restricted}
    # The preview may buy only the deficits certified by terminal balance.
    # Never introduce these events in an execution problem.
    if not executing:
        for item, n in balance.missing.items():
            starts[item][len(tasks)] = n
            if item in dual:
                starts[item, True][len(tasks)] = n
            tasks.append(opt.Task((opt.Mode(f"missing:{item}", 1),), optional=True, reward=(0, -n)))
    need = Counter()
    forge_keys = {}
    for step in balance.steps:
        if isinstance(step.recipe, ForgingRecipe):
            forge_keys[step.item] = step.key
    bounds = {}
    locations = {}
    sinks = set()
    # Upper bounds ignore future arrivals. Alternative inputs are mutually
    # exclusive per run, so propagate the maximum, not their sum.
    for p, g in enumerate(graph.groups):
        _check_limit(limit)
        if not g.variants:
            continue
        sample = graph.variants[p][0]
        if g.exclusive and g.item not in forge_keys:
            continue
        available = stock[g.item]
        if not g.restricted and g.item in dual:
            available = max(0, available - need[g.item, True])
        qty = max(g.target, need[g.item, g.restricted] - available)
        if not qty:
            continue
        bounds[p] = qty
        # Forge visits and delivery happen outside ordinary machines. Model
        # them as demand sinks so their inputs compete for the same inventory.
        locations[p] = [] if g.exclusive else _locations(sample, observations, excluded)
        if g.exclusive or isinstance(sample.recipe, dict) or (g.target and not locations[p]):
            sinks.add(p)
            locations[p] = [(None, p)]
        costs = Counter()
        for variant in g.variants:
            costs |= variant
        for k, n in costs.items():
            need[k, g.restricted] += n * qty
    # An optimistic material ceiling removes impossible modes, without
    # reserving any stock or selecting a supplier.
    possible = stock.copy()
    for item, events in arrivals.items():
        possible[item] += events.total()
    if not executing:
        possible.update(balance.missing)
    capacities = {}
    for p in reversed(bounds):
        if not locations[p]:
            continue
        g = graph.groups[p]
        for i, costs in enumerate(g.variants):
            _check_limit(limit)
            if g.exclusive and graph.variants[p][i].key != forge_keys[g.item]:
                continue
            cap = min([bounds[p], *(possible[k] // n for k, n in costs.items())])
            # A prefix of the certified mix leaves a feasible remainder.
            if executing and not balance.missing and len(g.variants) > 1:
                cap = min(cap, chosen.get((p, i), 0))
            if cap:
                capacities[p, i] = cap
                if p not in sinks:
                    possible[g.item] += cap
    for p, qty in bounds.items():
        g = graph.groups[p]
        group = {}
        target = g.target
        for i, step in enumerate(graph.variants[p]):
            cap = capacities.get((p, i), 0)
            if not cap:
                continue
            locs = locations[p]
            virtual = p in sinks
            seconds = 1 if virtual else max(1, step.recipe.seconds)
            batch = cap if virtual else step.recipe.batch_limit or cap
            size = min(batch, ceil(cap / len(locs)))
            # Include the residual after confirmed arrivals as a separate
            # block so the solver can choose either supply path.
            residual = chosen.get((p, i), 0)
            cuts = {0, cap, min(cap, residual), min(cap, target)}
            # A single large job would otherwise wait for the last ingredient
            # even when a smaller batch could run while it is being made.
            costs = g.variants[i]
            if executing and not virtual and any(arrivals.get(k) for k in costs):
                funded = min(stock[k] // n for k, n in costs.items())
                if 0 < funded < size:
                    cuts.add(funded)
            if not target and arrivals[g.item]:
                remaining = qty
                for delay in sorted(arrivals[g.item]):
                    _check_limit(limit)
                    remaining -= arrivals[g.item][delay]
                    if remaining <= 0:
                        break
                    if remaining < cap:
                        cuts.add(remaining)
            for left, right in pairwise(sorted(cuts)):
                for offset in range(left, right, size):
                    _check_limit(limit)
                    n = min(size, right - offset)
                    modes = []
                    for building, number in locs:
                        machine = f"{building}:{number}"
                        machines[machine] = building, number
                        modes.append(opt.Mode(machine, seconds * n))
                    j = len(tasks)
                    if offset < residual:
                        certified.append(j)
                    reward = (n,) if target and offset < target else ()
                    tasks.append(
                        opt.Task(tuple(modes), optional=executing or not reward or len(g.variants) > 1, reward=reward)
                    )
                    if not virtual or (not executing and isinstance(step.recipe, dict)):
                        jobs[j] = replace(step, runs=n)
                    group[j] = n
                    for k, cost in g.variants[i].items():
                        starts[k][j] = -cost * n
                        if g.restricted and k in dual:
                            starts[(k, True)][j] = -cost * n
                    if not virtual:
                        ends[g.item][j] = n
                        if g.restricted and g.item in dual:
                            ends[(g.item, True)][j] = n
        rewarded = {i: -n for i, n in group.items() if tasks[i].reward}
        if -sum(rewarded.values()) > target and target < qty:
            caps.append(opt.Reservoir(target, starts=rewarded))
        if sum(group.values()) > qty:
            caps.append(opt.Reservoir(qty, starts={i: -n for i, n in group.items()}))
    for key in starts.keys() | ends.keys():
        item = key[0] if isinstance(key, tuple) else key
        caps.append(opt.Reservoir(stock[item], starts=starts[key], ends=ends[key], arrivals=arrivals[item]))
    _check_limit(limit)
    problem = opt.Problem(tuple(tasks), reservoirs=tuple(caps))
    hint = {}
    if executing and not balance.missing and any(len(g.variants) > 1 for g in graph.groups):
        # Consumer-first groups reversed give a serial supplier-first incumbent.
        # solve validates the complete hint, including unavailable machines.
        hint = dict.fromkeys(range(len(tasks)))
        cursor = max((max(events, default=0) for events in arrivals.values()), default=0)
        for j in reversed(certified):
            _check_limit(limit)
            mode = tasks[j].modes[0]
            hint[j] = opt.Interval(mode.machine, cursor, cursor + mode.duration)
            cursor += mode.duration
    search_limit = limit
    if (remaining := limit.remaining_ms()) is not None:
        # Leave time to verify and trim the incumbent even on a search timeout.
        search_limit = opt.TimeLimit(remaining * 0.9, cancel=limit.reached)
    result = opt.solve(problem, limit=search_limit, node_limit=3000, hint=hint)
    if result.status in ("unknown", "infeasible"):
        return None, result.status
    return _finalize(problem, result, jobs, machines, balance, now, limit)


def _finalize(problem, result, jobs, machines, balance, now, limit):
    # Drop unused producers from the sinks backwards, including zero-cost
    # ties on parallel machines. Validate the entire inventory timeline.
    intervals = {i: job for i, job in enumerate(result.intervals) if job is not None}
    changed = False
    for i in sorted(intervals, key=lambda j: intervals[j].end, reverse=True):
        _check_limit(limit)
        if problem.tasks[i].reward:
            continue
        job = intervals.pop(i)
        if opt.delays(problem, intervals) is None:
            changed = True
            continue
        intervals[i] = job
        if i not in jobs or jobs[i].runs == 1:
            continue
        # At fixed start, more output by the original end can only help
        # consumers. Smaller runs free inputs and shorten machine occupancy.
        part = jobs[i]
        low, high = 1, part.runs
        base = problem
        while low < high:
            _check_limit(limit)
            n = (low + high) // 2
            trial = _resize(base, i, part.runs, n)
            shorter = replace(job, end=job.start + (job.end - job.start) // part.runs * n)
            if opt.delays(trial, intervals | {i: shorter}) is None:
                high = n
                changed = True
                problem = trial
                intervals[i] = shorter
                jobs[i] = replace(part, runs=n)
            else:
                low = n + 1
    if changed:
        _close_gaps(problem, intervals, limit)
    scheduled = []
    for i, part in jobs.items():
        _check_limit(limit)
        interval = intervals.get(i)
        if not interval:
            continue
        building, number = machines[interval.machine]
        scheduled.append(replace(part, building=building, number=number, start=interval.start, end=interval.end))
    scheduled.sort(key=lambda s: (s.start, s.first_request))
    ready = min((now + s.start for s in scheduled), default=None)
    return Plan(tuple(scheduled), balance.missing, result.status, ready), result.status
