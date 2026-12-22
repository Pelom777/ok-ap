"""从一次账本快照展开配方。只有 refresh_inventory 和 run_once 操作游戏。"""

import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from graphlib import TopologicalSorter
from itertools import combinations_with_replacement, product
from threading import get_ident
from types import MappingProxyType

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
from src.data.home_tabs import item_tab_key
from src.home.buildings import BuildingNavigator
from src.home.forge import ForgePanel, ForgeRecipeLockedError, planned_slot_targets
from src.home.harvest import claim_home
from src.home.inventory import HomeInventory
from src.home.orders.board import consume_home_orders
from src.home.production import QUEUE_CAPACITY, InsufficientMaterials, ProductionPanel, RecipeNotFoundError
from src.home.reading import HomeReadError
from src.home.terminal import (
    CONSUMERS,
    MAX_EQUIP_QUANTITY,
    MAX_QUANTITY,
    RevisionChanged,
    allocate_batches,
    available_stock,
    batch_outputs,
    remaining_inputs,
    request_row,
)
from src.home.workshop import Workshop
from src.tasks.account_session import check_terminal_account

if CONSUMERS.setdefault("home.submit_orders", consume_home_orders) is not consume_home_orders:
    raise ValueError("Duplicate home consumer")


@dataclass(frozen=True, slots=True)
class _Step:
    item: int | str
    recipe: HomeRecipe | ForgingRecipe | dict
    runs: int
    inputs: tuple[tuple[int, int], ...]
    first_request: int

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


@cache
def _food_choices(item):
    """A slot selects one stack for the entire batch. Unstarred sides have no weight."""
    recipe = TERMINAL_RECIPES[item]
    priority = FOOD_PRIORITIES.get(item)
    target = None if priority else BACKPACK_ITEMS[item].grade
    groups = [
        tuple(reversed(s.options)) if priority == "high" else s.options for s in recipe.ingredients if s.affects_quality
    ]
    choices = []
    for ingredients in product(*groups):
        if target and sum((o.grade - target) * o.count for o in ingredients):
            continue  # A fractional average can promote the output to another backpack ID.
        choices.append(ingredients)
    if target:
        choices.sort(key=lambda row: sum(abs(o.grade - target) * o.count for o in row))
    return tuple(choices)


@cache
def _mill_input(item):
    recipe = ITEM_RECIPES.get(item)
    if recipe and HomeBuilding.MILL in recipe.buildings:
        grade = BACKPACK_ITEMS[item].grade
        return next(o for o in recipe.ingredients[0].options if o.grade == grade)
    return None


def _constrained_mixture(rows, limits, needed):
    """Choose a row and bound how often it can be used in a complete plan."""
    capacities = [min(limits[o.item.item_id] for o in row) for row in rows]
    chosen, minimum, rank = 0, 0, None
    for slot in zip(*rows, strict=True):
        partners = defaultdict(list)
        for i, option in enumerate(slot):
            partners[option.item.item_id].append(i)
        spare = sum(limits[key] for key in partners) - needed
        if spare < 0:
            return None
        for key, matches in partners.items():
            # Even using every other grade in the slot leaves this many
            # servings that must use this grade. Prefer its scarcest matches.
            required = limits[key] - spare
            if required <= 0:
                continue
            slack = sum(capacities[i] for i in matches) - required
            if slack < 0:
                return None
            if rank is None or (len(matches), slack) < rank:
                rank = len(matches), slack
                chosen = matches[0]
                minimum = max(0, capacities[chosen] - slack)
    return chosen, minimum, capacities[chosen]


def _food_batches(item, quantity, available):
    """Choose whole batches on a copy. Only the common expansion books the actual costs."""
    choices = _food_choices(item)
    priority = item in FOOD_PRIORITIES
    stock = Counter(available)

    def cost(row, runs):
        # A crop can be needed both directly and as flour in the same dish.
        costs = Counter()
        for option in row:
            key = option.item.item_id
            needed = runs * option.count
            if stock[key] < needed and (raw := _mill_input(key)):
                costs[raw.item.item_id] += (needed - stock[key]) * raw.count
                needed = stock[key]
            costs[key] += needed
        return costs

    def fits(row, runs):
        return all(stock[key] >= n for key, n in cost(row, runs).items())

    def servings(option):
        key = option.item.item_id
        raw = _mill_input(key)
        extra = stock[raw.item.item_id] // raw.count if raw else 0
        return (stock[key] + extra) // option.count

    def capacity(row, limit):
        limit = min(limit, min(map(servings, row)))
        if fits(row, limit):
            return limit
        # Only a crop shared between slots can reduce this upper bound.
        if limit == 1 or not fits(row, 1):
            return 0
        low, high = 1, limit - 1
        while low < high:
            middle = (low + high + 1) // 2
            if fits(row, middle):
                low = middle
            else:
                high = middle - 1
        return low

    if priority:
        # Consume ready stacks in game order. Don't make more flour of the
        # first grade while another ready stack could supply the next batch.
        batches = []
        while quantity:
            best = None
            selected, limit = choices[0], quantity
            for row in choices:
                short = sum(max(0, n - stock[k]) for k, n in cost(row, 1).items())
                ready = [stock[o.item.item_id] // o.count for o in row]
                rank = short, ready.count(0)
                if best is None or rank < best:
                    best, selected = rank, row
                    limit = min(quantity, min((n for n in ready if n), default=quantity))
                if rank == (0, 0):
                    break
            count = capacity(selected, limit) or quantity
            batches.append((selected, count))
            stock.subtract(cost(selected, count))
            quantity -= count
        return batches

    # Try the same grade first, then mixtures needing the least extra milling.
    # Taking the maximum from one row can strand two complementary mixtures.
    rows = sorted(
        (row for row in choices if fits(row, 1)),
        key=lambda row: (row != choices[0], sum(max(0, o.count - stock[o.item.item_id]) for o in row)),
    )
    batches = []
    remaining = quantity
    for row in rows:
        if runs := capacity(row, remaining):
            batches.append((row, runs))
            remaining -= runs
            if not remaining:
                return batches
            stock.subtract(cost(row, runs))

    # A greedy split failed. If a slot has room for 20 servings and needs
    # all 20, each grade in it must be used. Resolve the grades with the
    # fewest partners first instead of enumerating all distributions.
    stock = Counter(available)
    options = {o.item.item_id: o for row in rows for o in row}

    def allocate(candidates, needed):
        nonlocal checks
        checks -= 1
        limits = {k: min(needed, servings(o)) for k, o in options.items()}
        viable = [row for row in candidates if all(limits[o.item.item_id] for o in row)]
        if not viable or not (bounds := _constrained_mixture(viable, limits, needed)):
            return None
        index, minimum, maximum = bounds
        chosen = viable.pop(index)
        for runs in range(capacity(chosen, maximum), minimum - 1, -1):
            if runs == needed:
                return [(chosen, runs)]
            if not checks or not viable:
                return None
            debit = cost(chosen, runs)
            stock.subtract(debit)
            rest = allocate(viable, needed - runs)
            stock.update(debit)
            if rest:
                return [(chosen, runs), *rest] if runs else rest
        return None

    if len(rows) > 1:
        # Bound backtracking on the GUI thread. If the first search exhausted
        # its budget, reverse tie breaks to explore a different allocation.
        for candidates in (rows, rows[::-1]):
            checks = 2048
            if alternative := allocate(candidates, quantity):
                return alternative
            if checks:
                break
    # Report missing materials at the requested grade. Never lower it.
    return [*batches, (choices[0], remaining)]


def _choices(recipe, item, runs, stock):
    """Split a batch only where an actual selected ingredient changes."""
    if len(recipe.products) > 1:
        for row, n in _food_batches(item, runs, stock):
            selected = iter(row)
            options = [next(selected) if s.affects_quality else s.options[0] for s in recipe.ingredients]
            yield n, tuple((o.item.item_id, o.count) for o in options)
        return
    while runs:
        n = runs
        costs = Counter()
        inputs = []
        for slot in recipe.ingredients:
            choices = slot.options
            if choices[0].item.item_type == 10:
                choices = sorted(choices, key=lambda o: -stock[o.item.item_id])
            option = next((o for o in choices if stock[o.item.item_id] >= costs[o.item.item_id] + o.count), choices[0])
            key = option.item.item_id
            inputs.append((key, option.count))
            costs[key] += option.count
            if len(choices) > 1 and stock[key] >= costs[key]:
                n = min(n, stock[key] // costs[key])
        yield n, tuple(inputs)
        runs -= n
        for key, cost in costs.items():
            stock[key] -= cost * n


def _expand(snapshot, rows, forging):
    """Merge all parent costs before expanding a material. P − A is already in unassigned."""
    batches = snapshot["batches"]
    _, unassigned = allocate_batches(rows, batches)
    supply = available_stock(snapshot)
    for batch in batches:
        if "remaining" in batch:
            supply[batch["item"]] += batch["remaining"]
    targets, kiln_targets = Counter(), Counter()
    demand, kiln_demand = Counter(), Counter()
    first: dict[int | str, int] = {}
    recipes = {}
    for row in rows:
        item = row["item"]
        if item not in forging and not unassigned.get(row["id"]):
            continue
        first.setdefault(item, row["id"])
        if "recipe" in row:
            recipes[item] = row
        if n := unassigned.get(row["id"], 0):
            targets[item] += n
            if row.get("kiln"):
                kiln_targets[item] += n

    # Each material waits for all its parents, including any virtual recipe.
    # Independent fixed costs must be known before assigning interchangeable stacks.
    graph = TopologicalSorter()
    seen = set()

    def visit(item):
        if item in seen:
            return
        seen.add(item)
        graph.add(item)
        if item in recipes:
            children = {k for k, _ in remaining_inputs(recipes[item]).values()}
        elif item in forging:
            children = {k for _, inputs in forging[item][1] for k, _ in inputs}
        elif recipe := TERMINAL_RECIPES.get(item):
            recipes[item] = recipe
            children = {o.item.item_id for s in recipe.ingredients for o in s.options}
        else:
            return
        for key in children:
            graph.add(key, item)
            visit(key)

    for item in first:
        visit(item)
    graph.prepare()

    steps, missing = [], Counter()

    def reserve(item, recipe, runs, inputs, permitted):
        steps.append(_Step(item, recipe, runs, inputs, first[item]))
        for key, cost in inputs:
            demand[key] += runs * cost
            kiln_demand[key] += permitted * cost
            first[key] = min(first.get(key, first[item]), first[item])

    def ordering(item):
        recipe = recipes.get(item)
        flexible = isinstance(recipe, HomeRecipe) and any(s.material_group for s in recipe.ingredients)
        return bool(flexible), item in FOOD_PRIORITIES, first.get(item, float("inf")), _key_order(item)

    ready = set()
    while graph.is_active():
        ready.update(graph.get_ready())
        item = min(ready, key=ordering)
        ready.remove(item)
        graph.done(item)
        if item in forging:
            recipe, parts = forging[item]
            for n, inputs in parts:
                reserve(item, recipe, n, inputs, 0)
            continue
        shortage = demand[item] - supply[item]
        quantity = max(0, targets[item], shortage)
        if not quantity:
            continue
        recipe = recipes.get(item)
        if not recipe:
            missing[item] += quantity
            continue
        # The unlicensed share can use stock, WIP and explicit requests, but cannot authorize conversions.
        permitted = max(kiln_targets[item], min(kiln_demand[item], shortage))
        if isinstance(recipe, dict):
            reserve(item, recipe, 1, tuple(remaining_inputs(recipe).values()), permitted)
            continue
        if HomeBuilding.ELEMENTAL_KILN in recipe.buildings:
            allowed = max(targets[item], permitted)
            if quantity > allowed:
                missing[item] += quantity - allowed
                quantity = allowed
        if not quantity:
            continue
        size = recipe.products[0].count
        runs = (quantity + size - 1) // size
        permitted = (permitted + size - 1) // size
        remaining = Counter({k: max(0, supply[k] + targets[k] - demand[k]) for k in seen})
        for n, inputs in _choices(recipe, item, runs, remaining):
            reserve(item, recipe, n, inputs, min(n, permitted))
            permitted = max(0, permitted - n)
    steps.sort(key=lambda s: (s.first_request, _key_order(s.key)))
    return steps, missing


def _forge_parts(recipe, runs, stock):
    """At most four attempts per visit. Enumerate the possible slot splits, including mixed batches."""
    rows = [
        tuple((o.item.item_id, o.count) for o in opts) for opts in product(*(s.options for s in recipe.ingredients))
    ]
    if runs > QUEUE_CAPACITY and len(rows) > 1:
        # The catalog has independent raw-gem and craftable-ingot slots. Allocate the
        # gems once per stack. Try each ingot split against the common expansion.
        columns = []
        for slot in recipe.ingredients:
            options = [(o.item.item_id, o.count) for o in slot.options]
            if len(options) == 1:
                columns.append([options * runs])
            elif any(key in TERMINAL_RECIPES for key, _ in options):
                a, b = options
                ready = min(runs, stock[a[0]] // a[1])
                splits = sorted(range(runs + 1), key=lambda k: abs(ready - k))
                columns.append([a] * n + [b] * (runs - n) for n in splits)
            else:
                stacks = []
                for key, cost in options:
                    n = min(runs - len(stacks), stock[key] // cost)
                    stacks.extend([(key, cost)] * n)
                if len(stacks) != runs:
                    return
                columns.append([stacks])
        for selection in product(*columns):
            yield [(n, inputs) for inputs, n in Counter(zip(*selection, strict=True)).items()]
        return
    for choices in combinations_with_replacement(rows, runs):
        yield [(n, inputs) for inputs, n in Counter(choices).items()]


def _plan(snapshot, include_equipment, unavailable=(), *, capacity_item=None, executing=False):
    rows = [r for r in snapshot["requests"] if "recipe" not in r or r["recipe"]["consumer"] in CONSUMERS]
    active = {key for b in snapshot["batches"] if "attempts" in b for key in batch_outputs(b)}
    equipment = Counter()
    if include_equipment:
        for r in rows:
            if r["item"] in EQUIPMENT_TARGETS_BY_ID:
                equipment[r["item"]] += r["remaining"]
    forging = {}
    shortfall = Counter()
    # Probe candidates against the same expansion and inventory as ordinary requests.
    for item, quantity in equipment.items():
        capacity = item == capacity_item
        if item in active:
            continue
        index = next(i for i, row in enumerate(rows) if row["item"] == item)
        target, earlier = rows[index], rows[:index]
        previous, baseline = _expand(snapshot, earlier, forging)
        stock = available_stock(snapshot)
        for step in previous:
            stock.subtract({k: n * step.runs for k, n in step.costs().items()})
        best, fallback = None, None
        for candidate in EQUIPMENT_TARGETS_BY_ID[item].candidates:
            recipe = candidate.recipe
            pool = {p.item.item_id for p in recipe.possible_products}
            if recipe.recipe_id in unavailable or pool & active & equipment.keys():
                continue
            for runs in [quantity] if capacity else range(min(quantity, QUEUE_CAPACITY), 0, -1):
                for parts in _forge_parts(recipe, runs, +stock):
                    trial = {**forging, item: (recipe, parts)}
                    steps, missing = _expand(snapshot, [*earlier, target], trial)
                    rank = ((missing - baseline).total(), sum(s.runs for s in steps if s.item != item))
                    if runs == 1 and fallback is None:
                        fallback = recipe, parts
                    if not rank[0] and (best is None or rank < best[0]):
                        best = rank, (recipe, parts)
                        if capacity:
                            break
                if best:
                    break
            if best:
                break
        if capacity and not best:
            return [], Counter({item: quantity})
        if best:
            forging[item] = best[1]
            active.update(p.item.item_id for p in best[1][0].possible_products)
        elif fallback:
            if executing:
                shortfall[item] += 1
            else:
                forging[item] = fallback
    steps, missing = _expand(snapshot, rows, forging)
    return steps, missing + shortfall


def plan_crafting(snapshot, *, include_equipment=True):
    """Return outstanding runs keyed by game recipe ID (or virtual ID), and missing material counts."""
    steps, missing = _plan(snapshot, include_equipment)
    runs = Counter()
    for step in steps:
        runs[step.key] += step.runs
    return runs, missing


def preview_request(snapshot, item, quantity, *, kiln=False):
    row = request_row(snapshot["revision"] + 1, item, quantity, kiln=kiln)
    return {**snapshot, "requests": [*snapshot["requests"], row]}


def max_craftable(snapshot, item, *, kiln=False):
    """Additional units or attempts without increasing an existing shortfall."""
    equip = item in EQUIPMENT_TARGETS_BY_ID
    if equip and any(item in batch_outputs(b) for b in snapshot["batches"]):
        return 0
    _, before = _plan(snapshot, True)

    def fits(n):
        trial = preview_request(snapshot, item, n, kiln=kiln)
        steps, missing = _plan(trial, True, capacity_item=item if equip else None)
        return not (missing - before) and (not equip or any(s.item == item for s in steps))

    if not fits(1):
        return 0
    lo, hi = 1, MAX_EQUIP_QUANTITY if equip else MAX_QUANTITY
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def required_items(snapshot, *, include_equipment=True):
    """Real IDs only. Include alternate materials so a stale snapshot cannot decide recipe selection."""
    wanted, visited = set(), set()

    def add(item, kiln=False, *, target=False):
        wanted.update(output_ids(item))
        if item in TERMINAL_RECIPES:
            recipe = TERMINAL_RECIPES[item]
            if not target and not kiln and HomeBuilding.ELEMENTAL_KILN in recipe.buildings:
                return
            recipes = (recipe,)
        elif item in EQUIPMENT_TARGETS_BY_ID:
            recipes = (c.recipe for c in EQUIPMENT_TARGETS_BY_ID[item].candidates)
        else:
            return
        if (item, kiln) in visited:
            return
        visited.add((item, kiln))
        for recipe in recipes:
            for slot in recipe.ingredients:
                for option in slot.options:
                    add(option.item.item_id, kiln)

    for r in snapshot["requests"]:
        kiln = r.get("kiln", False)
        if "recipe" in r:
            if r["recipe"]["consumer"] in CONSUMERS:
                for key, _ in remaining_inputs(r).values():
                    add(key, kiln)
        elif include_equipment or r["item"] not in EQUIPMENT_TARGETS_BY_ID:
            add(r["item"], kiln, target=True)
    for b in snapshot["batches"]:
        if include_equipment or "attempts" not in b:
            wanted.update(output_ids(b["item"]))
    return wanted


def refresh_inventory(task, terminal, items=None, *, scanned=None, collected_at=None):
    """One collection, one backpack visit and one commit, including explicit zeroes."""
    wanted = set(BACKPACK_ITEMS if items is None else items)
    if not wanted.issubset(BACKPACK_ITEMS.keys() | EQUIPMENT_TARGETS_BY_ID.keys()):
        raise ValueError("Only real inventory IDs can be scanned")
    tabs = {item_tab_key(k) for k in wanted}
    for _ in task.loop(time_out=300, yield_frame=False):
        check_terminal_account(task, terminal)
        snapshot = terminal.read()
        if not wanted:
            return snapshot
        if collected_at is None:
            collected_at = time.time()
            claim_home(task)
            if scanned is not None:
                # Collection may deliver any in-flight batch output (including cross-slot forge drops).
                for batch in snapshot["batches"]:
                    scanned.difference_update(batch_outputs(batch))
        counts = HomeInventory(task).scan_tabs(tabs)
        check_terminal_account(task, terminal)
        if not counts:
            raise HomeReadError("No verified inventory counts")
        try:
            updated = terminal.apply_scan(snapshot["revision"], counts, collected_at)
        except RevisionChanged:
            collected_at = None
            continue
        if scanned is not None:
            scanned.update(counts)
        if not wanted.issubset(counts):
            raise HomeReadError(f"Incomplete inventory scan: {wanted - counts.keys()}")
        return updated


def _consume(task, terminal, revision, row):
    inputs = remaining_inputs(row)
    consume = CONSUMERS[row["recipe"]["consumer"]]
    confirmed = set()
    active = True
    thread = get_ident()

    def confirm(slots):
        nonlocal revision
        indices = tuple(slots)
        if (
            not active
            or get_ident() != thread
            or not indices
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or i not in inputs or i in confirmed for i in indices)
        ):
            raise ValueError("Invalid or expired consumption confirmation")
        check_terminal_account(task, terminal)
        revision = terminal.confirm_consumption(revision, row["id"], {i: inputs[i] for i in indices})
        confirmed.update(indices)

    with terminal.execution() as current:
        if current != revision:
            return "changed", None
        check_terminal_account(task, terminal)
        try:
            consume(task, MappingProxyType(inputs), confirm)
        finally:
            active = False
    if len(confirmed) != len(inputs):
        return "blocked", ("consumption", task.tr("配方原料未全部确认消耗。"))
    return "progress", revision


def _start(nav, terminal, snapshot, building, step, runs):
    recipe = step.recipe
    task = nav.task
    if isinstance(recipe, ForgingRecipe):
        forge = ForgePanel(nav)
        frame, free, baskets = forge.read_queue()
        if baskets:
            return "collect", None
        if not free:
            return "full", None
        frame = forge.open_recipe(frame, recipe)
        preferred = set(step.costs())
        slots = planned_slot_targets(recipe, preferred)
        frame = forge.select_planned_materials(frame, recipe, preferred)
        frame = forge.ensure_materials(frame, recipe, locked_slots=slots)

        def start():
            return forge.start_batch(frame, recipe, min(runs, free), free, planned_slots=slots)
    else:
        panel = ProductionPanel(nav, building)
        frame, free = panel.read_queue("free production slots")
        if not free:
            return "full", None
        frame = panel.open_recipe(frame, recipe)
        verify = Workshop(panel).select_materials(frame, recipe, step.item, step.inputs)

        def start():
            return panel.start_batch(
                recipe,
                min(runs, recipe.batch_limit or runs),
                inputs=step.inputs,
                selection_ok=verify,
                expected_free=free,
            )

    revision = snapshot["revision"]
    with terminal.execution() as current:
        if current != revision:
            return "changed", None
        check_terminal_account(task, terminal)
        result = start()
        if not result.quantity:
            return "blocked", ("start", task.tr("未确认开工，已停止本次制作。"))
        check_terminal_account(task, terminal)
        consumed = Counter()
        for key, cost in result.inputs:
            consumed[key] += result.quantity * cost
        previous = [b["eta_at"] for b in snapshot["batches"] if b["building"] == building]
        eta = max([time.time(), *previous]) + recipe.seconds * result.quantity
        batch_id = terminal.confirm_start(revision, step.item, recipe, building, result.quantity, consumed, eta)
        return "progress", batch_id


class _BuildingSession:
    """Keep the building list and open production panel alive across consecutive starts."""

    def __init__(self, task):
        self.task = task
        self.nav: BuildingNavigator | None = None
        self.locations: dict[HomeBuilding, list] = {}
        self.indexed: set[HomeBuilding] = set()
        self.page = 0
        self.current: tuple[HomeBuilding, int] | None = None

    def ensure_indexed(self, targets: set[HomeBuilding]):
        missing = targets - self.indexed
        if not missing:
            return
        if self.nav is None:
            self.nav = BuildingNavigator(self.task)
        else:
            self.close_panel()
            if self.page:
                self.nav.seek(self.page, 0)
                self.page = 0
        result = self.nav.index_buildings(missing, exhaustive=True)
        self.locations.update(result.locations)
        self.indexed.update(missing)
        self.page = result.page

    def open(self, building: HomeBuilding, number: int, target_page: int, card):
        location = building, number
        if self.current == location:
            return
        assert self.nav is not None
        self.close_panel()
        self.nav.seek(self.page, target_page)
        self.page = target_page
        self.nav.open(building, card)
        self.current = location

    def close_panel(self):
        if self.current is not None:
            assert self.nav is not None
            self.nav.close()
            self.current = None

    def leave(self):
        if self.nav is None:
            return
        self.close_panel()
        self.nav.leave_to_home()
        self.nav = None
        self.locations.clear()
        self.indexed.clear()
        self.page = 0


def _dispatch(task, terminal, snapshot, steps, tried, scanned, session):
    """Run the next eligible step, reusing the open building panel or list when possible."""
    stock = available_stock(snapshot)
    failure = None
    targets = {
        b
        for s in steps
        if not isinstance(s.recipe, dict) and all(stock[k] >= n for k, n in s.costs().items())
        for b in s.recipe.buildings
    }
    for step in steps:
        runs = min([step.runs, *(stock[k] // cost for k, cost in step.costs().items())])
        if not runs:
            continue
        if isinstance(step.recipe, dict):
            session.leave()
            scanned.clear()
            return _consume(task, terminal, snapshot["revision"], step.recipe)
        session.ensure_indexed(targets)
        for building in step.recipe.buildings:
            for number, (target_page, card) in enumerate(session.locations.get(building, ())):
                location = building, number
                key = step.item, step.key, step.inputs, location
                if location in tried:
                    failure = failure or tried[location]
                    continue
                if key in tried:
                    failure = failure or tried[key]
                    continue
                session.open(building, number, target_page, card)
                try:
                    status, detail = _start(session.nav, terminal, snapshot, building, step, runs)
                except ForgeRecipeLockedError:
                    status, detail = "locked", step.key
                except InsufficientMaterials:
                    status, detail = "rescan", set(step.costs())
                except RecipeNotFoundError:
                    status, detail = "recipe", None
                # Unexpected failures, including cancellation, propagate without further input.
                if status == "full":
                    session.close_panel()
                    tried[location] = ("building", task.tr("队列被占用"))
                    failure = failure or tried[location]
                elif status == "recipe":
                    tried[key] = ("recipe", task.tr("未找到配方"))
                    failure = failure or tried[key]
                elif status in ("rescan", "collect"):
                    tried[key] = None
                    return status, detail
                else:
                    return status, detail
    return "idle", failure


def _due_items(snapshot, batches, now):
    items = set()
    for batch in batches:
        if batch["eta_at"] > now:
            continue
        items.update(output_ids(batch["item"]))
        if "attempts" in batch:
            pool = batch_outputs(batch)
            items.update(r["item"] for r in snapshot["requests"] if r["item"] in pool)
    if items:
        items.update(k for k, entry in snapshot["stock"].items() if entry["consumed"])
    return items


def run_once(task, terminal, *, scanned=None, include_equipment=True):
    """Schedule all currently runnable production and consumption in one visit. The host owns waiting."""
    check_terminal_account(task, terminal)
    if scanned is None:
        scanned = set()
    tried, locked, rescanned = {}, set(), set()
    collected = False
    session = _BuildingSession(task)
    for _ in task.loop(time_out=600, yield_frame=False):
        snapshot = terminal.read()
        requests = [r for r in snapshot["requests"] if include_equipment or r["item"] not in EQUIPMENT_TARGETS_BY_ID]
        batches = [b for b in snapshot["batches"] if include_equipment or "attempts" not in b]
        if not requests and not batches:
            session.leave()
            return "done", None
        wanted = required_items(snapshot, include_equipment=include_equipment) - scanned
        wanted.update(_due_items(snapshot, batches, time.time()))
        if wanted:
            session.leave()
            # Collection can also deliver products that were not due yet.
            wanted.update(_due_items(snapshot, batches, float("inf")))
            refresh_inventory(task, terminal, wanted, scanned=scanned)
            tried.clear()
            continue
        steps, missing = _plan(snapshot, include_equipment, locked, executing=True)
        status, detail = _dispatch(task, terminal, snapshot, steps, tried, scanned, session)
        if status == "progress":
            continue
        if status == "changed":
            tried.clear()
            continue
        if status == "locked":
            locked.add(detail)
            continue
        if status == "collect" and not collected:
            session.leave()
            collected = True
            refresh_inventory(
                task, terminal, required_items(snapshot, include_equipment=include_equipment), scanned=scanned
            )
            tried.clear()
            continue
        if status == "rescan":
            if detail - rescanned:
                session.leave()
                rescanned.update(detail)
                refresh_inventory(task, terminal, detail | _due_items(snapshot, batches, float("inf")), scanned=scanned)
            continue
        if status == "collect":
            continue
        session.leave()
        if status == "blocked":
            return status, detail
        if batches:
            return "waiting", min(b["eta_at"] for b in batches)
        if any("recipe" in r and r["recipe"]["consumer"] not in CONSUMERS for r in requests):
            return "blocked", ("consumer", task.tr("未注册配方的消耗函数。"))
        if status == "idle" and detail:
            return "blocked", detail
        if locked and not steps:
            return "blocked", ("locked", task.tr("该套装或难度尚未解锁"))
        if missing or rescanned:
            return "blocked", ("materials", task.tr("原材料不足"))
        return "blocked", ("building", task.tr("未找到建筑"))
