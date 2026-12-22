"""从一次账本快照展开配方。只有 refresh_inventory 和 run_once 操作游戏。"""

import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from threading import get_ident
from types import MappingProxyType
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import (
    BACKPACK_ITEMS,
    TERMINAL_RECIPES,
    output_ids,
)
from src.data.home_recipes import ForgingRecipe
from src.data.home_tabs import item_tab_key
from src.home import optimization as opt
from src.home.building_session import BuildingObservation, BuildingSession
from src.home.buildings import BuildingNavigator
from src.home.forge import ForgePanel, ForgeRecipeLockedError, planned_slot_targets
from src.home.harvest import claim_home
from src.home.inventory import HomeInventory
from src.home.orders.board import consume_home_orders
from src.home.planner import (
    Plan,
    Step,
    max_craftable,
    plan,
    plan_crafting,
    preview_request,
    production_steps,
    ready_forging,
    select_orders,
    single_step,
)
from src.home.production import QUEUE_CAPACITY, InsufficientMaterials, ProductionPanel, RecipeNotFoundError
from src.home.reading import HomeReadError
from src.home.terminal import (
    CONSUMERS,
    HomeTerminal,
    RevisionChanged,
    available_stock,
    batch_outputs,
    remaining_inputs,
)
from src.home.workshop import Workshop
from src.tasks.account_session import check_terminal_account

if TYPE_CHECKING:
    from src.core.base_game_task import BaseGameTask

__all__ = [
    "CommitConflictError",
    "due_for_collection",
    "max_craftable",
    "plan_crafting",
    "preview_request",
    "refresh_inventory",
    "required_items",
    "run_once",
    "select_orders",
]

if CONSUMERS.setdefault("home.submit_orders", consume_home_orders) is not consume_home_orders:
    raise ValueError("Duplicate home consumer")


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


class CommitConflictError(RevisionChanged):
    """The game may already have applied this input. Never replay it."""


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
        try:
            revision = terminal.confirm_consumption(revision, row["id"], {i: inputs[i] for i in indices})
        except RevisionChanged as exc:
            raise CommitConflictError(task.tr("游戏操作已生效，但账本已变更。请核对库存和制作请求后再继续。")) from exc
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


def _start(nav, terminal, snapshot, step, runs, expected_free, machine_eta):
    building = step.building
    recipe = step.recipe
    panel = ProductionPanel(nav, building)
    frame, free = panel.read_queue("free production slots")
    if not free or free < expected_free:
        return "full", free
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

    return _commit(nav.task, terminal, snapshot, step, machine_eta, start)


def _start_forge(nav, terminal, snapshot, step, runs, expected_free, machine_eta):
    recipe = step.recipe
    forge = ForgePanel(nav)
    frame, free, baskets = forge.read_queue()
    if baskets:
        return "collect", None
    if not free or free < expected_free:
        return "full", free
    frame = forge.open_recipe(frame, recipe)
    preferred = set(step.costs())
    slots = planned_slot_targets(recipe, preferred)
    frame = forge.select_planned_materials(frame, recipe, preferred)
    frame = forge.ensure_materials(frame, recipe, locked_slots=slots)

    def start():
        return forge.start_batch(frame, recipe, min(runs, free), free, planned_slots=slots)

    return _commit(nav.task, terminal, snapshot, step, machine_eta, start)


def _commit(task, terminal, snapshot, step, machine_eta, start):
    recipe = step.recipe
    building = step.building
    location = building, step.number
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
        eta = max(time.time(), machine_eta.get(location, 0)) + recipe.seconds * result.quantity
        try:
            batch_id = terminal.confirm_start(revision, step.item, recipe, building, result.quantity, consumed, eta)
        except RevisionChanged as exc:
            raise CommitConflictError(task.tr("游戏操作已生效，但账本已变更。请核对库存和制作请求后再继续。")) from exc
        machine_eta[location] = eta
        return "progress", (batch_id, result.quantity)


class _BuildingSession(BuildingSession):
    def __init__(self, task):
        super().__init__(task, BuildingNavigator)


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


def due_for_collection(batches, now, cooldowns, *, include_equipment=True):
    """One sweep covers all due batches. Keep cooldowns local to this visit."""
    active = {b["id"] for b in batches}
    for key in cooldowns.keys() - active:
        del cooldowns[key]
    due = False
    for batch in batches:
        if not include_equipment and "attempts" in batch:
            continue
        key = batch["id"]
        if batch["eta_at"] <= now and now >= cooldowns.get(key, 0):
            cooldowns[key] = now + 15
            due = True
    return due


def _order_costs(row):
    costs = Counter()
    for item, count in remaining_inputs(row).values():
        costs[item] += count
    return costs


class State(Enum):
    SYNC_INVENTORY = auto()
    CONSUME_READY = auto()
    PROBE_BUILDINGS = auto()
    PLAN = auto()
    DISPATCH = auto()
    WAIT = auto()
    DONE = auto()
    BLOCKED = auto()


Location = tuple[HomeBuilding, int]


@dataclass
class _ProductionMemory:
    """Batch locations and backoff for one live terminal."""

    account: str
    locations: dict[int, Location] = field(default_factory=dict)
    stall_count: dict[tuple, int] = field(default_factory=dict)
    locked: set = field(default_factory=set)

    def clear(self):
        self.locations.clear()
        self.stall_count.clear()
        self.locked.clear()

    def tails(self, batches, observations):
        active = {b["id"] for b in batches}
        self.locations = {i: loc for i, loc in self.locations.items() if i in active}
        tails = {}
        for batch in batches:
            location = self.locations.get(batch["id"])
            if location is None:
                # Old ledger entries have no instance number. Only a unique match is unambiguous.
                matches = [loc for loc in observations if loc[0] == batch["building"]]
                if len(matches) != 1:
                    continue
                location = matches[0]
            tails[location] = max(tails.get(location, 0), batch["eta_at"])
        return tails


@dataclass
class ProductionSession:
    task: "BaseGameTask"
    terminal: HomeTerminal
    scanned: set
    include_equipment: bool
    session: BuildingSession
    memory: _ProductionMemory
    state: State = State.SYNC_INVENTORY
    rescanned: set = field(default_factory=set)
    collected: bool = False
    excluded: set = field(default_factory=set)
    observations: dict[Location, BuildingObservation] = field(default_factory=dict)
    machine_eta: dict[Location, float] = field(default_factory=dict)
    snapshot: dict = field(default_factory=dict)
    demand: list[Step] = field(default_factory=list)
    current_plan: Plan | None = None
    failure: tuple | None = None
    wake_at: float | None = None

    def __post_init__(self):
        if self.memory.account != self.terminal.account:
            self.memory.clear()
            self.memory.account = self.terminal.account
            self.scanned.clear()

    @property
    def locked(self):
        return self.memory.locked

    def _read(self):
        data = self.terminal.read()
        if not self.include_equipment:
            data["requests"] = [r for r in data["requests"] if r["item"] not in EQUIPMENT_TARGETS_BY_ID]
            data["batches"] = [b for b in data["batches"] if "attempts" not in b]
        self.snapshot = data

    def _refresh(self, items):
        self.session.leave()
        self.observations.clear()
        items.update(_due_items(self.snapshot, self.snapshot["batches"], float("inf")))
        refresh_inventory(self.task, self.terminal, items, scanned=self.scanned)
        return State.SYNC_INVENTORY

    def sync_inventory(self):
        self._read()
        batches = self.snapshot["batches"]
        if not self.snapshot["requests"] and not batches:
            self.memory.stall_count.clear()
            return State.DONE
        wanted = required_items(self.snapshot) - self.scanned
        wanted.update(_due_items(self.snapshot, batches, time.time()))
        if wanted:
            return self._refresh(wanted)
        return State.CONSUME_READY

    def consume_ready(self):
        stock = available_stock(self.snapshot)
        for row in self.snapshot["requests"]:
            if "recipe" not in row or row["recipe"]["consumer"] not in CONSUMERS:
                continue
            if _order_costs(row) <= stock:
                self.session.leave()
                self.scanned.clear()
                status, detail = _consume(self.task, self.terminal, self.snapshot["revision"], row)
                if status == "blocked":
                    self.failure = detail
                    return State.BLOCKED
                return State.SYNC_INVENTORY
        return State.PROBE_BUILDINGS

    def _production_steps(self):
        return production_steps(
            self.snapshot, self.include_equipment, self.locked, limit=opt.TimeLimit(150, cancel=self._cancelled)
        )

    def probe_buildings(self):
        self.demand = self._production_steps()
        stock = available_stock(self.snapshot)
        targets = dict.fromkeys(b for step in self.demand for b in step.recipe.buildings)
        if targets and any(step.costs() <= stock for step in self.demand):
            first_recipe = self.demand[0].recipe
            first_buildings = () if isinstance(first_recipe, dict) else first_recipe.buildings
            ordered = sorted(targets, key=lambda b: b in first_buildings)
            groups = self.session.probe_all(ordered, keep_last_open=True)
            self.observations = {(o.building, o.number): o for group in groups.values() for o in group}
            self.machine_eta = self.memory.tails(self.snapshot["batches"], self.observations)
            for key in list(self.memory.stall_count):
                if any(o.free_slots and o.building in key for o in self.observations.values()):
                    del self.memory.stall_count[key]
        else:
            self.observations.clear()
        return State.PLAN

    def _cancelled(self):
        # check_enabled raises the framework's cancellation exception.
        self.task.executor.check_enabled()
        return False

    def make_plan(self):
        self.current_plan = plan(
            self.snapshot,
            self.include_equipment,
            self.locked,
            observations=self.observations.copy(),
            excluded=self.excluded,
            now=time.time(),
            limit=opt.TimeLimit(150, cancel=self._cancelled),
            executing=True,
        )
        self._cancelled()
        return State.DISPATCH

    def _submit(self, step, runs, start=_start):
        location = step.building, step.number
        obs = self.observations[location]
        self.session.open(*location, obs.page, obs.card)
        try:
            status, detail = start(
                self.session.nav, self.terminal, self.snapshot, step, runs, obs.free_slots, self.machine_eta
            )
        except InsufficientMaterials:
            items = set(step.costs())
            if items - self.rescanned:
                self.rescanned.update(items)
                return self._refresh(items)
            self.excluded.add((step.key, *location))
            return State.PLAN
        except RecipeNotFoundError:
            self.failure = ("recipe", self.task.tr("未找到配方"))
            self.excluded.add((step.key, *location))
            return State.PLAN

        match status:
            case "changed":
                return State.SYNC_INVENTORY
            case "full":
                self.observations[location] = replace(obs, free_slots=detail)
                return State.PLAN
            case "collect":
                return self._collect_forge()
            case "blocked":
                self.failure = detail
                return State.BLOCKED
            case "progress":
                batch_id, quantity = detail
                self.memory.locations[batch_id] = location
                used = quantity if isinstance(step.recipe, ForgingRecipe) else 1
                self.observations[location] = replace(obs, free_slots=max(0, obs.free_slots - used))
                self._read()
                if self.snapshot["revision"] != batch_id or quantity != runs:
                    return State.SYNC_INVENTORY
                return None
            case _:
                raise ValueError(status)

    def dispatch(self):
        result = self.current_plan
        assert result is not None
        steps = [
            s
            for s in result.steps
            if not isinstance(s.recipe, (dict, ForgingRecipe)) and s.building != HomeBuilding.FORGE
        ]
        # Stable within each priority group. A serial successor may already be
        # enqueued when its ingredients are on hand and a queue slot is free.
        steps.sort(key=lambda s: (s.building, s.number) != self.session.current)
        queued = {}
        for step in steps:
            self.task.executor.check_enabled()
            assert step.building is not None and step.number is not None
            location = step.building, step.number
            if step.start > 0 and step.start != queued.get(location):
                continue
            obs = self.observations[location]
            if not obs.free_slots:
                continue
            stock = available_stock(self.snapshot)
            planned = step.runs
            runs = min([planned, *(stock[k] // n for k, n in step.costs().items())])
            if not runs:
                continue
            if transition := self._submit(step, runs):
                self.current_plan = None
                return transition
            queued[location] = step.end
            if runs < planned:
                return State.SYNC_INVENTORY
        if queued:
            if result.degraded:
                return State.SYNC_INVENTORY
            self.demand = self._production_steps()
        return State.WAIT

    def _collect_forge(self):
        if self.collected:
            for loc, obs in self.observations.items():
                self.observations[loc] = replace(obs, free_slots=0)
            return State.PLAN
        self.collected = True
        return self._refresh(required_items(self.snapshot))

    def _leave(self):
        error = sys.exception()
        try:
            self.session.leave()
        except BaseException:
            if error is None:
                raise
            self.task.logger.exception("Failed to leave building during production cleanup")

    def _wake_times(self, backoffs):
        times = list(backoffs)
        ordinary = []
        for batch in self.snapshot["batches"]:
            if "attempts" in batch:
                times.append(batch["eta_at"])
            else:
                ordinary.append(batch)
        if not ordinary:
            return times

        # One run can start a partial batch. Delivery needs every remaining slot.
        ordinary.sort(key=lambda b: b["eta_at"])
        stock = available_stock(self.snapshot)
        costs = [step.costs() for step in self.demand]
        costs.extend(
            _order_costs(row)
            for row in self.snapshot["requests"]
            if "recipe" in row and row["recipe"]["consumer"] in CONSUMERS
        )
        for cost in costs:
            missing = cost - stock
            if not missing:
                continue
            for batch in ordinary:
                item = batch["item"]
                if item not in missing:
                    continue
                missing[item] -= batch["remaining"]
                if missing[item] <= 0:
                    del missing[item]
                if not missing:
                    times.append(batch["eta_at"])
                    break
        # Settle outstanding batches even if no downstream step is funded.
        times.append(ordinary[-1]["eta_at"])
        return times

    def forge_gap(self, backoffs):
        """Use only the gap before the next ordinary wake-up. Never wait inside the forge."""
        deadline = min(self._wake_times(backoffs), default=None)
        building = HomeBuilding.FORGE
        changed_recipe = False

        def checkpoint():
            if deadline is not None and time.time() >= deadline:
                if not self.snapshot["requests"] and not self.snapshot["batches"]:
                    return State.DONE
                self.wake_at = min(self._wake_times(backoffs), default=None)
                return State.WAIT if self.wake_at is not None else State.SYNC_INVENTORY
            return None

        def resync():
            self._read()
            now = time.time()
            backoffs[:] = [t for t in backoffs if t > now]
            return checkpoint() or State.SYNC_INVENTORY

        def ready():
            return ready_forging(self.snapshot, self.locked, limit=opt.TimeLimit(150, cancel=self._cancelled))

        if next(ready(), None) is None:
            return None
        try:
            if stop := checkpoint():
                return stop
            rows = self.session.probe_all([building], keep_last_open=True)[building]
            self.observations = {(building, o.number): o for o in rows}
            self.machine_eta = self.memory.tails(self.snapshot["batches"], self.observations)
            if any(o.free_slots for o in rows):
                self.memory.stall_count.pop((building,), None)
            if any(o.baskets for o in rows) and self._collect_forge() == State.SYNC_INVENTORY:
                return resync()
            for _ in self.task.loop(time_out=600, yield_frame=False):
                if stop := checkpoint():
                    return stop
                occupied = False
                for step in ready():
                    candidates = [o for loc, o in self.observations.items() if (step.key, *loc) not in self.excluded]
                    obs = next((o for o in candidates if o.free_slots), None)
                    if obs is not None:
                        break
                    occupied |= bool(candidates)
                else:
                    if occupied and not any("attempts" in b for b in self.snapshot["batches"]):
                        self._backoff((building,), backoffs)
                    return State.SYNC_INVENTORY if changed_recipe else None
                step = replace(step, building=building, number=obs.number)
                try:
                    transition = self._submit(step, min(step.runs, obs.free_slots), _start_forge)
                except ForgeRecipeLockedError:
                    self.locked.add(step.key)
                    changed_recipe = True
                else:
                    if transition == State.BLOCKED:
                        return transition
                    if transition == State.SYNC_INVENTORY:
                        return resync()
                    if transition == State.PLAN:
                        continue
                    if stop := checkpoint():
                        return stop
            raise TimeoutError("Loop time out.")
        finally:
            self.observations.clear()
            self._leave()

    def _backoff(self, key, times):
        count = self.memory.stall_count.get(key, 0)
        times.append(time.time() + (120, 300, 600)[count])
        self.memory.stall_count[key] = min(count + 1, 2)

    def wait(self):
        if self.terminal.read()["revision"] != self.snapshot["revision"]:
            self.current_plan = None
            return State.SYNC_INVENTORY
        result = self.current_plan
        assert result is not None
        batches = self.snapshot["batches"]
        backoffs = []
        stock = available_stock(self.snapshot)
        stalled = set()
        for step in self.demand:
            if isinstance(step.recipe, dict):
                continue
            buildings = step.recipe.buildings
            candidates = [
                o
                for loc, o in self.observations.items()
                if o.building in buildings and (step.key, *loc) not in self.excluded
            ]
            if not candidates or any(o.free_slots for o in candidates) or not step.costs() <= stock:
                continue
            locations = {(o.building, o.number) for o in candidates}
            types = {o.building for o in candidates}
            occupied = [
                b
                for b in batches
                if b["building"] in types
                and (b["id"] not in self.memory.locations or self.memory.locations[b["id"]] in locations)
            ]
            if sum(b.get("attempts", 1) for b in occupied) < QUEUE_CAPACITY * len(candidates):
                stalled.add(tuple(buildings))
            if occupied:
                # Keep the release deadline when forge_gap replaces observations.
                backoffs.append(min(b["eta_at"] for b in occupied))
        for key in stalled:
            self._backoff(key, backoffs)
        if not batches and not backoffs:
            fallback = single_step(
                self.snapshot,
                self.demand,
                self.observations.values(),
                self.excluded,
                result.missing,
                result.status,
                time.time(),
            )
            if fallback.steps:
                self.current_plan = fallback
                return State.DISPATCH
        if self.include_equipment and any(r["item"] in EQUIPMENT_TARGETS_BY_ID for r in self.snapshot["requests"]):
            transition = self.forge_gap(backoffs)
            if transition:
                return transition
        if times := self._wake_times(backoffs):
            self.wake_at = min(times)
            return State.WAIT
        if any("recipe" in r and r["recipe"]["consumer"] not in CONSUMERS for r in self.snapshot["requests"]):
            self.failure = ("consumer", self.task.tr("未注册配方的消耗函数。"))
        elif self.failure is None:
            if (
                any(
                    all(c.recipe.recipe_id in self.locked for c in EQUIPMENT_TARGETS_BY_ID[r["item"]].candidates)
                    for r in self.snapshot["requests"]
                    if r["item"] in EQUIPMENT_TARGETS_BY_ID
                )
                and not result.missing
            ):
                self.failure = ("locked", self.task.tr("该套装或难度尚未解锁"))
            elif result.missing or self.rescanned:
                self.failure = ("materials", self.task.tr("原材料不足"))
            else:
                self.failure = ("building", self.task.tr("未找到建筑"))
        return State.BLOCKED

    def run(self):
        handlers = {
            State.SYNC_INVENTORY: self.sync_inventory,
            State.CONSUME_READY: self.consume_ready,
            State.PROBE_BUILDINGS: self.probe_buildings,
            State.PLAN: self.make_plan,
            State.DISPATCH: self.dispatch,
            State.WAIT: self.wait,
        }
        try:
            check_terminal_account(self.task, self.terminal)
            for _ in self.task.loop(time_out=600, yield_frame=False):
                try:
                    self.state = handlers[self.state]()
                except CommitConflictError:
                    raise
                except RevisionChanged:
                    self.current_plan = None
                    self.state = State.SYNC_INVENTORY
                if self.state == State.DONE:
                    return "done", None
                if self.state == State.BLOCKED:
                    return "blocked", self.failure
                if self.wake_at is not None:
                    return "waiting", self.wake_at
            raise TimeoutError("Loop time out.")
        finally:
            self.observations.clear()
            self._leave()


# Manual callers share instance tails and backoff only while their terminal lives.
_manual_memory = WeakKeyDictionary()


def run_once(task, terminal, *, scanned=None, include_equipment=True):
    """Advance production until the host must wait or resolve a blocker."""
    memory = _manual_memory.setdefault(terminal, _ProductionMemory(terminal.account))
    memory.locked.clear()
    return ProductionSession(
        task,
        terminal,
        set() if scanned is None else scanned,
        include_equipment,
        _BuildingSession(task),
        memory,
    ).run()
