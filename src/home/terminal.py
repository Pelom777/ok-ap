"""按账号保存制作请求、实际库存和已确认开工的批次。"""

import json
import math
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Collection, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from heapq import merge
from threading import RLock
from typing import TYPE_CHECKING
from uuid import uuid4

from PySide6.QtCore import QLockFile

from src.core.user_data import HOME_TERMINAL_FILE
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES, SELLABLE_RECIPES, TERMINAL_RECIPES, output_ids
from src.data.home_recipes import FORGING_RECIPES_BY_ID, ForgingRecipe, HomeRecipe
from src.workshop.store import atomic_write

if TYPE_CHECKING:
    from src.core.base_game_task import BaseGameTask

MAX_QUANTITY = 99999
MAX_EQUIP_QUANTITY = 999
Inputs = Mapping[int, tuple[int, int]]
Confirm = Callable[[Collection[int]], None]
Consume = Callable[["BaseGameTask", Inputs, Confirm], None]
CONSUMERS: dict[str, Consume] = {}
_ACCOUNT_LOCKS = defaultdict(RLock)
_CURRENT = object()


@dataclass(frozen=True, slots=True)
class VirtualRecipe:
    ingredients: tuple[tuple[int, int], ...]
    consumer: str


class RevisionChanged(RuntimeError):
    """The caller must discard its observations and read a new snapshot."""


def _positive(n):
    return type(n) is int and n > 0


def _inventory_id(item):
    return type(item) is int and (item in BACKPACK_ITEMS or item in EQUIPMENT_TARGETS_BY_ID)


def validate_quantity(item, quantity, kiln=False):
    if not _positive(quantity) or type(kiln) is not bool:
        raise ValueError("Invalid quantity or kiln option")
    if type(item) is not int or (item <= 0 and item not in FOOD_PRIORITIES):
        raise ValueError("Invalid item ID")
    if item in EQUIPMENT_TARGETS_BY_ID:
        if quantity > MAX_EQUIP_QUANTITY or kiln:
            raise ValueError("Invalid equipment order")
    elif quantity > MAX_QUANTITY:
        raise ValueError("Invalid item quantity")


def validate_request(item, quantity, kiln=False, *, saved=False):
    if isinstance(item, VirtualRecipe):
        if (
            type(quantity) is not int
            or quantity != 1
            or type(kiln) is not bool
            or not isinstance(item.ingredients, tuple)
            or not item.ingredients
            or not isinstance(item.consumer, str)
            or not item.consumer.strip()
            or (not saved and not callable(CONSUMERS.get(item.consumer)))
        ):
            raise ValueError("Invalid virtual recipe or unknown consumer")
        for line in item.ingredients:
            if not isinstance(line, tuple) or len(line) != 2:
                raise ValueError("Invalid ingredient row")
            key, count = line
            if not _inventory_id(key) or not _positive(count):
                raise ValueError("Invalid ingredient")
    else:
        validate_quantity(item, quantity, kiln)
        if item not in TERMINAL_RECIPES and item not in EQUIPMENT_TARGETS_BY_ID:
            raise ValueError("Invalid home request")


def request_row(rid, item, quantity, *, owner=None, kiln=False):
    """Construct an unsaved request for a preview or a new ledger entry."""
    validate_request(item, quantity, kiln)
    row = {"id": rid, "quantity": quantity, "remaining": quantity, "kiln": kiln}
    if owner is not None:
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("Invalid owner")
        row["owner"] = owner
    if isinstance(item, VirtualRecipe):
        row["recipe"] = {"ingredients": item.ingredients, "consumer": item.consumer}
        item = f"virtual:preview:{rid}"
    row["item"] = item
    return row


def remaining_inputs(request) -> dict[int, tuple[int, int]]:
    used = set(request.get("consumed_slots", ()))
    return {i: tuple(row) for i, row in enumerate(request["recipe"]["ingredients"]) if i not in used}


def available_stock(snapshot) -> Counter[int]:
    return Counter({k: v["last_count"] - v["consumed"] for k, v in snapshot["stock"].items()})


def batch_outputs(batch) -> tuple[int, ...]:
    if "attempts" in batch:
        return tuple(p.item.item_id for p in FORGING_RECIPES_BY_ID[batch["recipe_id"]].possible_products)
    return output_ids(batch["item"])


def batch_remaining(batch) -> int:
    """Return unsettled output count (ordinary) or unsettled forging attempts (equipment)."""
    if "attempts" in batch:
        return batch["attempts"] - batch["received"]
    return batch["remaining"]


def allocate_batches(requests, batches):
    """Merge two creation-ordered streams. Surplus never crosses a later request's creation ID."""
    allocations = []
    outstanding = {}
    queues = defaultdict(deque)
    for row in merge(requests, batches, key=lambda r: r["id"]):
        item = row["item"]
        if item in EQUIPMENT_TARGETS_BY_ID or "attempts" in row:
            continue
        queue = queues[item]
        if "quantity" in row:
            outstanding[row["id"]] = row["remaining"]
            queue.append(row["id"])
            continue
        left = row["remaining"]
        while left and queue:
            rid = queue[0]
            count = min(left, outstanding[rid])
            allocations.append((row["id"], rid, count))
            outstanding[rid] -= count
            left -= count
            if not outstanding[rid]:
                queue.popleft()
    return allocations, outstanding


def _settle(snapshot, counts, collected_at):
    stock = snapshot["stock"]
    gained = Counter()
    for item, count in counts.items():
        if not _inventory_id(item):
            raise ValueError("Invalid stock item")
        if type(count) is not int or count < 0:
            raise ValueError("Invalid stock count")
        if old := stock.get(item):
            gained[item] = max(0, count - old["last_count"] + old["consumed"])
        stock[item] = {"last_count": count, "consumed": 0}

    requests = {r["id"]: r for r in snapshot["requests"]}
    batches = snapshot["batches"]
    by_batch = defaultdict(list)
    for bid, rid, n in allocate_batches(requests.values(), batches)[0]:
        by_batch[bid].append((rid, n))

    # Fix the FIFO assignment once, even if a later batch arrives first.
    def priority(b):
        return b["item"] in FOOD_PRIORITIES, b["eta_at"], b["id"]

    finished = set()
    for batch in sorted(batches, key=priority):
        bid = batch["id"]
        outputs = batch_outputs(batch)
        if "attempts" in batch:
            relevant = {batch["item"]}
            for r in requests.values():
                key = r["item"]
                if r["id"] >= bid or key not in outputs or not r["remaining"]:
                    continue
                relevant.add(key)
                n = min(gained[key], r["remaining"], batch["attempts"] - batch["received"])
                gained[key] -= n
                r["remaining"] -= n
                batch["received"] += n
            complete = batch["received"] == batch["attempts"]
        else:
            relevant = set(outputs)
            received = 0
            for key in outputs:
                n = min(gained[key], batch["remaining"])
                gained[key] -= n
                batch["remaining"] -= n
                received += n
            for rid, assigned in by_batch[bid]:
                n = min(assigned, received)
                requests[rid]["remaining"] -= n
                received -= n
            complete = not batch["remaining"]
        if complete or (batch["eta_at"] <= collected_at and relevant.issubset(counts)):
            finished.add(bid)
    # 只有实际入包才产生出售待办。取消请求和批次预计到期都不能触发出售。
    for row in requests.values():
        if not row["remaining"] and "sale" in row:
            snapshot.setdefault("sales", []).append({"id": row["id"], "item": row["item"], "sale": row["sale"]})
    snapshot["requests"] = [r for r in requests.values() if r["remaining"]]
    snapshot["batches"] = [b for b in batches if b["id"] not in finished]


def _consume(stock, costs):
    for key, count in costs.items():
        if (
            type(key) is not int
            or not _positive(count)
            or key not in stock
            or stock[key]["last_count"] - stock[key]["consumed"] < count
        ):
            raise ValueError(f"Unverified material cost: {key}")
        stock[key]["consumed"] += count


def _accounts():
    try:
        data = json.loads(HOME_TERMINAL_FILE.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Invalid home ledger")
    if "accounts" not in data and "version" in data:
        return {}  # The old single-account file is discarded in full.
    if not isinstance(data.get("accounts"), dict):
        raise ValueError("Invalid home accounts")
    return data["accounts"]


def _snapshot(accounts, account) -> dict:
    data = accounts.get(account, {"revision": 0, "requests": [], "stock": {}, "batches": []})
    try:
        data["stock"] = {int(k): v for k, v in data["stock"].items()}
        _validate(data)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid home ledger") from exc
    return data


def _validate_sale(item, policy):
    if type(item) is not int or item not in SELLABLE_RECIPES or policy not in ("always", "increased"):
        raise ValueError("Invalid home sale")


def _validate(data):
    revision = data["revision"]
    if type(revision) is not int or revision < 0:
        raise ValueError("Invalid revision")
    previous = 0
    for row in merge(data["requests"], data["batches"], key=lambda r: r["id"]):
        if not _positive(row["id"]) or not previous < row["id"] <= revision:
            raise ValueError("Invalid creation order")
        previous = row["id"]
    owners = set()
    virtual_ids = set()
    for sale in data.get("sales", ()):
        if not _positive(sale["id"]) or sale["id"] > revision:
            raise ValueError("Invalid completed request")
        _validate_sale(sale["item"], sale["sale"])
    for row in data["requests"]:
        item = row["item"]
        if "sale" in row:
            _validate_sale(item, row["sale"])
        if "owner" in row:
            owner = row["owner"]
            if not isinstance(owner, str) or not owner.strip() or owner in owners:
                raise ValueError("Invalid request owner")
            owners.add(owner)
        if "recipe" in row:
            if not isinstance(item, str) or not item.startswith("virtual:") or item in virtual_ids:
                raise ValueError("Invalid virtual item")
            virtual_ids.add(item)
            recipe = row["recipe"]
            lines = recipe["ingredients"] = tuple(tuple(line) for line in recipe["ingredients"])
            item = VirtualRecipe(**recipe)
            slots = row.get("consumed_slots", [])
            if (
                len(slots) >= len(lines)
                or len(set(slots)) != len(slots)
                or any(type(slot) is not int or not 0 <= slot < len(lines) for slot in slots)
            ):
                raise ValueError("Invalid consumed slots")
        validate_request(item, row["quantity"], row.get("kiln", False), saved=True)
        if not _positive(row["remaining"]) or row["remaining"] > row["quantity"]:
            raise ValueError("Invalid request balance")
    for key, entry in data["stock"].items():
        if (
            not _inventory_id(key)
            or type(entry["consumed"]) is not int
            or type(entry["last_count"]) is not int
            or not 0 <= entry["consumed"] <= entry["last_count"]
        ):
            raise ValueError("Invalid material balance")
    for batch in data["batches"]:
        if "attempts" in batch:
            recipe = FORGING_RECIPES_BY_ID[batch["recipe_id"]]
            if (
                not _positive(batch["attempts"])
                or batch["attempts"] > 4
                or type(batch["received"]) is not int
                or not 0 <= batch["received"] < batch["attempts"]
                or batch["item"] not in batch_outputs(batch)
                or "remaining" in batch
            ):
                raise ValueError("Invalid forging batch")
        else:
            recipe = TERMINAL_RECIPES[batch["item"]]
            if not _positive(batch["remaining"]):
                raise ValueError("Invalid batch balance")
        if batch["building"] not in recipe.buildings or not math.isfinite(batch["eta_at"]) or batch["eta_at"] <= 0:
            raise ValueError("Invalid batch building or time")


class HomeTerminal:
    def __init__(self, account: str):
        if not isinstance(account, str) or account.strip() != account:
            raise ValueError("Invalid home account")
        self._account = account
        self._lock = _ACCOUNT_LOCKS[account]

    @property
    def account(self):
        return self._account

    def read(self) -> dict:
        return _snapshot(_accounts(), self.account)

    @contextmanager
    def execution(self):
        """Read the final revision and serialize the action with writes, without locking the file."""
        with self._lock:
            yield self.read()["revision"]

    @contextmanager
    def _save(self, revision=_CURRENT):
        with self._lock:
            path = HOME_TERMINAL_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = QLockFile(str(path) + ".lock")
            if not lock.tryLock(3000):
                raise BlockingIOError(str(path))
            try:
                accounts = _accounts()
                data = _snapshot(accounts, self.account)
                current = data["revision"]
                if revision is not _CURRENT and (type(revision) is not int or revision != current):
                    raise RevisionChanged
                yield data
                if data["revision"] == current:
                    return
                accounts[self.account] = data
                atomic_write(path, json.dumps({"accounts": accounts}, ensure_ascii=False, allow_nan=False).encode())
            finally:
                lock.unlock()

    def add_request(
        self, item: int | VirtualRecipe, quantity: int, *, owner=None, kiln=False, sale=None, revision=_CURRENT
    ) -> int:
        with self._save(revision) as data:
            request = request_row(data["revision"] + 1, item, quantity, owner=owner, kiln=kiln)
            if sale is not None:
                _validate_sale(item, sale)
                request["sale"] = sale
            if owner is not None:
                for row in data["requests"]:
                    if row.get("owner") != owner:
                        continue
                    target = VirtualRecipe(**row["recipe"]) if "recipe" in row else row["item"]
                    if (target, row["quantity"], row.get("kiln", False), row.get("sale")) != (
                        item,
                        quantity,
                        kiln,
                        sale,
                    ):
                        raise ValueError("Conflicting home request owner")
                    return row["id"]
            return self._append_request(data, request)

    @staticmethod
    def _append_request(data, request):
        if "recipe" in request:
            request["item"] = f"virtual:{uuid4().hex}"
        data["requests"].append(request)
        data["revision"] += 1
        return data["revision"]

    def replace_virtual_request(self, revision, owner: str, recipe: VirtualRecipe | None, *, kiln=False):
        """在同一次写入中撤销原请求并登记新配方。已开工批次仍按实际收取量结算。"""
        if not owner or (recipe is not None and not isinstance(recipe, VirtualRecipe)):
            raise ValueError("Expected a named virtual request")
        with self._save(revision) as data:
            old = next((r for r in data["requests"] if r.get("owner") == owner), None)
            if old is not None:
                if "recipe" not in old:
                    raise ValueError("Conflicting home request owner")
                data["requests"].remove(old)
            if recipe is not None:
                request = request_row(revision + 1, recipe, 1, owner=owner, kiln=kiln)
                return self._append_request(data, request)
            if old is not None:
                data["revision"] += 1
            return None

    def finish_sales(self, revision, *, sold: Mapping[int, int] | None = None, completed=()):
        """只扣本单核实售出的数量。未涨价、空库存或周额度已满时也只检查一次。"""
        with self._save(revision) as data:
            if sold:
                _consume(data["stock"], sold)
            if completed:
                data["sales"] = [s for s in data["sales"] if s["id"] not in completed]
            data["revision"] += 1
            return data["revision"]

    def cancel_request(self, request_id):
        if not _positive(request_id):
            raise ValueError("Invalid request ID")
        with self._save() as data:
            for row in data["requests"]:
                if row["id"] == request_id:
                    data["requests"].remove(row)
                    data["revision"] += 1
                    return True
            return False

    def confirm_consumption(self, revision, request_id, slots: Inputs):
        with self._save(revision) as data:
            row = next((r for r in data["requests"] if r["id"] == request_id and "recipe" in r), None)
            if not _positive(request_id) or not row or not slots:
                raise ValueError("Invalid consumption")
            pending = remaining_inputs(row)
            costs = Counter()
            for i, line in slots.items():
                if type(i) is not int or pending.get(i) != line:
                    raise ValueError("Invalid consumption slot")
                costs[line[0]] += line[1]
            _consume(data["stock"], costs)
            if len(pending) == len(slots):
                data["requests"].remove(row)
            else:
                row.setdefault("consumed_slots", []).extend(slots)
            data["revision"] += 1
            return data["revision"]

    def apply_scan(self, revision, counts, collected_at):
        if not math.isfinite(collected_at) or collected_at < 0:
            raise ValueError("Invalid collection time")
        with self._save(revision) as data:
            _settle(data, counts, collected_at)
            data["revision"] += 1
            return data

    def confirm_start(self, revision, item, recipe, building, actual_runs, consumed, eta_at):
        if (
            type(item) is not int
            or not _positive(actual_runs)
            or not math.isfinite(eta_at)
            or eta_at <= 0
            or building not in recipe.buildings
        ):
            raise ValueError("Invalid production result")
        with self._save(revision) as data:
            data["revision"] += 1
            batch = {"id": data["revision"], "item": item, "building": str(building), "eta_at": eta_at}
            if isinstance(recipe, ForgingRecipe):
                batch.update(recipe_id=recipe.recipe_id, attempts=actual_runs, received=0)
                if item not in batch_outputs(batch) or actual_runs > 4:
                    raise ValueError("Invalid forging result")
            elif isinstance(recipe, HomeRecipe) and recipe == TERMINAL_RECIPES.get(item):
                batch["remaining"] = recipe.products[0].count * actual_runs
            else:
                raise ValueError("Invalid production recipe")
            _consume(data["stock"], consumed)
            data["batches"].append(batch)
            return batch["id"]
