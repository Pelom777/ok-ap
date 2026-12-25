"""耕作小屋选种。只根据一次库存快照规划，不依赖游戏或具体坐标。"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations

from src.data.home_orders import BACKPACK_ITEMS
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SLOT_COUNT, SeedKind, SeedStack


@dataclass(frozen=True, slots=True)
class AllGrades:
    kind: SeedKind


@dataclass(frozen=True, slots=True)
class MostAbundant:
    kind: SeedKind


@dataclass(frozen=True, slots=True)
class LeastProduct:
    """按种类比较常规产物总数，或传具体种子 ID 比较同星产物。"""

    candidates: tuple[SeedKind | int, ...]

    def __init__(self, candidates: Iterable[SeedKind | int]):
        choices = tuple(dict.fromkeys(candidates))
        if not choices:
            raise ValueError("At least one seed candidate is required")
        object.__setattr__(self, "candidates", choices)

    def groups(self) -> Iterable[tuple[int, ...]]:
        for candidate in self.candidates:
            if isinstance(candidate, SeedKind):
                ids = tuple(k for k in SEED_PRODUCTS if SEED_KINDS[k] is candidate)
            else:
                ids = (candidate,) if candidate in SEED_PRODUCTS else ()
            if not ids:
                raise ValueError(f"Seed has no single crop product: {candidate}")
            yield ids


type SeedTarget = int | AllGrades | MostAbundant | LeastProduct


def requested_products(targets: Iterable[SeedTarget]) -> set[int]:
    """合并所有选种条件需要的产物，与种子共用一次素材页扫描。"""
    return {
        SEED_PRODUCTS[key]
        for target in targets
        if isinstance(target, LeastProduct)
        for group in target.groups()
        for key in group
    }


@dataclass(frozen=True, slots=True)
class SeedPlan:
    """required 是按优先级展开的需求，slots 是存取和排序完成后的十二格物品 ID。"""

    required: tuple[int, ...]
    slots: tuple[int | None, ...]
    withdraw: tuple[int, ...]
    deposit: tuple[int, ...]
    refill: tuple[int, ...]
    refill_first: bool = False


def deposit_order(
    slots: tuple[int | None, ...], target: tuple[int | None, ...], items: Iterable[int]
) -> tuple[int, ...]:
    """给当前可用的整堆分配空格。沿错位链找到缺的种子，尽量让每条链独立成环。"""
    pending = dict.fromkeys(items)
    order = []
    for index, item in enumerate(slots):
        if len(order) == len(pending):
            break
        if item is not None:
            continue
        want = target[index]
        while want is not None and want in slots:
            want = target[slots.index(want)]
        order.append(want if want in pending else None)
    # 先保留能闭环的位置，再用本页剩余的种子填补，避免为了排序折返横栏。
    rest = iter(k for k in pending if k not in order)
    return tuple(k if k is not None else next(rest) for k in order)


def before_withdrawal(
    slots: tuple[int | None, ...], target: tuple[int | None, ...]
) -> tuple[tuple[int | None, ...], tuple[int, ...]]:
    """选择先交换的布局和延后下架的种子。延后项等新种子追加后与它互换，再从末尾移出。"""
    occupied = {i: k for i, k in enumerate(slots) if k is not None}
    keep = tuple(i for i, k in occupied.items() if k in target)
    if not keep or len(keep) == len(occupied) or list(occupied) != list(range(len(occupied))):
        return slots, ()

    def score(indices):
        # 对保留的格子建立「当前种子 → 目标种子」的部分置换。
        # 每个已闭合的环（含原位）省一次交换，未闭合的链可在上种时补齐。
        edges = {occupied[i]: target[j] for j, i in enumerate(indices) if i in keep}
        # 若空出的保留位置最终需要背包种子，必须额外交换一次才能把它从末尾换进来。
        from_bag = 0
        for j, i in enumerate(indices):
            if i not in keep:
                item = target[j]
                while item in edges:
                    item = edges[item]
                from_bag += item not in slots
        cycles = 0
        while edges:
            start = item = next(iter(edges))
            while item in edges:
                item = edges.pop(item)
            cycles += item == start
        deferred = len(indices) - len(keep)
        return cycles - max(deferred, from_bag), -deferred, sum(i in keep for i in indices)

    # 每个延后项多一次互换，但能避免后面的种子整体前移。预留一个追加位复用。
    limit = min(len(occupied), SLOT_COUNT - 1, sum(k is not None for k in target))
    best = max(
        (indices for n in range(len(keep), limit + 1) for indices in combinations(occupied, n)),
        key=score,
    )
    if best == keep:
        return slots, ()
    moving = [occupied[i] for i in keep if i not in best]
    partial = tuple(slots[i] if i in keep else None for i in best)
    missing = [k for k in target if k is not None and k not in slots]
    fill = deposit_order(partial, target, [*moving, *missing])
    result = list(slots)
    holes = [i for i in best if i not in keep]
    # 若链从保留区以外开始，优先把这颗在仓种子交换进来，剩余位置由新种子补。
    remaining = iter(k for k in moving if k not in fill)
    deferred = []
    for dest, key in zip(holes, fill, strict=True):
        if key not in moving:
            key = next(remaining, None)
        if key is None:
            deferred.append(occupied[dest])
            continue
        source = slots.index(key)
        result[source], result[dest] = result[dest], key
    return tuple(result), tuple(deferred)


@dataclass(frozen=True, slots=True)
class SeedStock:
    slots: tuple[SeedStack | None, ...]
    bag: tuple[SeedStack, ...]
    products: Mapping[int, int] = field(default_factory=dict)

    def __post_init__(self):
        if len(self.slots) != SLOT_COUNT:
            raise ValueError(f"Expected {SLOT_COUNT} seed slots")
        for group in (self.slots, self.bag):
            items = [s.item_id for s in group if s is not None]
            if len(set(items)) != len(items):
                raise ValueError("Duplicate seed stack in storage or backpack")

    @property
    def slot_ids(self) -> tuple[int | None, ...]:
        """按画面从左到右、从上到下保留全部格子，包括空位。"""
        return tuple(s.item_id if s else None for s in self.slots)

    @property
    def stored(self) -> tuple[int, ...]:
        return tuple(s.item_id for s in self.slots if s is not None)

    def _totals(self) -> Counter[int]:
        totals: Counter[int] = Counter()
        for stack in (*self.slots, *self.bag):
            if stack is not None:
                totals[stack.item_id] += stack.count
        return totals

    @staticmethod
    def _grades(kind: SeedKind, totals: Counter[int]) -> list[int]:
        return sorted((k for k in totals if SEED_KINDS[k] is kind), key=lambda k: BACKPACK_ITEMS[k].grade, reverse=True)

    def _product_count(self, keys: tuple[int, ...]) -> int:
        # 缺少扫描结果和确认库存为零是两种状态。
        try:
            return sum(self.products[SEED_PRODUCTS[k]] for k in keys)
        except KeyError as exc:
            raise ValueError(f"Product was not scanned: {exc.args[0]}") from None

    def _select(self, targets: Iterable[SeedTarget]) -> tuple[int, ...]:
        stored = self.stored
        totals = self._totals()

        def most(keys: Iterable[int]) -> int:
            return max(keys, key=lambda k: (totals[k], k in stored, BACKPACK_ITEMS[k].grade))

        required = []
        for target in targets:
            if isinstance(target, int):
                if target not in totals:
                    raise ValueError(f"Seed unavailable: {target}")
                required.append(target)
            elif isinstance(target, (AllGrades, MostAbundant)):
                candidates = self._grades(target.kind, totals)
                if not candidates:
                    raise ValueError(f"No seeds available for {target.kind}")
                if isinstance(target, AllGrades):
                    required.extend(candidates)
                else:
                    required.append(most(candidates))
            elif isinstance(target, LeastProduct):
                groups = [group for group in target.groups() if any(k in totals for k in group)]
                if not groups:
                    raise ValueError("None of the candidate seeds are available")
                chosen = min(groups, key=self._product_count)
                required.append(most(k for k in chosen if k in totals))
            else:
                raise TypeError(f"Unknown seed target: {target!r}")
        return tuple(dict.fromkeys(required))

    def least_product(self, candidates: Iterable[SeedKind | int]) -> int:
        """返回产物最少且有种子的候选 ID。产物相同时优先靠前的候选。"""
        (item,) = self._select([LeastProduct(candidates)])
        return item

    def daily_targets(self, ratios: Mapping[SeedKind, int]) -> tuple[int, ...]:
        """按全星产物总量除以比例选一种有种子的作物，同分时保留列表先后顺序。"""
        totals = self._totals()
        best = None
        chosen = []
        for kind, ratio in ratios.items():
            if not ratio:
                continue
            grades = self._grades(kind, totals)
            if not grades:
                continue
            group = tuple(k for k in SEED_PRODUCTS if SEED_KINDS[k] is kind)
            score = Fraction(self._product_count(group), ratio)
            if best is None or score < best:
                best, chosen = score, grades
        stored = self.stored
        chosen.sort(key=lambda k: (totals[k], k in stored, BACKPACK_ITEMS[k].grade), reverse=True)
        return tuple(chosen)

    def plan(self, targets: Iterable[SeedTarget], *, exact: bool = False) -> SeedPlan:
        """目标依次占据前几格。非精确模式按原顺序保留能放下的其他种子。"""
        stored = self.stored
        required = self._select(targets)
        if len(required) > SLOT_COUNT:
            raise ValueError(f"{len(required)} seeds require more than {SLOT_COUNT} slots")
        if not required:
            if exact:
                raise ValueError("An exact seed selection must not be empty")
            return SeedPlan((), self.slot_ids, (), (), ())

        extra = tuple(k for k in stored if k not in required)
        keep = 0 if exact else SLOT_COUNT - len(required)
        withdraw = tuple(reversed(extra[keep:]))
        final = required + extra[:keep]
        slots = final + (None,) * (SLOT_COUNT - len(final))
        bag = {s.item_id for s in self.bag}
        full = len(final) == SLOT_COUNT
        wanted = tuple(k for k in (final if full else required) if k in bag)
        missing = tuple(k for k in wanted if k not in stored)
        merges = tuple(k for k in wanted if k in stored)
        # 下架会把其他种子送回横栏。能在下架前安全一键存完时，不必再逐堆找卡。
        if bag.issubset(wanted) and len(stored) + len(missing) <= SLOT_COUNT:
            return SeedPlan(required, slots, withdraw, (), wanted, bool(withdraw and wanted))
        # 满仓的一键添加只合并已有种子。新种子整堆拖入，不再留一颗占位。
        if full:
            return SeedPlan(required, slots, withdraw, missing, merges)
        if len(stored) == SLOT_COUNT and merges and not bag.intersection(withdraw):
            return SeedPlan(required, slots, withdraw, missing, merges, True)
        return SeedPlan(required, slots, withdraw, wanted, ())
