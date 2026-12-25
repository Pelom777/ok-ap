"""耕作小屋的仓库导航、盘点、存取与种植顺序调整。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping

from ok import TaskDisabledException, WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList as F
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SeedKind, SeedStack
from src.data.page import page_home
from src.home.inventory import HomeInventory
from src.home.reading import HomeReadError, recognize
from src.home.seed_plan import (
    AllGrades,
    LeastProduct,
    MostAbundant,
    SeedStock,
    SeedTarget,
    before_withdrawal,
    deposit_order,
    requested_products,
)
from src.image import home_farm_hut as hut
from src.image.home_items import reference_frame
from src.image.stability import RegionSettle


def _read_slots(task, image) -> tuple[SeedStack | None, ...] | None:
    items = hut.slot_items(image)
    if items is None:
        return None
    strips = [hut.slot_number(image, i) for i, item in enumerate(items) if item is not None]
    texts = recognize(task, strips)
    if len(texts) != len(strips) or not all(s.isdecimal() and int(s) > 0 for s in texts):
        return None
    numbers = iter(map(int, texts))
    return tuple(SeedStack(item, next(numbers)) if item is not None else None for item in items)


def _matches(image, index: int, item: int | None) -> bool:
    return hut.empty_slot(image, index) if item is None else hut.slot_seed(image, index) == item


class FarmHut:
    """先完成一次盘点和规划，再按计划操作，不在任务或账号间保留库存。"""

    def __init__(self, task: BaseGameTask):
        self.task = task

    def _enter_home(self) -> None:
        if not self.task.ui_ensure(page_home):
            raise TaskDisabledException()

    def _frames(self, timeout: float, error: Exception, *, navigate: bool = False) -> Iterator:
        """家园中枢 → 耕作小屋 → 种子仓库。到达后失去来源时不再点击外层入口。"""
        task = self.task
        next_input = 0.0
        for frame in task.loop(timeout, raise_if_time_out=error):
            if frame is None or task.is_loading_screen(frame):
                yield None
                continue
            if task.find_one(F.home_seed_storage, frame=frame):
                navigate = False
                yield frame
                continue
            if navigate and task.active_time() >= next_input:
                button = task.find_one(F.home_seed_manage, frame=frame) or task.find_one(F.home_farm_hut, frame=frame)
                if button:
                    task.click_box(button, after_sleep=0)
                    next_input = task.active_time() + 0.5
            yield None

    def add_all(self) -> None:
        """家园每日原有的一键添加，保持游戏默认的选种顺序。"""
        self._enter_home()
        stable_since = None
        for frame in self._frames(25, WaitFailedException("Could not verify seed storage"), navigate=True):
            if frame is None:
                stable_since = None
                continue
            enabled, full, reserve = hut.storage_state(frame)
            if full or not reserve:
                now = self.task.active_time()
                if stable_since is None:
                    stable_since = now
                elif now - stable_since >= (3 if enabled else 1):
                    return
            else:
                stable_since = None
            if enabled:
                self.task.click(0.884, 0.896, after_sleep=0.6)

    def _open(self) -> None:
        frame = self.task.next_frame()
        if (
            frame is not None
            and not self.task.is_loading_screen(frame)
            and (
                self.task.find_one(F.home_seed_storage, frame=frame)
                or self.task.find_one(F.home_seed_manage, frame=frame)
            )
        ):
            return
        self._enter_home()

    def read_slots(self) -> tuple[SeedStack | None, ...]:
        """入仓时等画面停稳，再对十二格批量识别一次。"""
        self._open()
        settle = None
        for frame in self._frames(12, HomeReadError("Could not read seed slots"), navigate=True):
            if frame is None:
                settle = None
                continue
            image = reference_frame(frame)
            sample = image[380:690:5, 480:1440:5]
            now = self.task.active_time()
            if settle is None:
                settle = RegionSettle(sample, now, settle_seconds=0.08, min_wait=0)
            if settle.update(sample, now) and (slots := _read_slots(self.task, image)) is not None:
                return slots
        raise HomeReadError("Missing seed storage")

    def read(self, *, products: Iterable[int] = SEED_PRODUCTS.values()) -> SeedStock:
        """背包素材页只扫一遍，种子和待比较的产物一起读取。"""
        products = set(products)
        counts = HomeInventory(self.task).scan(SEED_KINDS.keys() | products)
        bag = tuple(SeedStack(k, n) for k, n in counts.items() if k in SEED_KINDS and n > 0)
        return SeedStock(self.read_slots(), bag, {k: counts.get(k, 0) for k in products})

    def ensure_all(self, kind: SeedKind) -> SeedStock:
        """存入这种种子现有的所有星级，包含已在仓库的同星余量。"""
        return self.ensure([AllGrades(kind)])

    def adjust_daily(self, ratios: Mapping[SeedKind, int]) -> None:
        candidates = {kind: ratio for kind, ratio in ratios.items() if ratio > 0}
        if not candidates:
            return
        products = requested_products([LeastProduct(candidates)])
        stock = self.read(products=products)
        if targets := stock.daily_targets(candidates):
            self.ensure(targets, exact=True, stock=stock)

    def ensure_most(self, kind: SeedKind) -> SeedStock:
        """按仓库和背包合计，存入这种种子数量最多的一档。"""
        return self.ensure([MostAbundant(kind)])

    def ensure_least_product(self, candidates: Iterable[SeedKind | int]) -> SeedStock:
        """按产物库存挑选一项，种类候选取该种子数量最多的星级。"""
        return self.ensure([LeastProduct(candidates)])

    def ensure(
        self, targets: Iterable[SeedTarget], *, exact: bool = False, stock: SeedStock | None = None
    ) -> SeedStock:
        """按传入顺序安排前几格，exact 模式清空其余格。传入刚读取的快照时不再打开背包。"""
        targets = tuple(targets)
        if stock is None:
            stock = self.read(products=requested_products(targets))
        plan = stock.plan(targets, exact=exact)
        if stock.slot_ids == plan.slots and not plan.deposit and not plan.refill:
            return stock
        slots = list(stock.slot_ids)
        stored = {s.item_id: s.count for s in stock.slots if s}
        bag = Counter({s.item_id: s.count for s in stock.bag})

        def refill():
            slots[:] = self._refill(slots, stored, {k: bag[k] for k in plan.refill})
            for key in plan.refill:
                stored[key] = stored.get(key, 0) + bag.pop(key)

        def withdraw(key: int):
            index = slots.index(key)
            slots.pop(index)
            slots.append(None)
            self._withdraw(index, key, slots[index])
            bag[key] += stored.pop(key)

        if plan.refill_first:
            refill()
        prepared, deferred = before_withdrawal(tuple(slots), plan.slots)
        if prepared != tuple(slots):
            slots[:] = self._order_slots(prepared)
        for key in sorted(set(plan.withdraw) - set(deferred), key=slots.index, reverse=True):
            withdraw(key)

        delayed = iter(deferred)
        for card in self._find_cards(plan.deposit, slots, plan.slots):
            key = card.item_id
            new = key not in stored
            index = slots.index(None) if new else slots.index(key)
            count = bag[key]
            total = stored.get(key, 0) + count
            self._deposit(card, index, count, total)
            slots[index] = key
            stored[key] = total
            del bag[key]
            if new and (old := next(delayed, None)) is not None:
                swapped = slots.copy()
                swapped[slots.index(old)], swapped[index] = key, old
                slots[:] = self._order_slots(tuple(swapped))
                withdraw(old)

        if plan.refill and not plan.refill_first:
            refill()

        # 横栏顺序和一键添加的落位都可能与种植顺序不同。
        ordered = self._order_slots(plan.slots)
        return SeedStock(
            tuple(SeedStack(k, stored[k]) if k is not None else None for k in ordered),
            tuple(SeedStack(k, n) for k, n in bag.items()),
            stock.products,
        )

    def _order_slots(self, target: tuple[int | None, ...]) -> tuple[int | None, ...]:
        """每次互换将一颗种子归位，长度为 n 的置换环只需 n-1 次。拖后重读全部格子。"""
        expected = Counter(target)
        previous = None
        stable_since = next_drag = 0.0
        for frame in self._frames(40, HomeReadError(f"Could not verify seed order {target}")):
            current = hut.slot_items(reference_frame(frame)) if frame is not None else None
            if current is None or Counter(current) != expected:
                previous = None
                continue
            now = self.task.active_time()
            if current != previous:
                previous, stable_since = current, now
                continue
            if now - stable_since < 0.1:
                continue
            if current == target:
                return current
            if now < next_drag:
                continue
            dest = next(i for i, key in enumerate(target) if key is not None and current[i] != key)
            source = current.index(target[dest])
            x1, y1 = hut.SLOTS[source]
            x2, y2 = hut.SLOTS[dest]
            self.task.long_press_drag((x1 / 1920, y1 / 1080), (x2 / 1920, y2 / 1080))
            previous = None
            next_drag = self.task.active_time() + 0.6
        raise HomeReadError("Missing seed order result")

    def _withdraw(self, index: int, item: int, following: int | None) -> None:
        """只检查原格。移出后必须看到下一堆前移，或出现明确的空格。"""
        next_click = 0.0
        x, y = hut.SLOTS[index]
        for frame in self._frames(6, HomeReadError(f"Could not withdraw seed {item}")):
            if frame is None:
                continue
            image = reference_frame(frame)
            if _matches(image, index, following):
                return
            if self.task.active_time() >= next_click and hut.slot_seed(image, index) == item:
                self.task.click((x - 47) / 1920, (y - 38) / 1080)
                next_click = self.task.active_time() + 0.5

    def _find_cards(
        self, items: tuple[int, ...], slots: list[int | None], target: tuple[int | None, ...]
    ) -> Iterator[hut.SeedCard]:
        """横栏只向右走。每次停稳后按当前图标找待存项，不读卡片数量。"""
        pending = set(items)
        if not pending:
            return
        settle = None
        previous: tuple[hut.SeedCard, ...] = ()
        deposited = set()
        error = HomeReadError(f"Could not locate seed cards {items}")
        for frame in self._frames(30 + 8 * len(pending), error):
            if frame is None:
                if settle:
                    settle.reset_baseline()
                continue
            image = reference_frame(frame)
            sample = image[898:1035:4, 280:1605:4]
            now = self.task.active_time()
            # 减号生效和横栏重新排版不在同一帧，等卡片停稳才匹配图标。
            if settle is None:
                settle = RegionSettle(sample, now, settle_seconds=0.08, min_wait=0)
            if not settle.update(sample, now):
                continue
            # 仓库数字可能比横栏前移先更新。上一堆还在横栏时不能按旧坐标拖下一堆。
            cards = hut.bag_cards(image)
            if not cards or any(c.item_id in deposited or c.selected(image) for c in cards):
                settle.reset_baseline()
                continue
            matches = {c.item_id: c for c in cards if c.item_id in pending}
            if matches:
                layout = tuple(k if k in target else None for k in slots)
                new = deposit_order(layout, target, (k for k in matches if k not in slots))
                key = new[0] if new else next(iter(matches))
                yield matches[key]
                deposited.add(key)
                pending.remove(key)
                if not pending:
                    return
                # 取下一张新帧核对滚动落点，不能在存入前的画面上滚动。
                settle = None
                previous = ()
                continue
            if hut.bag_end(image, cards) and (cards[-1].x < hut.LAST_X - 1 or cards == previous):
                raise HomeReadError(f"Seeds missing from storage bar: {sorted(pending)}")
            previous = cards
            middle = cards[len(cards) // 2]
            if not middle.matches(image):
                continue
            # 实机每格滚轮约移动 34 像素。保留至少一张完整卡的重叠，吞滚轮时原方向补发。
            self.task.scroll_relative(middle.x / 1920, hut.CARD_Y / 1080, -30)
            settle = RegionSettle(sample, self.task.active_time(), settle_seconds=0.08, min_wait=0.35)

    def _deposit(self, card: hut.SeedCard, index: int, count: int, total: int) -> None:
        """横栏长按拖入总是整堆合并或填首个空位。以目标格的种子和总数确认。"""
        item = card.item_id
        before = total - count
        x, y = hut.SLOTS[index]
        retry_at = 0.0
        changed = False
        for frame in self._frames(8, HomeReadError(f"Could not deposit seed {item}")):
            if frame is None:
                continue
            image = reference_frame(frame)
            now = self.task.active_time()
            if card.selected(image):
                # 拖动中途丢失时可能只打开了数量面板。关闭后重新取帧，绝不确认默认数量。
                if now >= retry_at and card.matches(image) and card.deposit_panel(image):
                    self.task.click(0.5, 0.32)
                    retry_at = self.task.active_time() + 0.6
                continue
            if hut.slot_seed(image, index) == item:
                counts = recognize(self.task, [hut.slot_number(image, index)])
                if counts == [str(total)]:
                    return
                if before and (not counts or not counts[0].isdecimal()):
                    continue
                if not before or counts != [str(before)]:
                    changed = True
                    continue
            elif before or not hut.empty_slot(image, index):
                continue
            if changed or now < retry_at:
                continue
            if not card.matches(image):
                # 每次整堆拖走后横栏会前移，只在当前视口重新定位。
                relocated = card.relocate(image)
                if relocated is None or relocated.selected(image):
                    continue
                card = relocated
            self.task.long_press_drag((card.x / 1920, hut.CARD_Y / 1080), (x / 1920, y / 1080))
            retry_at = self.task.active_time() + 0.6

    def _refill(
        self, slots: list[int | None], stored: dict[int, int], amounts: dict[int, int]
    ) -> tuple[int | None, ...]:
        """按实际落位核对一键添加，允许留空。任一堆发生变化后只核验，不再重发。"""
        before = tuple(slots)
        expected = stored.keys() | amounts.keys()
        retry_at = 0.0
        changed = False
        for frame in self._frames(8, HomeReadError("Could not verify automatic seed refill")):
            if frame is None:
                continue
            image = reference_frame(frame)
            current = hut.slot_items(image)
            if current is None:
                continue
            if current != before:
                changed = True
            entries = [(i, k) for i, k in enumerate(current) if k in amounts]
            counts = recognize(self.task, [hut.slot_number(image, i) for i, _ in entries])
            if set(current) - {None} == expected and counts == [str(stored.get(k, 0) + amounts[k]) for _, k in entries]:
                return current
            if changed or len(counts) != len(entries) or not all(s.isdecimal() for s in counts):
                continue
            if counts != [str(stored[k]) for _, k in entries]:
                changed = True
                continue
            if self.task.active_time() >= retry_at and hut.add_enabled(image):
                self.task.click(0.884, 0.896)
                retry_at = self.task.active_time() + 0.6
        raise HomeReadError("Missing seed refill result")
