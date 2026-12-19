"""Recipe and queue controls for one building."""

import re
from collections.abc import Callable, Generator
from dataclasses import dataclass
from itertools import chain

import cv2
from cv2.typing import MatLike
from ok import WaitFailedException

from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.home_orders import CRAFTS_BY_BUILDING
from src.data.home_recipes import HomeRecipe
from src.data.page import PageNotFoundError
from src.home.buildings import BuildingNavigator
from src.home.reading import HomeReadError, clean, item_name, ratio
from src.image.home_items import crop, reference_frame
from src.image.home_recipes import (
    RECIPE_GRID,
    active_recipe_tab,
    active_recipe_tab_index,
    find_recipe_cards,
    has_red_ingredient_count,
    matches_recipe_detail,
    material_choice_info,
    material_slot_selected,
    recipe_tab_pos,
    visible_recipe_tabs,
)
from src.image.stability import RegionSettle, hamming_distance, perceptual_hash, stability_sample
from src.interaction.cloud_game import CloudInteraction, cloud_scroll_budget

QUEUE_CAPACITY = 4
IDLE_SLOT_BOX = (0.105, 0.510, 0.165, 0.866)
QUALITY_SWITCH = (0.636, 0.483, 0.827, 0.546)
UPGRADE_CHANCE = (0.758, 0.348, 0.877, 0.409)
QUANTITY_ROW_Y = 0.762
PICKER_USE_POS: tuple[float, float] = (0.729, 0.694)
PICKER_CLOSE_POS: tuple[float, float] = (0.822, 0.264)
QUEUE_CLAIM_BOX = (0.210, 0.490, 0.248, 0.883)
QUEUE_SLOT_CENTERS = tuple(0.540 + index * 0.092 for index in range(QUEUE_CAPACITY))
MAX_RECIPE_SCROLLS = 18
SCROLL_AFTER_SLEEP = 0.0
SCROLL_SETTLE_SECONDS = 0.18
SCROLL_MIN_WAIT = 0.36
SCROLL_SETTLE_POLL = 0.05
SCROLL_SETTLE_MAX_RATIO = 0.02
SCROLL_BOUNCE_MIN_RATIO = 0.12
ALL_RECIPES_TAB = 201
RECIPE_TAB_LABELS = {
    301: "production",
    303: "decoration",
    1008: "merchandise",
    1009: "adventure",
    ALL_RECIPES_TAB: "all_recipes",
}


class RecipeNotFoundError(HomeReadError):
    """The requested recipe could not be located in the building."""


class InsufficientMaterials(RuntimeError):
    """The preview showed red counts before clicking Start."""


class BatchUnconfirmed(RuntimeError):
    """Start may have succeeded. Never repeat the click for this batch."""


@dataclass(frozen=True, slots=True)
class StartedBatch:
    slot: int
    quantity: int
    started: float


def count_idle_slots(task, frame: MatLike) -> int:
    """生产建筑和孵化桩共用左侧四格队列。"""
    return len(
        task.find_feature(
            FeatureList.home_production_idle,
            box=task.box_of_screen(*IDLE_SLOT_BOX),
            frame=frame,
            limit=QUEUE_CAPACITY,
        )
    )


def scroll_views(
    panel,
    region,
    scroll: Callable[[], None],
    limit: int,
    *,
    ticks: int = 0,
) -> Generator[MatLike, None, None]:
    """只交付静止后的新页面。观测到触边弹性回弹即确认边界，否则连续三次无位移判定边界。"""
    previous = None
    misses = pages = 0
    settle: RegionSettle | None = None
    timeout = 5 + limit * 2 + cloud_scroll_budget(panel.task, ticks, limit + 3)
    for frame in panel.task.loop(timeout, raise_if_time_out=False):
        if frame is None or not panel.on_building(frame):
            if settle is not None:
                settle.reset_baseline()
            continue
        view = crop(frame, *region)
        sample = stability_sample(view)
        bounced = False
        if settle is not None:
            if not settle.update(sample, panel.task.active_time()):
                panel.task.sleep(SCROLL_SETTLE_POLL)
                continue
            bounced = settle.bounced(sample)
            settle = None
        fingerprint = perceptual_hash(view)
        if previous is not None and hamming_distance(previous, fingerprint) <= 2:
            misses += 1
            if bounced or misses >= 3:
                return
        else:
            yield frame
            if pages >= limit:
                return
            pages += 1
            misses = 0
            previous = fingerprint
        scroll()
        settle = RegionSettle(
            sample,
            panel.task.active_time(),
            settle_seconds=SCROLL_SETTLE_SECONDS,
            min_wait=SCROLL_MIN_WAIT,
            max_settle_ratio=SCROLL_SETTLE_MAX_RATIO,
            min_bounce_ratio=SCROLL_BOUNCE_MIN_RATIO,
        )
    raise HomeReadError("Screenshot timed out while scrolling recipes")


def select_card(panel, frame, cards, selected):
    """同图标可能对应多个配方。按当前帧的置信度依次查找，每次点选后先核对详情。"""
    candidates = cards(frame)
    if not candidates:
        return None
    for index in range(len(candidates)):
        for current in panel.task.loop(2.5, raise_if_time_out=False):
            if current is None or not panel.on_building(current):
                continue
            if selected(current):
                return current
            options = cards(current)
            if index < len(options):
                panel.task.click_box(options[index], after_sleep=0.45)
    return None


def open_material_picker(panel, recipe, center):
    x, y = center
    for frame in panel.task.loop(5, raise_if_time_out=False):
        if frame is None:
            continue
        if material_choice_info(frame):
            return frame
        if panel.on_recipe(frame, recipe):
            panel.task.click(x / 1920, y / 1080, after_sleep=0.4)
    raise HomeReadError("Cannot open the material picker")


def apply_material_choice(panel, recipe, x=None, *, valid=None):
    """弹窗里只操作本帧核实的选项。x 为空时仅关闭，选中后才可点使用。"""
    closing = False
    for frame in panel.task.loop(6, raise_if_time_out=False):
        if frame is None:
            continue
        if material_choice_info(frame):
            if x is not None:
                if valid is not None and not valid(frame, x):
                    continue
                if not material_slot_selected(reference_frame(frame), x):
                    panel.task.click(x / 1920, 420 / 1080, after_sleep=0.35)
                    continue
            panel.task.click(*(PICKER_CLOSE_POS if x is None else PICKER_USE_POS), after_sleep=0.4)
            closing = True
        elif closing and panel.on_recipe(frame, recipe):
            return frame
    raise HomeReadError(f"Could not confirm material choice for {recipe.name}")


class ProductionPanel:
    def __init__(self, nav: BuildingNavigator, building: HomeBuilding):
        if building not in CRAFTS_BY_BUILDING:
            raise ValueError(f"Unsupported production building: {building}")
        self.nav = nav
        self.task = nav.task
        self.building = building

    def on_building(self, frame) -> bool:
        return self.nav.on_building(frame, self.building)

    def count_idle_slots(self, frame: MatLike | None) -> int | None:
        """统计空位模板的命中数，缺少画面时返回 None。"""
        if frame is None:
            return None
        return count_idle_slots(self.task, frame)

    def _require_building(self, frame):
        if not self.on_building(frame):
            raise HomeReadError("The production building changed")

    def read_queue(self, label):
        previous = None
        for frame in self.task.loop(5, raise_if_time_out=False):
            if frame is None or not self.on_building(frame):
                previous = None
                continue
            free = self.count_idle_slots(frame)
            if free is not None and free == previous:
                return frame, free
            previous = free
            self.task.sleep(0.1)
        raise HomeReadError(f"Could not verify {label}")

    def _words(self, frame, region):
        h, w = frame.shape[:2]
        return [
            (b.name, b.center()[0] / w, b.center()[1] / h) for b in self.task.ocr(*region, frame=frame, threshold=0.55)
        ]

    def _text(self, frame, region):
        words = sorted(self._words(frame, region), key=lambda word: word[1])
        return clean("".join(word for word, _, _ in words))

    def _production_match(self, key, text):
        original = clean(text).casefold()
        name = item_name(text).casefold()
        spellings = (original, name) if original != name else (name,)
        for match in self.task.lang.home_production.matchers_for_all_locales(key):
            if isinstance(match, re.Pattern):
                if any(match.fullmatch(spelling) for spelling in spellings):
                    return True
            elif name == item_name(match).casefold():
                return True
        return False

    def on_recipe(self, frame, recipe: HomeRecipe):
        return self.on_building(frame) and matches_recipe_detail(frame, recipe, self.building)

    def next_frame(self):
        frame = self.task.next_frame()
        if frame is None:
            raise HomeReadError("Screenshot timed out while reading home production")
        return frame

    def _scroll_views(self, region, scroll, limit, *, ticks: int = 0):
        """Yield the initial view and each changed view, including the last page."""
        return scroll_views(self, region, scroll, limit, ticks=ticks)

    def _select_visible_recipe(self, frame, recipe: HomeRecipe):
        return select_card(
            self,
            frame,
            lambda current: find_recipe_cards(current, recipe, self.building),
            lambda current: self.on_recipe(current, recipe),
        )

    def _search_recipe_panel(self, frame, recipe: HomeRecipe, *, selection_checked=False):
        if not selection_checked and self.on_recipe(frame, recipe):
            return frame
        if (selected := self._select_visible_recipe(frame, recipe)) is not None:
            return selected
        # Round the calibrated wheel steps down to keep the next row clear of the viewport edge.
        if self.building.compact_cards:
            page_scroll = -18  # Four rows of square cards.
        elif self.building.tabs:
            page_scroll = -16  # Four rows of wide cards below a tab bar.
        else:
            page_scroll = -21  # Five rows of wide cards.
        for _ in self._scroll_views(
            RECIPE_GRID,
            lambda: self.task.scroll_relative(0.46, 0.49, 90, after_sleep=SCROLL_AFTER_SLEEP),
            MAX_RECIPE_SCROLLS,
            ticks=90,
        ):
            pass
        views = self._scroll_views(
            RECIPE_GRID,
            lambda: self.task.scroll_relative(0.46, 0.49, page_scroll, after_sleep=SCROLL_AFTER_SLEEP),
            MAX_RECIPE_SCROLLS,
            ticks=page_scroll,
        )
        for current in views:
            if self.on_recipe(current, recipe):
                return current
            if (selected := self._select_visible_recipe(current, recipe)) is not None:
                return selected
        return None

    def _required_recipe_tab(self, recipe: HomeRecipe) -> int | None:
        if self.building in (HomeBuilding.WORKBENCH, HomeBuilding.WORKSHOP) and recipe.tab_id in self.building.tabs:
            return recipe.tab_id
        return None

    def open_recipe(self, frame, recipe: HomeRecipe):
        if self.on_recipe(frame, recipe):
            return frame

        # Workbench/workshop recipes target their own tab. Cooking can reuse
        # the current page before falling back to the all-recipes tab.
        required_tab = self._required_recipe_tab(recipe)
        if required_tab is None:
            selected = self._search_recipe_panel(frame, recipe, selection_checked=True)
            if selected is not None:
                return selected
            if (
                self.building in (HomeBuilding.COOKING_POT, HomeBuilding.COOKING_SHOP)
                and active_recipe_tab(frame, self.building) != ALL_RECIPES_TAB
            ):
                required_tab = ALL_RECIPES_TAB

        if required_tab is not None:
            for current in self.task.loop(6, raise_if_time_out=False):
                if current is None or not self.on_building(current):
                    continue
                tabs = visible_recipe_tabs(current, self.building)
                if tabs is None or required_tab not in tabs:
                    continue
                target = tabs.index(required_tab)
                active = active_recipe_tab_index(current, len(tabs))
                if active is None:
                    continue
                if active == target:
                    if (selected := self._search_recipe_panel(current, recipe)) is not None:
                        return selected
                    break
                self.task.click(*recipe_tab_pos(len(tabs), target), after_sleep=0.45)
            else:
                label = RECIPE_TAB_LABELS.get(required_tab, str(required_tab))
                raise RecipeNotFoundError(f"The required recipe tab could not be read: {label}")

        raise RecipeNotFoundError(f"Recipe details could not be verified: {recipe.name}")

    def _quality_control(self, frame):
        for label, x, y in self._words(frame, QUALITY_SWITCH):
            if self._production_match("prefer_high_quality", label):
                return "high", x, y
            if self._production_match("prefer_low_quality", label):
                return "low", x, y
        return None

    def _quantity(self, frame):
        value = self._text(frame, (0.730, 0.747, 0.797, 0.789))
        if value.isdecimal():
            return int(value)
        # A slim digit can touch the standard crop's top edge on cooking panels.
        value = self._text(frame, (0.730, 0.735, 0.798, 0.789))
        return int(value) if value.isdecimal() else None

    def no_upgrade_chance(self, frame):
        return self._production_match("no_upgrade_chance", self._text(frame, UPGRADE_CHANCE))

    def refresh_quality(self, recipe: HomeRecipe, target, *, force=False):
        # 手动改过原料时标签不会变化。需要刷新时先确认反向选项，再切回目标。
        priority = None
        for frame in self.task.loop(10, raise_if_time_out=False):
            if frame is None or not self.on_recipe(frame, recipe) or not (control := self._quality_control(frame)):
                continue
            if priority is None:
                priority = target
                if control[0] == target and (force or target == "high"):
                    priority = "low" if target == "high" else "high"
            if control[0] == priority:
                if priority == target:
                    return frame
                priority = target
            self.task.click(*control[1:], after_sleep=0.30)
        raise HomeReadError(f"Cannot verify {target} ingredient priority")

    has_red_ingredient_count = staticmethod(has_red_ingredient_count)

    def _cloud_quantity(self, verify, limit: int):
        """Keep focus off the cloud IME. The caller accounts for the actual batch size."""
        previous = None
        tried_max = False
        requested_max_from = None
        increased_from = None
        increments = 0
        for frame in self.task.loop(30, raise_if_time_out=False):
            if frame is None or not verify(frame):
                previous = None
                continue
            count = 0 if self.has_red_ingredient_count(frame) else self._quantity(frame)
            if count is None or count != previous:
                previous = count
                self.task.sleep(0.12)
                continue
            if count == 0 or count == limit:
                return frame, count
            if requested_max_from is not None and requested_max_from < count < limit:
                return frame, count
            requested_max_from = None
            if increased_from is not None and increased_from < count < limit:
                increments += 1
            increased_from = None
            # Accept a smaller confirmed batch if repeated steps are expensive.
            # The remaining quantity stays in the plan.
            if increments >= 8 and 1 < count < limit:
                return frame, count
            hold = 0.02
            if not tried_max and limit > 8:
                x = 0.858  # MAX
            elif count > limit and count - limit >= min(limit, 16):
                x = 0.657  # MIN
            elif count > limit:
                x = 0.678  # minus
            else:
                x = 0.835  # plus
                if limit - count > 12 and increments < 3:
                    hold = 0.85
            if self.task.click(x, QUANTITY_ROW_Y, down_time=hold, after_sleep=0.20) is not False:
                if x == 0.858:
                    tried_max = True
                    requested_max_from = count
                elif x == 0.835:
                    increased_from = count
            previous = None
        raise HomeReadError("Could not verify cloud production quantity")

    def _quantity_preview(self, verify, limit=None):
        """少输一位、失焦或吞回车都会留下旧值。每次重新聚焦并输入整个数量。"""
        if limit is not None and isinstance(self.task.executor.interaction, CloudInteraction):
            return self._cloud_quantity(verify, limit)
        previous = entered_from = None
        retry_at = 0.0
        for frame in self.task.loop(8, raise_if_time_out=False):
            if frame is None or not verify(frame):
                previous = None
                continue
            number = 0 if self.has_red_ingredient_count(frame) else self._quantity(frame)
            if number is None:
                previous = None
                continue
            if number == previous:
                if not number or limit is None or number == limit:
                    return frame, number
                # Only accept a game-imposed cap after a visible change. A
                # subsequence of the requested digits can also be a lost key.
                if entered_from is not None and number != entered_from and number < limit:
                    digits = iter(str(limit))
                    if not all(digit in digits for digit in str(number)):
                        return frame, number
            if limit is not None and number and number != limit and self.task.active_time() >= retry_at:
                entered_from = None
                if self.task.click(0.765, QUANTITY_ROW_Y) is not False:
                    typed = all(self.task.send_key(digit) is not False for digit in str(limit))
                    accepted = self.task.send_key("enter", after_sleep=0.4)
                    if typed and accepted is not False:
                        entered_from = number
                retry_at = self.task.active_time() + 0.6
                previous = None
            else:
                previous = number
                self.task.sleep(0.1)
        raise HomeReadError("Could not verify production quantity preview")

    def start_batch(
        self,
        recipe: HomeRecipe,
        requested: int,
        *,
        selection_ok: Callable[[MatLike], bool] | None = None,
        expected_free: int | None = None,
        before_start: Callable[[int], None] | None = None,
    ) -> StartedBatch:
        """先记一笔待核对，只有原预览和空位持续不变才允许重发。"""
        if requested <= 0:
            raise ValueError("Batch size must be positive")

        def verify(current):
            return self.on_recipe(current, recipe) and (selection_ok is None or selection_ok(current))

        frame, actual = self._quantity_preview(verify, limit=requested)
        if actual == 0:
            raise InsufficientMaterials(f"Insufficient ingredients for {recipe.name}")

        def same_preview(current):
            return verify(current) and not self.has_red_ingredient_count(current) and self._quantity(current) == actual

        free_before = None
        previous = None
        retry_at = 0.0
        changed = False
        slot = 0
        try:
            for current in chain((frame,), self.task.loop(8, raise_if_time_out=False)):
                if current is None:
                    previous = None
                    continue
                if free_before is None and current is not frame and not same_preview(current):
                    continue
                try:
                    self._require_building(current)
                    free = self.count_idle_slots(current)
                except HomeReadError:
                    changed |= free_before is not None
                    previous = None
                    continue
                if free is None:
                    previous = None
                    continue
                if free_before is None:
                    if free <= 0 or (expected_free is not None and free != expected_free):
                        raise HomeReadError("Production queue changed before confirming the batch")
                    slot = QUEUE_CAPACITY - free
                    if before_start:
                        before_start(actual)
                    free_before = free
                else:
                    stable = free == previous
                    previous = free
                    if free != free_before:
                        changed = True
                        if stable and free == free_before - 1 and self.slot_quantity(current, slot) == actual:
                            return StartedBatch(slot, actual, self.task.active_time())
                        self.task.sleep(0.1)
                        continue
                    if changed or not stable or self.task.active_time() < retry_at:
                        self.task.sleep(0.1)
                        continue
                    if not same_preview(current):
                        changed = True
                        continue
                self.task.click(0.820, 0.839)
                previous = None
                retry_at = self.task.active_time() + 2
            if free_before is None:
                raise HomeReadError("Could not verify the same production quantity with a free slot")
            raise BatchUnconfirmed(f"Could not confirm {recipe.name} in slot {slot + 1}")
        except (HomeReadError, PageNotFoundError, WaitFailedException, TimeoutError) as exc:
            if free_before is None:
                raise
            raise BatchUnconfirmed(f"Could not confirm {recipe.name} in slot {slot + 1}") from exc

    def slot_progress(self, frame, index: int):
        y = QUEUE_SLOT_CENTERS[index]
        return ratio(self._text(frame, (0.150, y - 0.016, 0.208, y + 0.018)))

    def slot_quantity(self, frame, index):
        y = QUEUE_SLOT_CENTERS[index]
        region = (0.150, y - 0.016, 0.208, y + 0.018)
        number = ratio(self._text(frame, region))
        if number is None:
            count = crop(frame, region[0], region[1], 0.196, region[3])
            count = cv2.resize(count, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            text = self._text(count, (0, 0, 1, 1))
            number = ratio(text)
            # A completed batch can display the same number on both sides of the slash.
            if (
                number is None
                and (repeated := re.fullmatch(r"([1-9]\d{0,4})1\1", text))
                and self.task.find_one(
                    FeatureList.home_hatch_collect,
                    box=self.task.box_of_screen(QUEUE_CLAIM_BOX[0], y - 0.05, QUEUE_CLAIM_BOX[2], y + 0.04),
                    frame=frame,
                )
            ):
                number = repeated[1], int(repeated[1])
        if number is not None and number[0].isdecimal() and int(number[0]) <= number[1]:
            return number[1]
        return None
