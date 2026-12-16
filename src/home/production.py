"""Recipe and queue controls for one building."""

import re
from collections.abc import Callable, Generator
from dataclasses import dataclass

import cv2
from cv2.typing import MatLike
from ok import WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.home_orders import CRAFTS_BY_BUILDING
from src.data.home_recipes import HomeRecipe
from src.data.page import PageNotFoundError
from src.home.buildings import BuildingNavigator
from src.home.reading import HomeReadError, clean, item_name, ratio
from src.image.home_items import crop
from src.image.home_recipes import RECIPE_GRID, find_recipe_cards, has_red_ingredient_count, matches_recipe_detail
from src.image.stability import hamming_distance, perceptual_hash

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
RECIPE_TABS = {1008: "merchandise", 1009: "adventure"}
RECIPE_TAB_BOX = (0.245, 0.143, 0.627, 0.190)
RECIPE_TAB_FEATURES = {
    "merchandise": [
        FeatureList.home_recipe_tab_merchandise,
        FeatureList.home_recipe_tab_merchandise_active,
    ],
    "adventure": [
        FeatureList.home_recipe_tab_adventure,
        FeatureList.home_recipe_tab_adventure_active,
    ],
    "all_recipes": [
        FeatureList.home_recipe_tab_all,
        FeatureList.home_recipe_tab_all_active,
        FeatureList.pot_category_all_activated,
    ],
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


def wait_view(
    task: BaseGameTask,
    check: Callable[[MatLike], object],
    label: str,
    timeout: float = 5.0,
) -> MatLike:
    """Poll frames on ``task`` until ``check(frame)`` returns truthy, preserving the last read error."""
    reason: Exception | None = None
    for frame in task.loop(timeout, raise_if_time_out=False):
        if frame is None:
            continue
        try:
            if check(frame):
                return frame
        except HomeReadError as exc:
            reason = exc
        task.sleep(0.10)
    raise HomeReadError(f"Timed out waiting for {label}") from reason


def scroll_views(
    next_frame: Callable[[], MatLike],
    region: tuple[float, float, float, float],
    scroll: Callable[[], None],
    limit: int,
) -> Generator[MatLike, None, None]:
    """Yield the initial view and each perceptually changed view, stopping at the scroll boundary."""
    previous: int | None = None
    for index in range(limit + 1):
        frame = next_frame()
        fingerprint = perceptual_hash(crop(frame, *region))
        if previous is not None and hamming_distance(previous, fingerprint) <= 2:
            return
        yield frame
        previous = fingerprint
        if index < limit:
            scroll()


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

    def wait_queue(self, label, accept=None):
        previous = None

        def read(frame):
            nonlocal previous
            self._require_building(frame)
            free = self.count_idle_slots(frame)
            assert free is not None
            stable = free == previous
            previous = free
            return stable and (accept is None or accept(frame, free))

        frame = self.wait_view(read, label)
        assert previous is not None
        return frame, previous

    def _words(self, frame, region):
        h, w = frame.shape[:2]
        return [
            (b.name, b.center()[0] / w, b.center()[1] / h) for b in self.task.ocr(*region, frame=frame, threshold=0.55)
        ]

    def _text(self, frame, region):
        words = sorted(self._words(frame, region), key=lambda word: word[1])
        return clean("".join(word for word, _, _ in words))

    def wait_view(self, check, label, timeout=5):
        return wait_view(self.task, check, label, timeout)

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

    def _scroll_views(self, region, scroll, limit):
        """Yield the initial view and each changed view, including the last page."""
        return scroll_views(self.next_frame, region, scroll, limit)

    def _select_visible_recipe(self, frame, recipe: HomeRecipe):
        for card in find_recipe_cards(frame, recipe, self.building):
            self.task.click_box(card, after_sleep=0)
            try:
                return self.wait_view(lambda current: self.on_recipe(current, recipe), recipe.name, 1.5)
            except HomeReadError:
                continue
        return None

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
            lambda: self.task.scroll_relative(0.46, 0.49, 90, after_sleep=0.35),
            MAX_RECIPE_SCROLLS,
        ):
            pass
        views = self._scroll_views(
            RECIPE_GRID,
            lambda: self.task.scroll_relative(0.46, 0.49, page_scroll, after_sleep=0.30),
            MAX_RECIPE_SCROLLS,
        )
        for current in views:
            if self.on_recipe(current, recipe):
                return current
            if (selected := self._select_visible_recipe(current, recipe)) is not None:
                return selected
        return None

    def open_recipe(self, frame, recipe: HomeRecipe):
        if self.on_recipe(frame, recipe):
            return frame

        # Workbench recipes target their own tab. Cooking can reuse the
        # current page before falling back to the all-recipes tab.
        required_tab = RECIPE_TABS.get(recipe.tab_id) if self.building.has_recipe_tabs else None
        if required_tab is None:
            selected = self._search_recipe_panel(frame, recipe, selection_checked=True)
            if selected is not None:
                return selected
            if self.building in (HomeBuilding.COOKING_POT, HomeBuilding.COOKING_SHOP):
                required_tab = "all_recipes"

        if required_tab is not None:
            hit = self.task.find_one(
                RECIPE_TAB_FEATURES[required_tab], box=self.task.box_of_screen(*RECIPE_TAB_BOX), frame=frame
            )
            if hit is None:
                raise RecipeNotFoundError(f"The required recipe tab could not be read: {required_tab}")
            height, width = frame.shape[:2]
            x, y = hit.center()
            self.task.click(x / width, y / height, after_sleep=0.45)
            if (selected := self._search_recipe_panel(self.next_frame(), recipe)) is not None:
                return selected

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
        control = None

        def at_priority(frame, priority=None):
            nonlocal control
            if not self.on_recipe(frame, recipe):
                return False
            found = self._quality_control(frame)
            if found is None or (priority is not None and found[0] != priority):
                return False
            control = found
            return True

        frame = self.wait_view(at_priority, "ingredient quality control")
        assert control is not None
        if control[0] == target:
            if target == "low" and not force:
                return frame
            # Manually changing a slot leaves the old priority label visible.
            priorities = ("low" if target == "high" else "high", target)
        else:
            priorities = (target,)
        for priority in priorities:
            self.task.click(*control[1:], after_sleep=0.30)
            frame = self.wait_view(
                lambda frame, expected=priority: at_priority(frame, expected), f"{priority} ingredient quality priority"
            )
        return frame

    has_red_ingredient_count = staticmethod(has_red_ingredient_count)

    def _wait_quantity_preview(self, verify, limit=None):
        previous = None

        def settled(frame):
            nonlocal previous
            number = None
            if verify(frame):
                number = 0 if self.has_red_ingredient_count(frame) else (self._quantity(frame) or None)
            if number is not None and limit is not None and number > limit:
                number = None
            unchanged = number is not None and number == previous
            previous = number
            return unchanged

        frame = self.wait_view(settled, "production quantity preview")
        assert previous is not None
        return frame, previous

    def _preview_batch(self, requested, verify):
        if requested <= 0:
            raise ValueError("Batch size must be positive")
        self.task.click(0.765, QUANTITY_ROW_Y)
        for digit in str(requested):
            self.task.send_key(digit)
        self.task.send_key("enter", after_sleep=0.4)
        return self._wait_quantity_preview(verify, limit=requested)

    def start_batch(
        self,
        recipe: HomeRecipe,
        requested: int,
        *,
        selection_ok: Callable[[MatLike], bool] | None = None,
        expected_free: int | None = None,
        before_start: Callable[[int], None] | None = None,
    ) -> StartedBatch:
        """Confirm exactly one new slot. Only pre-click readings may be retried."""

        def verify(current):
            return self.on_recipe(current, recipe) and (selection_ok is None or selection_ok(current))

        frame, actual = self._preview_batch(requested, verify)
        if actual == 0:
            raise InsufficientMaterials(f"Insufficient ingredients for {recipe.name}")

        free_before = 0

        def ready(current):
            nonlocal free_before
            count = self.count_idle_slots(current)
            if count is None:
                raise HomeReadError("Screenshot timed out while reading production queue slots")
            free_before = count
            return count > 0 and (expected_free is None or count == expected_free)

        try:
            has_space = ready(frame)
        except HomeReadError:
            self.wait_view(
                lambda current: (
                    verify(current)
                    and self._quantity(current) == actual
                    and not self.has_red_ingredient_count(current)
                    and ready(current)
                ),
                "the same production quantity with a free slot",
            )
        else:
            if not has_space:
                raise HomeReadError("Production queue changed before confirming the batch")

        slot = QUEUE_CAPACITY - free_before
        if before_start:
            before_start(actual)
        try:
            self.task.click(0.820, 0.839)
            self.wait_queue(
                "new production slot",
                lambda current, free: free == free_before - 1 and self.slot_quantity(current, slot) == actual,
            )
        except (HomeReadError, PageNotFoundError, WaitFailedException, TimeoutError) as exc:
            raise BatchUnconfirmed(f"Could not confirm {recipe.name} in slot {slot + 1}") from exc
        return StartedBatch(slot, actual, self.task.active_time())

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
