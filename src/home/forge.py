"""Single-building forge panel controls for HomeBuilding.FORGE."""

from collections.abc import Callable, Collection, Generator, Mapping
from itertools import chain

from cv2.typing import MatLike
from ok import WaitFailedException
from ok.feature.Box import Box

from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.home_forging import difficulty_slot_index, forge_ui_slots
from src.data.home_recipes import ForgingRecipe
from src.data.page import PageNotFoundError
from src.home.buildings import BuildingNavigator
from src.home.production import (
    QUEUE_CAPACITY,
    SCROLL_AFTER_SLEEP,
    InsufficientMaterials,
    RecipeNotFoundError,
    StartedBatch,
    apply_material_choice,
    open_material_picker,
    scroll_views,
    select_card,
)
from src.home.reading import HomeReadError, recognize
from src.image.home_forge import (
    FORGE_CARD_GRID,
    FORGE_IDLE_SLOT_BOX,
    FORGE_INGREDIENT_PLACEMENTS,
    FORGE_QUANTITY_BOX,
    FORGE_QUEUE_CLAIM_BOX,
    active_difficulty_index,
    find_forge_set_cards,
    forge_quantity_controls_visible,
    forge_slot_has_red_count,
    forge_targeting_unset,
    has_forge_red_ingredient_count,
    matches_forge_recipe_detail,
    matches_forge_set_any_tier,
    picker_option_columns,
    picker_option_has_red_count,
    selected_forge_option,
)
from src.image.home_items import crop, reference_frame
from src.image.home_recipes import material_slot_selected

FORGE_SCROLL_POS: tuple[float, float] = (0.322, 0.500)
FORGE_SCROLL_TOP_TICKS = 200
FORGE_SCROLL_ROW_TICKS = -55
MAX_FORGE_SCROLLS = 8

FORGE_MIN_POS: tuple[float, float] = (0.5231, 0.9044)
FORGE_MINUS_POS: tuple[float, float] = (0.5446, 0.9044)
FORGE_PLUS_POS: tuple[float, float] = (0.6825, 0.9043)
FORGE_MAX_POS: tuple[float, float] = (0.7040, 0.9043)
FORGE_START_POS: tuple[float, float] = (0.8859, 0.9009)


class ForgeRecipeLockedError(HomeReadError):
    """The selected equipment set or difficulty tier is locked (Start button replaced by Go to Commission)."""


class ForgeTargetingOccupiedError(HomeReadError):
    """The targeting blueprint slot is occupied; refuse to spend Weaving Patterns automatically."""


def planned_slot_targets(recipe: ForgingRecipe, preferred_items: Collection[int]) -> dict[int, int]:
    """Map each multi-choice UI slot index to the planner-chosen option index."""
    if not preferred_items:
        return {}
    targets: dict[int, int] = {}
    for index, slot in enumerate(forge_ui_slots(recipe)):
        if len(slot.options) < 2:
            continue
        target_idx = next((i for i, opt in enumerate(slot.options) if opt.item.item_id in preferred_items), None)
        if target_idx is not None:
            targets[index] = target_idx
    return targets


class ForgePanel:
    """Single-building controls for the equipment forge without inventory or scheduling policy."""

    SETTLE_FRAMES = 3
    SETTLE_INTERVAL = 0.14

    def __init__(self, nav: BuildingNavigator) -> None:
        self.nav = nav
        self.task = nav.task
        self.building = HomeBuilding.FORGE

    def on_building(self, frame: MatLike | None) -> bool:
        return frame is not None and self.nav.on_building(frame, self.building)

    def on_set(self, frame: MatLike | None, recipe: ForgingRecipe) -> bool:
        return self.on_building(frame) and matches_forge_set_any_tier(frame, recipe)

    def on_recipe(self, frame: MatLike | None, recipe: ForgingRecipe) -> bool:
        return self.on_building(frame) and matches_forge_recipe_detail(frame, recipe)

    def next_frame(self) -> MatLike:
        frame = self.task.next_frame()
        if frame is None:
            raise HomeReadError("Screenshot timed out while reading the forge")
        return frame

    def count_idle_slots(self, frame: MatLike | None) -> int | None:
        if frame is None:
            return None
        return len(
            self.task.find_feature(
                FeatureList.home_production_idle,
                box=self.task.box_of_screen(*FORGE_IDLE_SLOT_BOX),
                threshold=0.80,
                frame=frame,
                limit=QUEUE_CAPACITY,
            )
        )

    def find_claim_baskets(self, frame: MatLike | None) -> list[Box]:
        """Observe ready baskets in the tilted queue without clicking them."""
        if frame is None:
            return []
        hits = self.task.find_feature(
            FeatureList.home_hatch_collect,
            box=self.task.box_of_screen(*FORGE_QUEUE_CLAIM_BOX),
            use_gray_scale=True,
            threshold=0.72,
            frame=frame,
            limit=QUEUE_CAPACITY,
        )
        ordered = sorted(hits, key=lambda box: box.y)
        deduped: list[Box] = []
        for box in ordered:
            if not deduped or abs(box.y - deduped[-1].y) > max(16, box.height // 2):
                deduped.append(box)
        return deduped[:QUEUE_CAPACITY]

    def count_claim_baskets(self, frame: MatLike | None) -> int | None:
        """Count ready baskets in the tilted queue (observe only, never collected in-panel)."""
        if frame is None:
            return None
        return len(self.find_claim_baskets(frame))

    def read_queue(
        self,
        label: str = "forge queue",
        *,
        accept: Callable[[MatLike, int, int], bool] | None = None,
        timeout: float = 6.0,
        stable_frames: int | None = None,
    ) -> tuple[MatLike, int, int]:
        """Confirm ``(idle_slots, claim_baskets)`` remain identical across consecutive frames (observe only)."""
        required = self.SETTLE_FRAMES if stable_frames is None else max(2, stable_frames)
        previous: tuple[int, int] | None = None
        streak = 0
        for frame in self.task.loop(timeout, raise_if_time_out=False):
            if frame is None or not self.on_building(frame):
                previous = None
                streak = 0
                self.task.sleep(0.10)
                continue
            idle = self.count_idle_slots(frame)
            baskets = self.count_claim_baskets(frame)
            if idle is None or baskets is None or idle + baskets > QUEUE_CAPACITY:
                previous = None
                streak = 0
                self.task.sleep(0.10)
                continue
            current = (idle, baskets)
            if current == previous:
                streak += 1
            else:
                previous = current
                streak = 1
            if streak >= required and (accept is None or accept(frame, idle, baskets)):
                return frame, idle, baskets
            self.task.sleep(self.SETTLE_INTERVAL)
        raise HomeReadError(f"Timed out waiting for {label}")

    def _scroll_views(
        self,
        scroll: Callable[[], None],
        limit: int,
        *,
        ticks: int = 0,
    ) -> Generator[MatLike, None, None]:
        return scroll_views(self, FORGE_CARD_GRID, scroll, limit, ticks=ticks)

    def _select_visible_set(self, frame: MatLike, recipe: ForgingRecipe) -> MatLike | None:
        def cards(current):
            return find_forge_set_cards(current, recipe, include_locked=False) or find_forge_set_cards(
                current, recipe, include_locked=True
            )

        return select_card(self, frame, cards, lambda current: self.on_set(current, recipe))

    def _ensure_set_selected(self, frame: MatLike, recipe: ForgingRecipe) -> MatLike:
        if self.on_set(frame, recipe):
            return frame
        if (selected := self._select_visible_set(frame, recipe)) is not None:
            return selected

        for _ in self._scroll_views(
            lambda: self.task.scroll_relative(
                *FORGE_SCROLL_POS, FORGE_SCROLL_TOP_TICKS, after_sleep=SCROLL_AFTER_SLEEP
            ),
            4,
            ticks=FORGE_SCROLL_TOP_TICKS,
        ):
            pass

        for current in self._scroll_views(
            lambda: self.task.scroll_relative(
                *FORGE_SCROLL_POS, FORGE_SCROLL_ROW_TICKS, after_sleep=SCROLL_AFTER_SLEEP
            ),
            MAX_FORGE_SCROLLS,
            ticks=FORGE_SCROLL_ROW_TICKS,
        ):
            if self.on_set(current, recipe):
                return current
            if (selected := self._select_visible_set(current, recipe)) is not None:
                return selected

        raise RecipeNotFoundError(f"Forge equipment set could not be located: {recipe.name}")

    def open_recipe(self, frame: MatLike, recipe: ForgingRecipe) -> MatLike:
        """Select ``recipe``'s set card and left-aligned difficulty slot, blocking locked ``前往委托``."""
        if self.on_recipe(frame, recipe) and forge_quantity_controls_visible(frame):
            return frame
        self._ensure_set_selected(frame, recipe)
        expected_k, tier_count = difficulty_slot_index(recipe)
        locked = False
        for current in self.task.loop(5, raise_if_time_out=False):
            if current is None or not self.on_set(current, recipe):
                locked = False
                continue
            if self.on_recipe(current, recipe):
                if forge_quantity_controls_visible(current):
                    return current
                if locked:
                    raise ForgeRecipeLockedError(f"Forge recipe is locked: {recipe.name}")
                locked = True
                continue
            locked = False
            active = active_difficulty_index(current, tier_count)
            if active is not None and active != expected_k:
                self.task.click((1032 + 96 * expected_k) / 1920, 308 / 1080, after_sleep=0.4)
        raise HomeReadError(f"Cannot verify {recipe.name} tier {recipe.difficulty}")

    def read_quantity(self, frame: MatLike) -> int | None:
        """Read the integer batch count ``1..4`` from ``FORGE_QUANTITY_BOX``."""
        texts = recognize(self.task, [crop(frame, *FORGE_QUANTITY_BOX)])
        text = texts[0] if texts else ""
        if text.isdecimal():
            value = int(text)
            if 1 <= value <= QUEUE_CAPACITY:
                return value
        return None

    def _reset_to_min_quantity(self, recipe: ForgingRecipe) -> MatLike:
        for frame in self.task.loop(4, raise_if_time_out=False):
            if frame is None or not self.on_recipe(frame, recipe) or not forge_quantity_controls_visible(frame):
                continue
            if self.read_quantity(frame) == 1:
                return frame
            self.task.click(*FORGE_MIN_POS, after_sleep=0.35)
        raise HomeReadError("Cannot verify minimum forge quantity")

    def _switch_slot_material(
        self,
        recipe: ForgingRecipe,
        slot_index: int,
        option_count: int,
        *,
        preferred_index: int | None = None,
    ) -> MatLike:
        cx, cy, _ = FORGE_INGREDIENT_PLACEMENTS[slot_index]
        picker = open_material_picker(self, recipe, (cx, cy))
        ref = reference_frame(picker)
        columns = picker_option_columns(option_count)

        if preferred_index is not None and 0 <= preferred_index < len(columns):
            target_x = columns[preferred_index]
            if picker_option_has_red_count(picker, target_x):
                apply_material_choice(self, recipe)
                raise InsufficientMaterials(
                    f"Planned material option depleted in slot {slot_index + 1} for {recipe.name}"
                )
            return apply_material_choice(
                self, recipe, target_x, valid=lambda frame, x: not picker_option_has_red_count(frame, x)
            )

        unselected_ok: list[int] = []
        selected_ok: list[int] = []
        for x in columns:
            if picker_option_has_red_count(picker, x):
                continue
            if material_slot_selected(ref, x):
                selected_ok.append(x)
            else:
                unselected_ok.append(x)

        candidates = unselected_ok or selected_ok
        if not candidates:
            apply_material_choice(self, recipe)
            raise InsufficientMaterials(
                f"All material alternatives exhausted in slot {slot_index + 1} for {recipe.name}"
            )

        return apply_material_choice(
            self, recipe, candidates[0], valid=lambda frame, x: not picker_option_has_red_count(frame, x)
        )

    def select_planned_materials(
        self,
        frame: MatLike,
        recipe: ForgingRecipe,
        preferred_items: Collection[int],
    ) -> MatLike:
        """Align multi-choice slots with the planner's chosen options (e.g. to honor delivery constraints)."""
        if not preferred_items:
            return frame
        for index, slot in enumerate(forge_ui_slots(recipe)):
            if len(slot.options) < 2:
                continue
            target_idx = next((i for i, opt in enumerate(slot.options) if opt.item.item_id in preferred_items), None)
            if target_idx is None:
                continue
            current = selected_forge_option(frame, index, slot)
            if current == target_idx:
                continue
            if self.read_quantity(frame) not in (None, 1):
                frame = self._reset_to_min_quantity(recipe)
            frame = self._switch_slot_material(recipe, index, len(slot.options), preferred_index=target_idx)
        return frame

    def ensure_materials(
        self,
        frame: MatLike,
        recipe: ForgingRecipe,
        *,
        locked_slots: Collection[int] = (),
    ) -> MatLike:
        """Substitute depleted unlocked multi-choice materials; raise ``InsufficientMaterials`` if exhausted."""
        if not forge_quantity_controls_visible(frame):
            raise HomeReadError(f"Cannot verify controls for {recipe.name}")
        if not has_forge_red_ingredient_count(frame):
            return frame

        # Ensure red-count inspection reflects single-item affordability rather than a leftover >1 preview.
        if self.read_quantity(frame) not in (None, 1):
            frame = self._reset_to_min_quantity(recipe)
            if not has_forge_red_ingredient_count(frame):
                return frame

        ui_slots = forge_ui_slots(recipe)
        locked = set(locked_slots)
        for index, slot in enumerate(ui_slots):
            if (len(slot.options) == 1 or index in locked) and forge_slot_has_red_count(frame, index):
                raise InsufficientMaterials(
                    f"Insufficient {'planned' if index in locked else 'fixed'} material in slot {index + 1} for {recipe.name}"
                )

        for index, slot in enumerate(ui_slots):
            if len(slot.options) > 1 and index not in locked and forge_slot_has_red_count(frame, index):
                frame = self._switch_slot_material(recipe, index, len(slot.options))

        if has_forge_red_ingredient_count(frame):
            raise InsufficientMaterials(f"Insufficient ingredients for {recipe.name}")
        return frame

    def _quantity_preview(self, recipe: ForgingRecipe, *, limit: int, free_slots: int) -> tuple[MatLike, int]:
        previous = None
        max_from = None
        stalled_value = None
        stalled_clicks = 0
        stalled_frames = 0
        retry_at = 0.0
        for frame in self.task.loop(8, raise_if_time_out=False):
            if frame is None or not self.on_recipe(frame, recipe) or not forge_quantity_controls_visible(frame):
                previous = None
                max_from = None
                stalled_value = None
                stalled_clicks = 0
                stalled_frames = 0
                continue
            if not forge_targeting_unset(frame):
                raise ForgeTargetingOccupiedError(self.task.tr("锻造定向槽非空，请清空后再试。"))
            number = 0 if has_forge_red_ingredient_count(frame) else self.read_quantity(frame)
            if number is None:
                previous = None
                stalled_frames = 0
                continue
            if number == previous:
                if number in (0, limit):
                    return frame, number
                if max_from is not None and max_from < number < limit:
                    return frame, number
            if (
                stalled_value == number
                and stalled_clicks >= 3
                and 0 < number < limit
                and self.task.active_time() >= retry_at
            ):
                stalled_frames += 1
                if stalled_frames >= 2:
                    return frame, number
                previous = number
                self.task.sleep(0.1)
                continue
            stalled_frames = 0
            if number and number != limit and self.task.active_time() >= retry_at:
                if limit == free_slots:
                    pos = FORGE_MAX_POS
                elif limit == 1:
                    pos = FORGE_MIN_POS
                elif number > limit:
                    pos = FORGE_MINUS_POS
                else:
                    pos = FORGE_PLUS_POS
                if self.task.click(*pos, after_sleep=0.25) is not False:
                    max_from = number if pos == FORGE_MAX_POS else None
                    if pos in (FORGE_MAX_POS, FORGE_PLUS_POS):
                        if stalled_value == number:
                            stalled_clicks += 1
                        else:
                            stalled_value = number
                            stalled_clicks = 1
                    else:
                        stalled_value = None
                        stalled_clicks = 0
                retry_at = self.task.active_time() + 0.35
                previous = None
            else:
                previous = number
                self.task.sleep(0.1)
        raise HomeReadError("Could not verify forge quantity")

    def start_batch(
        self,
        frame: MatLike,
        recipe: ForgingRecipe,
        requested: int,
        free_slots: int,
        *,
        planned_slots: Mapping[int, int] | None = None,
    ) -> StartedBatch:
        """Verify the requested preview and return the stable number of newly occupied slots."""
        if requested <= 0:
            raise ValueError("Requested forge batch size must be positive")
        if not 1 <= free_slots <= QUEUE_CAPACITY:
            raise ValueError(f"Invalid free_slots count: {free_slots}")
        if not forge_quantity_controls_visible(frame):
            raise HomeReadError(f"Cannot verify controls for {recipe.name}")
        if not forge_targeting_unset(frame):
            raise ForgeTargetingOccupiedError(self.task.tr("锻造定向槽非空，请清空后再试。"))

        ui_slots = forge_ui_slots(recipe)

        def planned_ok(current_frame: MatLike) -> bool:
            if not planned_slots:
                return True
            return all(
                selected_forge_option(current_frame, idx, ui_slots[idx]) == opt_idx
                for idx, opt_idx in planned_slots.items()
            )

        desired = min(requested, free_slots)
        ready_frame, actual = self._quantity_preview(recipe, limit=desired, free_slots=free_slots)
        if actual == 0:
            raise InsufficientMaterials(f"Insufficient ingredients for {recipe.name}")

        if self.count_idle_slots(ready_frame) != free_slots:
            raise HomeReadError("Forge queue changed before Start")
        if not planned_ok(ready_frame):
            raise HomeReadError("Forge material selection changed before Start")

        inputs = []
        selected_slots = {}
        for idx, slot in enumerate(ui_slots):
            selected = selected_forge_option(ready_frame, idx, slot)
            if selected is None:
                raise HomeReadError("Unknown forge material")
            selected_slots[idx] = selected
            option = slot.options[selected]
            inputs.append((option.item.item_id, option.count))
        try:
            retry_at = None
            changed = False
            previous = None
            streak = 0
            for current in chain((ready_frame,), self.task.loop(8, raise_if_time_out=False)):
                if retry_at is not None:
                    if current is None:
                        previous = None
                        continue
                    if not self.on_building(current):
                        changed = True
                        previous = None
                        continue
                    idle = self.count_idle_slots(current)
                    baskets = self.count_claim_baskets(current)
                    if idle is None or baskets is None or idle + baskets > QUEUE_CAPACITY:
                        previous = None
                        continue
                    state = idle, baskets
                    streak = streak + 1 if previous == state else 1
                    previous = state
                    changed |= idle != free_slots
                    if streak >= self.SETTLE_FRAMES and idle < free_slots:
                        if free_slots - idle > desired:
                            break
                        return StartedBatch(free_slots - idle, tuple(inputs))
                    if changed or streak < self.SETTLE_FRAMES or self.task.active_time() < retry_at:
                        self.task.sleep(self.SETTLE_INTERVAL)
                        continue
                    if not (
                        self.on_recipe(current, recipe)
                        and forge_quantity_controls_visible(current)
                        and forge_targeting_unset(current)
                        and not has_forge_red_ingredient_count(current)
                        and all(
                            selected_forge_option(current, idx, ui_slots[idx]) == choice
                            for idx, choice in selected_slots.items()
                        )
                        and self.read_quantity(current) == actual
                    ):
                        changed = True
                        continue
                self.task.click(*FORGE_START_POS, after_sleep=0)
                retry_at = self.task.active_time() + 2
                previous = None
                self.task.sleep(self.SETTLE_INTERVAL)
        except (HomeReadError, PageNotFoundError, WaitFailedException, TimeoutError):
            pass
        self.task.log_warning(f"Could not confirm forge batch of {actual} for {recipe.name}")
        return StartedBatch(0, ())
