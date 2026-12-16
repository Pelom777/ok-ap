"""Automation panel and target-equipment wave runner for the equipment forge (HomeBuilding.FORGE)."""

from collections.abc import Callable, Generator
from dataclasses import dataclass
from enum import Enum

from cv2.typing import MatLike
from ok import WaitFailedException
from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.home_forging import (
    EquipmentTarget,
    difficulty_slot_index,
    forge_ui_slots,
)
from src.data.home_recipes import ForgingRecipe
from src.data.page import PageNotFoundError, page_home
from src.home.buildings import BuildingNavigator
from src.home.harvest import claim_home
from src.home.inventory import HomeInventory
from src.home.production import (
    PICKER_CLOSE_POS,
    PICKER_USE_POS,
    QUEUE_CAPACITY,
    BatchUnconfirmed,
    InsufficientMaterials,
    RecipeNotFoundError,
    scroll_views,
    wait_view,
)
from src.home.reading import HomeReadError, recognize
from src.image.home_buildings import matches_building_detail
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
)
from src.image.home_items import crop, reference_frame
from src.image.home_recipes import material_choice_info, material_slot_selected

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


class ForgeStatus(Enum):
    IN_PROGRESS = "制作中"
    COMPLETED = "已完成"
    OUT_OF_MATERIALS = "原材料不足"
    RECIPE_LOCKED = "该套装或难度尚未解锁"
    RECIPE_NOT_FOUND = "未找到配方"
    BUILDING_NOT_FOUND = "未找到建筑"
    BUSY = "队列被占用"
    READ_FAILED = "无法读取锻造铺界面"
    UNCONFIRMED = "批次待核对"


@dataclass(slots=True)
class ForgeRunResult:
    equipment: EquipmentTarget
    target: int
    current_count: int = 0
    checked: bool = False
    baseline: int | None = None
    done: int = 0
    started: int = 0
    in_flight: int = 0
    claimed_batches: int = 0
    active_recipe_key: str | None = None
    active_recipe: ForgingRecipe | None = None
    status: ForgeStatus = ForgeStatus.IN_PROGRESS


class ForgePanel:
    """Single-building controls for the equipment forge."""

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

    def wait_view(
        self,
        check: Callable[[MatLike], bool],
        label: str,
        timeout: float = 5.0,
    ) -> MatLike:
        return wait_view(self.task, check, label, timeout)

    def wait_queue_settled(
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
    ) -> Generator[MatLike, None, None]:
        return scroll_views(self.next_frame, FORGE_CARD_GRID, scroll, limit)

    def _select_visible_set(self, frame: MatLike, recipe: ForgingRecipe) -> MatLike | None:
        cards = find_forge_set_cards(frame, recipe, include_locked=False)
        if not cards:
            cards = find_forge_set_cards(frame, recipe, include_locked=True)
        for card in cards:
            self.task.click_box(card, after_sleep=0.15)
            try:
                return self.wait_view(
                    lambda current: self.on_set(current, recipe),
                    f"forge set {recipe.name}",
                    timeout=1.8,
                )
            except HomeReadError:
                continue
        return None

    def _ensure_set_selected(self, frame: MatLike, recipe: ForgingRecipe) -> MatLike:
        if self.on_set(frame, recipe):
            return frame
        if (selected := self._select_visible_set(frame, recipe)) is not None:
            return selected

        for _ in self._scroll_views(
            lambda: self.task.scroll_relative(*FORGE_SCROLL_POS, FORGE_SCROLL_TOP_TICKS, after_sleep=0.30),
            4,
        ):
            pass

        for current in self._scroll_views(
            lambda: self.task.scroll_relative(*FORGE_SCROLL_POS, FORGE_SCROLL_ROW_TICKS, after_sleep=0.28),
            MAX_FORGE_SCROLLS,
        ):
            if self.on_set(current, recipe):
                return current
            if (selected := self._select_visible_set(current, recipe)) is not None:
                return selected

        raise RecipeNotFoundError(f"Forge equipment set could not be located: {recipe.name}")

    def open_recipe(self, frame: MatLike, recipe: ForgingRecipe) -> MatLike:
        """Select ``recipe``'s set card and left-aligned difficulty slot, blocking locked ``前往委托``."""
        if not self.on_recipe(frame, recipe):
            frame = self._ensure_set_selected(frame, recipe)
            expected_k, tier_count = difficulty_slot_index(recipe)
            if active_difficulty_index(frame, tier_count) != expected_k or not self.on_recipe(frame, recipe):
                slot_x = (1032 + 96 * expected_k) / 1920
                slot_y = 308 / 1080
                self.task.click(slot_x, slot_y, after_sleep=0.18)
                try:
                    frame = self.wait_view(
                        lambda current: self.on_recipe(current, recipe),
                        f"{recipe.name} tier {recipe.difficulty}",
                        timeout=2.5,
                    )
                except HomeReadError as exc:
                    latest = self.next_frame()
                    if self.on_set(latest, recipe) and not forge_quantity_controls_visible(latest):
                        raise ForgeRecipeLockedError(
                            f"Forge recipe is locked: {recipe.name} (difficulty {recipe.difficulty})"
                        ) from exc
                    raise

        if not forge_quantity_controls_visible(frame):
            raise ForgeRecipeLockedError(f"Forge recipe is locked: {recipe.name} (difficulty {recipe.difficulty})")
        return frame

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
        self.task.click(*FORGE_MIN_POS, after_sleep=0.18)
        return self.wait_view(
            lambda current: self.on_recipe(current, recipe) and self.read_quantity(current) == 1,
            "minimum forge quantity",
            timeout=2.5,
        )

    def _switch_slot_material(
        self,
        recipe: ForgingRecipe,
        slot_index: int,
        option_count: int,
    ) -> MatLike:
        cx, cy, _ = FORGE_INGREDIENT_PLACEMENTS[slot_index]
        self.task.click(cx / 1920, cy / 1080, after_sleep=0.20)
        picker = self.wait_view(lambda current: material_choice_info(current) is not None, "forge material picker")
        ref = reference_frame(picker)
        columns = picker_option_columns(option_count)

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
            self.task.click(*PICKER_CLOSE_POS, after_sleep=0.18)
            self.wait_view(lambda current: self.on_recipe(current, recipe), recipe.name)
            raise InsufficientMaterials(
                f"All material alternatives exhausted in slot {slot_index + 1} for {recipe.name}"
            )

        target_x = candidates[0]
        if not material_slot_selected(ref, target_x):
            self.task.click(target_x / 1920, 420 / 1080, after_sleep=0.14)
            self.wait_view(
                lambda current: (
                    material_choice_info(current) is not None
                    and material_slot_selected(reference_frame(current), target_x)
                ),
                "selected forge ingredient option",
            )
        self.task.click(*PICKER_USE_POS, after_sleep=0.18)
        return self.wait_view(lambda current: self.on_recipe(current, recipe), recipe.name)

    def ensure_materials(self, frame: MatLike, recipe: ForgingRecipe) -> MatLike:
        """Substitute depleted multi-choice materials via the picker; raise ``InsufficientMaterials`` if exhausted."""
        if not forge_quantity_controls_visible(frame):
            raise ForgeRecipeLockedError(f"Forge recipe is locked: {recipe.name} (difficulty {recipe.difficulty})")
        if not has_forge_red_ingredient_count(frame):
            return frame

        # Ensure red-count inspection reflects single-item affordability rather than a leftover >1 preview.
        if self.read_quantity(frame) not in (None, 1):
            frame = self._reset_to_min_quantity(recipe)
            if not has_forge_red_ingredient_count(frame):
                return frame

        ui_slots = forge_ui_slots(recipe)
        for index, slot in enumerate(ui_slots):
            if len(slot.options) == 1 and forge_slot_has_red_count(frame, index):
                raise InsufficientMaterials(f"Insufficient fixed material in slot {index + 1} for {recipe.name}")

        for index, slot in enumerate(ui_slots):
            if len(slot.options) > 1 and forge_slot_has_red_count(frame, index):
                frame = self._switch_slot_material(recipe, index, len(slot.options))

        if has_forge_red_ingredient_count(frame):
            raise InsufficientMaterials(f"Insufficient ingredients for {recipe.name}")
        return frame

    def _wait_quantity_preview(
        self,
        recipe: ForgingRecipe,
        *,
        limit: int,
    ) -> tuple[MatLike, int]:
        previous: int | None = None

        def settled(current: MatLike) -> bool:
            nonlocal previous
            if not self.on_recipe(current, recipe):
                previous = None
                return False
            if not forge_quantity_controls_visible(current):
                raise ForgeRecipeLockedError(f"Forge recipe is locked: {recipe.name} (difficulty {recipe.difficulty})")
            if not forge_targeting_unset(current):
                raise HomeReadError("Forge targeting blueprint slot is not empty")
            if has_forge_red_ingredient_count(current):
                number: int | None = 0
            else:
                qty = self.read_quantity(current)
                number = qty if (qty is not None and 1 <= qty <= limit) else None
            unchanged = number is not None and number == previous
            previous = number
            return unchanged

        frame = self.wait_view(settled, "forge quantity preview")
        assert previous is not None
        return frame, previous

    def start_batch(
        self,
        frame: MatLike,
        recipe: ForgingRecipe,
        requested: int,
        free_slots: int,
    ) -> int:
        """Configure batch size (``MAX`` or ``MIN`` + ``+``), click Start once, and confirm queue decrement."""
        if requested <= 0:
            raise ValueError("Requested forge batch size must be positive")
        if not 1 <= free_slots <= QUEUE_CAPACITY:
            raise ValueError(f"Invalid free_slots count: {free_slots}")
        if not forge_quantity_controls_visible(frame):
            raise ForgeRecipeLockedError(f"Forge recipe is locked: {recipe.name} (difficulty {recipe.difficulty})")
        if not forge_targeting_unset(frame):
            raise HomeReadError("Forge targeting blueprint slot is not empty")

        desired = min(requested, free_slots)
        if desired >= free_slots:
            self.task.click(*FORGE_MAX_POS, after_sleep=0.20)
        else:
            self.task.click(*FORGE_MIN_POS, after_sleep=0.18)
            for _ in range(desired - 1):
                self.task.click(*FORGE_PLUS_POS, after_sleep=0.16)

        ready_frame, actual = self._wait_quantity_preview(recipe, limit=desired)
        if actual == 0:
            raise InsufficientMaterials(f"Insufficient ingredients for {recipe.name}")

        idle_now = self.count_idle_slots(ready_frame)
        if idle_now != free_slots:
            ready_frame = self.wait_view(
                lambda current: (
                    self.on_recipe(current, recipe)
                    and forge_quantity_controls_visible(current)
                    and forge_targeting_unset(current)
                    and not has_forge_red_ingredient_count(current)
                    and self.read_quantity(current) == actual
                    and self.count_idle_slots(current) == free_slots
                ),
                "consistent forge queue slots before Start",
            )

        expected_idle = free_slots - actual
        try:
            self.task.click(*FORGE_START_POS, after_sleep=0)
            self.wait_queue_settled(
                "forge queue after starting batch",
                accept=lambda _f, idle, _b: idle == expected_idle,
            )
        except (HomeReadError, PageNotFoundError, WaitFailedException, TimeoutError) as exc:
            raise BatchUnconfirmed(
                f"Could not confirm forge batch of {actual} for {recipe.name}; never repeating Start click"
            ) from exc
        return actual


class ForgeRunner:
    """Claim ready home production, count target equipment in backpack, and forge waves until ``target_count``."""

    WAIT_POLL_INTERVAL = 0.50

    def __init__(self, task: BaseGameTask) -> None:
        self.task = task
        self.nav = BuildingNavigator(task)

    def _notify_queue_progress(self) -> None:
        ctx = vars(self.task).get("queue_context")
        if ctx is not None and callable(progress := getattr(ctx, "progress", None)):
            progress()

    def _enter_forge(self, panel: ForgePanel) -> bool:
        current = self.task.next_frame()
        if panel.on_building(current):
            return True
        reused_list = current is not None and (
            self.nav.list_visible(current)
            or self.nav.queue_visible(current)
            or matches_building_detail(current, HomeBuilding.FORGE)
        )
        self.nav.ensure_list()
        for attempt in range(2 if reused_list else 1):
            if attempt:
                for _ in range(self.nav.MAX_SCROLLS):
                    if self.nav.scroll(down=False):
                        break
            for page in range(self.nav.MAX_SCROLLS):
                if page and self.nav.scroll(down=True):
                    break
                tiles = self.nav.cards(HomeBuilding.FORGE)
                for cell in sorted(tiles, reverse=True):
                    self.nav.open(HomeBuilding.FORGE, tiles[cell], retry=True)
                    return True
        return False

    def _leave_forge(self, panel: ForgePanel) -> None:
        frame = self.task.next_frame()
        if panel.on_building(frame) or (frame is not None and matches_building_detail(frame, HomeBuilding.FORGE)):
            self.nav.close()
            self.task.send_key("esc", after_sleep=0.25)
        elif self.nav.list_visible(frame):
            self.task.send_key("esc", after_sleep=0.25)
        if not self.task.ui_ensure(page_home):
            raise HomeReadError("Could not leave forge")

    def _observe_wave_on_forge(
        self,
        panel: ForgePanel,
        *,
        started_at: float,
        active_slots: int,
        recipe_seconds: int,
        drain_all: bool,
    ) -> tuple[MatLike, int, int]:
        """Sleep half the estimated duration, then observe slots read-only until ready (never clicking baskets)."""
        slots = max(1, min(QUEUE_CAPACITY, active_slots))
        half_due = started_at + max(1.0, slots * recipe_seconds * 0.5)
        initial_delay = max(0.0, half_due - self.task.active_time())
        if initial_delay > 0:
            for _ in self.task.loop(initial_delay, yield_frame=False, raise_if_time_out=False):
                left = half_due - self.task.active_time()
                if left <= 0:
                    break
                self.task.sleep(min(left, self.WAIT_POLL_INTERVAL))

        timeout = float(slots * max(recipe_seconds, 60) + 90)
        off_building_since: float | None = None
        for frame in self.task.loop(timeout, raise_if_time_out=False):
            if frame is None:
                continue
            if not panel.on_building(frame):
                now = self.task.active_time()
                if off_building_since is None:
                    off_building_since = now
                elif now - off_building_since > 6.0:
                    raise HomeReadError("Left the forge screen while observing batch completion")
                self.task.sleep(0.20)
                continue
            off_building_since = None

            idle = panel.count_idle_slots(frame)
            baskets = panel.count_claim_baskets(frame)
            if idle is None or baskets is None or idle + baskets > QUEUE_CAPACITY:
                self.task.sleep(0.15)
                continue

            ready = (baskets >= 1 and idle + baskets >= QUEUE_CAPACITY) if drain_all else (baskets >= 1)
            if ready:
                return panel.wait_queue_settled(
                    "completed forge baskets",
                    accept=(
                        (lambda _f, i, b: b >= 1 and i + b >= QUEUE_CAPACITY)
                        if drain_all
                        else (lambda _f, _i, b: b >= 1)
                    ),
                )
            self.task.sleep(self.WAIT_POLL_INTERVAL)

        raise HomeReadError("Timed out waiting for forged equipment to finish")

    def _select_and_start_wave(
        self,
        panel: ForgePanel,
        frame: MatLike,
        target_equip: EquipmentTarget,
        free_slots: int,
        result: ForgeRunResult,
    ) -> tuple[int, ForgeStatus | None]:
        saw_insufficient = False
        saw_locked = False
        for index, candidate in enumerate(target_equip.candidates):
            if index > 0:
                frame = panel.next_frame()
            recipe = candidate.recipe
            try:
                frame = panel.open_recipe(frame, recipe)
                frame = panel.ensure_materials(frame, recipe)
                actual = panel.start_batch(frame, recipe, free_slots, free_slots)
            except InsufficientMaterials as exc:
                self.task.log_info(f"{HomeBuilding.FORGE} [{candidate.recipe_key}]: {exc}")
                saw_insufficient = True
                continue
            except ForgeRecipeLockedError as exc:
                self.task.log_info(f"{HomeBuilding.FORGE} [{candidate.recipe_key}]: {exc}")
                saw_locked = True
                continue
            except RecipeNotFoundError as exc:
                self.task.log_warning(f"{HomeBuilding.FORGE} [{candidate.recipe_key}]: {exc}")
                continue
            result.active_recipe_key = candidate.recipe_key
            result.active_recipe = recipe
            return actual, None

        if saw_insufficient:
            return 0, ForgeStatus.OUT_OF_MATERIALS
        if saw_locked:
            return 0, ForgeStatus.RECIPE_LOCKED
        return 0, ForgeStatus.RECIPE_NOT_FOUND

    def run(
        self,
        target_equip: EquipmentTarget,
        target_count: int = 0,
        *,
        additional: int | None = None,
        baseline: int | None = None,
        done: int = 0,
        on_progress: Callable[[ForgeRunResult], None] | None = None,
    ) -> ForgeRunResult:
        """Forge waves of ``target_equip`` until meeting ``target_count`` or ``+additional`` above ``baseline``."""
        if additional is not None:
            if additional <= 0:
                raise ValueError("Forge additional quantity must be positive")
            if baseline is not None and baseline < 0:
                raise ValueError("Forge baseline cannot be negative")
            if done < 0 or done > additional:
                raise ValueError("Invalid forge done count")
            cur_baseline: int | None = baseline
            cur_done = done
            initial_target = (cur_baseline + additional) if cur_baseline is not None else additional
        else:
            if target_count <= 0:
                raise ValueError("Forge target quantity must be positive")
            cur_baseline = None
            cur_done = 0
            initial_target = target_count

        if not target_equip.candidates:
            raise ValueError(f"Equipment target has no forging candidates: {target_equip.key}")

        primary = target_equip.candidates[0]
        result = ForgeRunResult(
            equipment=target_equip,
            target=initial_target,
            baseline=cur_baseline,
            done=cur_done,
            active_recipe_key=primary.recipe_key,
            active_recipe=primary.recipe,
        )
        if on_progress is not None:
            on_progress(result)

        def reconcile_count(observed: int) -> bool:
            nonlocal cur_baseline, cur_done
            result.current_count = observed
            result.checked = True
            if additional is None:
                return observed >= result.target
            if cur_baseline is None:
                cur_baseline = observed
                cur_done = 0
            elif observed > cur_baseline + cur_done:
                cur_done = min(additional, observed - cur_baseline)
            elif observed < cur_baseline + cur_done:
                cur_baseline = max(0, observed - cur_done)
            result.baseline = cur_baseline
            result.done = cur_done
            result.target = cur_baseline + additional
            return cur_done >= additional

        inventory = HomeInventory(self.task)
        panel = ForgePanel(self.nav)

        try:
            claim_home(self.task)
            have = inventory.count_equipment(target_equip)
            goal_met = reconcile_count(have)
            self._notify_queue_progress()
            if goal_met:
                result.status = ForgeStatus.COMPLETED
                if on_progress is not None:
                    on_progress(result)
                return result
            if on_progress is not None:
                on_progress(result)

            busy_waits = 0
            for _ in self.task.loop(float("inf"), yield_frame=False):
                if goal_met:
                    break

                if not self._enter_forge(panel):
                    result.status = ForgeStatus.BUILDING_NOT_FOUND
                    if on_progress is not None:
                        on_progress(result)
                    return result

                frame, free_slots, baskets = panel.wait_queue_settled("forge queue")
                prior_busy = max(0, QUEUE_CAPACITY - free_slots - baskets)

                if free_slots <= 0:
                    if busy_waits >= QUEUE_CAPACITY:
                        result.status = ForgeStatus.BUSY
                        if on_progress is not None:
                            on_progress(result)
                        return result
                    busy_waits += 1
                    if baskets <= 0:
                        self._observe_wave_on_forge(
                            panel,
                            started_at=self.task.active_time(),
                            active_slots=1,
                            recipe_seconds=primary.recipe.seconds,
                            drain_all=False,
                        )
                    self._leave_forge(panel)
                    claim_home(self.task)
                    have = inventory.count_equipment(target_equip)
                    goal_met = reconcile_count(have)
                    self._notify_queue_progress()
                    if goal_met:
                        break
                    if on_progress is not None:
                        on_progress(result)
                    continue

                busy_waits = 0
                actual, terminal = self._select_and_start_wave(panel, frame, target_equip, free_slots, result)
                if terminal is not None:
                    result.status = terminal
                    if on_progress is not None:
                        on_progress(result)
                    return result

                wave_started = self.task.active_time()
                result.started += actual
                result.in_flight = actual
                self._notify_queue_progress()
                assert result.active_recipe is not None
                recipe_seconds = result.active_recipe.seconds
                self.task.log_info(
                    f"Queued {HomeBuilding.FORGE}: {result.active_recipe.name} "
                    f"(tier {result.active_recipe.difficulty}) x{actual} "
                    f"for {target_equip.item.name} (have {result.current_count}/{result.target}, "
                    f"started {result.started})"
                )
                if on_progress is not None:
                    on_progress(result)

                self._observe_wave_on_forge(
                    panel,
                    started_at=wave_started,
                    active_slots=prior_busy + actual,
                    recipe_seconds=recipe_seconds,
                    drain_all=True,
                )
                self._leave_forge(panel)
                claim_home(self.task)
                result.in_flight = 0
                result.claimed_batches += 1
                self._notify_queue_progress()

                have = inventory.count_equipment(target_equip)
                goal_met = reconcile_count(have)
                self._notify_queue_progress()
                if goal_met:
                    break
                if on_progress is not None:
                    on_progress(result)

        except BatchUnconfirmed as exc:
            self.task.log_warning(f"{HomeBuilding.FORGE}: {exc}")
            result.status = ForgeStatus.UNCONFIRMED
            if on_progress is not None:
                on_progress(result)
            return result
        except (HomeReadError, PageNotFoundError, WaitFailedException, TimeoutError) as exc:
            self.task.log_warning(f"{HomeBuilding.FORGE}: {exc}")
            result.status = ForgeStatus.READ_FAILED
            if on_progress is not None:
                on_progress(result)
            return result

        result.status = ForgeStatus.COMPLETED
        if on_progress is not None:
            on_progress(result)
        return result
