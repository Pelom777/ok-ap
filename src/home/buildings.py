"""Building management controls. Callers own traversal order and the exit page."""

from typing import Final

from ok import WaitFailedException
from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.data.home_orders import CRAFTS_BY_BUILDING
from src.data.page import page_home
from src.image.home_buildings import BUILDING_GRID, building_grid_clear, find_building_cards, matches_building_detail
from src.image.stability import hamming_distance, perceptual_hash


class BuildingNavigator:
    MAX_SCROLLS: Final = 5

    def __init__(self, task: BaseGameTask):
        self.task = task

    def queue_visible(self, frame) -> bool:
        """用队列折角确认当前帧仍是建筑详情页。"""
        return (
            frame is not None
            and self.task.find_one(
                FeatureList.home_production_queue,
                box=self.task.box_of_screen(0.175, 0.65, 0.26, 0.81),
                threshold=0.8,
                frame=frame,
            )
            is not None
        )

    def on_building(self, frame, building: HomeBuilding) -> bool:
        # 列表滚动时也会经过同一坐标，队列和建筑必须在同一帧内出现。
        return self.queue_visible(frame) and matches_building_detail(frame, building)

    def open(self, building: HomeBuilding, target: Box, *, retry=False) -> None:
        """Only hatch visits retry a missed click while the same grid is still visible."""
        retry_at = 0.0

        def enter():
            nonlocal retry_at
            now = self.task.active_time()
            if now >= retry_at and self.list_ready(self.task.frame):
                self.task.click_box(target, after_sleep=0)
                retry_at = now + 1

        if not retry:
            self.task.click_box(target, after_sleep=0)
        self.task.wait_until(
            lambda: self.on_building(self.task.frame, building),
            time_out=10,
            pre_action=enter if retry else None,
            raise_if_not_found=True,
        )

    def list_visible(self, frame) -> bool:
        return frame is not None and self.task.find_one(FeatureList.home_building_check, frame=frame) is not None

    def list_ready(self, frame) -> bool:
        return self.list_visible(frame) and building_grid_clear(frame)

    def list_frame(self):
        """返回时右侧页签先于详情面板淡出，等到卡片之间露出纸面再读列表。"""
        for frame in self.task.loop(5, raise_if_time_out=False):
            if self.list_ready(frame):
                return frame
        raise WaitFailedException("Building Management did not appear")

    def cards(self, building: HomeBuilding, frame=None) -> dict[tuple[int, int], Box]:
        """Read one ready list frame, even when the target is absent."""
        return find_building_cards(self.list_frame() if frame is None else frame, building)

    def close(self) -> None:
        self.task.send_key("esc", after_sleep=0)
        self.list_frame()

    def ensure_list(self) -> None:
        """复用已打开的列表，从生产详情返回，或从家园主页点击管理入口。"""
        frame = self.task.next_frame()
        if frame is None:
            raise WaitFailedException("Missing frame while opening Building Management")
        if self.list_visible(frame):
            return
        if (
            self.queue_visible(frame)
            or matches_building_detail(frame, HomeBuilding.FORGE)
            or any(matches_building_detail(frame, b) for b in CRAFTS_BY_BUILDING)
        ):
            self.close()
            return
        if not self.task.ui_ensure(page_home):
            raise WaitFailedException("Could not reach home")
        # 家园淡入时入口已经可见，但游戏可能忽略第一次点击。只在同一帧
        # 仍能确认家园和管理入口时重试，翻书或进入列表后不再点旧位置。
        retry_at = 0.0
        for frame in self.task.loop(10, raise_if_time_out=False):
            if self.list_visible(frame):
                return
            now = self.task.active_time()
            if frame is None or now < retry_at or not self.task._ui_page_appear_in_frame(page_home, frame):
                continue
            if target := self.task.find_one(FeatureList.home_building_manage, frame=frame):
                self.task.click_box(target, after_sleep=0)
                retry_at = now + 1
        raise WaitFailedException("Building Management did not appear")

    def _grid_hash(self):
        frame = self.task.next_frame()
        if frame is None:
            raise WaitFailedException("Missing frame while scrolling Building Management")
        return perceptual_hash(self.task.box_of_screen(*BUILDING_GRID).crop_frame(frame))

    def scroll(self, *, down: bool) -> bool:
        """Move two rows and return True at the corresponding boundary."""
        before = self._grid_hash()
        self.task.scroll_relative(0.5, 0.5, -18 if down else 18, after_sleep=0.2)
        return hamming_distance(before, self._grid_hash()) <= 3

    def seek(self, current: int, target: int) -> None:
        """Return to an indexed page. A clamped scroll cannot be reversed reliably."""
        if target < current:
            self.task.scroll_relative(0.5, 0.5, 100, after_sleep=0.25)
            current = 0
        if target > current:
            self.task.scroll_relative(0.5, 0.5, -18 * (target - current), after_sleep=0.28)
        self.list_frame()
