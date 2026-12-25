"""孵化桩补蛋。同一颗蛋的选择和开工逐帧核实，确认空位减少后再选下一颗。"""

import re
from functools import partial

import cv2
from ok import Box, WaitFailedException

from src.data.feature_list import FeatureList
from src.home.hatch import HatchCollector
from src.home.production import count_idle_slots
from src.home.reading import clean
from src.image.home_hatch import Egg, has_card_cost, scroll_position, visible_eggs
from src.interaction.cloud_game import cloud_scroll_budget


class HatchIncubator(HatchCollector):
    MAX_EGG_SCROLLS = 18

    def __init__(self, task, *, include_special: bool = False):
        super().__init__(task)
        self.include_special = include_special
        self.started = 0
        self._occupied_prefix = 0

    def process_building(self) -> None:
        super().process_building()
        # 只有本桩的蛋移到最前面。去掉本桩状态条和不孵的特殊蛋后，之前顺序放入的蛋仍占据列表前部。
        self._occupied_prefix = self.started
        frame, free = self._queue()
        for _ in range(free):
            if not (egg := self._select_next(frame, free)):
                break
            frame, free = self._queue(after_start=free, egg=egg)
            self.started += 1
            self.task.logger.info(f"自动孵蛋：已放入 {self.started} 颗，本桩剩余 {free} 个空位")

    def _queue(self, *, after_start: int | None = None, egg: Egg | None = None):
        """空位连续两帧恰好减少一个才记账。出现消耗弹窗或空位变化后不再点开始。"""
        task = self.task
        ctx = vars(task).get("queue_context")
        previous = None
        submitted = False
        dialog_seen = False
        prompt = None
        prompt_mismatch = 0
        confirmations = 0
        start_at = check_at = confirm_at = 0.0
        observe_only = False
        for frame in task.loop(10, raise_if_time_out=False):
            if frame is None:
                previous = None
                prompt_mismatch = 0
                if dialog_seen and (confirmations or observe_only):
                    observe_only = True
                continue
            if task.is_loading_screen(frame) or self._notice_visible(frame):
                previous = None
                prompt_mismatch = 0
                if dialog_seen:
                    observe_only = True
                continue

            # 弹窗淡出时可能同时看见队列。空位变化立即停止输入，等弹窗消失后再核实结果。
            free = count_idle_slots(task, frame) if self.nav.on_building(frame, self.building) else None
            if after_start is not None and free is not None and free != after_start:
                observe_only = True
            dialog = self._card_dialog(frame) if submitted else None
            if dialog is not None:
                dialog_seen = True
                previous = None
                if observe_only:
                    continue
                # 首次确认前，空帧、漏检、正文不可读、勾选未知或单帧正文不一致只跳过当前帧。
                action, text = dialog
                confirming = action is not None and action.name == FeatureList.confirm_button_2
                if text is None:
                    prompt_mismatch = 0
                    if confirmations:
                        observe_only = True
                    continue
                if prompt is None:
                    prompt = text
                if text != prompt:
                    if confirmations:
                        observe_only = True
                    else:
                        prompt_mismatch += 1
                        if prompt_mismatch >= 2:
                            observe_only = True
                    continue
                prompt_mismatch = 0
                if confirmations and not confirming:
                    observe_only = True
                    continue
                if action is None:
                    continue
                if confirming and task.active_time() >= confirm_at:
                    if task.click(action, after_sleep=0) is not False:
                        confirmations += 1
                        observe_only = confirmations == 2
                    confirm_at = task.active_time() + 1.5
                elif not confirming and task.active_time() >= check_at:
                    task.click(action, after_sleep=0)
                    check_at = task.active_time() + 0.5
                continue

            if dialog_seen:
                prompt_mismatch = 0
                if confirmations or observe_only:
                    observe_only = True
            if free is not None and free == previous:
                if after_start is None:
                    return frame, free
                if submitted and free == after_start - 1:
                    if ctx:
                        ctx.pending_review = ""
                    return frame, free
                if (
                    egg is not None
                    and not dialog_seen
                    and free == after_start
                    and not observe_only
                    and task.active_time() >= start_at
                    and self._ready(frame, egg)
                ):
                    if task.click(0.82, 0.838, after_sleep=0) is not False:
                        submitted = True
                        if ctx:
                            ctx.pending_review = task.tr("未能确认孵化已开始，已停止放入奇波蛋。")
                    start_at = task.active_time() + 1.5
                    continue
            previous = free
            task.sleep(0.12)
        if after_start is not None:
            raise WaitFailedException(task.tr("未能确认孵化已开始，已停止放入奇波蛋。"))
        raise WaitFailedException(task.tr("无法确认孵化桩的空位。"))

    def _scroll_eggs(self, position, free, *, top=False):
        attempts = 0
        ticks = 100 if top else -12
        timeout = 5 + cloud_scroll_budget(self.task, ticks, 3)
        for frame in self.task.loop(timeout, raise_if_time_out=False):
            if frame is None or not self.nav.on_building(frame, self.building) or self._notice_visible(frame):
                continue
            if count_idle_slots(self.task, frame) != free:
                continue
            current = scroll_position(frame)
            if current is None:
                continue
            if current <= 3 if top else current > position + 3:
                return frame
            if not top and attempts >= 3:
                return None
            self.task.scroll_relative(0.44, 0.49, ticks, after_sleep=0.4)
            attempts += 1
        raise WaitFailedException(self.task.tr("无法确认孵化桩的空位。"))

    def _select_next(self, frame, free: int) -> Egg | None:
        if (position := scroll_position(frame)) is not None and position > 3:
            frame = self._scroll_eggs(position, free, top=True)
        for page in range(self.MAX_EGG_SCROLLS + 1):
            position = scroll_position(frame)
            eggs = [e for e in visible_eggs(frame) if not e.busy and (self.include_special or not e.special)]
            for egg in eggs[self._occupied_prefix if page == 0 else 0 :]:
                if self._preview(egg, free):
                    return egg
                if page == 0:
                    self._occupied_prefix += 1
            if position is None or page == self.MAX_EGG_SCROLLS:
                break
            frame = self._scroll_eggs(position, free)
            if frame is None:
                break
        return None

    def _matched_text(self, frame, area, key):
        text = clean("".join(b.name for b in self.task.ocr(*area, frame=frame, threshold=0.6)))
        if any(re.search(p, text) for p in self.task.lang.home_production.matchers_for_all_locales(key)):
            return text
        return None

    def _ready(self, frame, egg):
        return (
            any(
                e.selected
                and not e.busy
                and e.x == egg.x
                and abs(e.y - egg.y) < 4
                and e.special == egg.special
                and (self.include_special or not e.special)
                for e in visible_eggs(frame)
            )
            and has_card_cost(frame)
            and self._matched_text(frame, (0.774, 0.811, 0.875, 0.864), "start_hatching") is not None
        )

    def _preview(self, egg: Egg, free: int) -> bool:
        """只在仍能定位到原格时点选，等到右页也显示可开工。"""
        task = self.task
        for frame in task.loop(4, raise_if_time_out=False):
            if frame is None or not self.nav.on_building(frame, self.building) or self._notice_visible(frame):
                continue
            if count_idle_slots(task, frame) != free:
                continue
            current = next((e for e in visible_eggs(frame) if e.x == egg.x and abs(e.y - egg.y) < 4), None)
            if current is None or current.special != egg.special:
                continue
            if current.busy or (current.special and not self.include_special):
                return False
            if not current.selected:
                task.click(current.x / 1920, current.y / 1080, after_sleep=0.35)
            elif not has_card_cost(frame):
                return False
            elif self._ready(frame, egg):
                return True
            task.sleep(0.12)
        raise WaitFailedException(task.tr("未能确认选中的奇波蛋可以孵化。"))

    def _card_dialog(self, frame) -> tuple[Box | None, str | None] | None:
        """没有弹窗返回 None。弹窗可见时分别返回本帧允许的操作和已核对的消耗正文。"""
        task = self.task
        confirm = task.find_one(
            FeatureList.confirm_button_2, box=task.box_of_screen(0.565, 0.58, 0.61, 0.65), frame=frame
        )
        if not confirm:
            return None
        # 日文问句会换行，勾选框也随之下移。正文还可能被卡片图标分成两段。
        text = self._matched_text(frame, (0.27, 0.443, 0.73, 0.502), "hatch_card_prompt")
        if not text:
            return None, None
        band = task.box_of_screen(0.34, 0.494, 0.49, 0.55)
        checked = self._remember_icon(frame, band, FeatureList.dialog_remember_check)
        empty = self._remember_icon(frame, band, FeatureList.dialog_remember_uncheck)
        checked_score = checked.confidence if checked else 0
        empty_score = empty.confidence if empty else 0
        if checked_score >= 0.65 and checked_score - empty_score >= 0.1:
            action = confirm
        elif empty_score >= 0.8 and empty_score - checked_score >= 0.1:
            action = empty
        else:
            action = None
        return action, text

    def _remember_icon(self, frame, band: Box, feature: FeatureList) -> Box | None:
        best = self.task.find_one(feature, box=band, frame=frame, threshold=0.55)
        # 720p 时图标只有约 12 像素。相邻像素取均值可补偿缩放产生的半像素偏移。
        if frame.shape[0] < 1080:
            for kernel in ((2, 1), (1, 2), (2, 2)):
                match = self.task.find_one(
                    feature, box=band, frame=frame, threshold=0.55, frame_processor=partial(cv2.blur, ksize=kernel)
                )
                if match and (not best or match.confidence > best.confidence):
                    best = match
        return best
