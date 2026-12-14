"""逐行检查家园孵化柱并领取已孵化的奇波。"""

from ok import Box, WaitFailedException

from src.data.feature_list import FeatureList
from src.data.page import page_home, page_home_building, page_main
from src.icons import Icons
from src.image.button_detector import ButtonThresholds
from src.tasks.onetime.home_building_task import HomeBuildingTask

# 左侧「危机讨伐」通知的浅色倒计时条会盖住领取区。限制字带宽高比和密度，排除队列里的蛋。
_NOTICE_TIMER = ButtonThresholds.for_light_button(
    text_upper=(180, 100, 180),
    backdrop_lower=(0, 0, 205),
    min_backdrop_ratio=0.78,
    center_x_range=(0.05, 0.95),
    min_band_aspect=3,
    max_band_density=0.65,
)
# 右侧纸页倾斜，分别取「多人挑战」「单人挑战」按钮内侧。
_CHALLENGE_BOXES = ((0.610, 0.780, 0.700, 0.808), (0.740, 0.805, 0.830, 0.833))
_CHALLENGE_BUTTON = ButtonThresholds.for_dark_button(
    require_backdrop=True, min_backdrop_ratio=0.75, center_x_range=(0.1, 0.9)
)


class HatchClaimFailed(WaitFailedException):
    """未能确认本次孵化领取，交给日常编排决定能否继续。"""


class _LeftHatchStation(HatchClaimFailed):
    """退出危机讨伐后回到了外层页面，原建筑列表的位置已经失效。"""


class HomeHatchTask(HomeBuildingTask):
    """处理孵化柱中已完成的孵化。"""

    MAX_CLAIMS = 4
    MAX_BUILDINGS = 3
    building_feature = FeatureList.home_hatch_station

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visible = False
        self.name = "自动孵化"
        self.description = "目前仅支持收取"
        self.icon = Icons.Task

    def run(self) -> None:
        try:
            super().run()
        except _LeftHatchStation:
            self.logger.warning("孵化领取：退出危机讨伐后已离开孵化柱，重新扫描一次建筑列表")
            super().run()

    def _challenge_visible(self, frame) -> bool:
        return all(
            self.find_button(self.box_of_screen(*bounds), frame=frame, thresholds=_CHALLENGE_BUTTON)
            for bounds in _CHALLENGE_BOXES
        )

    def _notice_visible(self, frame) -> bool:
        return (
            self.find_button(self.box_of_screen(0.070, 0.540, 0.127, 0.570), frame=frame, thresholds=_NOTICE_TIMER)
            is not None
        )

    def _claim_once(self, area: Box, index: int) -> bool:
        """只有看到结果并回到生产队列才计数。通知消失后重新定位篮子。"""
        empty_since = None
        attempts = 0
        closing_result = False
        returning = False
        # 每个阶段沿用 10 秒超时。通知可能持续数十秒，等待其消失也受单次领取总时限约束。
        phase_start = self.active_time()
        for frame in self.loop(45, raise_if_time_out=False):
            now = self.active_time()
            if now - phase_start > 10:
                break
            if frame is None:
                empty_since = None
                continue

            if self.find_one(FeatureList.home_hatch_result, frame=frame):
                if not closing_result:
                    closing_result = True
                    phase_start = now
                self.click(0.5, 0.93, after_sleep=1)
                continue

            if not self._production_queue_visible(frame):
                empty_since = None
                if self._challenge_visible(frame):
                    if not returning:
                        self.logger.warning("孵化领取：误入危机讨伐，返回孵化柱")
                        self.send_key("esc", after_sleep=1)
                        returning = True
                        phase_start = now
                elif returning and any(
                    self._ui_page_appear_in_frame(page, frame) for page in (page_home_building, page_home, page_main)
                ):
                    raise _LeftHatchStation(self.tr("未能确认孵化领取结果。"))
                continue

            if closing_result:
                return True
            if self._notice_visible(frame):
                empty_since = None
                phase_start = now
                self.sleep(0.2)
                continue

            if attempts >= 3:
                self.sleep(0.1)
                continue
            if basket := self.find_one(FeatureList.home_hatch_collect, box=area, frame=frame):
                if not attempts:
                    # 重试只在同一格重新找篮子，避免结果动画出现前抢点另一格。
                    area = basket.scale(1.5)
                    phase_start = now
                attempts += 1
                returning = False
                self.logger.info(f"孵化领取：第 {index} 次领取，尝试 {attempts}")
                self.click_box(basket, after_sleep=1)
            elif not attempts:
                # 仅在未点击且队列持续可见时判空，过场和点击后短暂消失的篮子不算完成。
                if empty_since is None:
                    empty_since = now
                elif now - empty_since >= 2:
                    return False

        self.logger.warning(f"孵化领取：第 {index} 次领取未确认，尝试 {attempts} 次")
        raise HatchClaimFailed(self.tr("未能确认孵化领取结果。"))

    def process_building(self) -> None:
        """领取当前孵化柱中已完成的奇波，最多领取四次。"""
        claim_area = self.box_of_screen(0.18, 0.49, 0.25, 0.90)
        claimed = 0
        for _ in range(self.MAX_CLAIMS):
            if not self._claim_once(claim_area, claimed + 1):
                break
            claimed += 1
        self.logger.info(f"孵化领取：本柱完成 {claimed} 次领取")
