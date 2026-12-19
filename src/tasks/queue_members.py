"""Adapt registered task instances without starting another executor or saving temporary settings."""

import time
from contextlib import contextmanager

from src.account.context import AccountScope
from src.account.override_mixin import AccountOverrideMixin
from src.data.feature_list import FeatureList
from src.data.home_buildings import HomeBuilding
from src.home.harvest import find_levelup_popup
from src.image.button_detector import ButtonThresholds
from src.image.home_buildings import matches_building_detail
from src.image.home_inventory import backpack_visible
from src.image.panel_close import panel_close_visible
from src.image.team_portraits import valid_frame
from src.super_queue.scheduler import Defer, Done, Yield

_PANEL_EXIT = ButtonThresholds.for_dark_button(
    require_backdrop=True, min_backdrop_ratio=0.8, center_x_range=(0.15, 0.85)
)


def _panel_close_button(task, frame):
    """收获、选料和确认框共用白色关闭叉。灰度相关性也会命中被遮罩压暗的下层按钮。"""
    crosses = task.find_feature(
        FeatureList.home_claim_cross,
        box=task.box_of_screen(0.66, 0.008, 0.997, 0.44),
        frame=frame,
        use_gray_scale=True,
        threshold=0.78,
        target_height=1080,
    )
    visible = [box for box in crosses if (box.crop_frame(frame)[:, :, :3].min(axis=2) > 175).mean() >= 0.10]
    return visible[0] if len(visible) == 1 else None


def _panel_exit_button(task, frame):
    """结算、教程等没有关闭叉的界面，只接受唯一且带按钮底色的完整返回或关闭文本。"""
    matches = task.lang.navigation.matchers_for_all_locales("panel_exit")
    if not matches:
        return None
    labels = task.ocr(
        0.15,
        0.595,
        0.945,
        0.976,
        frame=frame,
        match=matches,
        threshold=0.9,
        target_height=1080,
    )
    if len(labels) != 1:
        return None
    x, y = labels[0].center()
    x, y = x / frame.shape[1], y / frame.shape[0]
    box = task.box_of_screen(x - 0.055, y - 0.020, x + 0.055, y + 0.020)
    return task.find_button(box, frame=frame, thresholds=_PANEL_EXIT)


class ReviewRequired(RuntimeError):
    """Do not dispatch more work in this game session."""


class InvalidMember(ValueError):
    """An unavailable target or invalid setting should skip retries."""


def registered(executor):
    return {
        f"{type(t).__module__}.{type(t).__name__}": t
        for t in executor.onetime_tasks
        if getattr(t, "visible", True) and getattr(t, "owns_game", False) is not True
    }


def task_settings(task, options, account):
    """Determine the login mode before selecting anyone's overrides."""
    if not options.keys() <= task.default_config.keys():
        raise InvalidMember(task.tr("任务参数已变化，请重新配置。"))
    for key, value in options.items():
        base = task.default_config[key]
        if base is not None and type(value) is not type(base) and not (type(base) is float and type(value) is int):
            raise InvalidMember(task.tr("任务参数已变化，请重新配置。"))
    controls = {**task.default_config, **(task.config or {}), **options}
    # A switching daily task selects its own identity inside each round.
    scope = AccountScope.load(
        "" if controls.get("多账户模式") else account,
        independent=controls.get("多账户独立配置", True),
    )
    return scope, scope.config_for(task, options)


def task_options(task, options, account):
    return task_settings(task, options, account)[1]


@contextmanager
def _temporary(task, **attrs):
    old = vars(task).copy()
    try:
        vars(task).update(attrs)
        yield
    finally:
        for name in attrs:
            if name in old:
                vars(task)[name] = old[name]
            else:
                vars(task).pop(name, None)


class MemberSession:
    """Cooperative exits happen on the executor thread, after releasing the member's inputs."""

    def __init__(self, host, queue, run):
        self.host = host
        self.queue = queue
        self.run = run
        self.member = queue.members[run.member_id]
        self.entry = run.entry
        self.checkpoint = run.checkpoint
        self.result = None
        self.retry_allowed = True
        self.last = host.active_time()
        self.next_panel_check = 0.0

    def recover_page(self, task, frame) -> bool:
        """归位时处理页面图以外的界面。只处理当前层，下一帧重新判断去向。"""
        if not valid_frame(frame):
            return False
        if task.find_one(FeatureList.home_hatch_result, frame=frame):
            task.click(0.5, 0.93)
        elif find_levelup_popup(task, frame) or task.find_one(FeatureList.big_month_card_levelup_popup, frame=frame):
            task.click(task.safe_box)
        elif close := _panel_close_button(task, frame):
            task.click(close)
        elif (
            panel_close_visible(frame)
            or task.find_one(FeatureList.close_button, frame=frame)
            or backpack_visible(frame)
        ):
            task.send_key("esc")
        else:
            # 遍历建筑、OCR 和地形配准较慢，只在没有更明确的退出入口时检查。
            if task.active_time() < self.next_panel_check:
                return False
            self.next_panel_check = task.active_time() + 1
            # 装备和采集类建筑不用普通生产队列布局，按各自的详情图标及产物预览核对。
            if any(
                matches_building_detail(frame, building)
                for building in HomeBuilding
                if building.equipment_layout or building.collection_layout
            ):
                task.send_key("esc")
            elif button := _panel_exit_button(task, frame):
                task.click(button)
            elif arrow := task.find_one(
                FeatureList.tutorial_arrow_right, frame=frame, threshold=0.96, target_height=1080
            ):
                # 教程末页才有关闭按钮，灰色的下一页箭头不能点击。
                task.click(arrow)
            elif task.map_panel_visible(frame):
                task.send_key("esc", down_time=0.08)
            else:
                return False
        return True

    def elapsed(self):
        now = self.host.active_time()
        elapsed = max(0, now - self.last)
        self.run.active += elapsed
        self.run.idle += elapsed
        self.last = now

    def check(self):
        self.elapsed()
        if self.member.stall_timeout and self.run.idle >= self.member.stall_timeout:
            raise TimeoutError(self.host.tr("成员长时间没有进展。"))

    def progress(self):
        self.elapsed()
        self.run.idle = 0

    def should_yield(self, *, allow_preemption=True):
        self.host.executor.check_enabled()
        if self.host.skip_id == self.run.id:
            return True
        if not allow_preemption:
            return False
        priority = self.queue.priority(self.run.member_id)
        return self.queue.select(time.time(), above=priority, blocked=self.host.blocked) is not None

    def boundary(self, checkpoint, *, final=False, allow_preemption=True):
        """True tells the caller to return now. It must not enter another game step."""
        self.progress()
        if not final and self.should_yield(allow_preemption=allow_preemption):
            self.result = Yield(checkpoint)
            return True
        return False

    def task(self):
        task = registered(self.host.executor).get(self.member.target)
        if task is None:
            raise InvalidMember(self.member.target)
        plan = self.queue.state.plan
        scope, config = task_settings(task, self.member.options, plan.account)
        binding = (
            task.use_account(scope, config=config)
            if isinstance(task, AccountOverrideMixin)
            else _temporary(task, config=config, current_account_id=scope.account_id, current_user="")
        )
        with (
            binding,
            _temporary(
                task,
                info={},
                _logged_in=False,
                queue_context=self,
                queue_production=plan.production,
                active_time=self.host.active_time,
                daily_runner=None,
                running=True,
                _enabled=True,
                _paused=False,
                exit_after_task=False,
            ),
        ):
            launch = bool(getattr(self.host, "_launch_ensure_main", False))
            should_ensure = (
                task.should_ensure_main_before_run(launch_ensure_main=launch)
                if hasattr(task, "should_ensure_main_before_run")
                else getattr(task, "should_ensure_main_on_start", lambda: False)()
            )
            if should_ensure:
                task.ensure_main(time_out=task.start_ensure_main_timeout)
                self.host._launch_ensure_main = False
            # Only opt-in tasks can repeat a failed run() without duplicating side effects.
            self.retry_allowed = getattr(task, "queue_replay_safe", False) is True
            try:
                with (
                    _temporary(self.host, needs_frame=getattr(task, "needs_frame", True)),
                    self.host.use_sleep_check(task.sleep_check, task.sleep_check_interval),
                ):
                    returned = task.run()
            finally:
                if launch and getattr(task, "_logged_in", False):
                    self.host._launch_ensure_main = False
            if (
                launch
                and getattr(self.host, "_launch_ensure_main", False)
                and (
                    getattr(task, "ensure_main_on_launch", True)
                    or (getattr(task, "support_multi_account", False) and not config.get("多账户模式", False))
                )
            ):
                # e.g. single-account DailyTask delegates ensure_main() to DailyTaskRunner.
                self.host._launch_ensure_main = False
            if self.result is not None:
                return self.result
            if isinstance(returned, (Yield, Defer, Done)):
                return returned
            if task.daily_runner and task.daily_runner.final_summary.get("status") == "未开始":
                return Done("skipped")
            if returned is False or (task.daily_runner and task.daily_runner.final_summary.get("all_fail_tasks")):
                # A known negative outcome is terminal. Do not replay an entire daily round.
                return Done("failed", task.tr("任务执行失败"))
            return Done()
