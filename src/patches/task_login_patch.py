"""ok-script 3.0.27 任务启动登录补丁：任意任务启动前统一处理登录并返回主界面。

背景：原本只有一键日常（DailyTaskRunner）会在运行前调用 ensure_main() 处理登录页、
加载画面、小月卡与领奖弹窗，其他一次性任务、自定义任务或仅通过顶部开始按钮启动
触发任务时无法完成登录。

本补丁通过两个入口覆盖全部启动方式：
1. 一次性任务执行前（TaskExecutor._prepare_task_for_run）：重置登录状态，并在任务开启
   should_ensure_main_on_start()，或本次刚由脚本拉起游戏/从云游戏大厅进入串流且任务未
   显式排除时（如 SuperQueueTask、ChiyoTask、HomeProductionTask 等），统一在执行 run() 前
   调用 ensure_main() 完成登录并回到主界面。仅多账户切号任务（含首个立即执行成员为多账户
   任务的超级队列）与调试类任务保留原页面；经 DailyFeature 或 run_task_by_class 调用的子任务
   不经过此入口，不会重复归位。
2. 仅启动游戏或仅运行触发任务（StartController._do_start 未启用任何一次性任务）：
   在执行器首次调度前检查一次是否刚拉起游戏或当前正处于登录/小月卡/加载阶段；
   若是则完成登录并稳定回到主界面，若已在游戏内则不干预，避免误触返回或打断游玩。

升级 ok-script 前复核 StartController 与 TaskExecutor 契约。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from functools import wraps
from typing import Protocol, cast

from ok import FinishedException, Logger, TaskDisabledException, og
from ok.core.events import EventSignal, communicate
from ok.task.TaskExecutor import error_screenshot_name
from ok.util.process import prevent_sleeping

from src.core.base_game_task import BaseGameTask
from src.interaction.child_session import device_uses_child_session, track_child_session_launch

logger = Logger.get_logger(__name__)

_PATCH_INSTALLED = False
_start_state = threading.local()


class _LoginEventBus(Protocol):
    notification: EventSignal
    starting_emulator: EventSignal
    task: EventSignal
    screenshot: EventSignal


class _FallbackApp:
    @staticmethod
    def tr(message: str) -> str:
        return message


class _StartupLoginHelper(BaseGameTask):
    """处理仅启动游戏或仅运行触发任务时的登录到主界面流程。"""

    ensure_main_on_start = False

    def __init__(self, executor, app):
        super().__init__(executor, app)
        self.name = "StartupLogin"

    def is_task_disabled(self) -> bool:
        executor = self.executor
        if executor.exit_event.is_set() or executor.paused or executor.exclusive_owner is not None:
            return True
        lock = getattr(executor, "lock", None)
        if lock is not None:
            with lock:
                if getattr(executor, "_job_queue", None) or getattr(executor, "onetime_task_queue", None):
                    return True
        elif getattr(executor, "_job_queue", None) or getattr(executor, "onetime_task_queue", None):
            return True
        return any(task.enabled for task in getattr(executor, "onetime_tasks", ()))

    def _check_interrupted(self) -> None:
        if self.executor.exit_event.is_set():
            raise FinishedException()
        if self.is_task_disabled():
            raise TaskDisabledException()

    def next_frame(self, time_out: float = 6.0):
        deadline = self.active_time() + time_out
        for _ in self.loop(time_out, yield_frame=False, raise_if_time_out=False):
            self._check_interrupted()
            if self.executor.can_capture():
                remaining = max(0.05, deadline - self.active_time())
                frame = self.executor.next_frame(time_out=min(0.1, remaining))
                self._check_interrupted()
                if frame is not None:
                    return frame
            remaining = deadline - self.active_time()
            if remaining > 0:
                self.executor._wait_for_activity(min(0.1, remaining))
        return None

    def sleep(self, timeout):
        if timeout <= 0:
            return True
        deadline = self.active_time() + timeout
        for _ in self.loop(timeout, yield_frame=False, raise_if_time_out=False):
            self._check_interrupted()
            remaining = deadline - self.active_time()
            if remaining > 0:
                self.executor._wait_for_activity(min(remaining, 0.1))
        return True


def _resolve_app(executor):
    app = getattr(og, "app", None)
    if app is not None:
        return app
    for tasks in (getattr(executor, "onetime_tasks", ()), getattr(executor, "trigger_tasks", ())):
        for task in tasks:
            task_app = getattr(task, "_app", None)
            if task_app is not None:
                return task_app
    return _FallbackApp()


def _member_skips_launch_ensure_main(member, registered_tasks) -> bool:
    if member.kind != "task":
        return False
    member_task = registered_tasks.get(member.target)
    if member_task is None:
        return False
    if getattr(member_task, "support_multi_account", False):
        defaults = {
            **(getattr(member_task, "default_config", None) or {}),
            **(getattr(member_task, "config", None) or {}),
        }
        options = member.options or {}
        if options.get("多账户模式", defaults.get("多账户模式", False)):
            return True
    if not getattr(member_task, "needs_frame", True):
        return True
    return not getattr(member_task, "ensure_main_on_launch", True) and not member_task.should_ensure_main_on_start()


def _first_queue_member(task: BaseGameTask):
    from dataclasses import replace

    from src.account.store import account_key
    from src.super_queue.model import Plan
    from src.super_queue.scheduler import Scheduler, State
    from src.super_queue.store import TimingStore

    pending_plan = getattr(task, "pending_plan", None)
    if not isinstance(pending_plan, Plan) or not pending_plan.members:
        return None
    trial = bool(getattr(task, "trial", False))
    plan = pending_plan
    if trial:
        plan = replace(plan, production=False, members=tuple(m for m in plan.members if not m.schedule))
    plan = replace(plan, account=account_key(plan.account))
    try:
        history = {} if trial else TimingStore(plan).load()
    except (OSError, ValueError, TypeError):
        history = {}
    scheduler = Scheduler(State(plan, history=history))
    blocked = {m.id for m in scheduler.members.values() if m.kind == "order"}
    now = time.time()
    key = scheduler.select(now, production=False, blocked=blocked)
    if key is None and scheduler.next_at is not None:
        key = scheduler.select(scheduler.next_at, production=False, blocked=blocked)
    if key is None:
        return None
    return scheduler.members.get(key)


def _requires_login_page(task: BaseGameTask) -> bool:
    """多账户或首个成员显式排除归位时保留当前/登录页，不提前进入主界面。"""
    if getattr(task, "support_multi_account", False) and (task.config or {}).get("多账户模式", False):
        return True
    first_member = _first_queue_member(task)
    if first_member is None:
        return False
    from src.tasks.queue_members import registered

    return _member_skips_launch_ensure_main(first_member, registered(task.executor))


def _should_ensure_main_before_run(task: BaseGameTask, *, launch_ensure_main: bool) -> bool:
    """统一判断一次性任务执行前是否需要先进入主界面。"""
    if task.should_ensure_main_on_start():
        return True
    if not launch_ensure_main:
        return False
    if not getattr(task, "needs_frame", True) or not getattr(task, "ensure_main_on_launch", True):
        return False
    return not _requires_login_page(task)


def _has_active_onetime_task(executor) -> bool:
    lock = getattr(executor, "lock", None)
    if lock is not None:
        with lock:
            if any(task.enabled for task in getattr(executor, "onetime_task_queue", ())):
                return True
    elif any(task.enabled for task in getattr(executor, "onetime_task_queue", ())):
        return True
    return any(task.enabled for task in getattr(executor, "onetime_tasks", ()))


def _prepare_host_start(task, exit_after):
    if task.enabled and task.paused:
        return None
    if any(getattr(task, key, None) is not None for key in ("pending_plan", "requested_store", "single_route_key")):
        # A manual run shares the host with schedules. Do not inherit -e from a stopped run.
        task.exit_after_task = exit_after
        return None

    # ok-script 3.0.27 的计划任务用 -t 模块路径.类名。旧路线快捷方式的数字序号可能指向同一宿主。
    target = getattr(og.ok, "args", {}).get("task")
    load_plan = getattr(task, "load_scheduled_plan", None)
    if (
        not task.enabled
        and not task.running
        and task.support_schedule_task
        and callable(load_plan)
        and isinstance(target, str)
        and target.rsplit(".", 1)[-1] == type(task).__name__
    ):
        task.pending_plan = load_plan()
        task.trial = False
        return task.pending_plan
    raise ValueError(task.tr("请从超级队列或家园终端启动。"))


def _run_startup_login(executor, *, launched: bool) -> bool:
    """在未指定一次性任务时检查并处理登录流程。被中断时返回 True。"""
    helper = _StartupLoginHelper(executor, _resolve_app(executor))
    try:
        if not launched:
            frame = helper.next_frame(time_out=1.0)
            if frame is None or not helper.is_login_screen(frame):
                return False
        interaction = getattr(executor, "interaction", None)
        if interaction is not None:
            interaction.on_run()
        logger.info("startup login detected, ensuring main page")
        prevent_sleeping(True)
        try:
            helper.ensure_main(esc=True, time_out=helper.start_ensure_main_timeout)
        finally:
            prevent_sleeping(False)
        return False
    except FinishedException:
        raise
    except TaskDisabledException:
        logger.info("startup login interrupted")
        return True
    except Exception as exc:
        logger.error(f"startup login failed: {exc}", exc)
        bus = cast(_LoginEventBus, communicate)
        bus.notification.emit(str(exc), helper.name, True, True, None, None, None)
        frame = getattr(executor, "_frame", None)
        if frame is None:
            frame = getattr(executor, "_last_frame", None)
        if frame is not None:
            bus.screenshot.emit(frame, error_screenshot_name(helper, exc), True, None)
        return False


def _require_upstream_contract(TaskExecutor, StartController) -> None:
    executor_required = (
        "_prepare_task_for_run",
        "start",
        "next_task",
        "execute",
        "can_capture",
        "_wait_for_activity",
    )
    missing_executor = [name for name in executor_required if not hasattr(TaskExecutor, name)]
    if missing_executor:
        raise RuntimeError(f"task_login_patch missing TaskExecutor attrs: {missing_executor}")
    controller_required = (
        "start",
        "_resolve_task",
        "_do_start",
        "_mark_task_enabled",
        "is_task_pending",
        "start_device",
    )
    missing_controller = [name for name in controller_required if not hasattr(StartController, name)]
    if missing_controller:
        raise RuntimeError(f"task_login_patch missing StartController attrs: {missing_controller}")


class _PatchableTaskExecutor(Protocol):
    _prepare_task_for_run: Callable[..., object]
    start: Callable[..., object]
    next_task: Callable[..., tuple]


class _PatchableStartController(Protocol):
    start: Callable[..., object]
    _mark_task_enabled: Callable[..., object]
    _do_start: Callable[..., object]
    start_device: Callable[..., object]


def install_task_login_patch():
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from ok.core.start_controller import StartController
    from ok.task.TaskExecutor import TaskExecutor

    _require_upstream_contract(TaskExecutor, StartController)

    original_prepare_task_for_run = TaskExecutor._prepare_task_for_run
    original_executor_start = TaskExecutor.start
    original_next_task = TaskExecutor.next_task
    original_start = StartController.start
    original_enable = StartController._mark_task_enabled
    original_do_start = StartController._do_start
    original_start_device = StartController.start_device

    @wraps(original_prepare_task_for_run)
    def prepare_task_for_run(self, is_trigger_task):
        original_prepare_task_for_run(self, is_trigger_task)
        if is_trigger_task:
            return
        launch_ensure_main = bool(
            getattr(self, "_pending_launch_ensure_main", False) or getattr(self, "_startup_login_launched", False)
        )
        self._startup_login_pending = False
        self._startup_login_launched = False
        self._pending_launch_ensure_main = False
        task = getattr(self, "current_task", None)
        if not isinstance(task, BaseGameTask):
            return
        task._logged_in = False
        if not _should_ensure_main_before_run(task, launch_ensure_main=launch_ensure_main):
            return
        logger.info(f"ensure main before running onetime task: {task.name}")
        prevent_sleeping(True)
        try:
            task.ensure_main(time_out=task.start_ensure_main_timeout)
        finally:
            prevent_sleeping(False)

    @wraps(original_start_device)
    def start_device(self, initial_refresh_done=False):
        dm = getattr(og, "device_manager", None)
        device = dm.get_preferred_device() if dm is not None else None
        if device_uses_child_session(dm, device):
            launched_by_script = False

            def mark_launched():
                nonlocal launched_by_script
                launched_by_script = True

            with track_child_session_launch(dm, mark_launched):
                ok = original_start_device(self, initial_refresh_done=initial_refresh_done)
        else:
            launched_by_script = bool(device and not device.get("connected"))
            ok = original_start_device(self, initial_refresh_done=initial_refresh_done)
        if ok and getattr(_start_state, "in_do_start", False):
            _start_state.launched = launched_by_script or bool(getattr(self, "_last_start_entered_cloud", False))
        return ok

    def conflicts(task, controller=None):
        executor = getattr(og, "executor", None)
        if task is None or executor is None:
            return False
        owns = getattr(task, "owns_game", False) is True
        return (owns and bool(getattr(executor, "current_job", None))) or any(
            t is not task
            and (owns or getattr(t, "owns_game", False) is True)
            and (t.enabled or t.running or (controller is not None and controller.is_task_pending(t)))
            for t in getattr(executor, "onetime_tasks", ())
        )

    def reject(task):
        bus = cast(_LoginEventBus, communicate)
        bus.task.emit(task)
        bus.notification.emit(task.tr("请先停止正在运行的任务。"), task.name, True, False, None, None, None)

    @wraps(original_start)
    def start(self, task=None, exit_after=False):
        # The framework drains *all* pending requests after starting the game.
        # A request made during startup may never reach its own _do_start.
        resolved = self._resolve_task(task)
        if not isinstance(resolved, int) and conflicts(resolved, self):
            reject(resolved)
            return
        return original_start(self, task, exit_after)

    @wraps(original_enable)
    def enable(task):
        # Check once more after the pending list was drained (including
        # enable_after_start tasks and races between callers).
        if conflicts(task):
            reject(task)
            return
        return original_enable(task)

    @wraps(original_do_start)
    def do_start(self, task=None, exit_after=False):
        scheduled_plan = None
        if task is not None and not isinstance(task, int):
            if conflicts(task, self):
                cast(_LoginEventBus, communicate).starting_emulator.emit(True, self.tr("请先停止正在运行的任务。"), 0)
                return False
            if getattr(task, "owns_game", False) is True:
                try:
                    scheduled_plan = _prepare_host_start(task, exit_after)
                except ValueError as exc:
                    cast(_LoginEventBus, communicate).starting_emulator.emit(True, str(exc), 0)
                    return False
        prev_in = getattr(_start_state, "in_do_start", False)
        prev_armed = getattr(_start_state, "armed", False)
        prev_launched = getattr(_start_state, "launched", False)
        _start_state.in_do_start = True
        _start_state.armed = True
        _start_state.launched = False
        try:
            return original_do_start(self, task=task, exit_after=exit_after)
        finally:
            # A cancelled or failed launch never reaches SuperQueueTask.run() to consume the request.
            if (
                task is not None
                and scheduled_plan is not None
                and not task.enabled
                and task.pending_plan is scheduled_plan
            ):
                task.pending_plan = None
            _start_state.in_do_start = prev_in
            _start_state.armed = prev_armed
            _start_state.launched = prev_launched

    @wraps(original_executor_start)
    def executor_start(self):
        if getattr(_start_state, "armed", False):
            _start_state.armed = False
            launched = bool(getattr(_start_state, "launched", False))
            if _has_active_onetime_task(self):
                self._startup_login_pending = False
                self._startup_login_launched = False
                self._pending_launch_ensure_main = launched
            else:
                self._startup_login_pending = True
                self._startup_login_launched = launched
                self._pending_launch_ensure_main = False
        return original_executor_start(self)

    @wraps(original_next_task)
    def next_task(self):
        if _has_active_onetime_task(self):
            if getattr(self, "_startup_login_launched", False):
                self._pending_launch_ensure_main = True
            self._startup_login_pending = False
            self._startup_login_launched = False
            return original_next_task(self)
        if getattr(self, "_startup_login_pending", False):
            launched = bool(getattr(self, "_startup_login_launched", False))
            if launched or self.can_capture():
                self._startup_login_pending = False
                self._startup_login_launched = False
                if _run_startup_login(self, launched=launched):
                    if launched and _has_active_onetime_task(self):
                        self._pending_launch_ensure_main = True
                    wake = getattr(self, "_wake_executor", None)
                    if callable(wake):
                        wake()
                    return None, False, False
        return original_next_task(self)

    target_executor = cast(_PatchableTaskExecutor, TaskExecutor)
    target_executor._prepare_task_for_run = prepare_task_for_run
    target_executor.start = executor_start
    target_executor.next_task = next_task

    target_controller = cast(_PatchableStartController, StartController)
    target_controller.start = start
    target_controller._mark_task_enabled = staticmethod(enable)
    target_controller._do_start = do_start
    target_controller.start_device = start_device

    _PATCH_INSTALLED = True
    logger.info("task_login_patch installed")
