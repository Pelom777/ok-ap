"""Framework entry point and editor capture."""

import math
import time
from copy import deepcopy
from dataclasses import replace

from src.account.context import AccountScope
from src.account.store import account_key
from src.core.game_lifecycle import wait_with_game_closed
from src.core.game_window import capture_manual_frame
from src.core.local_meta import local_package
from src.core.subroute_settings import runnable_subroutes, subroute_settings
from src.data.page import Page
from src.home.forge import ForgeTargetingOccupiedError
from src.home.market import SaleWindow
from src.home.terminal import HomeTerminal
from src.image.bond_level_up import bond_level_up_visible
from src.image.map_location import locate_player
from src.patrol import Patrol, PatrolPoint, PatrolScheduler
from src.patrol.store import patrol_store
from src.route.base_scheduler import RoutePause
from src.route.store import Route, route_store
from src.route.task import BaseRouteTask
from src.super_queue.model import PRODUCTION, Plan
from src.super_queue.scheduler import Defer, Done, Scheduler, State
from src.super_queue.store import TimingStore, load_selected_plan
from src.tasks.account_session import check_terminal_account
from src.tasks.home_production import ProductionJob, has_production_work
from src.tasks.queue_members import InvalidMember, MemberSession, ReviewRequired, registered
from src.tasks.queue_recovery import MemberRecovery


class SuperQueueTask(BaseRouteTask):
    """Only this task owns the executor while the queue runs. GUI commands never drive the game."""

    ensure_main_on_start = False
    owns_game = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("超级队列")
        self.visible = False
        self.support_schedule_task = True
        self.single_kind = ""
        self.pending_plan: Plan | None = None
        self.queue_context: MemberSession | None = None
        self.progress = None
        self._capturing = False
        self._preparing_member = False
        self._queue = None
        self._home_terminal: HomeTerminal | None = None
        self.sale_window: SaleWindow | None = None
        self.close_game_after: float | None = None
        self._timing: TimingStore | None = None
        self.snapshot: State | None = None
        self._tasks = {}
        self.blocked = set()
        self.wait_message = ""
        self.skip_id = ""
        self.trial = False

    def load_scheduled_plan(self) -> Plan:
        saved = load_selected_plan()
        if saved is None:
            raise ValueError(self.tr("请先在「超级队列」中读取或保存有效方案，再运行计划任务。"))
        name, plan = saved
        if not plan.can_start():
            raise ValueError(self.tr("请先添加并启用成员。"))
        self.logger.info(f"Scheduled Super Queue plan: {name}")
        return plan

    def disable(self):
        # The executor can cancel an enqueued launch before run() consumes the plan.
        if self.pending_plan is not None:
            self.pending_plan = None
            self.trial = False
        super().disable()

    def next_frame(self):
        if self._capturing:
            return capture_manual_frame(self.executor.device_manager)
        return super().next_frame()

    def _inspect_frame(self, frame):
        # 归位时尚未开始移动，空帧交给页面循环跳过。路线运行时仍须立即中止。
        if frame is None and (self._preparing_member or (self.queue_context and self.queue_context.recovering)):
            return
        super()._inspect_frame(frame)

    def _prepare_member(self):
        self._logged_in = False
        self._preparing_member = True
        try:
            self.ensure_main(time_out=self.start_ensure_main_timeout)
        finally:
            self._preparing_member = False

    def capture_point(self, area_id):
        # The editor may start on an already open regional map or on the ordinary HUD.
        # All map reads, including automatic panning and confirmation, need fresh frames.
        self._capturing = True
        try:
            frame = self.next_frame()
            position = locate_player(frame)
            if position is None:
                position = self.get_player_position()
            if position.area_id != area_id:
                raise ValueError(self.tr("地图与巡游路线不符。"))
            return PatrolPoint(position.x, position.z)
        finally:
            self._capturing = False

    def _single(self, key):
        self.executor.check_enabled()
        self.ensure_main(time_out=self.start_ensure_main_timeout)
        if self.single_kind != "patrol":
            try:
                self.run_route(route_store.load(key))
            except RoutePause:
                return
            return
        self.run_patrol(patrol_store.load(key).directory)

    def run_patrol(self, folder):
        self.progress = None
        with local_package(folder / "meta.py") as (meta, source):
            plan = Patrol.parse(source, (source / "patrol.json").read_bytes())
            factory = meta.get("scheduler")
            if not callable(factory):
                raise ValueError("Patrol META needs a scheduler")
            scheduler = factory(self, plan)
            if not isinstance(scheduler, PatrolScheduler) or scheduler.task is not self or scheduler.plan is not plan:
                raise TypeError("Expected a PatrolScheduler bound to this task and plan")
            with self._watch_frames(None, None):
                scheduler.execute()

    @property
    def queue(self) -> Scheduler:
        if self._queue is None:
            raise RuntimeError("Queue not initialized")
        return self._queue

    def _retry_storage(self, operation):
        """只重试可重复的读写。时间记录落盘前不得执行该成员。"""
        for attempt, _ in enumerate(self.loop(time_out=6, yield_frame=False)):
            try:
                return operation()
            except OSError as exc:
                if attempt >= 3:
                    raise
                self.logger.warning(f"Queue storage temporarily unavailable: {exc}")
                self.executor.sleep(0.25 * 2**attempt)
                self.executor.check_enabled()

    def _publish(self):
        if timing := self._timing:
            self._retry_storage(lambda: timing.save(self.queue.state.history))
        # Qt reads a separate copy while the executor continues scheduling.
        self.snapshot = deepcopy(self.queue.state)
        self.queue.dirty = False

    @property
    def home_terminal(self):
        if self._home_terminal is None:
            raise RuntimeError("No active queue plan")
        return self._home_terminal

    def _member_tasks(self):
        if not any(m.kind == "task" for m in self.queue.members.values()):
            return {}
        registered_tasks = registered(self.executor)
        return {m.id: registered_tasks.get(m.target) for m in self.queue.members.values() if m.kind == "task"}

    def _uses_home(self):
        return (
            self.queue.state.plan.production
            or any(m.kind == "order" for m in self.queue.members.values())
            or any(getattr(task, "uses_home", False) for task in self._tasks.values())
        )

    def _check_home(self):
        state = self.queue.state
        if not self._uses_home():
            return False
        snapshot = self.home_terminal.read()
        self.blocked.clear()
        owners = {r.get("owner") for r in snapshot["requests"]}
        work = has_production_work(snapshot)
        now = time.time()
        sale_due = self.sale_window is not None and self.sale_window.next_at(now) <= now
        if sale_due:
            self.queue.wake_home(now)
        for key, member in self.queue.members.items():
            if member.kind == "order" and f"queue/{state.plan.id}/{key}" in owners and key not in state.runs:
                self.blocked.add(key)
                if not member.schedule and state.history[key].result != "pending":
                    self.queue.note(key, now, "pending")
        for key, task in self._tasks.items():
            member = self.queue.members[key]
            # 家园每日会按当前看板更新旧请求，只有切号成员需要等待账本结清。
            if (work or sale_due or state.runs.keys() - {key}) and self._multi_account(member, task):
                self.blocked.add(key)
        return sale_due or (state.plan.production and work)

    @staticmethod
    def _multi_account(member, task):
        if task is None or not getattr(task, "support_multi_account", False):
            return False
        return member.options.get("多账户模式", (task.config or task.default_config).get("多账户模式", False))

    def _load(self, plan):
        if self.trial:
            plan = replace(plan, production=False, members=tuple(m for m in plan.members if not m.schedule))
        plan = replace(plan, account=account_key(plan.account))
        self._timing = None if self.trial else TimingStore(plan)
        history = self._timing.load() if self._timing else {}
        self._queue = Scheduler(State(plan, history=history), single_pass=self.trial)
        self._tasks = self._member_tasks()
        self.blocked.clear()
        self.skip_id = ""
        self.wait_message = ""
        self._home_terminal = HomeTerminal(plan.account)
        self.sale_window = None
        self.close_game_after = None
        self._publish()

    def run(self):
        plan, self.pending_plan = self.pending_plan, None
        key, self.single_route_key = self.single_route_key, None
        failure = None
        try:
            if key:
                return self._single(key)
            if plan is None:
                raise ValueError(self.tr("请从超级队列或家园终端启动。"))
            self._retry_storage(lambda: self._load(plan))
            self._dispatch()
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                if self._queue is not None:
                    self._finish_queue(failure)
            finally:
                self._queue = None
                self._home_terminal = None
                self.sale_window = None
                self.close_game_after = None
                self._timing = None
                self._tasks.clear()
                self.single_kind = ""
                self.trial = False

    def _finish_queue(self, failure):
        state = self.queue.state
        reason = (str(failure) or type(failure).__name__) if failure is not None else ""
        now = time.time()
        for member_id, run in state.runs.items():
            if self.trial and failure is None and run.phase == "retry":
                # 试跑本轮已结束，未到重试时间的成员保留本次实际失败原因。
                self.queue.note(member_id, now, "failed", state.history[member_id].detail)
            else:
                self.queue.note(member_id, now, "stopped", reason if run.phase == "running" else "")
        state.runs.clear()
        self.snapshot = deepcopy(state)
        if self._timing:
            try:
                self._timing.save(state.history)
            except Exception:
                if failure is None:
                    raise
                self.logger.exception("Could not save timing while stopping queue")

    def _dispatch(self):
        queue = self.queue
        state = queue.state
        hibernation_failed_for = None
        for _ in self.loop(time_out=math.inf, yield_frame=False):
            self.executor.check_enabled()
            if self.paused or self.executor.paused:
                self.executor.sleep(0.1)
                continue
            available = self._retry_storage(self._check_home)
            now = time.time()
            key = queue.select(now, production=available, blocked=self.blocked)
            if queue.dirty:
                self._publish()
            if not key:
                if self.trial:
                    return
                home_waiting = (
                    PRODUCTION.id in state.runs and state.runs[PRODUCTION.id].phase == "waiting"
                ) or self.sale_window is not None
                wake_at = queue.next_at
                if self.sale_window is not None:
                    sale_at = self.sale_window.next_at(now)
                    wake_at = sale_at if wake_at is None else min(wake_at, sale_at)
                if (
                    home_waiting
                    and self.close_game_after is not None
                    and wake_at is not None
                    and wake_at - now > self.close_game_after
                    and hibernation_failed_for != wake_at
                ):

                    def _on_closed(due):
                        self.wait_message = (
                            self.tr("已关闭游戏，下次运行") + " " + time.strftime("%m-%d %H:%M:%S", time.localtime(due))
                        )
                        self._publish()

                    def _on_relaunching():
                        self.wait_message = self.tr("正在重新启动游戏…")
                        self._publish()

                    restarted = wait_with_game_closed(
                        self,
                        wake_at,
                        on_closed=_on_closed,
                        on_relaunching=_on_relaunching,
                    )
                    if restarted is True:
                        self.wait_message = ""
                        continue
                    hibernation_failed_for = wake_at
                if queue.next_at:
                    self.wait_message = (
                        self.tr("下次运行") + " " + time.strftime("%m-%d %H:%M:%S", time.localtime(queue.next_at))
                    )
                elif any(h.isolated for h in state.history.values()):
                    self.wait_message = self.tr("待核对")
                elif self.blocked:
                    self.wait_message = self.tr("已有待办")
                else:
                    self.wait_message = self.tr("等待唤醒")
                self.sleep(min(1, max(0.1, (queue.next_at or now + 1) - now)))
                continue
            self.wait_message = ""
            self._run_member(queue.acquire(key, now))
            # A multi-account round leaves the game logged in as the last account.
            if self._multi_account(queue.members[key], self._tasks.get(key)):
                return
            self.sleep(0.25)

    def _run_member(self, run):
        queue = self.queue
        member = queue.members[run.member_id]
        self.info_set(self.tr("轮次"), queue.state.cycle)
        self.info_set(self.tr("当前成员"), member.label or member.target)
        self._publish()
        ctx = MemberSession(self, queue, run)
        try:
            MemberRecovery(ctx).execute()
        finally:
            self.skip_id = ""
        self._publish()
        if member.pause_on_failure and queue.state.history[member.id].result == "failed":
            self.pause()

    def _known_screen(self, frame):
        if bond_level_up_visible(frame) or any(
            self._ui_page_appear_in_frame(page, frame) for page in Page.iter_pages()
        ):
            return True
        if self.queue_context:
            return self.queue_context.panel_exit(self, frame) is not None
        return self.map_panel_visible(frame)

    def _execute(self, ctx):
        m = ctx.member
        if m.kind == "order":
            self.home_terminal.add_request(
                int(m.target),
                m.options.get("quantity", 1),
                owner=f"queue/{self.queue.state.plan.id}/{m.id}",
                kiln=m.options.get("kiln", False),
            )
            return Done()
        if m.kind == "task":
            return ctx.task()
        if m == PRODUCTION:
            # 家园回访与下单成员使用同一方案账号。已有的会话身份仍由终端核验。
            if not self.has_account_binding and not self.current_account_id:
                with self.use_account(AccountScope.load(self.queue.state.plan.account)):
                    return self._produce(ctx)
            return self._produce(ctx)
        try:
            plan = (route_store if m.kind == "route" else patrol_store).load(m.target)
            if isinstance(plan, (Route, Patrol)):
                states = subroute_settings.enabled_states(m.kind, plan)
                if not any(states):
                    raise InvalidMember(self.tr("请先启用至少一条子路线。"))
                if not runnable_subroutes(plan, states):
                    raise InvalidMember(m.target)
            elif not plan.runnable:
                raise InvalidMember(m.target)
        except InvalidMember:
            raise
        except (KeyError, ValueError, OSError) as exc:
            raise InvalidMember(str(exc)) from exc
        self._prepare_member()
        ctx.replay_checkpoint = None
        if m.kind == "route":
            self.run_route(plan)
        else:
            self.run_patrol(plan.directory)
        return ctx.result or Done()

    def _produce(self, ctx):
        check_terminal_account(self, self.home_terminal)
        self._prepare_member()
        job = ProductionJob(self.home_terminal, sale_window=self.sale_window)
        wake_at = 0
        for _ in self.loop(time_out=math.inf, yield_frame=False):
            self.executor.check_enabled()
            now = time.time()
            delay = wake_at - now
            if delay > 0:
                if self.skip_id == ctx.run.id:
                    return Defer(time.time() + 5, {})
                self.sleep(min(delay, 1.0))
                continue
            ctx.replay_checkpoint = None
            before = self.home_terminal.read()
            try:
                status, detail = job.advance(self, produce=ctx.queue.state.plan.production)
            except ForgeTargetingOccupiedError as exc:
                raise ReviewRequired(str(exc)) from exc
            after = self.home_terminal.read()
            if (after["requests"], after["batches"]) != (before["requests"], before["batches"]):
                ctx.progress()
            if status == "waiting":
                if self.skip_id == ctx.run.id:
                    return Defer(time.time() + 5, {})
                # 日常清单还有可运行的项目时，即便只等几秒也先交还操作权。
                waiting_task = any(
                    r.phase == "yielded" and getattr(self._tasks.get(r.member_id), "uses_home", False)
                    for r in ctx.queue.state.runs.values()
                )
                limit = 0 if waiting_task else ctx.queue.state.plan.threshold
                if self.close_game_after is not None:
                    limit = min(limit, self.close_game_after)
                if detail - time.time() > limit:
                    return Defer(detail, {})
                wake_at = detail
            elif status == "blocked":
                reason, message = detail
                if reason == "materials":
                    ctx.queue.state.history[PRODUCTION.id].blocked_until = time.time() + 60
                    return Done("materials")
                raise RuntimeError(message)
            elif status == "done":
                return Done()
            else:
                raise ValueError(status)
