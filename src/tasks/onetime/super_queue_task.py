"""Framework entry point and editor capture."""

import math
import time
from copy import deepcopy
from dataclasses import replace

from ok import CannotFindException, FinishedException, TaskDisabledException, WaitFailedException
from ok.task.exceptions import CaptureBusyException, CaptureException

from src.account.store import account_key
from src.core.base_mixin.map_mixin import MapLockedError, MapUnavailableError, WaypointLockedError
from src.core.game_window import capture_manual_frame
from src.core.local_meta import local_package
from src.data.page import PageNotFoundError
from src.home.orders.board import OrderBoard
from src.home.reading import HomeReadError
from src.home.scheduler import TerminalRunner
from src.home.terminal import terminal_store
from src.image.map_location import locate_player
from src.interaction.mouse import InputFocusError
from src.patrol import Patrol, PatrolPoint, PatrolScheduler
from src.patrol.store import patrol_store
from src.route.base_scheduler import RoutePause
from src.route.navigation import RouteInputReleaseError, RouteNavigationError
from src.route.store import route_store
from src.route.task import BaseRouteTask
from src.super_queue.model import PRODUCTION, Plan
from src.super_queue.scheduler import Defer, Done, Entry, Scheduler, State, Yield
from src.super_queue.store import TimingStore, load_selected_plan
from src.tasks.account_session import resolve_ledger_accounts
from src.tasks.queue_members import InvalidMember, MemberSession, ReviewRequired, registered

_SCREEN_ERRORS = (
    PageNotFoundError,
    RouteNavigationError,
    MapUnavailableError,
    HomeReadError,
    CannotFindException,
    WaitFailedException,
    TimeoutError,
)


class SuperQueueTask(BaseRouteTask):
    """Only this task owns the executor while the queue runs. GUI commands never drive the game."""

    ensure_main_on_start = False
    ensure_main_on_launch = False  # 延迟到实际锁定成员后再归位，避免耗时归位跨过预约时间导致多账户无法切号。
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
        self._launch_ensure_main = False
        self._queue = None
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
        self._launch_ensure_main = False
        super().disable()

    def next_frame(self):
        if self._capturing:
            return capture_manual_frame(self.executor.device_manager)
        return super().next_frame()

    def _inspect_frame(self, frame):
        # 归位时尚未开始移动，空帧交给页面循环跳过。路线运行时仍须立即中止。
        if frame is None and self._preparing_member:
            return
        super()._inspect_frame(frame)

    def _prepare_member(self):
        self._logged_in = False
        self._preparing_member = True
        try:
            self.ensure_main(time_out=self.start_ensure_main_timeout)
            self._launch_ensure_main = False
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
        self._launch_ensure_main = False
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

    def _publish(self):
        if self._timing:
            self._timing.save(self.queue.state.history)
        # Qt reads a separate copy while the executor continues scheduling.
        self.snapshot = deepcopy(self.queue.state)
        self.queue.dirty = False

    @property
    def home_store(self):
        return terminal_store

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
        ledger = self.home_store.read()
        self.blocked.clear()
        for key, task in self._tasks.items():
            m = self.queue.members[key]
            if (
                ((ledger.running or ledger.uncertain) and not m.target.endswith(".TestScreenshotTask"))
                or (state.plan.production and ledger.deliver_after and getattr(task, "submits_home_orders", False))
                or ((ledger.unsettled or state.runs.keys() - {m.id}) and self._multi_account(m, task))
            ):
                self.blocked.add(m.id)
        if ledger.uncertain or (ledger.running and not ledger.slots):
            self.blocked.add(PRODUCTION.id)
            if state.plan.production:
                raise ReviewRequired(self.tr("有批次尚未核实入包，请检查游戏后更新库存。"))
        for req in ledger.pending:
            if req.owner in self.queue.members and req.owner not in state.runs:
                m = self.queue.members[req.owner]
                if m.kind == "order":
                    self.blocked.add(req.owner)
                    if not m.schedule and state.history[req.owner].result != "pending":
                        self.queue.note(req.owner, time.time(), "pending")
        return bool(ledger.pending or ledger.slots or ledger.deliver_after)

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
        self._queue = Scheduler(State(plan, history=history))
        self._tasks = self._member_tasks()
        self.blocked.clear()
        self.skip_id = ""
        self.wait_message = ""
        if self._uses_home() and self.home_store.read().account != plan.account:
            try:
                with self.home_store.edit() as ledger:
                    resolve_ledger_accounts(ledger)
                    if ledger.account != plan.account:
                        ledger.bind_empty(plan.account)
            except ValueError as exc:
                raise ReviewRequired(self.tr("请核对账号与家园终端的归属。")) from exc
        self._publish()

    def run(self):
        plan, self.pending_plan = self.pending_plan, None
        key, self.single_route_key = self.single_route_key, None
        try:
            if key:
                return self._single(key)
            if plan is None:
                raise ValueError(self.tr("请从超级队列或家园终端启动。"))
            self._load(plan)
            self._dispatch()
        finally:
            if self._queue is not None:
                state = self.queue.state
                for member_id in state.runs:
                    self.queue.note(member_id, time.time(), "stopped")
                state.runs.clear()
                self._publish()
            self._queue = None
            self._timing = None
            self._tasks.clear()
            self.single_kind = ""
            self.trial = False
            self._launch_ensure_main = False

    def _dispatch(self):
        queue = self.queue
        state = queue.state
        for _ in self.loop(time_out=math.inf, yield_frame=False):
            self.executor.check_enabled()
            if self.paused or self.executor.paused:
                self.executor.sleep(0.1)
                continue
            available = self._check_home()
            if self.trial:
                self.blocked.update(k for k, history in state.history.items() if history.end is not None)
            now = time.time()
            key = queue.select(now, production=available, blocked=self.blocked)
            if queue.dirty:
                self._publish()
            if not key:
                if self.trial:
                    return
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
        ctx = self.queue_context = MemberSession(self, queue, run)
        check_popup = False
        try:
            self.executor.check_enabled()
            result = self._execute(ctx)
            ctx.elapsed()
            if self.skip_id == run.id and member != PRODUCTION:
                result = Done("skipped")
            queue.apply(run, result, time.time())
        except (FinishedException, TaskDisabledException, RouteInputReleaseError, InputFocusError, ReviewRequired):
            raise
        except Exception as exc:
            self.logger.exception(f"Queue member {member.id} failed")
            permanent = isinstance(exc, (InvalidMember, FileNotFoundError, MapLockedError, WaypointLockedError))
            check_popup = (
                not permanent
                and isinstance(exc, _SCREEN_ERRORS)
                and member.kind != "order"
                and getattr(self._tasks.get(member.id), "needs_frame", True)
            )
            queue.fail(
                run,
                time.time(),
                exc,
                retry=ctx.retry_allowed,
                permanent=permanent,
            )
        finally:
            self.queue_context = None
            self.skip_id = ""
        if check_popup:
            self._recover_bond_level_up()
        self._publish()
        if member.pause_on_failure and queue.state.history[member.id].result == "failed":
            self.pause()

    def _recover_bond_level_up(self):
        # 成员已释放输入。只清除已识别的遮挡，保留原来的失败结果和重试策略。
        try:
            for frame in self.loop(time_out=3, raise_if_time_out=False):
                if frame is None or self.is_loading_screen(frame):
                    continue
                if not self._handle_bond_level_up(frame):
                    return
        except (CaptureBusyException, CaptureException, RouteNavigationError, TimeoutError) as exc:
            self.logger.warning(f"Cannot check for bond level-up after member failure: {exc}")

    def _execute(self, ctx):
        m = ctx.member
        if m.kind == "order":
            with terminal_store.edit() as state:
                added = state.queue_order(
                    m.id, int(m.target), m.options.get("quantity", 1), kiln=m.options.get("kiln", False)
                )
            return Done() if added else Done("pending")
        if m.kind == "task":
            return ctx.task()
        if m == PRODUCTION:
            return self._produce(ctx)
        try:
            plan = (route_store if m.kind == "route" else patrol_store).load(m.target)
            if not plan.runnable:
                raise InvalidMember(m.target)
        except (KeyError, ValueError, OSError) as exc:
            raise InvalidMember(str(exc)) from exc
        self._prepare_member()
        if m.kind == "route":
            self.run_route(plan)
        else:
            self.run_patrol(plan.directory)
        return ctx.result or Done()

    def _produce(self, ctx):
        state = terminal_store.read()
        self._prepare_member()
        if state.deliver_after and state.delivery <= state.stock and not state.running and not state.stale:
            ctx.retry_allowed = False
            # Disarm before clicking. Always reopen the board and verify each current card.
            with terminal_store.edit() as current:
                current.deliver_after = 0
                current.stale = True

            def acknowledge(order):
                with terminal_store.edit() as current:
                    current.confirm_delivery(order)

            scan = OrderBoard(self).scan(planned=state.delivery_orders, on_delivery=acknowledge)
            if scan.submitted != state.deliver_after or terminal_store.read().delivery:
                raise ReviewRequired(self.tr("订单未全部确认交付，请核对看板和终端预留。"))
            return Done()
        visit = TerminalRunner(self, terminal_store).advance(
            threshold=ctx.queue.state.plan.threshold,
            should_yield=ctx.should_yield,
        )
        if visit.blocked or (not visit.progressed and not visit.check_at and state.deliver_after):
            # Gathering and harvest can change the backpack without updating the ledger.
            # Recheck once after backoff, unless another member already supplied a fresh scan.
            with terminal_store.edit() as current:
                if current.deliver_after and not current.stale and current.delivery <= current.stock:
                    # The new scan satisfied the reservation. Leave it valid for the board visit.
                    return Done()
                if not current.running and not current.uncertain:
                    current.stale = True
            ctx.queue.state.history[PRODUCTION.id].blocked_until = time.time() + 60
            return Done("materials")
        if visit.check_at:
            pending = terminal_store.read().slots
            slots = {"observed": [r.observed for r in pending]}
            if ctx.entry == Entry.WAKE and slots["observed"] == ctx.checkpoint.get("observed"):
                slots["stalls"] = ctx.checkpoint.get("stalls", 0) + 1
                if slots["stalls"] >= 6:
                    raise InvalidMember(self.tr("成员长时间没有进展。"))
            if visit.yielded:
                if self.skip_id == ctx.run.id:
                    return Defer(max(time.time() + 5, visit.check_at), slots)
                return Yield(slots)
            return Defer(max(visit.check_at, time.time() + 1), slots)
        return Done()
