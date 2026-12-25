"""每个账号独立的一轮超级队列。普通成员只跑一次，制作可以多次让位。"""

import time
from datetime import datetime

from src.core.game_lifecycle import wait_with_game_closed
from src.home.scheduler import CommitConflictError
from src.super_queue.model import PRODUCTION, Member, Plan
from src.super_queue.scheduler import Defer, Done, Entry, Run, Scheduler, State
from src.tasks.home_production import ProductionJob


class DailyQueue:
    def __init__(self, task, items):
        self.task = task
        members = tuple(Member("task", key, retries=0) for key, *_ in items)
        self.items = {m.id: item for m, item in zip(members, items, strict=True)}
        plan = Plan(members, account=getattr(task, "current_account_id", ""), threshold=0)
        self.scheduler = Scheduler(State(plan), single_pass=True)
        self.job: ProductionJob | None = None
        self.pending: list[str] = []
        self.needs_refresh = False

    def _submit(self, key, job: ProductionJob):
        if self.job:
            # 盘点可能追加补货。保留原终端的调度记忆和定时出售，改用最新一轮读数。
            self.job.scanned = job.scanned
            if job.sale_window:
                self.job.sale_window = job.sale_window
            if job.close_game_after is not None:
                self.job.close_game_after = job.close_game_after
        else:
            self.job = job
        self.needs_refresh = False
        self.pending.append(key)
        self.scheduler.request_production(time.time())

    def _visit(self, run: Run, finish):
        job = self.job
        assert job is not None
        if self.needs_refresh:
            self.task.ensure_main(time_out=90)
            job.scanned.clear()
            self.needs_refresh = False
        try:
            status, detail = job.advance(self.task, produce=bool(self.pending))
        except CommitConflictError as exc:
            self.task.info_set(self.task.tr("待核对"), str(exc))
            # 游戏可能已经受理，不能在后续库存更新时再次提交。
            raise
        now = time.time()
        if status == "waiting":
            # 取帧或暂停跨过唤醒点时，在下个调度周期立即复查。
            due = detail if detail > now else now + 0.1
            self.scheduler.apply(run, Defer(due, {}), now)
            self.task.info_set(self.task.tr("预计回访"), datetime.fromtimestamp(due).strftime("%m-%d %H:%M:%S"))
            return
        if status not in ("done", "blocked"):
            raise ValueError(status)
        if run.entry == Entry.WAKE:
            self.task.info_set(self.task.tr("预计回访"), "—")
        error = detail[1] if status == "blocked" else None
        self.scheduler.apply(run, Done(status, error or ""), now)
        for owner in self.pending:
            finish(owner, error)
        self.pending.clear()

    def run(self, execute, finish):
        """生产尚未到期时先执行下一项。只剩未来的出售时刻不延长日常。"""
        scheduler = self.scheduler
        hibernation_failed_for = None
        for _ in self.task.loop(time_out=float("inf"), yield_frame=False):
            self.task.executor.check_enabled()
            now = time.time()
            window = self.job.sale_window if self.job else None
            if window and window.next_at(now) <= now:
                scheduler.request_production(now)
            key = scheduler.select(now)
            if key is None:
                if scheduler.next_at is None:
                    return
                wake_at = scheduler.next_at
                if window:
                    sale_at = window.next_at(now)
                    if sale_at < wake_at:
                        wake_at = sale_at
                close_after = self.job.close_game_after if self.job else None
                if close_after is not None and wake_at - now > close_after and hibernation_failed_for != wake_at:
                    restarted = wait_with_game_closed(
                        self.task,
                        wake_at,
                        on_closed=lambda due: self.task.info_set(
                            self.task.tr("预计回访"),
                            f"{datetime.fromtimestamp(due).strftime('%m-%d %H:%M:%S')} ({self.task.tr('已关闭游戏')})",
                        ),
                        on_relaunching=lambda: self.task.info_set(
                            self.task.tr("预计回访"), self.task.tr("正在重新启动游戏…")
                        ),
                    )
                    if restarted is True:
                        if self.job:
                            self.job.scanned.clear()
                        self.needs_refresh = False
                        continue
                    hibernation_failed_for = wake_at
                delay = wake_at - now
                if delay > 0:
                    self.task.sleep(min(1, delay))
                continue

            run = scheduler.acquire(key, now)
            if key == PRODUCTION.id:
                self._visit(run, finish)
                continue

            item = self.items[key]
            outcome = execute(*item)
            status = "skipped" if outcome is None else "failed" if outcome is False else "done"
            scheduler.apply(run, Done(status), time.time())
            if isinstance(outcome, ProductionJob):
                self._submit(item[0], outcome)
            elif self.job and outcome is not None:
                self.needs_refresh = True
