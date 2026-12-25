"""Scheduling for one queue launch, driven by an injected wall clock."""

from dataclasses import dataclass, field
from enum import StrEnum

from src.super_queue.model import PRODUCTION, Plan, new_id, number


class Entry(StrEnum):
    START = "start"
    RESUME = "resume"
    WAKE = "wake"


@dataclass(frozen=True)
class Done:
    result: str = "done"
    detail: str = ""


@dataclass(frozen=True)
class Defer:
    due: float
    checkpoint: dict


@dataclass(frozen=True)
class Yield:
    checkpoint: dict


@dataclass
class Run:
    member_id: str
    id: str = field(default_factory=new_id)
    entry: Entry = Entry.START
    phase: str = "running"
    checkpoint: dict = field(default_factory=dict)
    due: float = 0
    attempts: int = 0
    active: float = 0
    idle: float = 0


@dataclass
class History:
    last_slot: float = -1
    start: float | None = None
    end: float | None = None
    failures: int = 0
    blocked_until: float = 0
    result: str = ""
    detail: str = ""
    isolated: bool = False

    def eligible_at(self, member):
        base = self.start if member.from_start else self.end
        return max(self.blocked_until, base + member.cooldown if base is not None else 0)


@dataclass
class State:
    plan: Plan
    cursor: int = 0
    cycle: int = 1
    history: dict[str, History] = field(default_factory=dict)
    runs: dict[str, Run] = field(default_factory=dict)
    events: list = field(default_factory=list)


class Scheduler:
    def __init__(self, state: State, *, single_pass: bool = False):
        self.state = state
        self.single_pass = single_pass
        self._production_requested = False
        plan = state.plan
        members = (*plan.members, PRODUCTION) if plan.production else plan.members
        self.members = {m.id: m for m in members if m.enabled}
        self.loop = [m for m in self.members.values() if not m.schedule]
        for key in self.members:
            state.history.setdefault(key, History())
        self.dirty = False
        self.next_at: float | None = None

    def wake_home(self, now: float):
        """定时出售复用家园成员的排队、让位与失败处理，不改方案的制作开关。"""
        if PRODUCTION.id not in self.members:
            self.members[PRODUCTION.id] = PRODUCTION
            self.loop.append(PRODUCTION)
            self.state.history[PRODUCTION.id] = History()
        run = self.state.runs.get(PRODUCTION.id)
        if run and run.phase == "waiting":
            run.due = min(run.due, now)

    def request_production(self, now: float):
        """新需求在下个安全边界先排产。同一份制作待办只唤醒一次，保留失败退避。"""
        if not self.state.plan.production:
            return
        if PRODUCTION.id in self.state.runs:
            self.wake_home(now)
        else:
            self._production_requested = True

    def priority(self, key):
        run = self.state.runs.get(key)
        if (run and run.entry == Entry.WAKE) or (key == PRODUCTION.id and self._production_requested):
            return 2
        return 1 if self.members[key].schedule else 0

    def note(self, key, now, result, detail=""):
        history = self.state.history[key]
        history.result, history.detail = result, str(detail)[:300]
        self.state.events.append([now, key, result, history.detail])
        del self.state.events[:-60]
        self.dirty = True

    def _later(self, stamp):
        if stamp is not None and (self.next_at is None or stamp < self.next_at):
            self.next_at = stamp

    def select(self, now, *, production=False, blocked=frozenset(), above=-1):
        """Peek without acquiring work. Record skipped occurrences exactly once."""
        self.next_at = None
        state = self.state
        ready = []
        for order, member in enumerate(self.members.values()):
            key = member.id
            h = state.history[key]
            run = state.runs.get(key)
            if member.schedule:
                slot, future = member.schedule.window(now, state.plan.offset)
                self._later(future)
                if slot is not None and slot > h.last_slot:
                    reason = None
                    if run or h.isolated:
                        reason = "overlap"
                    elif member.schedule.is_late(now, slot):
                        reason = "late"
                    elif key in blocked and member.kind == "order":
                        reason = "pending"
                    elif now < h.eligible_at(member):
                        reason = "cooldown"
                    if reason:
                        h.last_slot = slot
                        self.dirty = True
                        if not h.isolated:
                            self.note(key, now, reason)
                    elif key not in blocked and above < 1:
                        ready.append((-1, 1, slot, order, key))
            if key in blocked or h.isolated or self.priority(key) <= above:
                continue
            if member == PRODUCTION and self._production_requested and not run:
                if (when := h.eligible_at(member)) <= now:
                    ready.append((-2, 0, now, order, key))
                else:
                    self._later(when)
                continue
            if run:
                if run.phase == "running":
                    continue
                if run.due > now:
                    self._later(run.due)
                else:
                    ready.append((-self.priority(key), 0, run.due, order, key))
        if ready:
            return min(ready)[-1]
        if above >= 0:
            return None
        for index in range(len(self.loop)):
            member = self.loop[(state.cursor + index) % len(self.loop)]
            key = member.id
            h = state.history[key]
            if key in blocked or h.isolated or key in state.runs or (member == PRODUCTION and not production):
                continue
            if self.single_pass and h.end is not None:
                continue
            if (when := h.eligible_at(member)) > now:
                self._later(when)
                if h.result != "cooldown" and member.cooldown and when > h.blocked_until:
                    self.note(key, now, "cooldown")
                continue
            return key
        return None

    def acquire(self, key, now) -> Run:
        state = self.state
        if any(r.phase == "running" for r in state.runs.values()):
            raise RuntimeError("Game already in use")
        member = self.members[key]
        h = state.history[key]
        if key in state.runs:
            run = state.runs[key]
            if run.due > now:
                raise RuntimeError("Execution not ready")
            run.phase = "running"
        else:
            if member.schedule:
                slot, _ = member.schedule.window(now, state.plan.offset)
                if slot is None or slot <= h.last_slot:
                    raise RuntimeError("Occurrence already consumed")
                h.last_slot = slot
            elif member == PRODUCTION and self._production_requested:
                # 临时开工不移动循环游标，后续任务仍按原顺序运行。
                self._production_requested = False
            else:
                index = self.loop.index(member)
                if index < state.cursor:
                    state.cycle += 1
                state.cursor = index + 1
            h.start = now
            run = state.runs[key] = Run(key)
        self.note(key, now, run.entry.value)
        return run

    def _consume_overlap(self, key, now):
        # A non-cooperative task may have crossed one or many occurrences
        # without a call to select(). They all overlapped this execution.
        if schedule := self.members[key].schedule:
            slot, _ = schedule.window(now, self.state.plan.offset)
            h = self.state.history[key]
            if slot is not None and slot > h.last_slot:
                h.last_slot = slot
                self.note(key, now, "overlap")

    def apply(self, run: Run, result: Done | Defer | Yield, now):
        key = run.member_id
        state = self.state
        h = state.history[key]
        if state.runs.get(key) is not run or run.phase != "running":
            raise RuntimeError("Stale execution")
        if isinstance(result, Done):
            self._consume_overlap(key, now)
            del state.runs[key]
            h.end = now
            if result.result == "failed":
                h.failures += 1
                h.blocked_until = now + (state.plan.isolate_seconds if h.failures >= state.plan.failure_limit else 30)
            if result.result == "done":
                h.failures = 0
                h.blocked_until = 0
            self.note(key, now, result.result, result.detail)
            return
        if not isinstance(result, (Defer, Yield)) or not isinstance(result.checkpoint, dict):
            raise ValueError("Invalid execution result")
        if isinstance(result, Defer):
            if not number(result.due) or result.due <= now or result.due > 253402214400:
                raise ValueError("A promise must have a future deadline")
            run.entry = Entry.WAKE
            run.phase = "waiting"
            run.due = result.due
        else:
            run.entry = Entry.RESUME
            run.phase = "yielded"
            run.due = now
        run.checkpoint = result.checkpoint
        self.note(key, now, run.phase)

    def fail(self, run, now, error, *, permanent=False, retry=True):
        key = run.member_id
        member = self.members[key]
        if retry and not permanent and run.attempts < member.retries:
            run.due = now + min(300, 5 * 6**run.attempts)
            run.attempts += 1
            run.phase = "retry"
            run.idle = 0
            self.note(key, now, "retry", error)
            return
        self.apply(run, Done("failed", str(error)), now)
        self.state.history[key].isolated = permanent
