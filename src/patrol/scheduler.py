"""Flight primitives and extension hooks shared by local and workshop patrols."""

import math
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
from ok import TaskDisabledException

from src.core.base_mixin.map_mixin import (
    MapArrivalTimeout,
    MapLocalizationError,
    MapLockedError,
    MapUnavailableError,
    WaypointLockedError,
)
from src.data.game_map import map_catalog
from src.data.map_images import request_map
from src.image.kibo_hunt import ShinyBadge, ShinyConfirmation, draw_shiny_badges
from src.image.route_navigation import MinimapLocator, minimap_heading
from src.patrol.progress import Discoveries, Progress, marker_bearing, marker_position, save_report
from src.route.navigation import DIRECTIONS, FlightControl, RouteKeys, RouteNavigationError, RoutePathBlocked
from src.route.store import RoutePose


@dataclass
class _ShinyScan:
    """Keep per-badge evidence without changing the public detect/mark pair."""

    frame: np.ndarray
    badges: tuple[ShinyBadge, ...] = ()
    pending: dict[tuple[tuple[float, float], str], deque[ShinyBadge]] = field(default_factory=dict)
    map_matches: set[int] = field(default_factory=set)
    field_matches: set[int] = field(default_factory=set)
    saved: bool = False


class _TrackingLocator(MinimapLocator):
    """Notify on the exact frame used for steering, including turns and settling."""

    def __init__(self, area, origin, observe):
        super().__init__(area, origin)
        self.observe = observe

    def locate(self, frame, *, radius=24):
        position = super().locate(frame, radius=radius)
        if position is not None:
            self.observe(frame, position)
        return position


class PatrolScheduler:
    """Override individual hooks, go_to_point or the entire run. Indices are zero-based."""

    ascent_speed = 8.0
    descent_speed = 8.0
    cruise_speed = 12.0
    coast_seconds = 0.7
    arrival_radius = 6.0
    launch_height = 12.0
    switch_interval = 1.5
    scan_interval = 0.18

    def __init__(self, task, plan):
        self.task = task
        self.plan = plan
        self.locator: MinimapLocator | None = None
        self.subroute: int | None = None
        self.segment = None
        self.completed = set()
        self.position = None
        self.track = []
        self.tracks: list[tuple[int, list[tuple[float, float]]]] = []
        self.discoveries = Discoveries()
        self._next_scan = self._next_switch = 0.0
        self._shiny_evidence: _ShinyScan | None = None
        self._shiny_confirmation = ShinyConfirmation()
        self._slot = 1
        self._speed = self.cruise_speed
        self._lifting_until = None
        self._arrived = False
        self._speed_sample = None
        self._last_publish = -math.inf
        self._started = None
        self._resume_position = None
        self._resumed_from = None

    def _current_subroute(self):
        return self.plan.subroutes[self.subroute if self.subroute is not None else 0]

    def _seconds(self):
        return self.task.active_time() - self._started

    def lift_seconds(self, height):
        speed = self.ascent_speed if height > 0 else self.descent_speed
        return abs(height) / speed

    def remaining_seconds(self):
        seconds = 0.0
        if self._lifting_until is not None:
            seconds = max(0.0, self._lifting_until - self.task.active_time())
        offset = 0
        for sub_index, sub in enumerate(self.plan.subroutes):
            pending = [
                (offset + local_i, point)
                for local_i, point in enumerate(sub.points)
                if (offset + local_i) not in self.completed
                and not ((offset + local_i) == self.segment and self._arrived)
            ]
            offset += len(sub.points)
            if not pending:
                continue
            if sub_index == self.subroute and self.position is not None:
                here = self.position
            else:
                here = sub.origin
                if self.subroute is None or sub_index > self.subroute:
                    start_height = self.launch_height if sub.start_height is None else sub.start_height
                    seconds += self.lift_seconds(start_height)
            for _, point in pending:
                seconds += math.dist(here, point.xz) / self._speed
                seconds += self.lift_seconds(point.height)
                here = point.xz
        return seconds

    def _publish(self, state="running", error=""):
        self.task.progress = Progress(
            self.plan,
            state,
            self.segment,
            frozenset(self.completed),
            self.position,
            tuple(self.discoveries.items),
            self.remaining_seconds() if state == "running" else None,
            error=error,
            subroute=self.subroute,
            in_flight=self.segment is not None and not self._arrived,
            resumed_from=self._resumed_from,
        )
        self._last_publish = self.task.active_time()

    def execute(self):
        if self._started is not None or not self.plan.runnable:
            raise ValueError("Expected a fresh scheduler and at least one patrol point in each subroute")
        if not all(math.isfinite(v) and v > 0 for v in (self.ascent_speed, self.descent_speed, self.cruise_speed)):
            raise ValueError("Patrol speeds must be positive")
        if not math.isfinite(self.arrival_radius) or self.arrival_radius <= 0:
            raise ValueError("Patrol arrival radius must be positive")
        # Keep the shared downloads alive through report rendering, without waiting on them.
        catalog = map_catalog()
        self._map_requests = tuple(request_map(catalog[area_id]) for area_id in self.plan.areas)
        started = datetime.now().astimezone()
        self._started = self.task.active_time()
        self._publish("starting")
        try:
            self.run()
        except TaskDisabledException as exc:
            self._publish("stopped", str(exc))
            raise
        except Exception as exc:
            self._publish("failed", str(exc))
            raise
        else:
            self.segment = None
            self._publish("completed")
        finally:
            result = self.task.progress
            try:
                folder = save_report(result, started, self._seconds(), self.track, tracks=self.tracks)
                self.task.progress = replace(result, report=folder)
                self.task.info_set(self.task.tr("巡游报告"), str(folder))
            except Exception as exc:
                self.task.progress = replace(result, state="failed", error=f"{result.error} {exc}".strip())
                if result.state == "completed":
                    raise
                self.task.logger.exception("Cannot save patrol report")

    def resume_from(self, previous: Progress):
        """Only the default traversal has a known order and relative-height history."""
        if (
            type(self).run is not PatrolScheduler.run
            or replace(previous.plan, directory=self.plan.directory) != self.plan
        ):
            return
        self.completed.update(previous.completed)
        self._resumed_from = previous.report
        if previous.in_flight and previous.segment == len(self.completed):
            self._resume_position = previous.position

    def run(self):
        offset = 0
        for sub_index, sub in enumerate(self.plan.subroutes):
            indices = range(offset, offset + len(sub.points))
            offset += len(sub.points)
            if all(i in self.completed for i in indices):
                continue
            here = self._rejoin_position(sub, self._resume_position)
            self._resume_position = None
            if here is None:
                self.go_to_start(sub_index)
            else:
                self._select_subroute(sub_index)
                self._start_tracking(sub, here)
            for index in indices:
                if index not in self.completed:
                    self.go_to_point(index)
                elif here is None:
                    # After a teleport, replay only the path and relative heights needed
                    # to reach the unfinished leg. Completed point actions must not repeat.
                    point = self.plan.points[index]
                    self.approach(point)
                    self.change_height(point.height)

    def _rejoin_position(self, sub, expected):
        # The player may have moved, landed or changed maps since the interruption.
        if expected is None:
            return None
        try:
            pos = self.task.get_player_position()
            if pos.area_id != sub.area_id or not self._near_interrupted_leg(expected, (pos.x, pos.z)):
                return None
            self._check_control()
            self.task._ensure_airborne(allow_takeoff=False)
            locator = MinimapLocator(sub.area, (pos.x, pos.z))
            self._brake_glide(locator)
            here = self.task._resting_position(locator)
            if self._near_interrupted_leg(expected, here):
                return here
        except (MapLockedError, WaypointLockedError):
            raise
        except (MapUnavailableError, RouteNavigationError) as exc:
            self._check_control()
            self.task.logger.warning(f"Cannot resume patrol in place, returning to this subroute's start: {exc}")
        return None

    def _near_interrupted_leg(self, expected, here):
        # Releasing W does not stop every mount. Allow a short forward glide on
        # the unfinished leg, without widening the lateral or overshoot tolerance.
        if math.dist(expected, here) <= 8:
            return True
        target = self.plan.points[len(self.completed)].xz
        length = math.dist(expected, target)
        if not length or math.dist(expected, here) > 24:
            return False
        dx, dz = target[0] - expected[0], target[1] - expected[1]
        fraction = ((here[0] - expected[0]) * dx + (here[1] - expected[1]) * dz) / length**2
        closest = (expected[0] + dx * min(1, fraction), expected[1] + dz * min(1, fraction))
        return fraction > 0 and math.dist(here, closest) <= 8

    def _select_subroute(self, subroute):
        self._shiny_confirmation = ShinyConfirmation()
        sub = self.plan.subroutes[subroute]
        self.subroute = subroute
        self.segment = None
        self.locator = self.position = None
        self._publish("starting")
        if len(self.plan.subroutes) > 1:
            label = sub.name or self.task.tr(sub.area.waypoint(sub.waypoint_id).name)
            self.task.info_set(self.task.tr("子路线"), f"{subroute + 1}/{len(self.plan.subroutes)} · {label}")
        return sub

    def _start_tracking(self, sub, here):
        self.position = here
        self.locator = _TrackingLocator(sub.area, here, self.observe)
        self.track = [here]
        self.tracks.append((sub.area_id, self.track))
        self._publish()

    def go_to_start(self, subroute: int = 0):
        sub = self._select_subroute(subroute)
        self._start_tracking(sub, self._teleport(sub))
        if not self.task._set_mounted(True):
            raise RouteNavigationError(self.task.tr("未能确认骑乘状态。"))
        self.task._ensure_airborne()
        self._confirm_rest()
        self.change_height(self.launch_height if sub.start_height is None else sub.start_height)

    def _teleport(self, sub):
        try:
            return self._teleport_once(sub)
        except (MapLockedError, WaypointLockedError):
            raise
        except MapUnavailableError as exc:
            self._check_control()
            self.task.logger.warning(f"Retrying patrol teleport to {sub.waypoint_id}: {exc}")
            self.task.sleep(0.5)
            self._check_control()
            return self._teleport_once(sub)

    def _teleport_once(self, sub):
        try:
            arrival = self.task.teleport_to(sub.area_id, sub.waypoint_id)
        except (MapLocalizationError, MapArrivalTimeout) as exc:
            # A slow HUD or stacked icons can hide a successful teleport.
            # Keep the spawn check independent of the patrol point radius.
            self._check_control()
            self.task._return_map_hud()
            try:
                here = self.task._resting_position(MinimapLocator(sub.area, sub.origin))
            except RouteNavigationError as check:
                raise exc from check
            if math.dist(here, sub.origin) > 3:
                raise
            return here
        if arrival.area_id != sub.area_id:
            raise RouteNavigationError(self.task.tr("地图与巡游路线不符。"))
        return arrival.x, arrival.z

    def _can_move(self):
        return not self.task.paused and self.task._can_drive()

    def _check_control(self):
        self.task.executor.check_enabled()
        if not self._can_move():
            raise RouteNavigationError(self.task.tr("游戏窗口已失去焦点。"))

    def _confirm_rest(self):
        # Never retry a movement from the last fix before a stall or HUD loss.
        try:
            return self.task._resting_position(self.locator)
        except RouteNavigationError:
            self._check_control()
            return self.task._resting_position(self.locator)

    def _brake_glide(self, locator):
        """After an early exit from steering, brake only motion measured on fresh frames."""
        anchor = None
        since = self.task.active_time()
        self._next_switch = max(self._next_switch, since + 1.5)
        for frame in self.task.loop(time_out=1.5, raise_if_time_out=False):
            self._check_control()
            here = locator.locate(frame)
            now = self.task.active_time()
            if here is None or anchor is None or now - since > 0.5:
                anchor, since = here, now
                continue
            elapsed = now - since
            if elapsed < 0.18:
                continue
            distance = math.dist(here, anchor)
            if distance < max(0.65, 2.2 * elapsed):
                return
            camera = minimap_heading(frame, camera=True)
            if camera is None or distance > 24 * elapsed:
                anchor, since = here, now
                continue
            reverse = math.degrees(math.atan2(anchor[0] - here[0], anchor[1] - here[1]))
            relative = reverse - camera + locator.area.projection.rotation_deg
            self._check_control()
            with RouteKeys(self.task.executor.interaction, self._can_move) as keys:
                keys.set(*DIRECTIONS[round(relative / 45) % 8], max_hold=0.18)
                self.task.sleep(0.18)
            return

    def go_to_point(self, index):
        if self.locator is None or not 0 <= index < len(self.plan.points):
            raise ValueError("Start the patrol and choose a valid point")
        sub_index, _ = self.plan.subroute_of(index)
        self.subroute = sub_index
        point = self.plan.points[index]
        self.segment = index
        self._arrived = False
        self.completed.discard(index)
        self._speed_sample = self.task.active_time(), math.dist(self.locator.position, point.xz)
        self._publish()
        self.task.info_set(self.task.tr("途径点"), f"{index + 1}/{len(self.plan.points)}")
        self.approach(point)
        self._speed_sample = None
        self._arrived = True
        self.change_height(point.height)
        # Observe once at rest even on short legs where the entire approach was
        # inside the braking zone. This also lets the default action resume.
        self.locator.locate(self.task.next_frame())
        self._publish()
        self.on_point(index, point)
        self.completed.add(index)
        self.segment = None
        self._publish()

    def approach(self, point):
        """Fly to the horizontal target and confirm the resting position before any lift."""
        if self.locator is None:
            raise ValueError("Start the patrol before approaching a point")
        climbed = False
        with RouteKeys(self.task.executor.interaction, self._can_move) as keys:
            for attempt in range(3):
                self._check_control()
                failure = None
                try:
                    self._fly_towards(point, keys)
                except RouteNavigationError as exc:
                    failure = exc
                keys.set()
                self._check_control()
                if failure is not None:
                    self._brake_glide(self.locator)
                here = self._confirm_rest()
                self._check_control()
                distance = math.dist(here, point.xz)
                if distance <= self.arrival_radius:
                    return
                if attempt == 2:
                    if failure is not None:
                        raise failure
                    raise RouteNavigationError(self.task.tr("停稳后偏离巡游途径点。"))
                self.task.logger.warning(
                    f"Retrying patrol approach {attempt + 1}/2 from {here}, {distance:.1f} m to {point.xz}: "
                    f"{failure or 'outside arrival radius'}"
                )
                if isinstance(failure, RoutePathBlocked) and not climbed:
                    # Clear a tree or ledge once, then realign from the measured position.
                    self.change_height(8)
                    climbed = True

    def _fly_towards(self, point, keys):
        assert self.locator is not None
        x, z = self.locator.position
        distance = math.dist((x, z), point.xz)
        if distance <= self.arrival_radius:
            return
        if distance > 8:
            self.task._follow_line(
                self.locator,
                [RoutePose((x, z), True), RoutePose(point.xz, True)],
                keys,
                FlightControl(),
                align_departure=True,
                stop_at_end=True,
                coast_seconds=self.coast_seconds,
                arrival_radius=self.arrival_radius,
            )
            return
        # Translate briefly instead of banking in circles around a nearby destination.
        bearing = math.degrees(math.atan2(point.x - x, point.z - z))
        camera = minimap_heading(self.task.next_frame(), camera=True)
        if camera is None:
            if not self.task._face_departure(self.locator, direction=bearing):
                return
            direction = ("w",)
        else:
            relative = bearing - camera + self._current_subroute().area.projection.rotation_deg
            direction = DIRECTIONS[round(relative / 45) % 8]
        duration = min(0.6, (distance - 0.5 * self.arrival_radius) / self.cruise_speed)
        keys.set(*direction, max_hold=duration)
        self.wait(duration)
        keys.set()
        self._brake_glide(self.locator)

    def change_height(self, height):
        """Approximate relative metres from calibrated mount speed. Release all horizontal keys first."""
        if not height:
            return
        if self.locator is None:
            raise ValueError("Start the patrol before changing height")
        seconds = self.lift_seconds(height)
        key = "space" if height > 0 else "ctrl"
        anchor = self.locator.position
        try:
            with RouteKeys(self.task.executor.interaction, self._can_move) as keys:
                for attempt in range(2):
                    self._lifting_until = self.task.active_time() + seconds
                    keys.set(key, max_hold=seconds)
                    if key not in keys.held:
                        raise RouteNavigationError(self.task.tr("游戏窗口已失去焦点。"))
                    for frame in self.task.loop(time_out=seconds, raise_if_time_out=False):
                        here = self.locator.locate(frame)
                        remaining = self._lifting_until - self.task.active_time()
                        lost = here is None
                        if lost and not attempt:
                            # Release immediately. Time spent acquiring a new fix isn't lift time.
                            keys.set()
                            self._check_control()
                            here = self.task._resting_position(self.locator)
                        if here is None or math.dist(anchor, here) > 3.2 or not self._can_move():
                            raise RouteNavigationError(self.task.tr("升降时无法确认原地位置。"))
                        if remaining <= 0:
                            return
                        if lost:
                            seconds = remaining
                            break
                        keys.set(key, max_hold=remaining)
                    else:
                        return
        finally:
            self._lifting_until = None

    def observe(self, frame, position):
        self.position = position
        if not self.track or math.dist(position, self.track[-1]) >= 0.8:
            self.track.append(position)
        now = self.task.active_time()
        if self._speed_sample and self.segment is not None:
            previous, distance = self._speed_sample
            elapsed = now - previous
            if elapsed >= 2:
                remaining = math.dist(position, self.plan.points[self.segment].xz)
                measured = max(1.0, (distance - remaining) / elapsed)
                self._speed = 0.55 * self._speed + 0.45 * measured
                self._speed_sample = now, remaining
        if now >= self._next_scan:
            self._next_scan = now + self.scan_interval
            previous_evidence = self._shiny_evidence
            self._shiny_evidence = _ShinyScan(frame)
            try:
                for xz, source in self.detect(frame):
                    self.mark(xz, source)
            finally:
                self._shiny_evidence = previous_evidence
        if now - self._last_publish >= 0.15:
            self._publish()
        if self._can_move():
            self.on_frame(frame)

    def detect(self, frame):
        if self.locator is None:
            return
        badges = self._shiny_confirmation.scan(frame, self.task.executor.method)
        scan = self._shiny_evidence
        if scan is not None:
            scan.badges = badges
        for badge in badges:
            if badge.minimap:
                xz, source = marker_position(self.locator, *badge.right_ear())
            else:
                xz, source = self.locator.position, "sighting"
            if scan is not None:
                scan.pending.setdefault(((xz[0], xz[1]), source), deque[ShinyBadge]()).append(badge)
            yield xz, source

    def wait(self, seconds):
        """Hover while continuing localization, discovery and the configured frame action."""
        if self.locator is None:
            raise ValueError("Start the patrol before hovering")
        last_fix = self.task.active_time()
        for frame in self.task.loop(time_out=seconds, raise_if_time_out=False):
            if self.locator.locate(frame) is not None:
                last_fix = self.task.active_time()
            elif self.task.active_time() - last_fix > 3:
                raise RouteNavigationError(self.task.tr("小地图定位中断超过 3 秒，已停止移动。"))

    def mark(self, xz, source="minimap"):
        sub = self._current_subroute()
        count = len(self.discoveries.items)
        scan = self._shiny_evidence
        pending = scan.pending.get((tuple(xz), source)) if scan is not None else None
        bearing = matched = None
        if scan is not None and pending:
            badge = pending.popleft()
            if badge.minimap:
                bearing = marker_bearing(*badge.right_ear())
                matched = scan.map_matches
            else:
                matched = scan.field_matches
        found = self.discoveries.add(
            xz,
            source,
            self.segment + 1 if self.segment is not None else 0,
            self._seconds(),
            area_id=sub.area_id,
            subroute=(self.subroute + 1 if self.subroute is not None else 1),
            bearing=bearing,
            matched=matched,
        )
        if found:
            if len(self.discoveries.items) > count and scan is not None and matched is not None and not scan.saved:
                scan.saved = True
                self.task.screenshot("shiny/patrol", frame=draw_shiny_badges(scan.frame, scan.badges))
            self._publish()
            self.task.info_set(self.task.tr("特殊奇波"), len(self.discoveries.items))
            self.on_discovery(found)

    def on_frame(self, frame):
        """Called on located frames. Keep this short so steering can renew held keys."""
        # During the switch animation the game can miss movement key-up. Leave a
        # clear window for braking and vertical inputs (including Ctrl to descend).
        if self._lifting_until is not None or self.segment is None or self.position is None:
            return
        if not self._arrived and math.dist(self.position, self.plan.points[self.segment].xz) < 12:
            return
        sub = self._current_subroute()
        interval = sub.options.get("switch_interval", self.plan.options.get("switch_interval", self.switch_interval))
        now = self.task.active_time()
        if interval > 0 and now >= self._next_switch:
            self._next_switch = now + interval
            self.task.send_key(str(self._slot), down_time=0.045)
            self._slot = self._slot % 3 + 1

    def on_point(self, index, point):
        """Called after arrival and the configured height change."""

    def on_discovery(self, discovery):
        """Called for a new discovery or a refined location."""
