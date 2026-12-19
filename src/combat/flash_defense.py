from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import win32gui
from ok.task.exceptions import HotkeyConfigException

from src.combat.combat_events import CombatEvent, InterruptKind
from src.combat.flash_response import FlashDefenseMonitor, FlashResponse
from src.image.combat_flash import read_combat_flash
from src.interaction.child_session import GameChildSessionInteraction, is_child_session_window
from src.interaction.cloud_game import CloudInteraction
from src.interaction.game_interaction import GameInteraction
from src.interaction.key import InputReleaseError, release_held_input
from src.interaction.mouse import InputFocusError

if TYPE_CHECKING:
    from src.combat.combat import Combat

FLASH_SAMPLE_HZ = "闪光采样频率（Hz）"
FLASH_DEFENSE = "自动闪避与弹反"
FLASH_DODGE_ENABLED = "启用红光闪避"
FLASH_PARRY_ENABLED = "启用黄光弹反"
FLASH_DODGE_KEY = "红光闪避键"
FLASH_PARRY_KEY = "黄光弹反键"
FLASH_KEY_DEFAULTS = {FLASH_DODGE_KEY: "lshift", FLASH_PARRY_KEY: "mouse_right"}
MOUSE_BUTTONS = {"mouse_left": "left", "mouse_right": "right", "mouse_middle": "middle"}
DEFAULT_FLASH_SAMPLE_HZ = 60
MAX_FLASH_SAMPLE_HZ = 120
FLASH_TAP_DURATION = 0.08
FLASH_INPUT_TIMEOUT = 0.25


@dataclass(frozen=True)
class FlashDefenseSettings:
    enabled: bool = False
    dodge_enabled: bool = True
    parry_enabled: bool = True
    sample_hz: int = DEFAULT_FLASH_SAMPLE_HZ
    dodge_key: str = FLASH_KEY_DEFAULTS[FLASH_DODGE_KEY]
    parry_key: str = FLASH_KEY_DEFAULTS[FLASH_PARRY_KEY]


class CombatFlashDefense:
    """用当前战斗宿主的截图和输入执行调度器选中的闪光防御。"""

    def __init__(self, combat: Combat, settings: FlashDefenseSettings) -> None:
        self.combat = combat
        self.task = combat.task
        self.settings = settings

    def _flash_key(self, color: str) -> str:
        option = FLASH_DODGE_KEY if color == "red" else FLASH_PARRY_KEY
        configured = self.settings.dodge_key if color == "red" else self.settings.parry_key
        key = configured.strip().lower() or FLASH_KEY_DEFAULTS[option]
        if key in MOUSE_BUTTONS:
            return key
        if key in ("mouse4", "mouse5", "xbutton1", "xbutton2"):
            raise HotkeyConfigException(key)
        return self.task.validate_key(key)

    def _is_game_foreground(self) -> bool:
        interaction = self.task.executor.interaction
        window = getattr(interaction, "hwnd_window", None)
        if window is not None and is_child_session_window(window):
            return bool(window.exists and window.is_foreground())
        foreground = win32gui.GetForegroundWindow()
        return bool(window and foreground and foreground in (window.hwnd, getattr(window, "top_hwnd", None)))

    def _is_executor_ready(self) -> bool:
        executor = self.task.executor
        if getattr(self.task, "paused", False) or getattr(executor, "paused", False):
            return False
        exit_event = getattr(executor, "exit_event", None)
        if exit_event is not None and exit_event.is_set():
            return False
        # The deadline-aware RPC checks foreground inside the child session.
        return isinstance(executor.interaction, GameChildSessionInteraction) or self._is_game_foreground()

    def _send_flash_key(self, key: str, wait: Callable[[float], object]) -> bool:
        if "send_key" in self.task.__dict__:
            return self.task.send_key(key, down_time=FLASH_TAP_DURATION, after_sleep=0) is not False
        interaction = getattr(self.task.executor, "interaction", None)
        if interaction is not None and hasattr(interaction, "send_key_down") and hasattr(interaction, "send_key_up"):
            kwargs = {"activate": False} if isinstance(interaction, GameInteraction) else {}
            if interaction.send_key_down(key, **kwargs) is False:
                return False
            try:
                wait(FLASH_TAP_DURATION)
            finally:
                release_held_input(interaction, key)
            return True
        return self.task.send_key(key, down_time=FLASH_TAP_DURATION, after_sleep=0) is not False

    def _send_flash_input(self, key: str, monitor: FlashDefenseMonitor | None) -> bool:
        interaction = self.task.executor.interaction
        button = MOUSE_BUTTONS.get(key)
        wait = time.sleep if monitor is None else monitor.wait_until_stopped
        try:
            if isinstance(interaction, GameChildSessionInteraction):
                return interaction.tap_flash_control(
                    key,
                    button,
                    FLASH_TAP_DURATION,
                    FLASH_INPUT_TIMEOUT,
                    cancelled=lambda: not self._is_current_monitor(monitor),
                )
            if isinstance(interaction, CloudInteraction):
                # A confirmed press triggers the event even if the browser is still releasing it.
                return interaction.tap_flash_control(key, button, FLASH_TAP_DURATION, FLASH_INPUT_TIMEOUT, wait)
            if button is None:
                return self._send_flash_key(key, wait)
            if isinstance(interaction, GameInteraction):
                if interaction.mouse_down(key=button, activate=False) is False:
                    return False
                try:
                    wait(FLASH_TAP_DURATION)
                finally:
                    interaction.mouse_up(key=button)
                return True
            return interaction.click(key=button, down_time=FLASH_TAP_DURATION) is not False
        except (InputFocusError, InputReleaseError, TimeoutError):
            return False

    def _capture_flash_frame(self, monitor: FlashDefenseMonitor | None = None):
        from src.combat.combat import CombatScene

        executor = self.task.executor
        can_capture = getattr(executor, "can_capture", None)
        method = getattr(executor, "method", None)
        if callable(can_capture) and can_capture() and method is not None:
            frame = method.get_frame(busy_wait=0)
            if frame is not None:
                with self.combat.flash_monitor_lock:
                    if not self._is_current_monitor(monitor):
                        return None
                    executor._frame = frame
                    scene = getattr(executor, "scene", None)
                    if isinstance(scene, CombatScene):
                        scene.checked.discard(self.combat)
                return frame
        return getattr(executor, "_frame", None)

    def _can_run_flash_monitor(self) -> bool:
        if not self.combat.state.active:
            return False
        executor = self.task.executor
        if getattr(executor, "current_task", None) is self.task and not getattr(self.task, "enabled", True):
            return False
        if self.combat.is_interrupt_blocked(InterruptKind.FRAME_ACTION):
            return False
        return self._is_executor_ready()

    def _is_current_monitor(self, monitor: FlashDefenseMonitor | None) -> bool:
        return monitor is None or (not monitor.is_stopped and self.combat.flash_monitor is monitor)

    def _execute_flash_defense(self, color: str, *, monitor: FlashDefenseMonitor | None = None) -> bool:
        input_lock = self.combat.input_lock
        if not input_lock.acquire(blocking=monitor is None):
            return False
        try:
            if not self._is_current_monitor(monitor):
                return False
            if not self._can_run_flash_monitor():
                return False
            try:
                key = self._flash_key(color)
            except HotkeyConfigException as error:
                self.task.log_warning(str(error))
                return False
            source_index = self.combat.state.current_index
            if not self._is_current_monitor(monitor) or not self._send_flash_input(key, monitor):
                return False
            try:
                with self.combat.flash_monitor_lock:
                    if not self._is_current_monitor(monitor) or not self.combat.state.active:
                        return False
                    self.combat.on_flash_defense_sent(color)
                    event_timestamp = (
                        self.combat.state.clock.now
                        if self.combat.state.policy.track_timers
                        else self.combat.task.active_time()
                    )
                    self.combat.state.events.emit(
                        CombatEvent(
                            name=f"combat.flash_{color}",
                            source_index=source_index,
                            timestamp=event_timestamp,
                            payload={"color": color, "key": key},
                        )
                    )
                self.task.log_info(f"Combat flash: {color}, input: {key}")
            except Exception as exc:
                self.task.log_warning(f"Flash defense post-send logging error: {exc}")
        finally:
            input_lock.release()
        return True

    def _make_monitor(self) -> FlashDefenseMonitor:
        sample_hz = max(1, min(MAX_FLASH_SAMPLE_HZ, self.settings.sample_hz))

        def detect(frame):
            allow_red, allow_yellow = monitor.allowed_colors
            return read_combat_flash(frame, allow_red=allow_red, allow_yellow=allow_yellow)

        monitor = FlashDefenseMonitor(
            FlashResponse(sample_hz),
            get_frame=lambda: self._capture_flash_frame(monitor),
            get_time=self.task.active_time,
            detect=detect,
            on_flash=lambda color: self._execute_flash_defense(color, monitor=monitor),
            can_run=self._can_run_flash_monitor,
            on_error=lambda error: self.task.log_warning(f"Flash defense monitor error: {error}"),
        )
        return monitor

    def start(self, *, dodge: bool, parry: bool) -> FlashDefenseMonitor:
        monitor = self._make_monitor()
        monitor.set_mode(allow_red=dodge, allow_yellow=parry)
        with self.combat.flash_monitor_lock:
            if self.combat.state.active and self.combat.flash_monitor is None:
                self.combat.flash_monitor = monitor
                try:
                    monitor.start()
                except Exception:
                    self.combat.flash_monitor = None
                    monitor.stop(timeout=0)
                    raise
        return monitor

    @contextmanager
    def running(self, *, dodge: bool, parry: bool):
        monitor = self.start(dodge=dodge, parry=parry)
        try:
            yield
        finally:
            with self.combat.flash_monitor_lock:
                if self.combat.flash_monitor is monitor:
                    self.combat.flash_monitor = None
                monitor.stop(timeout=0)
