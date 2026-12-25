"""Close, wait offline, and relaunch the game across native, child-session, and cloud backends."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime
from enum import Enum
from typing import Any, cast

import psutil
import pywintypes
import win32gui
import win32process
from ok import FinishedException, Logger, TaskDisabledException, og
from ok.child_session.win_api import process_session_id
from ok.core.events import communicate
from ok.core.start_controller import StartController
from ok.util.process import execute, is_admin

from src.config import config as app_config
from src.interaction.child_session import device_uses_child_session, is_child_session_window
from src.interaction.cloud_game import CloudCapture
from src.patches.child_session_patch import suppress_child_session_auto_launch

logger = Logger.get_logger(__name__)

_PROCESS_TERMINATE = 0x0001
_CLOSE_CONFIRM_TIMEOUT = 10.0
_CLOUD_EXIT_WAIT_TIMEOUT = 5.0
_RELAUNCH_ENSURE_MAIN_MIN_TIMEOUT = 120.0
_CANCEL_POLL_INTERVAL = 0.1


class GameBackend(Enum):
    WINDOWS = "windows"
    CHILD_SESSION = "child_session"
    CLOUD = "cloud"
    UNSUPPORTED = "unsupported"


def _tr(task, message: str) -> str:
    tr = getattr(task, "tr", None)
    if callable(tr):
        with suppress(Exception):
            return str(tr(message))
    return message


def detect_backend(device_manager) -> GameBackend:
    """Identify which game runtime backend ``device_manager`` currently targets."""
    if device_manager is None:
        return GameBackend.UNSUPPORTED
    preferred = device_manager.get_preferred_device()
    capture = getattr(device_manager, "capture_method", None)
    if (
        getattr(device_manager, "cloud_selected", False) is True
        or (preferred is not None and preferred.get("device") == "browser")
        or isinstance(capture, CloudCapture)
    ):
        return GameBackend.CLOUD
    if device_uses_child_session(device_manager, preferred):
        return GameBackend.CHILD_SESSION
    if preferred is not None and preferred.get("device") == "windows":
        return GameBackend.WINDOWS
    return GameBackend.UNSUPPORTED


def _resolve_windows_exe(device_manager, device) -> str | None:
    hwnd_window = getattr(device_manager, "hwnd_window", None)
    candidates = [
        getattr(hwnd_window, "exe_full_path", None),
        device_manager.get_exe_path(device) if device is not None else None,
        (getattr(device_manager, "config", None) or {}).get("pc_full_path"),
    ]
    for path in candidates:
        if not isinstance(path, str) or not path:
            continue
        if "://" in path or os.path.exists(path):
            return path
    return None


def _sync_pc_full_path(device_manager, exe_path: str) -> None:
    if not exe_path or "://" in exe_path:
        return
    cfg = getattr(device_manager, "config", None)
    if cfg is not None and hasattr(cfg, "__setitem__"):
        with suppress(Exception):
            if cfg.get("pc_full_path") != exe_path:
                cfg["pc_full_path"] = exe_path


def _process_session_id(pid: int) -> int | None:
    try:
        sid = process_session_id(int(pid))
        return int(sid) if sid is not None else None
    except Exception:
        return None


def _matching_local_processes(exe_path: str, hwnd: int = 0) -> list[psutil.Process]:
    """Find running processes for ``exe_path`` or ``hwnd`` inside the current Windows session only."""
    current_pid = os.getpid()
    parent_pid = os.getppid()
    current_session = _process_session_id(current_pid)
    target = os.path.normcase(os.path.abspath(exe_path)) if exe_path and "://" not in exe_path else ""
    found: dict[int, psutil.Process] = {}

    if hwnd:
        with suppress(pywintypes.error, psutil.Error, OSError):
            if win32gui.IsWindow(hwnd):
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid and pid not in (current_pid, parent_pid):
                    found[pid] = psutil.Process(pid)

    if target:
        target_name = os.path.basename(target)
        for proc in psutil.process_iter(["pid", "name", "exe"]):
            try:
                pid = proc.info["pid"]
                if pid in (current_pid, parent_pid) or pid in found:
                    continue
                if current_session is not None and _process_session_id(pid) != current_session:
                    continue
                proc_exe = proc.info.get("exe")
                if proc_exe:
                    if os.path.normcase(os.path.abspath(proc_exe)) != target:
                        continue
                else:
                    # Elevated processes hide their exe path from non-elevated callers; match by
                    # image name so the caller can detect missing terminate permissions cleanly.
                    proc_name = (proc.info.get("name") or "").lower()
                    if not target_name or proc_name != target_name:
                        continue
                found[pid] = proc
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                continue

    return list(found.values())


def _can_terminate_pid(pid: int) -> bool:
    if is_admin():
        return True
    try:
        handle = ctypes.windll.kernel32.OpenProcess(_PROCESS_TERMINATE, False, int(pid))
    except Exception:
        return False
    if handle:
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    return not psutil.pid_exists(pid)


def _is_task_paused(task, executor) -> bool:
    blocked = getattr(executor, "blocked_by_pause", None)
    if callable(blocked):
        if blocked():
            return True
    elif getattr(executor, "paused", False):
        return True
    active = getattr(executor, "current_task", None) or task
    return bool(getattr(active, "paused", False))


def _is_aborted(task, executor) -> bool:
    exit_event = getattr(executor, "exit_event", None)
    if exit_event is not None and exit_event.is_set():
        return True
    job = getattr(executor, "current_job", None)
    if job is not None and getattr(job, "cancel_requested", False):
        return True
    current = getattr(executor, "current_task", None)
    active = current if current is not None else task
    return getattr(active, "_enabled", True) is False


def _raise_if_aborted(task, executor) -> None:
    exit_event = getattr(executor, "exit_event", None)
    if exit_event is not None and exit_event.is_set():
        raise FinishedException()
    check_enabled = getattr(executor, "check_enabled", None)
    if callable(check_enabled):
        try:
            check_enabled(check_pause=False)
        except TypeError:
            check_enabled()
    if _is_aborted(task, executor):
        raise TaskDisabledException()


def _wait_activity(executor, timeout: float) -> None:
    if timeout <= 0:
        return
    waiter = getattr(executor, "_wait_for_activity", None)
    if callable(waiter):
        waiter(timeout)
    else:
        time.sleep(timeout)


def _clear_executor_frames(executor) -> None:
    reset_scene = getattr(executor, "reset_scene", None)
    if callable(reset_scene):
        with suppress(Exception):
            reset_scene(check_enabled=False)
    with suppress(Exception):
        executor._frame = None
        executor._last_frame = None


def _release_interaction(device_manager, *, clear: bool) -> None:
    interaction = getattr(device_manager, "interaction", None)
    if interaction is None:
        return
    release_inputs = getattr(interaction, "release_inputs", None)
    if callable(release_inputs):
        with suppress(Exception):
            release_inputs()
    on_destroy = getattr(interaction, "on_destroy", None)
    if callable(on_destroy):
        with suppress(Exception):
            on_destroy()
    if clear:
        device_manager.interaction = None


def _refresh_device_sync(device_manager) -> None:
    device_manager.do_refresh(True)
    preferred = device_manager.get_preferred_device()
    needs_start = (preferred is None and bool(getattr(device_manager, "device_dict", None))) or (
        preferred is not None
        and preferred.get("device") == "windows"
        and (
            getattr(device_manager, "hwnd_window", None) is None
            or getattr(device_manager, "capture_method", None) is None
        )
    )
    if needs_start:
        with suppress(Exception):
            device_manager.do_start(notify=False)


def _close_cloud(task, dm) -> bool:
    if not callable(getattr(dm, "ensure_cloud_connected", None)):
        task.log_warning(_tr(task, "当前运行环境不支持重新连接云游戏，保持游戏运行等待。"))
        return False
    browser_exe_fn = getattr(dm, "_browser_executable", None)
    if callable(browser_exe_fn):
        browser_exe = browser_exe_fn()
        if isinstance(browser_exe, str) and browser_exe and not os.path.isfile(browser_exe):
            task.log_warning(_tr(task, "云游戏浏览器路径不存在，保持游戏运行等待。"))
            return False

    browser_pid = 0
    session = getattr(dm, "_session", None)
    hwnd = getattr(session, "hwnd", 0) if session is not None else 0
    if hwnd:
        with suppress(pywintypes.error, OSError):
            if win32gui.IsWindow(hwnd):
                _, browser_pid = win32process.GetWindowThreadProcessId(hwnd)

    _clear_executor_frames(task.executor)
    dm.stop_hwnd()

    if browser_pid:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            proc = psutil.Process(browser_pid)
            psutil.wait_procs([proc], timeout=_CLOUD_EXIT_WAIT_TIMEOUT)

    capture = getattr(dm, "capture_method", None)
    if getattr(dm, "_session", None) is not None or (capture is not None and capture.connected()):
        task.log_warning(_tr(task, "未能确认云游戏窗口已关闭，保持运行等待。"))
        return False
    return True


def _close_child_session(task, dm, preferred) -> bool:
    exe_path = _resolve_windows_exe(dm, preferred)
    if not exe_path:
        task.log_warning(_tr(task, "未找到游戏程序路径，无法在回访时重新启动，保持游戏运行等待。"))
        return False
    client = dm.child_session_client()
    if client.try_call("ping") is None:
        task.log_warning(_tr(task, "子会话代理未连接，保持游戏运行等待。"))
        return False

    _sync_pc_full_path(dm, exe_path)
    _release_interaction(dm, clear=False)
    _clear_executor_frames(task.executor)
    dm.stop_hwnd()

    window = getattr(dm, "hwnd_window", None)
    deadline = time.monotonic() + _CLOSE_CONFIRM_TIMEOUT
    retried = False
    while time.monotonic() < deadline:
        _raise_if_aborted(task, task.executor)
        if window is None or not is_child_session_window(window):
            break
        info = window.info(refresh=True)
        if not info.get("exists"):
            break
        if not retried and deadline - time.monotonic() <= _CLOSE_CONFIRM_TIMEOUT - 3.0:
            retried = True
            dm.stop_hwnd()
        _wait_activity(task.executor, 0.25)

    still_open = bool(
        window is not None and is_child_session_window(window) and window.info(refresh=True).get("exists")
    )
    _refresh_device_sync(dm)
    if still_open:
        task.log_warning(_tr(task, "未能确认子会话内的游戏已关闭，保持运行等待。"))
        return False
    return True


def _close_windows(task, dm, preferred) -> bool:
    exe_path = _resolve_windows_exe(dm, preferred)
    if not exe_path:
        task.log_warning(_tr(task, "未找到游戏程序路径，无法在回访时重新启动，保持游戏运行等待。"))
        return False

    hwnd_window = getattr(dm, "hwnd_window", None)
    hwnd = getattr(hwnd_window, "hwnd", 0) if hwnd_window is not None else 0
    procs = _matching_local_processes(exe_path, hwnd=hwnd)
    if procs and not all(_can_terminate_pid(proc.pid) for proc in procs):
        task.log_warning(_tr(task, "当前权限不足以关闭游戏，请以管理员权限运行后再开启此选项。"))
        return False

    _sync_pc_full_path(dm, exe_path)
    _release_interaction(dm, clear=True)
    _clear_executor_frames(task.executor)

    # Tear down capture and HwndWindow before killing the game so HwndWindow's
    # background thread cannot treat our planned shutdown as an unexpected game exit
    # (which would trigger "Exit App when Game Exits" or error notifications).
    capture = getattr(dm, "capture_method", None)
    dm.capture_method = None
    if capture is not None:
        with suppress(Exception):
            capture.close()

    if hwnd_window is not None:
        dm.hwnd_window = None
        with suppress(Exception):
            hwnd_window.stop()
        with suppress(Exception):
            communicate.overlay_source_changed.emit()  # ty: ignore[missing-attribute]

    cfg = getattr(dm, "config", None)
    if cfg is not None and hasattr(cfg, "__setitem__"):
        with suppress(Exception):
            cfg["selected_hwnd"] = 0

    for proc in procs:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            proc.kill()

    deadline = time.monotonic() + _CLOSE_CONFIRM_TIMEOUT
    while time.monotonic() < deadline:
        _raise_if_aborted(task, task.executor)
        remaining = _matching_local_processes(exe_path)
        if not remaining:
            break
        _, alive = psutil.wait_procs(remaining, timeout=0.25)
        if not alive:
            break

    still_running = _matching_local_processes(exe_path)
    _refresh_device_sync(dm)
    if still_running:
        task.log_warning(_tr(task, "未能确认游戏进程已退出，保持运行等待。"))
        return False
    return True


def close_game(task) -> GameBackend | None:
    """Close the current game cleanly if the active backend can relaunch it later."""
    dm = getattr(task.executor, "device_manager", None)
    backend = detect_backend(dm)
    if dm is None or backend is GameBackend.UNSUPPORTED:
        return None
    preferred = dm.get_preferred_device()
    if backend is GameBackend.CLOUD:
        return backend if _close_cloud(task, dm) else None
    if backend is GameBackend.CHILD_SESSION:
        return backend if _close_child_session(task, dm, preferred) else None
    return backend if _close_windows(task, dm, preferred) else None


def wait_until_wake(task, wake_at: float, *, should_wake: Callable[[], bool] | None = None) -> None:
    """Wait until ``wake_at`` without requiring a live game capture or interaction backend."""
    executor = task.executor
    while True:
        _raise_if_aborted(task, executor)
        if _is_task_paused(task, executor):
            _wait_activity(executor, 0.2)
            continue
        if should_wake is not None and should_wake():
            return
        remaining = wake_at - time.time()
        if remaining <= 0:
            return
        _wait_activity(executor, min(remaining, 1.0))


def _resolve_start_controller(task, executor) -> StartController:
    for owner in (getattr(og, "app", None), getattr(task, "_app", None)):
        controller = getattr(owner, "start_controller", None)
        if controller is not None:
            return controller
    controller = StartController(app_config, executor.exit_event)
    min_size = (app_config.get("supported_resolution") or {}).get("min_size")
    if min_size is not None:
        controller.STARTED_WINDOW_MIN_SIZE = min_size
    return controller


def _start_windows_without_admin(controller: StartController, dm, device) -> bool:
    """Mirror StartController.start_device for non-elevated asInvoker Windows games."""
    path = _resolve_windows_exe(dm, device)
    if not path:
        communicate.starting_emulator.emit(  # ty: ignore[missing-attribute]
            True, controller.tr("Game path does not exist, Please open game manually!"), 0
        )
        return False
    args = controller._launch_arguments(device)
    logger.info(f"relaunching game without admin: {path} {args or ''}")
    if not execute(path, arguments=args, start_method=controller.start_method):
        communicate.starting_emulator.emit(  # ty: ignore[missing-attribute]
            True, controller.tr("Start game failed, please start game first"), 0
        )
        return False

    patched = cast(Any, controller)
    previous_wait = getattr(patched, "_wait_login_page_after_ready", False)
    previous_allow_main = getattr(patched, "_wait_allow_main", False)
    patched._wait_login_page_after_ready = True
    patched._wait_allow_main = False
    try:
        if not controller._wait_until_started_window_stable():
            return False
        if not controller._wait_until_device_ready(refresh_first=True):
            return False
    finally:
        patched._wait_login_page_after_ready = previous_wait
        patched._wait_allow_main = previous_allow_main

    controller.resize_to_requested_size()
    communicate.starting_emulator.emit(True, None, 0)  # ty: ignore[missing-attribute]
    return True


def relaunch_game(task, backend: GameBackend) -> None:
    """Relaunch the game for ``backend``, wait for the login screen, and return to page_main."""
    executor = task.executor
    dm = getattr(executor, "device_manager", None)
    if dm is None:
        raise RuntimeError(_tr(task, "设备管理器不可用，无法重新启动游戏。"))

    while _is_task_paused(task, executor):
        _raise_if_aborted(task, executor)
        _wait_activity(executor, 0.2)
    _raise_if_aborted(task, executor)

    controller = _resolve_start_controller(task, executor)
    stop_watch = threading.Event()
    previous_starting = getattr(controller, "starting", False)
    controller._cancel_requested.clear()
    controller.starting = True

    def _watch_cancel() -> None:
        while not stop_watch.wait(_CANCEL_POLL_INTERVAL):
            if _is_aborted(task, executor):
                controller._cancel_requested.set()
                return

    watcher = threading.Thread(target=_watch_cancel, name="RelaunchCancelWatch", daemon=True)
    watcher.start()
    try:
        _refresh_device_sync(dm)
        device = dm.get_preferred_device()
        if (
            backend is GameBackend.WINDOWS
            and not is_admin()
            and device is not None
            and device.get("device") == "windows"
            and not device.get("connected")
        ):
            started = _start_windows_without_admin(controller, dm, device)
        else:
            started = bool(controller.start_device(initial_refresh_done=True))
    finally:
        stop_watch.set()
        watcher.join(timeout=1.0)
        controller.starting = previous_starting

    _raise_if_aborted(task, executor)
    if not started:
        raise RuntimeError(_tr(task, "重新启动游戏失败，请检查游戏窗口后重试。"))

    # Base DeviceManager.set_preferred_device posts do_start asynchronously; make sure
    # capture and interaction are bound synchronously before entering ensure_main().
    if backend is GameBackend.WINDOWS and (
        getattr(dm, "capture_method", None) is None or not dm.capture_method.connected()
    ):
        _refresh_device_sync(dm)

    interaction = getattr(executor, "interaction", None)
    if interaction is not None:
        on_run = getattr(interaction, "on_run", None)
        if callable(on_run):
            on_run()

    _clear_executor_frames(executor)
    task._logged_in = False
    timeout = max(float(getattr(task, "start_ensure_main_timeout", 90.0)), _RELAUNCH_ENSURE_MAIN_MIN_TIMEOUT)
    task.ensure_main(time_out=timeout)


def wait_with_game_closed(
    task,
    wake_at: float,
    *,
    should_wake: Callable[[], bool] | None = None,
    should_relaunch: Callable[[], bool] | None = None,
    on_closed: Callable[[float], None] | None = None,
    on_relaunching: Callable[[], None] | None = None,
) -> bool | None:
    """Close the game, wait until ``wake_at``, and relaunch into the main screen.

    Returns:
        - ``False`` if closing the game was skipped or failed (caller should keep normal wait).
        - ``None`` if woken early and ``should_relaunch()`` returned ``False`` (no relaunch done).
        - ``True`` if the game was closed, waited, relaunched, and returned to ``page_main``.
    """
    with suppress_child_session_auto_launch():
        backend = close_game(task)
        if backend is None:
            return False

        stamp = datetime.fromtimestamp(wake_at).strftime("%m-%d %H:%M:%S")
        task.log_info(_tr(task, "已关闭游戏等待回访，预计 {time} 重新启动。").format(time=stamp))
        if on_closed is not None:
            on_closed(wake_at)

        wait_until_wake(task, wake_at, should_wake=should_wake)
        _raise_if_aborted(task, task.executor)

        if should_relaunch is not None and not should_relaunch():
            return None

        task.log_info(_tr(task, "回访时间已到，正在重新启动游戏…"))
        if on_relaunching is not None:
            on_relaunching()
        relaunch_game(task, backend)
    task.log_info(_tr(task, "游戏已重新启动并回到主界面，继续执行回访。"))
    return True
