"""Cancellable daily activities, driven only by fresh visual observations.

The adapter must re-identify a target before clicking and use a monotonic clock.
Completion is verified on the daily board, never inferred from an input event.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol

from .farm_flow import Target


ACTIVITY_ORDER = ("朋友圈", "好感度", "扮演派对", "拍照", "小镇")
WEEKLY_MILESTONES = (100, 200, 300, 400, 500)
ACTIVITY_PAGES = frozenset({
    "daily", "main", "moments", "affection", "meeting", "gift_grid",
    "gift_confirm", "party_list", "party_join", "party_intro", "party_scene",
    "party_exit_confirm", "flying", "camera", "photo_preview", "town_intro",
    "town_scene", "unknown",
})
_HOME_PAGES = frozenset({"main", "daily"})
_AFFECTION_PAGES = frozenset({"affection", "meeting", "gift_grid", "gift_confirm"})
_PARTY_PICKER_PAGES = frozenset({"party_list", "party_join"})
_PARTY_ENTRY_PAGES = frozenset({"party_intro", "party_scene"})
_RESUME_POPUPS = ("reward_popup_dismiss", "close_main_menu")


@dataclass(frozen=True, slots=True)
class ActivityObservation:
    page: str
    targets: dict[str, Target]
    liked: bool | None = None
    completed: frozenset[str] = frozenset()
    progress: int | None = None
    completed_slots: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if self.page not in ACTIVITY_PAGES:
            raise ValueError("unrecognized activity page")
        if self.liked is not None and type(self.liked) is not bool:
            raise ValueError("liked must be boolean or None")
        if self.progress is not None and (type(self.progress) is not int
                                          or not 0 <= self.progress <= 5):
            raise ValueError("progress must be a completed-task count from 0 to 5")
        if (not isinstance(self.completed_slots, frozenset)
                or any(type(slot) is not int or not 0 <= slot < 5 for slot in self.completed_slots)):
            raise ValueError("completed_slots must contain physical card indexes from 0 to 4")


@dataclass(frozen=True, slots=True)
class DailyActivitiesSettings:
    state_timeout: float = 15.0
    loading_timeout: float = 120.0
    completion_timeout: float = 10.0
    poll_interval: float = .2
    selection_settle: float = .3
    main_stable_seconds: float = 1.0
    town_wait_seconds: float = 1.0
    esc_interval: float = .3
    max_esc_groups: int = 4
    gift_result_wait: float = 1.0
    party_ready_seconds: float = 5.0
    party_exit_attempts: int = 3

    def __post_init__(self) -> None:
        for name in ("state_timeout", "loading_timeout", "completion_timeout",
                     "poll_interval", "selection_settle", "main_stable_seconds",
                     "town_wait_seconds", "esc_interval", "gift_result_wait", "party_ready_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name, minimum in (("selection_settle", .3), ("main_stable_seconds", 1),
                              ("town_wait_seconds", 1), ("gift_result_wait", 1),
                              ("party_ready_seconds", 1)):
            if getattr(self, name) < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if type(self.max_esc_groups) is not int or self.max_esc_groups < 1:
            raise ValueError("max_esc_groups must be a positive integer")
        if type(self.party_exit_attempts) is not int or self.party_exit_attempts < 1:
            raise ValueError("party_exit_attempts must be a positive integer")


class DailyActivityBackend(Protocol):
    def observe_activity(self) -> ActivityObservation: ...
    def click_activity(self, key: str) -> None: ...
    def press_key(self, key: str) -> None: ...
    def sleep(self, seconds: float) -> None: ...
    def now(self) -> float: ...
    def stopped(self) -> bool: ...
    def status(self, label: str, completed: int) -> None: ...


class DailyActivityError(RuntimeError):
    def __init__(self, state: str, description: str) -> None:
        self.state = state
        self.description = description
        super().__init__(f"{state}: {description}")


class ActivityTargetChanged(DailyActivityError):
    """The fresh-frame guard rejected a target before any input was sent."""

    def __init__(self) -> None:
        super().__init__("activity_target", "页面或操作目标已变化，已停止点击")


class _Stopped(Exception):
    pass


class DailyActivitiesFlow:
    def __init__(self, backend: DailyActivityBackend,
                 settings: DailyActivitiesSettings | None = None, *, already_completed: int = 0) -> None:
        self.backend = backend
        self.settings = settings or DailyActivitiesSettings()
        self.completed_tasks: set[str] = set()
        if type(already_completed) is not int or not 0 <= already_completed <= 5:
            raise ValueError("already_completed must be a card count from 0 to 5")
        self.already_completed = already_completed

    def resume_from_current(self, *, selection_only: bool = False) -> bool:
        """Reach the main screen or board from the currently visible daily step."""
        try:
            dismissed: set[str] = set()
            current = self._resume_page(dismissed)
            while current.page == "unknown":
                key = next(key for key in _RESUME_POPUPS if key in current.targets and key not in dismissed)
                self._status(f"daily_resume:{key}")
                self._click("unknown", key, retry_target_change=True, observed=current,
                            advanced_to=ACTIVITY_PAGES - {"unknown"})
                dismissed.add(key)
                current = self._resume_page(dismissed)

            page = current.page
            if page in _HOME_PAGES:
                return True
            self._status(f"daily_resume:{page}")
            if page == "moments":
                if not selection_only and current.liked is False and "moments_like" in current.targets:
                    try:
                        self._click("moments", "moments_like", observed=current)
                    except ActivityTargetChanged:
                        pass  # No input was sent. The board decides whether to try again.
                    else:
                        self._wait("moments_liked", lambda o: o.page == "moments" and o.liked is True)
                self._press("moments", "f1")
            elif page in _AFFECTION_PAGES:
                # The same meeting or gift grid can remain open after a gift.
                # Read the card before authorizing any new gift transaction.
                self._escape_groups(allow_daily=True)
            elif page in _PARTY_PICKER_PAGES and selection_only:
                self._back_out_of_party_picker()
            elif page in _PARTY_PICKER_PAGES | _PARTY_ENTRY_PAGES | {"party_exit_confirm"}:
                self._party_steps(current)
            elif page in {"camera", "photo_preview"}:
                # A plain camera screen is identical before and after a shot.
                # Close it and let the card determine whether a shot is needed.
                self._leave_camera(current)
            elif page in {"town_intro", "town_scene"}:
                self._town_steps(resumed=True, visit=not selection_only)
            else:
                raise DailyActivityError("resume_page", f"无法从当前画面接续日课：{page}")

            self._wait("resume_return", lambda o: o.page in _HOME_PAGES,
                       detail="接续后未能确认返回主界面或青崖书")
            return True
        except _Stopped:
            self.backend.status("daily_activities_stopped", self.already_completed)
            return False

    def _resume_page(self, dismissed: set[str]) -> ActivityObservation:
        def recognized(obs: ActivityObservation) -> bool:
            return obs.page != "unknown" or any(
                key in obs.targets and key not in dismissed for key in _RESUME_POPUPS)

        current = self._wait("resume_page", recognized,
                             detail="未能从当前画面确认日课步骤")
        if current.page == "flying":
            current = self._wait("resume_loading", lambda o: o.page != "flying" and recognized(o),
                                 timeout=self.settings.loading_timeout,
                                 detail="加载结束后未能确认日课步骤")
        return current

    def _back_out_of_party_picker(self) -> None:
        # Esc first closes the join overlay, then the list, if still visible.
        for _ in range(2):
            current = self._wait("party_picker_return", lambda o: o.page in _PARTY_PICKER_PAGES | _HOME_PAGES)
            if current.page in _HOME_PAGES:
                return
            self._check()
            self.backend.press_key("esc")
            self._sleep(self.settings.esc_interval)

    def run(self, *, tasks: tuple[str, ...] | None = None) -> bool:
        """Start on a selected daily board; return False only on cancellation."""
        self.completed_tasks.clear()
        planned = ACTIVITY_ORDER if tasks is None else tasks
        if (not isinstance(planned, tuple) or len(set(planned)) != len(planned)
                or any(task not in ACTIVITY_ORDER for task in planned)
                or len(planned) + self.already_completed > 5):
            raise ValueError("tasks must be distinct available daily activities")
        try:
            for task, perform in zip(ACTIVITY_ORDER, (
                self._moments, self._affection, self._party, self._photo, self._town,
            )):
                if task not in planned:
                    continue
                before = self._page("daily")
                if task in before.completed:
                    self._claim(task, before)
                    self.completed_tasks.add(task)
                    self._status(f"daily_activity_skipped:{task}")
                    continue
                self._status(f"daily_activity:{task}")
                self._click("daily", f"task_{task}", observed=before)
                returned = perform()
                self._verify(task, before.progress, observed=returned)
                self.completed_tasks.add(task)
                self._status(f"daily_activity_completed:{task}")
            if self.completed_tasks == set(planned):
                for key in ("daily_progress_reward", "weekly_progress_reward"):
                    self._progress_reward(key)
            self._status("daily_activities_complete")
            return True
        except _Stopped:
            self.backend.status("daily_activities_stopped", len(self.completed_tasks))
            return False
        except DailyActivityError:
            raise
        except Exception as error:
            if self.backend.stopped():
                return False
            raise DailyActivityError("activity_backend", f"每日活动后端操作失败：{error}") from error

    def _moments(self) -> ActivityObservation:
        obs = self._wait("moments_like_state", lambda o: o.page == "moments"
                         and o.liked is not None)
        if obs.liked:
            self._click("moments", "moments_like", observed=obs)
            obs = self._wait("moments_unliked", lambda o: o.page == "moments"
                       and o.liked is False)
        self._click("moments", "moments_like", observed=obs)
        self._wait("moments_liked", lambda o: o.page == "moments" and o.liked is True)
        self._press("moments", "f1")
        return self._page("daily")

    def _affection(self) -> ActivityObservation:
        self._click("affection", "affection_character")
        self._sleep(self.settings.selection_settle)
        self._click("affection", "meet")
        self._click("meeting", "gift")
        self._click("gift_grid", "first_gift")
        self._sleep(self.settings.selection_settle)
        self._click("gift_grid", "send_gift")
        self._sleep(self.settings.selection_settle)
        # The old gift grid can remain visible while a confirmation is loading.
        # Watch for it for a bounded window before backing out, never resend.
        result_deadline = self.backend.now() + self.settings.gift_result_wait
        result = self._wait("gift_result", lambda o: o.page in {"gift_confirm", "meeting"}
                            or (o.page == "affection" and "好感度" in o.completed)
                            or (o.page == "gift_grid" and self.backend.now() >= result_deadline),
                            timeout=self.settings.gift_result_wait + self.settings.state_timeout)
        if result.page == "gift_confirm":
            self._click("gift_confirm", "confirm_gift", observed=result)
            self._wait("gift_sent", lambda o: o.page in {"meeting", "gift_grid"}
                       or (o.page in {"gift_grid", "affection"}
                           and "好感度" in o.completed))
        self._escape_groups()
        self._press("main", "f1")
        return self._page("daily")

    def _escape_groups(self, *, allow_daily: bool = False) -> None:
        return_pages = _HOME_PAGES if allow_daily else {"main"}
        # Each observed gift/affection page authorizes the requested group of
        # three Esc presses; intermediate pages need not have visual classifiers.
        for group in range(self.settings.max_esc_groups + 1):
            current = self._wait("affection_return", lambda o: o.page in return_pages | _AFFECTION_PAGES
                                 or (o.page == "unknown" and "close_main_menu" in o.targets))
            if current.page in return_pages:
                return
            if current.page == "unknown":
                self._wait("close_main_menu", lambda o: o.page == "unknown"
                           and "close_main_menu" in o.targets)
                self._check()
                self.backend.press_key("esc")
                self._check()
                self._wait("affection_return", lambda o: o.page in return_pages)
                return
            if group == self.settings.max_esc_groups:
                break
            for _ in range(3):
                self._check()
                self.backend.press_key("esc")
                self._sleep(self.settings.esc_interval)
        raise DailyActivityError("affection_return", "连续多组 Esc 后仍未确认主界面")

    def _party(self) -> ActivityObservation:
        self._party_steps()
        self._press("main", "f1")
        return self._page("daily")

    def _party_steps(self, current: ActivityObservation | None = None) -> None:
        if current is None or current.page == "party_list":
            self._click("party_list", "party_first", observed=current)
            current = None
        elif current.page == "party_join":
            # The join button can briefly reappear while entry is starting.
            self._sleep(self.settings.main_stable_seconds)
            current = self._wait("party_resume_join", lambda o: o.page in
                                 _PARTY_ENTRY_PAGES | _PARTY_PICKER_PAGES | {"flying"})
            if current.page == "party_list":
                self._click("party_list", "party_first", observed=current)
                current = None
        if current is None or current.page == "party_join":
            self._click("party_join", "party_join", observed=current,
                        retry_target_change=True, advanced_to=_PARTY_ENTRY_PAGES | {"flying"})
            current = None
        if current is None or current.page == "flying":
            current = self._wait("party_arrival", lambda o: o.page in _PARTY_ENTRY_PAGES,
                                 timeout=self.settings.loading_timeout)
        if current.page == "party_exit_confirm":
            self._click("party_exit_confirm", "confirm_exit", observed=current,
                        retry_target_change=True, advanced_to=frozenset({"flying", "main"}))
        else:
            if current.page == "party_intro":
                self._click("party_intro", "party_intro_dismiss", retry_target_change=True,
                            observed=current, advanced_to=frozenset({"party_scene"}))
            self._exit_party()
        self._stable_page("main", self.settings.main_stable_seconds,
                          self.settings.loading_timeout)

    def _exit_party(self) -> None:
        since: float | None = None
        welcome_dismissed = False
        confirm_obs: ActivityObservation | None = None
        already_left = False

        def request_exit(current: ActivityObservation) -> bool:
            nonlocal since, welcome_dismissed, confirm_obs, already_left
            if current.page == "party_exit_confirm":
                confirm_obs = current
                return True
            if current.page in {"flying", "main"}:
                already_left = True
                return True
            if current.page != "party_scene":
                since = None
                # The welcome page can appear several seconds after the HUD.
                if (current.page == "party_intro" and "party_intro_dismiss" in current.targets
                        and not welcome_dismissed):
                    try:
                        self._click("party_intro", "party_intro_dismiss", observed=current)
                    except ActivityTargetChanged:
                        return False
                    welcome_dismissed = True
                return False
            now = self.backend.now()
            if since is None:
                since = now
            if now - since < self.settings.party_ready_seconds or "party_exit" not in current.targets:
                return False
            try:
                self._click("party_scene", "party_exit", observed=current)
            except ActivityTargetChanged:
                # The fresh-frame check can also encounter a late welcome page.
                return False
            return True

        for attempt in range(self.settings.party_exit_attempts):
            # The HUD can appear before entry/loading and the intro transition
            # finish. Require sustained scene recognition before each exit try.
            since = None
            confirm_obs = None
            already_left = False
            self._wait("party_exit", request_exit, timeout=self.settings.loading_timeout)
            if already_left:
                break
            try:
                self._click("party_exit_confirm", "confirm_exit", observed=confirm_obs,
                            retry_target_change=True, advanced_to=frozenset({"flying", "main"}))
            except DailyActivityError as error:
                # Only a confirmation that was never clicked can be reopened.
                # Input/focus failures and other states still stop immediately.
                if error.state != "confirm_exit" or attempt + 1 == self.settings.party_exit_attempts:
                    raise
                continue
            break

    def _photo(self) -> ActivityObservation:
        self._press("camera", "enter")
        self._leave_camera(self._page("photo_preview"))
        self._press("main", "f1")
        return self._page("daily")

    def _leave_camera(self, current: ActivityObservation) -> None:
        if current.page == "camera":
            self._press("camera", "esc")
            return
        for _ in range(3):
            self._click("photo_preview", "photo_close", observed=current,
                        retry_target_change=True, advanced_to=frozenset({"camera"}))
            retry_at = self.backend.now() + 2.0
            current = self._wait("photo_close_result", lambda o: o.page == "camera"
                                 or (o.page == "photo_preview" and self.backend.now() >= retry_at),
                                 timeout=self.settings.state_timeout + 2.0)
            if current.page == "camera":
                break
        else:
            raise DailyActivityError("photo_close", "三次关闭后仍停留拍照预览页")
        self._press("camera", "esc")

    def _town(self) -> ActivityObservation:
        self._town_steps()
        self._press("main", "f1")
        return self._page("daily")

    def _town_steps(self, *, resumed: bool = False, visit: bool = True) -> None:
        ready = self._wait_for_town_scene(
            stable_for=self.settings.town_wait_seconds, timeout=self.settings.loading_timeout)
        if visit and not resumed:
            self._check()
            self.backend.press_key("f2")
            self._sleep(self.settings.selection_settle)
        elif visit and "town_claim" in ready.targets:
            try:
                self._click("town_scene", "town_claim", observed=ready)
            except ActivityTargetChanged:
                pass  # Recheck the card on the board, without guessing at F2.
            else:
                self._sleep(self.settings.selection_settle)
                current = self._wait("town_reward_result", lambda o: o.page in {"town_scene", "town_intro"}
                                     or (o.page == "unknown" and "reward_popup_dismiss" in o.targets))
                if current.page == "unknown":
                    self._click("unknown", "reward_popup_dismiss", observed=current,
                                retry_target_change=True, advanced_to=frozenset({"town_scene"}))
        self._wait_for_town_scene()
        self._check()
        self.backend.press_key("esc")
        self._check()

    def _wait_for_town_scene(self, *, stable_for: float = 0,
                             timeout: float | None = None) -> ActivityObservation:
        since: float | None = None
        report_dismissed = False

        def ready(current: ActivityObservation) -> bool:
            nonlocal since, report_dismissed
            if current.page == "town_scene":
                now = self.backend.now()
                if since is None:
                    since = now
                return now - since >= stable_for
            since = None
            # The weekly report can open after the town HUD first appears.
            if current.page == "town_intro" and "town_intro_dismiss" in current.targets and not report_dismissed:
                try:
                    self._click("town_intro", "town_intro_dismiss", observed=current)
                except ActivityTargetChanged:
                    return False
                report_dismissed = True
            return False

        return self._wait("town_scene_stable" if stable_for else "town_scene", ready, timeout=timeout)

    def _verify(self, task: str, previous_progress: int | None, *,
                observed: ActivityObservation | None = None) -> None:
        self._check()
        def completed(o):
            return o.page == "daily" and (
            task in o.completed or (previous_progress is not None
                                    and o.progress is not None
                                    and o.progress > previous_progress))
        current = observed if observed is not None and completed(observed) else self._wait(
            "completion_unverified", completed,
            timeout=self.settings.completion_timeout,
            detail=f"无法确认「{task}」完成：需要青崖书独立完成标志或完成数量增加")
        self._claim(task, current)

    def _claim(self, task: str, current: ActivityObservation) -> None:
        key = f"claim_{task}"
        available = current
        if key not in current.targets:
            # Completion can render before its claim button. Keep observing the
            # board briefly so a delayed reward does not get skipped.
            deadline = self.backend.now() + self.settings.selection_settle
            available = self._wait("claim_available", lambda o: o.page == "daily" and (
                key in o.targets or self.backend.now() >= deadline),
                timeout=self.settings.selection_settle + self.settings.state_timeout)
            if key not in available.targets:
                return
        self._click("daily", key, observed=available)
        self._wait("claim_unverified", lambda o: o.page == "daily" and key not in o.targets
                   and (task in o.completed or (current.progress is not None
                        and o.progress is not None and o.progress >= current.progress))
                   and (current.progress is None or o.progress is None
                        or o.progress >= current.progress),
                   detail=f"无法确认「{task}」奖励已领取")

    def _progress_reward(self, key: str) -> None:
        # Only the lit, claimable daily-100/weekly reward has a target. Require
        # sustained absence on the daily board so a render gap or claim animation
        # cannot skip a reward or authorize a second click.
        def wait_for_state(*, allow_available: bool) -> ActivityObservation:
            absent_since: float | None = None
            popup_dismissed = False

            def ready(obs: ActivityObservation) -> bool:
                nonlocal absent_since, popup_dismissed
                if obs.page == "unknown" and "reward_popup_dismiss" in obs.targets:
                    absent_since = None
                    if not popup_dismissed:
                        self._check()
                        self.backend.click_activity("reward_popup_dismiss")
                        self._check()
                        popup_dismissed = True
                    return False
                if obs.page != "daily" or key in obs.targets:
                    absent_since = None
                    return allow_available and obs.page == "daily" and key in obs.targets
                if absent_since is None:
                    absent_since = self.backend.now()
                return self.backend.now() - absent_since >= self.settings.selection_settle

            return self._wait(
                "progress_reward_available" if allow_available else "progress_reward_unverified",
                ready,
                detail=f"无法确认{'日课100点' if key == 'daily_progress_reward' else '周课'}奖励"
                       + ("是否可领取" if allow_available else "已领取"),
            )

        current = wait_for_state(allow_available=True)
        if key not in current.targets:
            return
        if key == "weekly_progress_reward" and any(
                f"weekly_progress_reward_{tier}" in current.targets for tier in WEEKLY_MILESTONES):
            # Verify disappearance of each specific milestone, not the shared
            # alias: a different unlocked reward can remain visible after a claim.
            for tier in WEEKLY_MILESTONES:
                self._progress_reward(f"weekly_progress_reward_{tier}")
            return
        self._click("daily", key, retry_target_change=True, observed=current)
        wait_for_state(allow_available=False)

    def _click(self, page: str, key: str, *, loading: bool = False,
               retry_target_change: bool = False,
               observed: ActivityObservation | None = None,
               advanced_to: frozenset[str] = frozenset()) -> None:
        deadline = self.backend.now() + (
            self.settings.loading_timeout if loading else self.settings.state_timeout)

        def ready(current: ActivityObservation) -> bool:
            return current.page in advanced_to or (current.page == page and key in current.targets)

        while True:
            self._check()
            remaining = deadline - self.backend.now()
            if remaining <= 0:
                raise DailyActivityError(key, "等待目标页面或控件超时")
            # Reuse only an explicit immediately preceding observation as the
            # preliminary check. The adapter still takes a new frame and
            # re-identifies the page/target before sending any click.
            if observed is None or not ready(observed):
                observed = self._wait(key, ready, timeout=remaining)
            if observed.page in advanced_to:
                return
            observed = None  # Never reuse a rejected target on the retry path.
            self._check()
            try:
                self.backend.click_activity(key)
            except ActivityTargetChanged:
                if not retry_target_change:
                    raise
                # Effects can hide an exit or reward between the two frames.
                # Only a rejected, unsent click is retryable; never reuse its box.
                self._check()
                remaining = deadline - self.backend.now()
                if remaining <= 0:
                    raise DailyActivityError(key, "等待目标页面或控件超时")
                self._sleep(min(self.settings.poll_interval, remaining))
                continue
            self._check()
            return

    def _press(self, page: str, key: str) -> None:
        self._page(page)
        self._check()
        self.backend.press_key(key)
        self._check()

    def _page(self, page: str) -> ActivityObservation:
        return self._wait(page, lambda o: o.page == page)

    def _stable_page(self, page: str, seconds: float, timeout: float,
                     *, state: str | None = None) -> ActivityObservation:
        since: float | None = None

        def stable(obs: ActivityObservation) -> bool:
            nonlocal since
            if obs.page != page:
                since = None
                return False
            if since is None:
                since = self.backend.now()
            return self.backend.now() - since >= seconds

        return self._wait(state or f"{page}_stable", stable, timeout=timeout)

    def _wait(self, state: str, predicate: Callable[[ActivityObservation], bool],
              *, timeout: float | None = None, detail: str | None = None) -> ActivityObservation:
        effective_timeout = self.settings.state_timeout if timeout is None else timeout
        deadline = self.backend.now() + effective_timeout
        clear_after = min(4.0, effective_timeout * 0.4)
        stagnant_since: float | None = None
        last_clear_at: float | None = None
        clear_attempts = 0
        clear_fn = getattr(self.backend, "clear_activity_obstruction", None)
        while True:
            self._check()
            now = self.backend.now()
            if now > deadline:
                raise DailyActivityError(state, detail or "等待目标页面或控件超时")
            obs = self.backend.observe_activity()
            self._check()
            now = self.backend.now()
            if now <= deadline and predicate(obs):
                return obs
            if obs.page == "flying":
                stagnant_since = None
            elif stagnant_since is None:
                stagnant_since = now
            if (
                callable(clear_fn)
                and clear_attempts < 2
                and stagnant_since is not None
                and now < deadline
                and (now - stagnant_since) >= clear_after
                and (last_clear_at is None or (now - last_clear_at) >= 3.0)
            ):
                clear_attempts += 1
                last_clear_at = now
                if clear_fn(state, obs):
                    stagnant_since = None
                    continue
            remaining = deadline - now
            if remaining <= 0:
                raise DailyActivityError(state, detail or f"等待目标页面或控件超时，当前页面：{obs.page}")
            self._sleep(min(self.settings.poll_interval, remaining))

    def _sleep(self, seconds: float) -> None:
        remaining = seconds
        while remaining > 0:
            self._check()
            chunk = min(remaining, self.settings.poll_interval)
            started = self.backend.now()
            self.backend.sleep(chunk)
            remaining -= max(chunk, self.backend.now() - started)
        self._check()

    def _status(self, label: str) -> None:
        self._check()
        self.backend.status(label, self.already_completed + len(self.completed_tasks))
        self._check()

    def _check(self) -> None:
        if self.backend.stopped():
            raise _Stopped


__all__ = ["ACTIVITY_ORDER", "WEEKLY_MILESTONES", "ACTIVITY_PAGES", "ActivityObservation",
           "DailyActivitiesSettings", "DailyActivityBackend", "DailyActivityError", "ActivityTargetChanged",
           "DailyActivitiesFlow"]
