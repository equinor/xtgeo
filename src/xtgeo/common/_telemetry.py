"""Optional Azure telemetry for XTGeo using Python 3.12+ ``sys.monitoring``.

Telemetry is off unless the optional ``atlas_telemetry`` plugin is installed
and ``DISABLE_FMU_AZURE_LOGGING`` is not set. When active, it works in three
simple steps:

1. **At ``import xtgeo``**: Find XTGeo's public functions and class methods
   (from ``__all__``) and attach lightweight Python monitoring hooks. The Azure
   logging handler is *not* loaded yet so importing XTGeo stays fast.
2. **On the first XTGeo call**: The first caller loads the Azure handler
   synchronously while any other threads queue their events until it finishes
   loading, then all queued events are sent.
3. **During the rest of the run**: Record each public API call and deprecation
   warning at most once per process (stopping future call hooks for that API so
   loops stay fast), record unhandled ``Exception`` errors escaping public
   APIs, reset cleanly if the process forks, and flush records before exit.
"""

from __future__ import annotations

import atexit
import inspect
import logging
import os
import platform
import sys
import traceback
import warnings
from contextlib import suppress
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import entry_points
from pathlib import Path
from threading import Lock, local
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from importlib.metadata import EntryPoint
    from types import CodeType, FrameType, FunctionType


_TELEMETRY_ENTRY_POINT_GROUP = "atlas_telemetry"
_DISABLE_ENV_VAR = "DISABLE_FMU_AZURE_LOGGING"
_MAX_PENDING_RECORDS = 2048


_ERT_ENVIRONMENT = {
    "ert_experiment_id": "_ERT_EXPERIMENT_ID",
    "ert_ensemble_id": "_ERT_ENSEMBLE_ID",
    "ert_run_id": "ERT_RUN_ID",
    "ert_simulation_mode": "_ERT_SIMULATION_MODE",
    "ert_iteration_number": "_ERT_ITERATION_NUMBER",
    "ert_realization_number": "_ERT_REALIZATION_NUMBER",
    "ert_runpath": "_ERT_RUNPATH",
    "rms_exec_mode": "RUNRMS_EXEC_MODE",
    "rmsvenv_release": "RMSVENV_RELEASE",
}


def _is_xtgeo_module(module_name: object) -> bool:
    """Return True when ``module_name`` is ``xtgeo`` or a submodule of it."""
    return isinstance(module_name, str) and (
        module_name == "xtgeo" or module_name.startswith("xtgeo.")
    )


@dataclass
class _MonitoredAPI:
    """One tracked Python function and the public XTGeo names it maps to.

    Multiple public classes can share one Python function when subclasses
    inherit a method. For example, ``Well.get_dataframe`` and
    ``BlockedWell.get_dataframe`` share ``Well.get_dataframe``.
    ``member_names`` maps each class (keyed by ``id(cls)``) to its public name
    so we know which class was actually called.
    """

    function: FunctionType
    name: str
    member_names: dict[int, str] = field(default_factory=dict)

    def resolve_api_name(self, frame: FrameType) -> str | None:
        """Pick the public API name for a call based on the object being used.

        Example:
            Calling ``blocked_well.get_dataframe()`` checks ``BlockedWell``
            first, then its parent ``Well``, and returns
            ``"BlockedWell.get_dataframe"``. A custom user subclass of ``Well``
            falls back to ``"Well.get_dataframe"``.

        Returns ``None`` if the object is not an XTGeo class (for example, a
        user dataclass sharing Python's generated ``__repr__`` wrapper).
        """
        if not self.member_names:
            return self.name
        receiver = frame.f_locals.get(self.function.__code__.co_varnames[0])
        receiver_type = type(receiver)
        cls = receiver if issubclass(receiver_type, type) else receiver_type
        for base in cls.__mro__:
            if (name := self.member_names.get(id(base))) is not None:
                return name
        return None


def _iter_public_class_members(
    cls: type,
) -> Iterable[tuple[str, FunctionType, bool]]:
    """Yield ``(name, function, has_self_or_cls)`` for public members of ``cls``.

    Examples of yielded names:
        - Regular method: ``"copy"``
        - Property getter/setter: ``"ncol.get"``, ``"values.set"``
        - Staticmethod defined on ``cls``: ``"get_short_wellname"``

    Reads class definitions directly without triggering property getters, and
    skips private helpers (single leading ``_``) and ``__del__``.
    """
    for name, member in inspect.getmembers_static(cls):
        if name.startswith("_") and not (
            name.startswith("__") and name.endswith("__") and name != "__del__"
        ):
            continue
        if inspect.isfunction(member):
            yield name, member, True
        elif isinstance(member, classmethod):
            yield name, member.__func__, True
        elif isinstance(member, staticmethod):
            if name in cls.__dict__:
                yield name, member.__func__, False
        elif isinstance(member, property):
            for action, accessor in (
                ("get", member.fget),
                ("set", member.fset),
                ("delete", member.fdel),
            ):
                if inspect.isfunction(accessor):
                    yield f"{name}.{action}", accessor, True


def _register_class_apis(
    cls: type, apis: dict[int, _MonitoredAPI], classes: set[int]
) -> None:
    """Register all public Python members of one XTGeo class into ``apis``."""
    cls_id = id(cls)
    if cls_id in classes:
        return
    classes.add(cls_id)
    for name, function, bound in _iter_public_class_members(cls):
        if not _is_xtgeo_module(function.__module__):
            continue
        api_name = f"{cls.__name__}.{name}"
        api = apis.setdefault(id(function.__code__), _MonitoredAPI(function, api_name))
        if bound:
            api.member_names.setdefault(cls_id, api_name)


def _discover_public_apis() -> dict[int, _MonitoredAPI]:
    """Find all public XTGeo functions and class methods to monitor.

    Looks through ``__all__`` on ``xtgeo``, ``xtgeo.interfaces.rms``,
    ``xtgeo.interfaces.resinsight``, and any already-loaded public ``xtgeo.*``
    submodules (for example ``xtgeo.common_geometry``). Returns a dictionary
    mapping each function's code-object ID to its ``_MonitoredAPI`` entry.
    """
    from xtgeo.interfaces import resinsight, rms

    apis: dict[int, _MonitoredAPI] = {}
    classes: set[int] = set()
    modules = [sys.modules["xtgeo"], resinsight, rms]
    modules.extend(
        module
        for name, module in tuple(sys.modules.items())
        if name.startswith("xtgeo.")
        and all(not part.startswith("_") for part in name.split("."))
        and hasattr(module, "__all__")
        and module not in modules
    )

    for module in modules:
        for name in module.__all__:
            if name.startswith("_"):
                continue
            member = getattr(module, name)
            if not _is_xtgeo_module(getattr(member, "__module__", "")):
                continue
            if inspect.isfunction(member):
                apis.setdefault(id(member.__code__), _MonitoredAPI(member, name))
            elif inspect.isclass(member) and not issubclass(member, BaseException):
                _register_class_apis(member, apis, classes)
    return apis


@lru_cache(maxsize=1)
def _process_context(pid: int) -> dict[str, str | int]:
    """Return static process metadata cached by PID (resets after fork)."""
    return {
        "app_name": "xtgeo",
        "app_version": sys.modules["xtgeo"].__version__,
        "process_id": pid,
        "os": platform.system(),
        "architecture": platform.machine(),
    }


@lru_cache(maxsize=64)
def _case_context(runpath: str) -> dict[str, str]:
    """Read FMU case, model, and asset metadata from ``fmu_case.yml``.

    Example:
        For ``_ERT_RUNPATH="/scratch/case/realization-0/iter-0"``, this checks
        ``/scratch/case/share/metadata/fmu_case.yml`` (2 levels up) and
        ``/scratch/case/realization-0/share/metadata/fmu_case.yml`` (1 level
        up) to support both FMU folder layouts.

    Raises ``FileNotFoundError`` when no valid file is found so the cache only
    stores successful reads and a later call can pick up a file created mid-run.
    """
    from importlib import import_module

    with suppress(OSError, RuntimeError):
        for parent in reversed(Path(runpath).resolve().parents[:2]):
            case_file = parent / "share/metadata/fmu_case.yml"
            if not case_file.is_file():
                continue
            with suppress(Exception):
                yaml = import_module("yaml")
                with case_file.open(encoding="utf-8") as stream:
                    metadata = yaml.safe_load(stream)
                fmu = metadata.get("fmu", {})
                case = fmu.get("case", {})
                model = fmu.get("model", {})
                asset = metadata.get("access", {}).get("asset", {})
                properties = {
                    "asset_name": asset.get("name"),
                    "fmu_case_name": case.get("name"),
                    "fmu_case_uuid": case.get("uuid"),
                    "fmu_model_name": model.get("name"),
                    "fmu_model_revision": model.get("revision"),
                }
                context = {
                    key: value
                    for key, value in properties.items()
                    if isinstance(value, str)
                }
                if context:
                    return context
    # Raise on miss so lru_cache does not cache missing or broken metadata.
    raise FileNotFoundError(runpath)


def _runtime_context(frame: FrameType) -> dict[str, str | int]:
    """Collect process, ERT, FMU case, and RMS context for an API call frame."""
    context = _process_context(os.getpid()).copy()
    environment = {
        field: value
        for field, key in _ERT_ENVIRONMENT.items()
        if (value := os.environ.get(key))
    }
    context.update(environment)
    if runpath := environment.get("ert_runpath"):
        with suppress(OSError):
            context.update(_case_context(runpath))

    rmsapi = sys.modules.get("rmsapi")
    with suppress(Exception):
        if version := getattr(rmsapi, "__version__", None):
            context["rms_api_version"] = str(version)
    project_name = next(
        (
            name
            for name in ("project", "project_or_path", "projectname")
            if name in frame.f_code.co_varnames
        ),
        None,
    )
    if project_name is not None:
        project = frame.f_locals.get(project_name)
        with suppress(Exception):
            if isinstance(project, getattr(rmsapi, "Project", ())):
                project = getattr(project, "filename", None)
            if isinstance(project, (str, Path)) and project:
                context["rms_project_filename"] = str(project)
    return context


def _make_record(
    event: str, level: int, fields: dict[str, str | int]
) -> logging.LogRecord:
    """Build a ``logging.LogRecord`` on logger ``xtgeo.azure`` with extra fields."""
    record = logging.LogRecord(
        name="xtgeo.azure",
        level=level,
        pathname=str(fields.get("caller_file", __file__)),
        lineno=int(fields.get("caller_line", 0)),
        msg=event,
        args=(),
        exc_info=None,
        func=str(fields.get("caller_function", "")),
    )
    record.__dict__.update(fields, event_name=event)
    return record


class _Telemetry:
    """Connect ``sys.monitoring`` and deprecation hooks to the site handler."""

    def __init__(self, entry_point: EntryPoint, apis: dict[int, _MonitoredAPI]) -> None:
        """Store the site entry point and discovered public API inventory."""
        self._entry_point = entry_point
        self.apis = apis
        self._tool_id: int | None = None
        self._registered_callbacks: set[int] = set()
        self._lock = Lock()
        self._in_delivery = local()
        self._handler: logging.Handler | None = None
        self._pending: list[logging.LogRecord] | None = None
        self._draining = False
        self._seen_apis: set[str] = set()
        self._seen_deprecations: set[str] = set()

    def _register_exit_hooks(self) -> None:
        """Register exit callbacks so XTGeo flushes before OpenTelemetry stops.

        Python runs ``atexit`` callbacks in reverse order (last registered runs
        first). Re-registering ``shutdown`` right after the Azure handler loads
        ensures XTGeo flushes its events *before* OpenTelemetry closes its
        exporter. Also hooks ``multiprocessing.util.Finalize`` when available
        so forked worker processes flush before exiting.
        """
        atexit.unregister(self.shutdown)
        atexit.register(self.shutdown)
        mp_util = sys.modules.get("multiprocessing.util")
        if mp_util is not None and hasattr(mp_util, "Finalize"):
            with suppress(Exception):
                mp_util.Finalize(None, self.shutdown, exitpriority=10)

    def _rollback_seen(self, records: Iterable[logging.LogRecord]) -> None:
        """Undo seen-event markers for queued records that were never delivered."""
        self._seen_apis.difference_update(
            rec.api_name for rec in records if rec.msg == "api_call"
        )
        self._seen_deprecations.difference_update(
            getattr(rec, "warning_id", "")
            for rec in records
            if rec.msg == "api_deprecation"
        )

    def _load_handler(self, pending: list[logging.LogRecord]) -> None:
        """Load the Azure logging handler and send any events queued during startup.

        Runs outside ``self._lock`` because initializing the Azure handler can
        take ~1 second and should not stall other threads, while setting
        ``self._in_delivery.active`` so XTGeo calls or warnings made by the
        plugin factory do not claim application API or warning IDs. If loading
        fails or returns ``NullHandler``, telemetry turns itself off cleanly.
        If interrupted while draining ``pending``, unsent unique events are
        rolled back so later calls can still record them.
        """
        loaded: logging.Handler | None = None
        self._in_delivery.active = True
        try:
            with suppress(Exception, SystemExit):
                candidate = self._entry_point.load()()
                if isinstance(candidate, logging.Handler) and not isinstance(
                    candidate, logging.NullHandler
                ):
                    self._register_exit_hooks()
                    loaded = candidate
        finally:
            self._in_delivery.active = False
        if loaded is None:
            self.shutdown()
            return

        with self._lock:
            if self._pending is not pending or self._tool_id is None:
                return
            self._handler = loaded
            self._pending = None
            self._draining = True
        delivered = 0
        try:
            for record in pending:
                self._deliver(loaded, record)
                delivered += 1
        finally:
            with self._lock:
                if delivered < len(pending):
                    self._rollback_seen(pending[delivered:])
                self._draining = False

    def _deliver(self, handler: logging.Handler, record: logging.LogRecord) -> None:
        """Send one record to ``handler`` while ignoring any XTGeo calls it makes."""
        self._in_delivery.active = True
        try:
            with suppress(Exception, SystemExit):
                handler.handle(record)
        finally:
            self._in_delivery.active = False

    def _emit_record(self, record: logging.LogRecord) -> None:
        """Send one event, loading the site handler lazily on the first event.

        Example:
            When a script makes its first XTGeo call (such as
            ``xtgeo.surface_from_file(...)``), that caller loads the Azure
            handler synchronously. If another thread hits XTGeo at the same
            time, its events wait in ``self._pending`` and are sent to the
            handler right after it is ready.

        Repeatable ``api_error`` records are capped at ``_MAX_PENDING_RECORDS``
        during startup so error bursts cannot grow memory without bound, while
        unique ``api_call`` and ``api_deprecation`` records are always kept. If
        loading is interrupted (for example by Ctrl+C), queued unique names are
        rolled back so the next event can retry.
        """
        pending = None
        try:
            with self._lock:
                if self._tool_id is None:
                    return
                handler = self._handler
                if handler is None:
                    if self._pending is not None:
                        if len(self._pending) < _MAX_PENDING_RECORDS or record.msg in {
                            "api_call",
                            "api_deprecation",
                        }:
                            self._pending.append(record)
                        return
                    pending = [record]
                    self._pending = pending
            if handler is not None:
                self._deliver(handler, record)
            else:
                assert pending is not None
                self._load_handler(pending)
        finally:
            if pending is not None:
                with self._lock:
                    if self._pending is pending:
                        self._pending = None
                        self._rollback_seen(pending)

    def reset_after_fork(self) -> None:
        """Reset telemetry in a forked child process so it starts fresh.

        Example:
            If a workflow imports ``xtgeo``, loads a surface, and then forks
            worker processes with ``multiprocessing``, the child inherits the
            parent's state without OpenTelemetry's background exporter thread.
            Clearing the handler, locks, and seen-event sets lets the child
            create its own handler and record its own calls without touching
            any other monitoring tool.
        """
        self._lock = Lock()
        self._in_delivery = local()
        self._handler = None
        self._pending = None
        self._draining = False
        self._seen_apis.clear()
        self._seen_deprecations.clear()
        tool_id = self._tool_id
        if tool_id is not None:
            monitor = sys.monitoring
            with suppress(Exception):
                for api in self.apis.values():
                    code = api.function.__code__
                    monitor.set_local_events(tool_id, code, 0)
                    monitor.set_local_events(tool_id, code, monitor.events.PY_START)

    def start(self, tool_id: int) -> None:
        """Register ``sys.monitoring`` callbacks for public API calls and errors.

        Attaches two Python monitoring events to ``tool_id``:

        - ``PY_START`` (calls ``on_call``): fires when a function starts.
          Enabled locally on each discovered public XTGeo code object so
          unrelated user and library code is not slowed down.
        - ``PY_UNWIND`` (calls ``on_error``): fires when a function exits via
          an unhandled exception. Enabled globally because CPython only
          supports global ``PY_UNWIND`` events; ``on_error`` immediately
          ignores non-XTGeo code objects.
        """
        self._tool_id = tool_id
        monitor = sys.monitoring
        monitor.register_callback(tool_id, monitor.events.PY_START, self.on_call)
        self._registered_callbacks.add(monitor.events.PY_START)
        monitor.register_callback(tool_id, monitor.events.PY_UNWIND, self.on_error)
        self._registered_callbacks.add(monitor.events.PY_UNWIND)
        for api in self.apis.values():
            monitor.set_local_events(
                tool_id, api.function.__code__, monitor.events.PY_START
            )
        # CPython only offers PY_UNWIND globally; on_error filters by code first.
        monitor.set_events(tool_id, monitor.events.PY_UNWIND)

    def shutdown(self) -> None:
        """Detach monitoring callbacks, free the tool slot if safe, and flush records.

        On Python 3.12, ``free_tool_id()`` does not clear attached callbacks.
        Only frees ``tool_id`` once every callback we registered has been
        removed so another tool reclaiming the slot cannot inherit a stale
        XTGeo callback.
        """
        global _telemetry
        tool_id, self._tool_id = self._tool_id, None
        if tool_id is None:
            return
        if _telemetry is self:
            _telemetry = None
        monitor = sys.monitoring
        with suppress(Exception):
            monitor.set_events(tool_id, 0)
            for api in self.apis.values():
                monitor.set_local_events(tool_id, api.function.__code__, 0)
        for event in tuple(self._registered_callbacks):
            with suppress(Exception):
                monitor.register_callback(tool_id, event, None)
                self._registered_callbacks.discard(event)
        if not self._registered_callbacks:
            with suppress(Exception):
                monitor.free_tool_id(tool_id)
        with self._lock:
            handler, self._handler = self._handler, None
            self._pending = None
            self._draining = False
        if handler is not None:
            with suppress(Exception, SystemExit):
                getattr(handler, "force_flush", handler.flush)()

    def emit(
        self,
        event: str,
        frame: FrameType,
        *,
        level: int = logging.INFO,
        error: BaseException | None = None,
        **attributes: str,
    ) -> None:
        """Attach caller, runtime, and exception context, then emit the record."""
        # Telemetry errors must never interfere with XTGeo calls or exceptions.
        with suppress(Exception):
            if self._tool_id is None or getattr(self._in_delivery, "active", False):
                return
            caller = frame.f_back
            context = _runtime_context(frame)
            if caller is not None:
                module = caller.f_globals.get("__name__")
                context.update(
                    caller_module=module if isinstance(module, str) else "",
                    caller_function=caller.f_code.co_name,
                    caller_file=caller.f_code.co_filename,
                    caller_line=caller.f_lineno,
                )
            context.update(attributes)
            if error is not None:
                context["exception.type"] = type(error).__qualname__
                context["exception.message"] = attributes["error_message"]
                context["exception.stacktrace"] = "".join(
                    traceback.format_exception(error)
                )
            self._emit_record(_make_record(event, level, context))

    @staticmethod
    def _is_external_call(frame: FrameType) -> bool:
        """Return True when ``frame`` was called from outside ``xtgeo``."""
        caller = frame.f_back
        return caller is None or not _is_xtgeo_module(
            caller.f_globals.get("__name__", "")
        )

    def on_call(self, code: CodeType, _offset: int) -> object:
        """Record the first external call to a public API, then stop monitoring it.

        Telemetry only needs to know that an API was used at least once per
        process, not how many times it ran. Once every public name for ``code``
        has been recorded (and the handler is loaded), returning
        ``sys.monitoring.DISABLE`` tells Python not to invoke ``on_call`` again
        for that code object. This avoids duplicate events and keeps repeated
        calls in tight loops fast.

        Example:
            If user code reads ``grid.ncol`` 10,000 times in a loop, the first
            call records ``Grid.ncol.get`` and returns ``sys.monitoring.DISABLE``
            so Python stops invoking this callback for ``Grid.ncol``. For a
            shared method like ``Well.get_dataframe``, monitoring stays active
            until both ``Well.get_dataframe`` and ``BlockedWell.get_dataframe``
            have been recorded.
        """
        with suppress(Exception):
            frame = sys._getframe(1)
            if not self._is_external_call(frame) or getattr(
                self._in_delivery, "active", False
            ):
                return None
            api = self.apis[id(code)]
            api_name = api.resolve_api_name(frame)
            if api_name is None:
                return None
            if api_name not in self._seen_apis:
                should_emit = False
                with self._lock:
                    if api_name not in self._seen_apis:
                        self._seen_apis.add(api_name)
                        should_emit = True
                if should_emit:
                    self.emit("api_call", frame, api_name=api_name)
            if (
                self._handler is None
                or self._draining
                or api_name not in self._seen_apis
            ):
                return None
            if not api.member_names or all(
                name in self._seen_apis for name in api.member_names.values()
            ):
                return sys.monitoring.DISABLE
        return None

    def on_error(self, code: CodeType, _offset: int, error: BaseException) -> None:
        """Record exceptions that escape a public XTGeo API call.

        Example:
            ``xtgeo.grid_from_file("missing.egrid")`` raising ``OSError`` logs
            an ``api_error`` event with the error type, message, and traceback.
            Exceptions raised inside internal XTGeo-to-XTGeo calls, during
            handler startup/delivery, or user interrupts like
            ``KeyboardInterrupt`` and ``SystemExit`` are ignored. Formatting
            failures (including ``SystemExit`` from a custom ``__str__``) are
            suppressed so the original application exception always propagates.
        """
        api = self.apis.get(id(code))
        if (
            api is None
            or not isinstance(error, Exception)
            or getattr(self._in_delivery, "active", False)
        ):
            return
        with suppress(Exception, SystemExit):
            frame = sys._getframe(1)
            if self._is_external_call(frame) and (
                api_name := api.resolve_api_name(frame)
            ):
                self.emit(
                    "api_error",
                    frame,
                    level=logging.ERROR,
                    error=error,
                    api_name=api_name,
                    error_type=type(error).__name__,
                    error_message=str(error),
                )

    def on_deprecation(
        self,
        frame: FrameType,
        message: str,
        category: type[Warning],
        identifier: str | None,
    ) -> None:
        """Record a deprecation warning at most once per ``warning_id`` per process.

        Example:
            Calling ``surf.to_file("out.gri", engine="xtgeo")`` in a loop sets
            ``api_name="RegularSurface.to_file"`` and
            ``warning_id="RegularSurface.to_file.engine"``, and sends only one
            telemetry record for the process. If an internal helper triggers
            the warning, the stack walk still attributes ``api_name`` to the
            outer public XTGeo API that the user called.
        """
        if getattr(self._in_delivery, "active", False):
            return
        warning_frame = None
        api_frame = ancestor = frame
        while (
            _is_xtgeo_module(module := ancestor.f_globals.get("__name__", ""))
            or module == "contextlib"
        ):
            if id(ancestor.f_code) in self.apis:
                api_frame = ancestor
                if warning_frame is None:
                    warning_frame = ancestor
            parent = ancestor.f_back
            if parent is None:
                break
            ancestor = parent
        api = self.apis.get(id(api_frame.f_code))
        api_name = api.resolve_api_name(api_frame) if api else None
        warning_id = frame.f_code.co_qualname
        if warning_frame is not None:
            warning_id = (
                self.apis[id(warning_frame.f_code)].resolve_api_name(warning_frame)
                or warning_id
            )
        if identifier is not None:
            warning_id = f"{warning_id}.{identifier}"
        with self._lock:
            if warning_id in self._seen_deprecations:
                return
            self._seen_deprecations.add(warning_id)
        self.emit(
            "api_deprecation",
            api_frame,
            level=logging.WARNING,
            api_name=api_name or frame.f_code.co_qualname,
            warning_category=category.__name__,
            warning_message=message,
            warning_id=warning_id,
        )


_telemetry: _Telemetry | None = None


def configure_telemetry() -> None:
    """Set up optional telemetry at ``import xtgeo`` time.

    Python 3.12+ ``sys.monitoring`` provides 6 tool slots (0-5) so multiple
    tools can listen to interpreter events without overwriting each other.
    Slots 0-2 and 5 are reserved for debuggers, coverage tools, profilers,
    and optimizers, so XTGeo claims slot 4 (or 3 as fallback).

    Does nothing when running Python < 3.12, when
    ``DISABLE_FMU_AZURE_LOGGING`` is set, when no ``atlas_telemetry`` plugin
    is installed, or when both slots are busy.
    """
    global _telemetry
    monitor = getattr(sys, "monitoring", None)
    if monitor is None or _telemetry is not None or os.environ.get(_DISABLE_ENV_VAR):
        return

    with suppress(Exception):
        entry = next(iter(entry_points(group=_TELEMETRY_ENTRY_POINT_GROUP)), None)
        tool_id = next(
            (slot for slot in (4, 3) if monitor.get_tool(slot) is None), None
        )
        if entry is None or tool_id is None:
            return
        telemetry = _Telemetry(entry, _discover_public_apis())
        try:
            monitor.use_tool_id(tool_id, "xtgeo telemetry")
        except ValueError:
            return
        try:
            telemetry.start(tool_id)
        except Exception:
            telemetry.shutdown()
            return
        _telemetry = telemetry
        # On Unix, run reset_after_fork() in forked child processes (e.g.
        # multiprocessing workers) so they drop the parent's handler and locks
        # instead of inheriting a dead background exporter thread.
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=telemetry.reset_after_fork)
        atexit.register(telemetry.shutdown)


def warn_deprecated(
    message: str,
    category: type[Warning],
    *,
    stacklevel: int = 1,
    identifier: str | None = None,
) -> None:
    """Emit a deprecation warning and log it once per process when telemetry is on.

    Example:
        If ``RegularSurface.to_file`` passes ``stacklevel=2``, this helper
        passes ``stacklevel=3`` to ``warnings.warn`` to skip this wrapper frame
        so Python's warning still points to the user's line of code.
    """
    if _telemetry is not None:
        with suppress(Exception):
            _telemetry.on_deprecation(sys._getframe(1), message, category, identifier)
    warnings.warn(message, category, stacklevel=stacklevel + 1)
