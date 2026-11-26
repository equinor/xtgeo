"""Unit tests for telemetry callbacks using fake monitoring hooks (no real Azure)."""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from importlib.metadata import EntryPoint
from threading import Event, Thread, current_thread, main_thread
from types import FrameType, FunctionType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol
from unittest.mock import Mock

import pytest

from xtgeo.common import _telemetry as telemetry

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class StartTelemetry(Protocol):
    """Callable fixture signature for starting a stubbed ``_Telemetry`` adapter."""

    def __call__(
        self,
        apis: dict[int, telemetry._MonitoredAPI],
        factory: Callable[[], logging.Handler | None] | None = None,
    ) -> tuple[telemetry._Telemetry, CaptureHandler]:
        """Start telemetry with ``apis`` and an optional handler factory."""


@pytest.fixture
def monitor(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stub ``sys.monitoring`` and ``atexit`` so tests do not touch real tools."""
    stub = Mock(DISABLE=object())
    monkeypatch.setattr(
        telemetry,
        "sys",
        SimpleNamespace(monitoring=stub, modules=sys.modules, _getframe=sys._getframe),
    )
    monkeypatch.setattr(telemetry, "atexit", Mock())
    monkeypatch.setattr(telemetry, "_telemetry", None)
    monkeypatch.delenv("DISABLE_FMU_AZURE_LOGGING", raising=False)
    return stub


class CaptureHandler(logging.Handler):
    """In-memory logging handler that stores delivered telemetry records."""

    def __init__(self) -> None:
        """Initialize an empty record list and flushed flag."""
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.flushed = False

    def emit(self, record: logging.LogRecord) -> None:
        """Append a delivered record for assertions."""
        self.records.append(record)

    def flush(self) -> None:
        """Record that ``flush()`` was called."""
        self.flushed = True


@pytest.fixture
def start_telemetry(monitor: Mock) -> StartTelemetry:
    """Return a helper that starts ``_Telemetry`` on slot 4 with a stub handler."""
    handler = CaptureHandler()

    def start(
        apis: dict[int, telemetry._MonitoredAPI],
        factory: Callable[[], logging.Handler | None] | None = None,
    ) -> tuple[telemetry._Telemetry, CaptureHandler]:
        """Create and start a ``_Telemetry`` adapter for the supplied ``apis``."""
        entry = Mock()
        entry.load.return_value = factory or (lambda: handler)
        instance = telemetry._Telemetry(entry, apis)
        instance.start(4)
        return instance, handler

    return start


def _call(instance: telemetry._Telemetry) -> object:
    """Invoke ``on_call`` using this function's own code object and frame."""
    return instance.on_call(sys._getframe().f_code, 0)


def _call_other(instance: telemetry._Telemetry) -> object:
    """Invoke ``on_call`` for a second distinct test API."""
    return instance.on_call(sys._getframe().f_code, 0)


def _warn(instance: telemetry._Telemetry, identifier: str = "opt") -> None:
    """Emit a deprecation from one fixed frame so retries share the same warning ID."""
    instance.on_deprecation(sys._getframe(), "legacy option", FutureWarning, identifier)


def _invoke(function: Callable[..., Any], *args: Any) -> Any:
    """Call ``function(*args)`` from a frame whose ``__name__`` can be overridden."""
    return function(*args)


class SharedApi:
    """Base class whose methods are shared by multiple subclasses."""

    def call(self, instance: telemetry._Telemetry) -> object:
        """Invoke ``on_call`` for this shared method."""
        return instance.on_call(sys._getframe().f_code, 0)

    def fail(self, instance: telemetry._Telemetry, error: BaseException) -> None:
        """Raise ``error`` and forward it to ``on_error`` for this shared method."""
        try:
            raise error
        except BaseException as caught:
            instance.on_error(sys._getframe().f_code, 0, caught)


class FirstApi(SharedApi):
    """First registered subclass sharing ``SharedApi`` methods."""


class SecondApi(SharedApi):
    """Second registered subclass sharing ``SharedApi`` methods."""


def test_shared_call_callback_keeps_other_receivers_enabled(
    monitor: Mock,
    start_telemetry: StartTelemetry,
) -> None:
    """Keep monitoring a shared method until every subclass using it has been seen.

    Example:
        Like ``Well.get_dataframe`` and ``BlockedWell.get_dataframe`` sharing
        one method, calling ``FirstApi().call()`` twice must not turn off
        monitoring yet. Only after ``SecondApi().call()`` also runs should
        ``DISABLE`` be returned. Internal XTGeo calls and the base class itself
        are ignored.
    """
    api = telemetry._MonitoredAPI(
        SharedApi.call,
        "FirstApi.call",
        {id(FirstApi): "FirstApi.call", id(SecondApi): "SecondApi.call"},
    )
    instance, handler = start_telemetry({id(api.function.__code__): api})
    internal = FunctionType(_invoke.__code__, {"__name__": "xtgeo._internal"})

    assert internal(FirstApi().call, instance) is None
    assert SharedApi().call(instance) is None
    assert FirstApi().call(instance) is None
    assert FirstApi().call(instance) is None
    assert SecondApi().call(instance) is monitor.DISABLE
    assert [row.api_name for row in handler.records] == [
        "FirstApi.call",
        "SecondApi.call",
    ]


def test_call_callback_rechecks_name_under_lock(
    monitor: Mock,
    start_telemetry: StartTelemetry,
) -> None:
    """Log an API only once even when two threads call it at the exact same moment.

    Forces a worker thread to pause right after checking ``_seen_apis`` so the
    main thread logs ``"call"`` first. When the worker resumes, it re-checks
    inside the lock and skips emitting a duplicate record.
    """
    api = telemetry._MonitoredAPI(_call, "call")
    instance, handler = start_telemetry({id(_call.__code__): api})
    observed = Event()
    proceed = Event()

    class PausedLookup(set[str]):
        """Pause the worker thread after its initial unlocked membership test."""

        def __contains__(self, name: object) -> bool:
            """Wait for the main thread to finish before returning the stale check."""
            result = super().__contains__(name)
            if current_thread() is not main_thread() and not observed.is_set():
                observed.set()
                assert proceed.wait(5)
            return result

    instance._seen_apis = PausedLookup()
    results: list[object] = []
    worker = Thread(target=lambda: results.append(_call(instance)))
    worker.start()
    try:
        assert observed.wait(5)
        assert _call(instance) is monitor.DISABLE
    finally:
        proceed.set()
        worker.join(5)
    assert results == [monitor.DISABLE]
    assert [row.api_name for row in handler.records] == ["call"]


def test_error_callback_checks_receiver_exception_and_caller(
    start_telemetry: StartTelemetry,
) -> None:
    """Log only real ``Exception`` errors raised out of public XTGeo calls.

    Ignores unregistered functions, internal XTGeo-to-XTGeo calls, unregistered
    classes, ``KeyboardInterrupt``, errors raised during handler delivery, and
    exceptions whose ``__str__`` raises ``SystemExit``, while recording an
    external ``ValueError`` with its message and traceback.
    """

    class ExitingStrError(ValueError):
        """Exception whose ``__str__`` exits instead of returning a string."""

        def __str__(self) -> str:
            """Raise ``SystemExit`` when formatted."""
            raise SystemExit(41)

    api = telemetry._MonitoredAPI(
        SharedApi.fail, "FirstApi.fail", {id(FirstApi): "FirstApi.fail"}
    )
    instance, handler = start_telemetry({id(api.function.__code__): api})
    internal = FunctionType(_invoke.__code__, {"__name__": "xtgeo._internal"})

    instance.on_error(_invoke.__code__, 0, ValueError("unregistered"))
    internal(FirstApi().fail, instance, ValueError("internal"))
    SharedApi().fail(instance, ValueError("unrelated receiver"))
    FirstApi().fail(instance, KeyboardInterrupt())
    instance._in_delivery.active = True
    try:
        FirstApi().fail(instance, ExitingStrError("during delivery"))
    finally:
        instance._in_delivery.active = False
    FirstApi().fail(instance, ExitingStrError("bad str"))
    FirstApi().fail(instance, ValueError("external"))

    (record,) = handler.records
    assert (record.event_name, record.api_name, record.levelname) == (
        "api_error",
        "FirstApi.fail",
        "ERROR",
    )
    assert record.error_message == "external"
    assert record.__dict__["exception.stacktrace"].endswith("ValueError: external\n")


def test_startup_limits_repeatable_events_and_keeps_first_api_calls(
    monitor: Mock,
    start_telemetry: StartTelemetry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cap repeated error events during startup while keeping unique calls and warnings.

    With ``_MAX_PENDING_RECORDS = 2``, a concurrent worker thread queues two
    ``api_error`` events plus a unique ``api_call`` and ``api_deprecation``
    while the handler factory is running (and the factory itself tries to emit
    a warning, which must be ignored). The extra error is dropped while the
    unique call and deprecation from the worker are kept.
    """
    monkeypatch.setattr(telemetry, "_MAX_PENDING_RECORDS", 2)
    handler = CaptureHandler()
    started = Event()
    queued = Event()

    def create() -> CaptureHandler:
        """Ignore factory-thread warnings and wait for the worker thread to queue."""
        _warn(instance, "factory")
        started.set()
        assert queued.wait(5)
        return handler

    api = telemetry._MonitoredAPI(_call, "first API")
    instance, _ = start_telemetry({id(_call.__code__): api}, create)

    def concurrent_worker() -> None:
        """Queue an error burst and unique events while startup is in progress."""
        assert started.wait(5)
        try:
            for index in range(2):
                instance.emit("api_error", sys._getframe(), api_name=f"failure {index}")
            assert _call(instance) is None
            _warn(instance)
        finally:
            queued.set()

    worker = Thread(target=concurrent_worker)
    worker.start()
    try:
        instance.emit("api_deprecation", sys._getframe(), api_name="old method")
    finally:
        worker.join(5)
    assert not worker.is_alive()
    assert [(r.event_name, r.api_name) for r in handler.records] == [
        ("api_deprecation", "old method"),
        ("api_error", "failure 0"),
        ("api_call", "first API"),
        ("api_deprecation", _warn.__qualname__),
    ]
    assert _call(instance) is monitor.DISABLE


def test_cancelled_startup_discards_buffer_and_retries_api(
    start_telemetry: StartTelemetry,
) -> None:
    """Roll back pending unique events if factory startup is interrupted.

    Raises ``KeyboardInterrupt`` during the first load after a concurrent
    thread queues a repeatable error, a second API call, and a deprecation from
    ``_warn()``. Confirms retrying both calls and ``_warn()`` (with the exact
    same warning ID) succeeds once the factory runs cleanly.
    """
    handler = CaptureHandler()
    attempts: list[None] = []
    started = Event()
    queued = Event()

    def create() -> CaptureHandler:
        """Wait for concurrent events on the first load, then raise interrupt."""
        attempts.append(None)
        if len(attempts) == 1:
            started.set()
            assert queued.wait(5)
            raise KeyboardInterrupt
        return handler

    apis = {
        id(_call.__code__): telemetry._MonitoredAPI(_call, "call"),
        id(_call_other.__code__): telemetry._MonitoredAPI(_call_other, "other"),
    }
    instance, _ = start_telemetry(apis, create)

    def concurrent_worker() -> None:
        """Queue concurrent events during the interrupted factory startup."""
        assert started.wait(5)
        try:
            instance.emit("api_error", sys._getframe(), api_name="buffered error")
            _call_other(instance)
            _warn(instance)
        finally:
            queued.set()

    worker = Thread(target=concurrent_worker)
    worker.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _call(instance)
    finally:
        worker.join(5)
    assert not worker.is_alive()

    _call(instance)
    _call_other(instance)
    _warn(instance)
    assert len(attempts) == 2
    assert [(row.event_name, row.api_name) for row in handler.records] == [
        ("api_call", "call"),
        ("api_call", "other"),
        ("api_deprecation", _warn.__qualname__),
    ]


def test_interrupted_drain_rolls_back_only_undelivered_events(
    monitor: Mock,
    start_telemetry: StartTelemetry,
) -> None:
    """Keep callbacks enabled during startup drain and roll back unsent events.

    Queues three unique events during startup (``call``, ``other``, and
    ``_warn``). While the first record (``call``) is being delivered, a
    concurrent thread calls ``other`` again and must get ``None`` (not
    ``DISABLE``) because ``other`` is still queued. Interrupting delivery on
    ``other`` then keeps ``call`` deduplicated while rolling back ``other`` and
    ``_warn`` so retrying both delivers them with the same warning ID.
    """
    draining_first = Event()
    repeated_during_drain = Event()
    mid_drain_results: list[object] = []

    class InterruptSecondHandler(CaptureHandler):
        """Pause on the first record so a concurrent call runs, then interrupt."""

        def __init__(self) -> None:
            """Track whether the simulated interrupt has fired."""
            super().__init__()
            self.interrupted = False

        def emit(self, record: logging.LogRecord) -> None:
            """Pause after delivering the first record and interrupt on the second."""
            if len(self.records) == 1 and not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            super().emit(record)
            if len(self.records) == 1:
                draining_first.set()
                assert repeated_during_drain.wait(5)

    handler = InterruptSecondHandler()
    started = Event()
    queued = Event()

    def create() -> InterruptSecondHandler:
        """Wait for the worker thread to queue ``other`` and ``_warn``."""
        started.set()
        assert queued.wait(5)
        return handler

    apis = {
        id(_call.__code__): telemetry._MonitoredAPI(_call, "call"),
        id(_call_other.__code__): telemetry._MonitoredAPI(_call_other, "other"),
    }
    instance, _ = start_telemetry(apis, create)

    def concurrent_worker() -> None:
        """Queue ``other`` and ``_warn``, then repeat ``other`` during the drain."""
        assert started.wait(5)
        try:
            _call_other(instance)
            _warn(instance)
        finally:
            queued.set()
        assert draining_first.wait(5)
        try:
            mid_drain_results.append(_call_other(instance))
        finally:
            repeated_during_drain.set()

    worker = Thread(target=concurrent_worker)
    worker.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _call(instance)
    finally:
        worker.join(5)
    assert not worker.is_alive()
    assert mid_drain_results == [None]

    assert _call(instance) is monitor.DISABLE
    assert _call_other(instance) is monitor.DISABLE
    _warn(instance)
    _warn(instance)
    assert [(row.event_name, row.api_name) for row in handler.records] == [
        ("api_call", "call"),
        ("api_call", "other"),
        ("api_deprecation", _warn.__qualname__),
    ]


def test_failed_plugin_releases_tool_and_preserves_call(
    monitor: Mock,
    start_telemetry: StartTelemetry,
) -> None:
    """Shut down telemetry and release its tool slot if the factory returns ``None``."""
    api = telemetry._MonitoredAPI(_call, "call")
    instance, handler = start_telemetry({id(_call.__code__): api}, lambda: None)
    assert _call(instance) is None
    assert handler.records == []
    monitor.free_tool_id.assert_called_once_with(4)


def test_shutdown_while_factory_is_running_drops_late_handler(
    monitor: Mock,
    start_telemetry: StartTelemetry,
) -> None:
    """Ignore a handler returned after ``shutdown()`` and keep fork reset a no-op."""
    handler = CaptureHandler()

    def create() -> CaptureHandler:
        """Trigger shutdown before returning the newly created handler."""
        instance.shutdown()
        return handler

    instance, _ = start_telemetry({}, create)
    instance.emit("api_call", sys._getframe(), api_name="call")
    assert handler.records == []
    monitor.set_local_events.reset_mock()
    instance.reset_after_fork()
    monitor.set_local_events.assert_not_called()
    instance.emit("api_call", sys._getframe(), api_name="late call")
    assert handler.records == []


def test_shutdown_during_record_creation_rejects_late_record(
    start_telemetry: StartTelemetry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drop an event if ``shutdown()`` runs between context collection and delivery."""
    instance, handler = start_telemetry({})

    def finishing_context(frame: FrameType) -> dict[str, str | int]:
        """Simulate shutdown racing with context collection."""
        instance.shutdown()
        return {}

    monkeypatch.setattr(telemetry, "_runtime_context", finishing_context)
    instance.emit("api_call", sys._getframe(), api_name="late call")
    assert handler.records == []


@pytest.mark.parametrize(
    "failure",
    ["occupied", "claim race", "veto", "partial cleanup", "partial veto"],
)
def test_configure_handles_monitoring_slot_failures(
    monitor: Mock,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Handle unavailable slots and only free a slot when no callbacks remain.

    Covers five failure cases during ``configure_telemetry()``:
        - ``occupied``: both slots 4 and 3 are taken.
        - ``claim race``: ``use_tool_id`` raises ``ValueError``.
        - ``veto``: every ``register_callback`` call fails (0 callbacks
          attached), so fallback slot 3 is safely freed.
        - ``partial cleanup``: ``PY_START`` registers, ``PY_UNWIND`` fails, and
          detaching ``PY_START`` succeeds, so slot 3 is safely freed.
        - ``partial veto``: ``PY_START`` registers, ``PY_UNWIND`` fails, and
          detaching ``PY_START`` also fails, so slot 3 is not freed (avoiding
          stale callbacks on Python 3.12).
    """
    entry = EntryPoint("site", "test:factory", "atlas_telemetry")
    monkeypatch.setattr(telemetry, "entry_points", lambda **kwargs: [entry])
    if failure == "occupied":
        monitor.get_tool.return_value = "host"
    elif failure == "claim race":
        monitor.get_tool.return_value = None
        monitor.use_tool_id.side_effect = ValueError("another tool claimed the slot")
    elif failure == "veto":
        monitor.get_tool.side_effect = ["host", None]
        monitor.register_callback.side_effect = RuntimeError("audit hook veto")
    elif failure == "partial cleanup":
        monitor.get_tool.side_effect = ["host", None]
        monitor.register_callback.side_effect = [
            None,
            RuntimeError("second registration failed"),
            None,
        ]
    else:
        monitor.get_tool.side_effect = ["host", None]
        monitor.register_callback.side_effect = [
            None,
            RuntimeError("second registration failed"),
            RuntimeError("cleanup veto"),
        ]

    telemetry.configure_telemetry()

    assert telemetry._telemetry is None
    if failure in {"veto", "partial cleanup"}:
        monitor.use_tool_id.assert_called_once_with(3, "xtgeo telemetry")
        monitor.free_tool_id.assert_called_once_with(3)
    elif failure == "partial veto":
        monitor.use_tool_id.assert_called_once_with(3, "xtgeo telemetry")
        monitor.free_tool_id.assert_not_called()
    else:
        monitor.free_tool_id.assert_not_called()


def test_configure_supports_platform_without_fork(
    monitor: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enable telemetry on platforms without ``os.register_at_fork``."""
    entry = EntryPoint("site", "test:factory", "atlas_telemetry")
    monkeypatch.setattr(telemetry, "entry_points", lambda **kwargs: [entry])
    monkeypatch.setattr(telemetry, "os", SimpleNamespace(environ=os.environ))
    monitor.get_tool.return_value = None

    telemetry.configure_telemetry()
    instance = telemetry._telemetry
    assert instance is not None
    telemetry.atexit.register.assert_called_once_with(instance.shutdown)
    instance.shutdown()


def test_deprecation_uses_public_api_outside_context_manager(
    start_telemetry: StartTelemetry,
) -> None:
    """Attribute nested warnings to the outer public API and log each warning ID once.

    Example:
        When ``outer()`` uses a ``@contextmanager`` helper that calls
        ``inner()``, the record gets ``api_name="outer"`` and
        ``warning_id="inner.old"``. Calling ``outer("old")`` twice emits only
        one record, while ``outer("other")`` emits a second record for
        ``"inner.other"``.
    """
    instance, handler = start_telemetry({})
    namespace: dict[str, Any] = {
        "__name__": "xtgeo._test_api",
        "contextmanager": contextmanager,
        "instance": instance,
        "getframe": sys._getframe,
    }
    exec(
        "def outer(identifier='old'):\n"
        "    with wrapped(identifier):\n"
        "        pass\n"
        "@contextmanager\n"
        "def wrapped(identifier):\n"
        "    inner(identifier)\n"
        "    yield\n"
        "def inner(identifier):\n"
        "    instance.on_deprecation(\n"
        "        getframe(), 'old argument', FutureWarning, identifier)\n",
        namespace,
    )
    for name in ("outer", "inner"):
        function = namespace[name]
        instance.apis[id(function.__code__)] = telemetry._MonitoredAPI(function, name)

    namespace["outer"]("old")
    namespace["outer"]("old")
    namespace["outer"]("other")
    assert [(r.api_name, r.warning_id) for r in handler.records] == [
        ("outer", "inner.old"),
        ("outer", "inner.other"),
    ]


def test_deprecation_handles_a_frame_without_a_caller(
    start_telemetry: StartTelemetry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle an isolated frame with ``f_back is None`` without multiprocessing."""
    modules = sys.modules.copy()
    modules.pop("multiprocessing.util", None)
    monkeypatch.setattr(telemetry.sys, "modules", modules)
    instance, handler = start_telemetry({})
    namespace: dict[str, Any] = {"__name__": "xtgeo._test_api"}
    exec("def legacy():\n    yield\n", namespace)
    generator = namespace["legacy"]()
    try:
        frame = generator.gi_frame
        assert frame is not None and frame.f_back is None
        instance.on_deprecation(frame, "legacy", FutureWarning, None)
    finally:
        generator.close()
    (record,) = handler.records
    assert record.api_name == record.warning_id == "legacy"
    assert record.lineno == 0
    telemetry.atexit.register.assert_called_once_with(instance.shutdown)


def test_case_context_tries_both_possible_case_roots(tmp_path: Path) -> None:
    """Try both FMU parent folders if the outer ``fmu_case.yml`` has no fields.

    Simulates an empty ``fmu_case.yml`` two levels up and a valid file with
    ``fmu.case.name = "Drogon"`` one level up, confirming the valid file wins.
    """
    pytest.importorskip("yaml")
    runpath = tmp_path / "nested" / "realization"
    empty = tmp_path / "share/metadata/fmu_case.yml"
    empty.parent.mkdir(parents=True)
    empty.write_text("fmu: {}\n", encoding="utf-8")
    populated = runpath.parent / "share/metadata/fmu_case.yml"
    populated.parent.mkdir(parents=True)
    populated.write_text("fmu:\n  case:\n    name: Drogon\n", encoding="utf-8")

    assert telemetry._case_context(str(runpath)) == {"fmu_case_name": "Drogon"}


def test_runtime_context_extracts_rms_project_filename(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extract ``rms_project_filename`` from an RMS ``Project`` object when present."""

    class Project:
        """Minimal stub mimicking an open ``rmsapi.Project``."""

        def __init__(self, filename: str | None) -> None:
            """Store the project's filename (or ``None`` for an unsaved project)."""
            self.filename = filename

    def context_for(project: Project) -> dict[str, str | int]:
        """Collect runtime context from a frame holding a ``project`` parameter."""
        return telemetry._runtime_context(sys._getframe())

    monkeypatch.setitem(sys.modules, "rmsapi", SimpleNamespace(Project=Project))
    assert context_for(Project("field.rms"))["rms_project_filename"] == "field.rms"
    assert "rms_project_filename" not in context_for(Project(None))
