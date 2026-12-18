"""The shared child-turn harness (``centaur.agents._child``) and every child's use of it.

``run_child_turn`` owns the lifecycle every sandboxed agent child used to copy-paste: read
``$CENTAUR_TURN_INPUT``, open ``agent_tracing``, enter the turn's client context, run the agent with
the per-call ``message_history``, write ``$CENTAUR_TURN_RESULT`` (the output's ``model_dump()`` +
``_trace_id`` when tracing yields one + ``_message_history`` only for a history-carrying child),
write the best-effort ``$CENTAUR_TURN_METRICS``, and emit start/done progress.
``run_child_main`` is the shared ``main()`` wrapper (0 on success, 1 + stderr on an exception).

No model, network or sandbox is touched: tracing is faked and agents are stubs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, UserPromptPart
from pydantic_ai.usage import RunUsage

pytestmark = pytest.mark.filterwarnings("ignore:Using in-memory token storage")

# The full budget block the parent's Settings.turn_budget writes: children read every key strictly.
BUDGET: dict[str, Any] = {
    "request_limit": 7,
    "soft_request_limit": 5,
    "warning_start": 3,
    "tool_retries": 2,
    "timeout_seconds": 600.0,
    "loop_window": 9,
    "loop_repeated_call_threshold": 4,
    "loop_repeated_result_threshold": 2,
    "model_attempts": 3,
    "model_backoff_seconds": 0.1,
}
MODEL: dict[str, Any] = {"model_id": "claude-opus-5-5", "backend": "gateway", **BUDGET}


def _child() -> Any:
    """The harness module, imported per test so a missing module fails per-test, not collection."""
    import centaur.agents._child as child

    return child


def _history_json(marker: str) -> str:
    msgs = [ModelRequest(parts=[UserPromptPart(content=marker)])]
    return ModelMessagesTypeAdapter.dump_json(msgs).decode("utf-8")


class _Output:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def model_dump(self) -> dict[str, Any]:
        return dict(self._data)


class _Result:
    def __init__(self, data: dict[str, Any], history: str) -> None:
        self.output = _Output(data)
        self._history = history

    def usage(self) -> RunUsage:
        return RunUsage(requests=3, input_tokens=11, output_tokens=4)

    def all_messages_json(self) -> bytes:
        return self._history.encode("utf-8")


class _StubAgent:
    """Records each ``run`` call; returns a fixed output and an updated history."""

    def __init__(
        self, output: dict[str, Any] | None = None, *, history: str = "", fail: bool = False
    ) -> None:
        self.output = output if output is not None else {"answer": 42}
        self.history = history or _history_json("UPDATED-MARK")
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def run(self, prompt: str, **kwargs: Any) -> _Result:
        self.calls.append({"prompt": prompt, **kwargs})
        if self.fail:
            raise RuntimeError("model exploded")
        return _Result(self.output, self.history)


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CENTAUR_TURN_INPUT", str(tmp_path / "input.json"))
    monkeypatch.setenv("CENTAUR_TURN_RESULT", str(tmp_path / "result.json"))
    monkeypatch.setenv("CENTAUR_TURN_PROGRESS", str(tmp_path / "progress.ndjson"))
    monkeypatch.delenv("CENTAUR_TURN_METRICS", raising=False)
    monkeypatch.delenv("CENTAUR_OTLP_ENDPOINT", raising=False)
    monkeypatch.setenv("CENTAUR_MODEL_BASE_URL", "https://gateway.example")
    monkeypatch.setenv("CENTAUR_MODEL_KEY", "sk-test")
    worktree = tmp_path / "worktree"
    (worktree / ".git").mkdir(parents=True)
    monkeypatch.setenv("CENTAUR_TARGET_WORKTREE", str(worktree))
    return tmp_path


def _fake_tracing(monkeypatch: pytest.MonkeyPatch, *, trace_id: str | None) -> dict[str, Any]:
    """Swap the harness ``agent_tracing`` for one yielding a fixed trace id; record its args."""
    seen: dict[str, Any] = {}

    @contextmanager
    def _tracing(**kw: Any) -> Iterator[Any]:
        seen.update(kw)
        yield SimpleNamespace(instrument="INSTRUMENT", trace_id=trace_id)

    monkeypatch.setattr(_child(), "agent_tracing", _tracing)
    return seen


def _write_job(scratch: Path, job: dict[str, Any]) -> None:
    (scratch / "input.json").write_text(json.dumps(job), encoding="utf-8")


def _result(scratch: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((scratch / "result.json").read_text(encoding="utf-8"))
    return data


def _progress_lines(scratch: Path) -> list[dict[str, Any]]:
    path = scratch / "progress.ndjson"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _turn(agent: Any, **kw: Any) -> Any:
    return _child().ChildTurn(
        agent=agent,
        prompt=kw.pop("prompt", "PROMPT-MARK"),
        request_limit=kw.pop("request_limit", 7),
        soft_request_limit=kw.pop("soft_request_limit", 5),
        **kw,
    )


# --- run_child_turn: result payload --------------------------------------------------------------


async def test_harness_writes_output_and_trace_id(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _fake_tracing(monkeypatch, trace_id="a" * 32)
    agent = _StubAgent({"verdict": "pass", "n": 1})
    received: list[tuple[dict[str, Any], Any]] = []

    def build(job: dict[str, Any], tracing: Any) -> Any:
        received.append((job, tracing))
        return _turn(agent, request_limit=9)

    _write_job(scratch, {"task_id": "task-1", "model": MODEL})
    rc = await _child().run_child_turn(run_name="centaur_x task-1", start_stage="x", build=build)
    assert rc == 0
    payload = _result(scratch)
    assert payload == {"verdict": "pass", "n": 1, "_trace_id": "a" * 32}
    # The build callback gets the parsed job and the live tracing handle (its instrument).
    assert received[0][0] == {"task_id": "task-1", "model": MODEL}
    assert received[0][1].instrument == "INSTRUMENT"
    # The run name reaches tracing; the agent runs with the turn's prompt + request limit.
    assert seen["run_name"] == "centaur_x task-1"
    call = agent.calls[0]
    assert call["prompt"] == "PROMPT-MARK"
    assert call["usage_limits"].request_limit == 9
    assert call.get("message_history") is None


async def test_harness_omits_trace_id_when_tracing_yields_none(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": MODEL})
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_StubAgent({"k": "v"}))
    )
    assert rc == 0
    assert _result(scratch) == {"k": "v"}


async def test_harness_carries_history_only_when_asked(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": MODEL})
    updated = _history_json("NEW-HISTORY-MARK")
    agent = _StubAgent({"k": 1}, history=updated)
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(agent), carry_history=True
    )
    assert rc == 0
    payload = _result(scratch)
    assert payload["_message_history"] == updated
    assert payload["k"] == 1

    agent2 = _StubAgent({"k": 2}, history=updated)
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(agent2)
    )
    assert rc == 0
    assert "_message_history" not in _result(scratch)


async def test_harness_threads_the_turn_history_into_run(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": MODEL})
    prior = _child()._load_message_history(_history_json("PRIOR-MARK"))
    assert prior
    agent = _StubAgent()
    await _child().run_child_turn(
        run_name="r",
        start_stage="x",
        build=lambda _j, _t: _turn(agent, history=prior),
        carry_history=True,
    )
    assert agent.calls[0]["message_history"] == prior


async def test_harness_emits_start_and_done_progress(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": MODEL})
    await _child().run_child_turn(
        run_name="r", start_stage="judge", build=lambda _j, _t: _turn(_StubAgent())
    )
    stages = [line["stage"] for line in _progress_lines(scratch)]
    assert stages[0] == "judge"
    assert stages[-1] == "judge_done"


async def test_harness_propagates_an_agent_failure_and_writes_no_result(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": MODEL})
    with pytest.raises(RuntimeError, match="model exploded"):
        await _child().run_child_turn(
            run_name="r",
            start_stage="x",
            build=lambda _j, _t: _turn(_StubAgent(fail=True)),
        )
    assert not (scratch / "result.json").exists()


# --- metrics: best-effort ------------------------------------------------------------------------


async def test_harness_writes_metrics_when_env_is_set(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_StubAgent())
    )
    assert rc == 0
    metrics = json.loads((scratch / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["requests"] == 3
    assert metrics["input_tokens"] == 11
    assert metrics["output_tokens"] == 4
    assert metrics["messages"][0]["parts"][0]["content"] == "UPDATED-MARK"


async def test_harness_without_metrics_env_writes_none_and_succeeds(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": MODEL})
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_StubAgent())
    )
    assert rc == 0
    assert not (scratch / "metrics.json").exists()


async def test_harness_metrics_failure_never_changes_the_return_code(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    # An unwritable metrics path (a directory) makes the capture fail; the turn must still succeed.
    bad = scratch / "metrics-dir"
    bad.mkdir()
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(bad))

    class _BadResult(_Result):
        def usage(self) -> RunUsage:
            raise RuntimeError("usage broke")

    class _BadUsage(_StubAgent):
        async def run(self, prompt: str, **kwargs: Any) -> _Result:
            self.calls.append({"prompt": prompt, **kwargs})
            return _BadResult(self.output, self.history)

    _write_job(scratch, {"model": MODEL})
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_BadUsage({"ok": True}))
    )
    assert rc == 0
    assert _result(scratch) == {"ok": True}


def test_write_metrics_is_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    child = _child()
    monkeypatch.delenv("CENTAUR_TURN_METRICS", raising=False)
    # unset env: a no-op
    child._write_metrics(_Result({}, "[]"), max_tokens=None, history_len=0, soft_request_limit=1)
    bad = tmp_path / "is-a-dir"
    bad.mkdir()
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(bad))
    # unwritable: logged, never raised
    child._write_metrics(_Result({}, "[]"), max_tokens=None, history_len=0, soft_request_limit=1)
    assert "metrics capture failed" in capsys.readouterr().err


# --- run_child_main ------------------------------------------------------------------------------


def test_run_child_main_returns_the_turn_code() -> None:
    async def ok() -> int:
        return 0

    assert _child().run_child_main(ok) == 0


def test_run_child_main_records_the_entrypoint_pid_before_the_turn_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    pid_file = tmp_path / "turn.pid"
    monkeypatch.setenv("CENTAUR_TURN_PID", str(pid_file))
    seen: list[str] = []

    async def turn() -> int:
        seen.append(pid_file.read_text())
        return 0

    assert _child().run_child_main(turn) == 0
    assert seen == [str(os.getpid())]
    # Written atomically: no temp file is left beside it.
    assert [p.name for p in tmp_path.iterdir()] == ["turn.pid"]


def test_run_child_main_maps_an_exception_to_1_and_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def boom() -> int:
        raise ValueError("bad payload")

    assert _child().run_child_main(boom) == 1
    err = capsys.readouterr().err
    assert "ValueError" in err and "bad payload" in err


# --- shared primitives moved into _child ---------------------------------------------------------


def test_history_primitives_round_trip_and_tolerate_garbage() -> None:
    child = _child()
    assert child._load_message_history(None) is None
    assert child._load_message_history("not json") is None
    loaded = child._load_message_history(_history_json("H-MARK"))
    assert loaded and loaded[0].parts[0].content == "H-MARK"
    dumped = child._dump_message_history(_Result({}, _history_json("D-MARK")))
    assert dumped is not None and "D-MARK" in dumped

    class _Broken:
        def all_messages_json(self) -> bytes:
            raise RuntimeError("nope")

    assert child._dump_message_history(_Broken()) is None


def test_children_share_the_one_copy_of_each_primitive() -> None:
    # One source of truth: no child keeps its own _write_metrics/_progress copy.
    import centaur.agents.implement.child as impl
    import centaur.agents.planner.child as planner
    import centaur.agents.reflect.child as reflect
    import centaur.agents.verify.child as verify

    child = _child()
    for module in (planner, impl, verify, reflect):
        for name in ("_write_metrics", "_progress", "_load_message_history"):
            fn = getattr(module, name, None)
            assert fn is None or fn is getattr(child, name), f"{module.__name__}.{name} is a copy"


def test_harness_does_not_import_builders_or_prompting() -> None:
    # No import cycle: _child sits below every agents/*/child.py and imports no builder module.
    import ast
    import inspect

    source = inspect.getsource(_child())
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert not any(m.endswith(".agent") for m in imported), imported
    assert "centaur.agents.prompting" not in imported
    assert not any(m.endswith(".child") for m in imported), imported


# --- every child, every stage/mode: 0 on success, 1 + stderr on an exception ---------------------


def _planner_job(mode: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "task_id": "task-9",
        "target_repo": "git@github.com:acme/widget.git",
        "target_branch": "main",
        "sandbox_protocol": "Sandbox protocol.",
        "requirements": "Description:\nx\n\nAcceptance criteria:\n- AC-1: y",
        "context": "",
        "current_plan": "# plan",
        "model": MODEL,
    }


def _implement_job(stage: str, **extra: Any) -> dict[str, Any]:
    return {
        "stage": stage,
        "task_id": "task-9",
        "target_repo": "git@github.com:acme/widget.git",
        "sandbox_protocol": "Sandbox protocol.",
        "base_sha": "0" * 40,
        "requirements": "Description:\nx",
        "plan_markdown": "# plan",
        "repo_guide": {"summary": "s", "targets": [], "conventions": ""},
        "test_command": "make test",
        "model": MODEL,
        **extra,
    }


_IMPLEMENT_BUILDERS = (
    "build_discoverer",
    "build_warmer",
    "build_test_author",
    "build_implementer",
    "build_reviewer",
)

_CASES: list[tuple[str, tuple[str, ...], dict[str, Any]]] = [
    *[
        ("centaur.agents.planner.child", ("build_planner", "build_plan_reviewer"), _planner_job(m))
        for m in ("draft", "revise", "review")
    ],
    *[
        ("centaur.agents.implement.child", _IMPLEMENT_BUILDERS, _implement_job(s))
        for s in ("discoverer", "test_author", "implementer", "reviewer")
    ],
    (
        "centaur.agents.implement.child",
        _IMPLEMENT_BUILDERS,
        _implement_job("discoverer", warmup_only=True),
    ),
    (
        "centaur.agents.verify.child",
        ("build_verifier",),
        {"task_id": "task-9", "base_sha": "0" * 40, "criteria": [], "model": MODEL},
    ),
    (
        "centaur.agents.reflect.child",
        ("build_judge",),
        {"turn_uuid": "t-1", "transcript": "", "model": MODEL},
    ),
]
_IDS = [
    f"{mod.rsplit('.', 2)[-2]}-{job.get('mode') or job.get('stage') or 'turn'}"
    + ("-warmup" if job.get("warmup_only") else "")
    for mod, _b, job in _CASES
]


def _stub_builders(
    monkeypatch: pytest.MonkeyPatch, module: Any, names: tuple[str, ...], agent: _StubAgent
) -> list[str]:
    used: list[str] = []
    for name in names:

        def _fake(*_a: Any, _name: str = name, **_kw: Any) -> _StubAgent:
            used.append(_name)
            return agent

        monkeypatch.setattr(module, name, _fake)
    return used


@pytest.mark.parametrize(("module_name", "builders", "job"), _CASES, ids=_IDS)
def test_every_child_main_returns_0_on_success(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    builders: tuple[str, ...],
    job: dict[str, Any],
) -> None:
    import importlib

    module = importlib.import_module(module_name)
    _fake_tracing(monkeypatch, trace_id="b" * 32)
    used = _stub_builders(monkeypatch, module, builders, _StubAgent({"done": True}))
    _write_job(scratch, job)
    assert module.main() == 0
    assert len(used) == 1
    payload = _result(scratch)
    assert payload["done"] is True
    assert payload["_trace_id"] == "b" * 32


@pytest.mark.parametrize(("module_name", "builders", "job"), _CASES, ids=_IDS)
def test_every_child_main_returns_1_and_writes_stderr_on_failure(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module_name: str,
    builders: tuple[str, ...],
    job: dict[str, Any],
) -> None:
    import importlib

    module = importlib.import_module(module_name)
    _fake_tracing(monkeypatch, trace_id=None)
    _stub_builders(monkeypatch, module, builders, _StubAgent(fail=True))
    _write_job(scratch, job)
    assert module.main() == 1
    assert "model exploded" in capsys.readouterr().err
    assert not (scratch / "result.json").exists()


# --- per-child message-history policy ------------------------------------------------------------

_HISTORY_POLICY = [
    (_CASES[0], True),  # planner draft
    (_CASES[2], True),  # planner review
    (_CASES[3], False),  # implement discoverer
    (_CASES[6], False),  # implement reviewer
    (_CASES[8], False),  # verify
    (_CASES[9], False),  # reflect
]


@pytest.mark.parametrize(
    ("case", "carries"), _HISTORY_POLICY, ids=[_IDS[_CASES.index(c)] for c, _ in _HISTORY_POLICY]
)
def test_result_carries_message_history_only_for_history_children(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, tuple[str, ...], dict[str, Any]],
    carries: bool,
) -> None:
    import importlib

    module_name, builders, job = case
    module = importlib.import_module(module_name)
    _fake_tracing(monkeypatch, trace_id=None)
    updated = _history_json("WRITTEN-BACK-MARK")
    _stub_builders(monkeypatch, module, builders, _StubAgent({"x": 1}, history=updated))
    _write_job(scratch, job)
    assert module.main() == 0
    payload = _result(scratch)
    if carries:
        assert payload["_message_history"] == updated
    else:
        assert "_message_history" not in payload


@pytest.mark.parametrize(
    ("module_name", "builders", "job"),
    [_CASES[0], _CASES[2]],
    ids=["planner-draft", "planner-review"],
)
def test_history_child_threads_only_its_own_prior_history(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    builders: tuple[str, ...],
    job: dict[str, Any],
) -> None:
    # The payload carries ONE history: the one the parent kept for THIS agent. The child threads
    # exactly that into agent.run (never another agent's) and writes back the updated one.
    import importlib

    module = importlib.import_module(module_name)
    _fake_tracing(monkeypatch, trace_id=None)
    agent = _StubAgent({"x": 1}, history=_history_json("UPDATED-MARK"))
    _stub_builders(monkeypatch, module, builders, agent)
    _write_job(scratch, {**job, "message_history": _history_json("OWN-PRIOR-MARK")})
    assert module.main() == 0
    history = agent.calls[0]["message_history"]
    assert [p.content for m in history for p in m.parts] == ["OWN-PRIOR-MARK"]
    assert "UPDATED-MARK" in _result(scratch)["_message_history"]


def test_planner_and_reviewer_histories_never_cross(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two back-to-back calls of the same child process module (planner then reviewer), each handed
    # its own history: neither run ever sees the other's messages.
    import centaur.agents.planner.child as planner

    _fake_tracing(monkeypatch, trace_id=None)
    planner_agent = _StubAgent(history=_history_json("PLANNER-OUT"))
    reviewer_agent = _StubAgent(history=_history_json("REVIEWER-OUT"))
    monkeypatch.setattr(planner, "build_planner", lambda **_kw: planner_agent)
    monkeypatch.setattr(planner, "build_plan_reviewer", lambda **_kw: reviewer_agent)

    _write_job(
        scratch, {**_planner_job("draft"), "message_history": _history_json("PLANNER-PRIOR")}
    )
    assert planner.main() == 0
    assert "PLANNER-OUT" in _result(scratch)["_message_history"]
    _write_job(
        scratch, {**_planner_job("review"), "message_history": _history_json("REVIEWER-PRIOR")}
    )
    assert planner.main() == 0
    assert "REVIEWER-OUT" in _result(scratch)["_message_history"]

    def _contents(agent: _StubAgent) -> list[str]:
        return [p.content for m in agent.calls[0]["message_history"] for p in m.parts]

    assert _contents(planner_agent) == ["PLANNER-PRIOR"]
    assert _contents(reviewer_agent) == ["REVIEWER-PRIOR"]


# --- transient model-request retry through the shared turn path ----------------------------------
#
# run_child_turn installs retry.TransientRetryModel around the agent's own model (``model=`` on
# agent.run) from the job's ``model`` budgets: ``model_attempts``, ``model_backoff_seconds`` and
# ``timeout_seconds`` (the wall-clock deadline). It records ``model_attempts``,
# ``model_retry_last_error`` and (for streamed turns) ``model_max_event_wait_seconds`` in
# metrics.json — on success AND (best-effort) on failure, where it also writes ``messages``.


class _Answer(BaseModel):
    answer: int


class _ScriptedModel:
    """A FunctionModel body raising the scripted errors in order (or always), then answering."""

    def __init__(self, errors: list[Exception] | None = None, always: Exception | None = None):
        self.errors = list(errors or [])
        self.always = always
        self.calls = 0

    def __call__(self, _messages: list[Any], _info: Any) -> Any:
        from pydantic_ai.messages import ModelResponse, TextPart

        self.calls += 1
        if self.always is not None:
            raise self.always
        if self.errors:
            raise self.errors.pop(0)
        return ModelResponse(parts=[TextPart(json.dumps({"answer": 42}))])


def _http(status: int) -> Exception:
    from pydantic_ai.exceptions import ModelHTTPError

    return ModelHTTPError(status, "m")


def _real_agent(script: _ScriptedModel) -> Any:
    from pydantic_ai import Agent, PromptedOutput
    from pydantic_ai.models.function import FunctionModel

    return Agent(FunctionModel(script), output_type=PromptedOutput(_Answer))


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    from centaur.agents import retry as gateway

    slept: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr(gateway, "_sleep", _fake_sleep, raising=False)
    return slept


_RETRY_MODEL = {
    **MODEL,
    "model_attempts": 3,
    "model_backoff_seconds": 0.1,
    "timeout_seconds": 600.0,
}


def _metrics(scratch: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((scratch / "metrics.json").read_text(encoding="utf-8"))
    return data


async def test_transient_model_error_is_retried_and_the_turn_succeeds(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": _RETRY_MODEL})
    script = _ScriptedModel([_http(503)])
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
    )
    assert rc == 0
    assert _result(scratch) == {"answer": 42}
    assert script.calls == 2
    assert len(no_sleep) == 1
    metrics = _metrics(scratch)
    assert metrics["model_attempts"] == 2
    assert metrics["model_retry_last_error"] == "ModelHTTPError"


async def test_first_try_success_records_one_attempt(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": _RETRY_MODEL})
    script = _ScriptedModel()
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
    )
    assert rc == 0
    assert script.calls == 1
    metrics = _metrics(scratch)
    assert metrics["model_attempts"] == 1
    assert metrics.get("model_retry_last_error") is None


@pytest.mark.parametrize("key", ["model_attempts", "model_backoff_seconds", "timeout_seconds"])
def test_retry_policy_has_no_fallback_for_a_missing_budget_key(key: str) -> None:
    # config.py is the single home for defaults: a missing key fails the turn, naming the key.
    model = {k: v for k, v in _RETRY_MODEL.items() if k != key}
    with pytest.raises(ValueError, match=key):
        _child()._retry_policy({"model": model})


async def test_model_attempts_one_disables_retry(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": {**_RETRY_MODEL, "model_attempts": 1}})
    script = _ScriptedModel([_http(503)])
    with pytest.raises(Exception, match="503"):
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
        )
    assert script.calls == 1
    assert no_sleep == []
    assert not (scratch / "result.json").exists()


async def test_non_transient_model_error_fails_fast_with_no_result(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    _write_job(scratch, {"model": _RETRY_MODEL})
    error = _http(400)
    script = _ScriptedModel(always=error)
    with pytest.raises(type(error)) as caught:
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
        )
    assert caught.value is error
    assert script.calls == 1
    assert no_sleep == []
    assert not (scratch / "result.json").exists()


async def test_exhausted_transient_retries_fail_the_turn_and_record_retry_metrics(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": _RETRY_MODEL})
    script = _ScriptedModel(always=_http(504))
    with pytest.raises(Exception, match="504"):
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
        )
    assert script.calls == 3  # bounded by model_attempts
    assert not (scratch / "result.json").exists()
    metrics = _metrics(scratch)
    assert metrics["model_attempts"] == 3
    assert metrics["model_retry_last_error"] == "ModelHTTPError"


async def test_retry_metrics_write_failure_never_masks_the_original_error(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    bad = scratch / "metrics-dir"
    bad.mkdir()
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(bad))  # unwritable: a directory
    _write_job(scratch, {"model": _RETRY_MODEL})
    error = _http(503)
    script = _ScriptedModel(always=error)
    with pytest.raises(type(error)) as caught:
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
        )
    assert caught.value is error
    assert script.calls == 3


async def test_retry_is_bounded_by_the_turn_wall_clock(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    # The deadline is derived from timeout_seconds: once the next backoff (here 60s, jitter pinned
    # to its upper bound, cap lifted) would cross a 30s turn's wall clock, the wrapper gives up even
    # with attempts left, so a stuck turn still times out instead of sleeping past nono's kill.
    from centaur.agents import retry as gateway

    monkeypatch.setattr(gateway, "_uniform", lambda _a, b: b, raising=False)
    monkeypatch.setattr(gateway, "_MAX_BACKOFF", 1000.0, raising=False)
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(
        scratch,
        {
            "model": {
                **_RETRY_MODEL,
                "model_attempts": 10,
                "model_backoff_seconds": 60.0,
                "timeout_seconds": 30.0,
            }
        },
    )
    script = _ScriptedModel(always=_http(503))
    with pytest.raises(Exception, match="503"):
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
        )
    assert script.calls == 1
    assert no_sleep == []
    assert _metrics(scratch)["model_retry_last_error"] == "ModelHTTPError"


def _streaming_agent(chunks: tuple[str, ...] = ('{"answer": ', "42}"), delay: float = 0.0) -> Any:
    """A real agent whose model calls go through request_stream (like the implement Coder stack)."""
    import asyncio

    from pydantic_ai import Agent, PromptedOutput
    from pydantic_ai.capabilities import ProcessEventStream
    from pydantic_ai.models.function import FunctionModel

    def stream(_messages: list[Any], _info: Any) -> Any:
        async def body() -> Any:
            if delay:
                await asyncio.sleep(delay)
            for chunk in chunks:
                yield chunk

        return body()

    async def _drain(_ctx: Any, events: Any) -> None:
        async for _event in events:
            pass

    return Agent(
        FunctionModel(stream_function=stream),
        output_type=PromptedOutput(_Answer),
        capabilities=[ProcessEventStream(_drain)],
    )


@pytest.mark.parametrize("attempts", [1, 3])
async def test_streamed_turn_records_the_max_event_wait_next_to_model_attempts(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float], attempts: int
) -> None:
    # Recorded on every streamed turn, retry enabled or not, and it counts the first-event wait.
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": {**_RETRY_MODEL, "model_attempts": attempts}})
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_streaming_agent(delay=0.05))
    )
    assert rc == 0
    metrics = _metrics(scratch)
    assert metrics["model_attempts"] == 1
    assert isinstance(metrics["model_max_event_wait_seconds"], float)
    assert metrics["model_max_event_wait_seconds"] >= 0.04


async def test_failed_turn_writes_its_captured_messages_to_metrics(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    # The parent records metrics["messages"] as messagelog rows: a failed turn keeps its transcript,
    # in the same shape as a successful turn's all_messages_json().
    from pydantic_ai.messages import ModelMessagesTypeAdapter as Adapter

    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": _RETRY_MODEL})
    error = _http(504)
    script = _ScriptedModel(always=error)
    with pytest.raises(type(error)) as caught:
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
        )
    assert caught.value is error
    metrics = _metrics(scratch)
    assert metrics["model_attempts"] == 3
    messages = Adapter.validate_python(metrics["messages"])
    prompts = [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart)
    ]
    assert prompts == ["PROMPT-MARK"]


async def test_failed_turn_message_capture_failure_never_masks_the_original_error(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    # Serializing the captured messages blows up: the turn still raises its OWN error object.
    class _Broken:
        def __getattr__(self, _name: str) -> Any:
            raise RuntimeError("serializer exploded")

    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    monkeypatch.setattr(_child(), "ModelMessagesTypeAdapter", _Broken())
    _write_job(scratch, {"model": _RETRY_MODEL})
    error = _http(400)
    script = _ScriptedModel(always=error)
    with pytest.raises(type(error)) as caught:
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_real_agent(script))
        )
    assert caught.value is error
    assert not (scratch / "result.json").exists()


def test_retry_policy_reads_the_job_budgets() -> None:
    import time

    child = _child()
    before = time.monotonic()
    policy = child._retry_policy(
        {"model": {"model_attempts": 5, "model_backoff_seconds": 1.5, "timeout_seconds": 600.0}}
    )
    after = time.monotonic()
    assert policy.attempts == 5
    assert policy.backoff_seconds == 1.5
    # The deadline sits inside the turn's wall clock, with a safety margin before nono's kill.
    assert policy.deadline is not None
    assert before < policy.deadline < after + 600.0
    assert policy.deadline <= after + 600.0 - 1.0


# --- output-generation limit signals (finish_reason='length' + the 80% soft warning) -------------
#
# Captured child-side from the typed run object, scoped to THIS run's messages (never carried
# history): truncation = ANY of this run's responses had finish_reason='length' (a truncated typed
# output is retried, so the run usually ends 'stop'); the soft warning compares the PEAK
# single-response output_tokens to the turn's per-request max_tokens (ChildTurn.max_tokens).

_TRUNCATION = "output truncated at max_tokens"
_SOFT = "of max_tokens budget"


def _response(finish_reason: str | None, output_tokens: int | None = 5, text: str = "x") -> Any:
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.usage import RequestUsage

    usage = RequestUsage(output_tokens=output_tokens) if output_tokens is not None else None
    kwargs: dict[str, Any] = {"usage": usage} if usage is not None else {}
    return ModelResponse(parts=[TextPart(text)], finish_reason=finish_reason, **kwargs)  # type: ignore[arg-type]


def _request(text: str = "q") -> Any:
    return ModelRequest(parts=[UserPromptPart(content=text)])


class _MessagesResult:
    """A run result exposing typed messages: new_messages() (optional) + all_messages()."""

    def __init__(
        self,
        new: list[Any],
        *,
        history: list[Any] | None = None,
        cumulative_output: int | None = None,
        has_new_messages: bool = True,
    ) -> None:
        self._new = new
        self._history = history or []
        outputs = [getattr(getattr(m, "usage", None), "output_tokens", 0) or 0 for m in new]
        self._cumulative = cumulative_output if cumulative_output is not None else sum(outputs)
        if not has_new_messages:
            self.new_messages = None  # type: ignore[assignment]

    def usage(self) -> RunUsage:
        return RunUsage(requests=len(self._new), output_tokens=self._cumulative)

    def new_messages(self) -> list[Any]:
        return list(self._new)

    def all_messages(self) -> list[Any]:
        return [*self._history, *self._new]

    def all_messages_json(self) -> bytes:
        return ModelMessagesTypeAdapter.dump_json(self.all_messages())


def _write(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, result: Any, **kw: Any
) -> dict[str, Any]:
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    kw.setdefault("max_tokens", None)
    kw.setdefault("history_len", 0)
    # Far above any of these runs' request counts: the output-signal cases stay below soft.
    kw.setdefault("soft_request_limit", 1000)
    _child()._write_metrics(result, **kw)
    return _metrics(scratch)


def _truncation_warnings(metrics: dict[str, Any]) -> list[str]:
    return [w for w in metrics.get("warnings") or [] if _TRUNCATION in w]


def _soft_warnings(metrics: dict[str, Any]) -> list[str]:
    return [w for w in metrics.get("warnings") or [] if _SOFT in w]


def test_output_signals_flags_an_early_length_response_even_when_the_last_is_stop() -> None:
    msgs = [
        _request(),
        _response("length", 900),
        _request("retry"),
        _response("stop", 40),
    ]
    truncated, peak = _child()._output_signals(msgs)
    assert truncated is True
    assert peak == 900  # max per-response output, not the sum (940)


def test_output_signals_normal_finish_reasons_are_not_truncation() -> None:
    msgs = [_request(), _response("tool_call", 30), _request(), _response("stop", 70)]
    truncated, peak = _child()._output_signals(msgs)
    assert truncated is False
    assert peak == 70


def test_output_signals_is_neutral_on_empty_or_odd_input() -> None:
    child = _child()
    truncated, peak = child._output_signals([])
    assert truncated is False
    assert peak is None
    # A shape surprise never raises: capture must never fail the turn.
    truncated, _peak = child._output_signals([object(), {"kind": "response"}, None])
    assert truncated is False


def test_write_metrics_records_truncation_for_a_retried_then_successful_run(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _MessagesResult([_request(), _response("length", 50), _request(), _response("stop")])
    metrics = _write(scratch, monkeypatch, result)
    assert metrics["output_truncated"] is True
    assert _truncation_warnings(metrics) == [
        "output truncated at max_tokens (finish_reason=length)"
    ]
    # Below the soft limit: an output-limit signal never sets the request-count soft_limit_hit.
    assert "soft_limit_hit" not in metrics


# --- soft_limit_hit: the request-count signal, from the typed run usage ---------------------------


@pytest.mark.parametrize("requests", [4, 5])
def test_write_metrics_records_soft_limit_hit_at_or_past_the_soft_limit(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, requests: int
) -> None:
    result = _MessagesResult([m for _ in range(requests) for m in (_request(), _response("stop"))])
    # _MessagesResult.usage().requests counts its responses+requests; pin it to `requests`.
    monkeypatch.setattr(result, "usage", lambda: RunUsage(requests=requests), raising=False)
    metrics = _write(scratch, monkeypatch, result, soft_request_limit=4)
    assert metrics["requests"] == requests
    assert metrics["soft_limit_hit"] is True


def test_write_metrics_below_the_soft_limit_records_no_soft_limit_hit(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _MessagesResult([_request(), _response("stop", 10)])
    monkeypatch.setattr(result, "usage", lambda: RunUsage(requests=3), raising=False)
    metrics = _write(scratch, monkeypatch, result, soft_request_limit=4)
    assert metrics["requests"] == 3
    assert "soft_limit_hit" not in metrics


def test_output_limit_signals_below_the_soft_limit_never_set_soft_limit_hit(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Truncated AND a high output peak, but only 2 requests against a soft limit of 4.
    result = _MessagesResult([_request(), _response("length", 950), _response("stop", 900)])
    monkeypatch.setattr(result, "usage", lambda: RunUsage(requests=2), raising=False)
    metrics = _write(scratch, monkeypatch, result, soft_request_limit=4, max_tokens=1000)
    assert metrics["output_truncated"] is True
    assert _soft_warnings(metrics)
    assert "soft_limit_hit" not in metrics


def test_soft_limit_hit_computation_failure_never_fails_capture(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _MessagesResult([_request(), _response("stop", 10)])
    # A usage object whose requests is not an int: no soft_limit_hit, no exception.
    monkeypatch.setattr(result, "usage", lambda: SimpleNamespace(requests=None), raising=False)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _child()._write_metrics(result, max_tokens=None, history_len=0, soft_request_limit=1)
    path = scratch / "metrics.json"
    metrics = _metrics(scratch) if path.exists() else {}
    assert "soft_limit_hit" not in metrics


class _NRequests:
    """A FunctionModel body: `n - 1` plain-text non-JSON replies (retried), then the answer."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.calls = 0

    def __call__(self, _messages: list[Any], _info: Any) -> Any:
        self.calls += 1
        if self.calls < self.n:
            return _response("stop", 5, text='{"answer": "not-an-int"}')
        return _response("stop", 5, text=json.dumps({"answer": 1}))


async def test_run_child_turn_records_soft_limit_hit_from_the_turns_soft_limit(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai import Agent, PromptedOutput
    from pydantic_ai.models.function import FunctionModel

    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})
    body = _NRequests(3)
    agent = Agent(FunctionModel(body), output_type=PromptedOutput(_Answer), retries=5)
    rc = await _child().run_child_turn(
        run_name="r",
        start_stage="x",
        build=lambda _j, _t: _turn(agent, request_limit=7, soft_request_limit=3),
    )
    assert rc == 0
    metrics = _metrics(scratch)
    assert metrics["requests"] == 3
    assert metrics["soft_limit_hit"] is True


async def test_run_child_turn_below_the_soft_limit_records_no_soft_limit_hit(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})
    body = _NRequests(1)
    rc = await _child().run_child_turn(
        run_name="r",
        start_stage="x",
        build=lambda _j, _t: _turn(_function_agent(body), request_limit=7, soft_request_limit=3),
    )
    assert rc == 0
    metrics = _metrics(scratch)
    assert metrics["requests"] == 1
    assert "soft_limit_hit" not in metrics


def test_write_metrics_normal_stop_records_neither_signal(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _MessagesResult([_request(), _response("stop", 10)])
    metrics = _write(scratch, monkeypatch, result, max_tokens=1000)
    assert not metrics.get("output_truncated")
    assert metrics["warnings"] == []


def test_write_metrics_ignores_a_length_response_in_carried_history(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A prior turn of this agent was truncated (and hit 990/1000); THIS run is clean.
    history = [_request("old"), _response("length", 990)]
    result = _MessagesResult([_request("new"), _response("stop", 10)], history=history)
    metrics = _write(scratch, monkeypatch, result, max_tokens=1000, history_len=len(history))
    assert not metrics.get("output_truncated")
    assert _truncation_warnings(metrics) == []
    assert _soft_warnings(metrics) == []  # no stale peak from history


def test_write_metrics_falls_back_to_slicing_all_messages_by_history_len(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = [_request("old"), _response("length", 990)]
    clean = _MessagesResult(
        [_request("new"), _response("stop", 10)], history=history, has_new_messages=False
    )
    metrics = _write(scratch, monkeypatch, clean, max_tokens=1000, history_len=len(history))
    assert not metrics.get("output_truncated")
    assert metrics["warnings"] == []

    truncated = _MessagesResult(
        [_request("new"), _response("length", 10)], history=history, has_new_messages=False
    )
    metrics = _write(scratch, monkeypatch, truncated, max_tokens=1000, history_len=len(history))
    assert metrics["output_truncated"] is True
    assert len(_truncation_warnings(metrics)) == 1


def test_soft_warning_keys_off_the_peak_response_not_the_cumulative_sum(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Cumulative 2100 >= 0.8 * 1000, but every single response is below 800: no warning.
    many_small = _MessagesResult(
        [m for _ in range(3) for m in (_request(), _response("tool_call", 700))]
    )
    assert many_small.usage().output_tokens == 2100
    metrics = _write(scratch, monkeypatch, many_small, max_tokens=1000)
    assert _soft_warnings(metrics) == []

    # One response at 850/1000 does warn, naming the peak and the cap.
    one_big = _MessagesResult([_request(), _response("tool_call", 100), _response("stop", 850)])
    metrics = _write(scratch, monkeypatch, one_big, max_tokens=1000)
    soft = _soft_warnings(metrics)
    assert len(soft) == 1
    assert "85%" in soft[0]
    assert "(850/1000)" in soft[0]
    assert not metrics.get("output_truncated")  # a warning only


def test_soft_warning_is_skipped_when_the_turn_cap_is_unknown(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _MessagesResult([_request(), _response("stop", 500_000)])
    metrics = _write(scratch, monkeypatch, result, max_tokens=None)
    assert _soft_warnings(metrics) == []
    assert metrics["warnings"] == []


def test_write_metrics_signal_extraction_failure_never_fails_capture(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Exploding(_MessagesResult):
        def new_messages(self) -> list[Any]:
            raise RuntimeError("messages broke")

        def all_messages(self) -> list[Any]:
            raise RuntimeError("messages broke")

    metrics = _write(scratch, monkeypatch, _Exploding([]), max_tokens=1000)
    # Usage metrics still land; the signals degrade to absent.
    assert metrics["requests"] == 0
    assert not metrics.get("output_truncated")


class _LengthThenStop:
    """A FunctionModel body: the first response is truncated ('length'), the retry succeeds."""

    def __init__(self, first_tokens: int = 900, then_tokens: int = 5) -> None:
        self.first_tokens = first_tokens
        self.then_tokens = then_tokens
        self.calls = 0

    def __call__(self, _messages: list[Any], _info: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            # Parseable JSON but the wrong type, so pydantic-ai retries instead of raising.
            return _response("length", self.first_tokens, text='{"answer": "cut-off"}')
        return _response("stop", self.then_tokens, text=json.dumps({"answer": 42}))


def _function_agent(body: Any) -> Any:
    from pydantic_ai import Agent, PromptedOutput
    from pydantic_ai.models.function import FunctionModel

    return Agent(FunctionModel(body), output_type=PromptedOutput(_Answer))


async def test_successful_turn_with_a_truncated_retry_writes_the_truncation_signal(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})
    body = _LengthThenStop()
    rc = await _child().run_child_turn(
        run_name="r", start_stage="x", build=lambda _j, _t: _turn(_function_agent(body))
    )
    assert rc == 0
    assert body.calls == 2
    assert _result(scratch) == {"answer": 42}
    metrics = _metrics(scratch)
    assert metrics["output_truncated"] is True
    assert len(_truncation_warnings(metrics)) == 1


async def test_child_turn_max_tokens_is_threaded_into_the_soft_warning(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})

    def body(_m: list[Any], _i: Any) -> Any:
        return _response("stop", 900, text=json.dumps({"answer": 1}))

    rc = await _child().run_child_turn(
        run_name="r",
        start_stage="x",
        build=lambda _j, _t: _turn(_function_agent(body), max_tokens=1000),
    )
    assert rc == 0
    soft = _soft_warnings(_metrics(scratch))
    assert len(soft) == 1
    assert "(900/1000)" in soft[0]


async def test_child_turn_without_max_tokens_skips_the_soft_warning(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A native-backend turn has no known cap (ChildTurn.max_tokens defaults to None).
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})

    def body(_m: list[Any], _i: Any) -> Any:
        return _response("stop", 900_000, text=json.dumps({"answer": 1}))

    turn = _turn(_function_agent(body))
    assert turn.max_tokens is None
    rc = await _child().run_child_turn(run_name="r", start_stage="x", build=lambda _j, _t: turn)
    assert rc == 0
    metrics = _metrics(scratch)
    assert _soft_warnings(metrics) == []
    assert metrics["warnings"] == []


async def test_carried_history_truncation_is_not_reflagged_on_a_later_clean_turn(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})
    prior = [_request("old"), _response("length", 990, text='{"answer": "cut"}')]

    def body(_m: list[Any], _i: Any) -> Any:
        return _response("stop", 10, text=json.dumps({"answer": 7}))

    rc = await _child().run_child_turn(
        run_name="r",
        start_stage="x",
        build=lambda _j, _t: _turn(_function_agent(body), history=prior, max_tokens=1000),
        carry_history=True,
    )
    assert rc == 0
    metrics = _metrics(scratch)
    assert not metrics.get("output_truncated")
    assert metrics["warnings"] == []


async def test_hard_truncation_failure_records_the_signal_and_names_it_on_stderr(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every response is truncated: pydantic-ai gives up with OutputTokenLimitExceeded. The except
    # arm scans the captured messages, merges the signal into metrics.json, and prints a one-line
    # cause to stderr (the parent's turnlog error) before re-raising the ORIGINAL exception.
    from pydantic_ai.exceptions import OutputTokenLimitExceeded

    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": MODEL})

    def body(_m: list[Any], _i: Any) -> Any:
        return _response("length", 1000, text='{"answ')

    with pytest.raises(OutputTokenLimitExceeded):
        await _child().run_child_turn(
            run_name="r",
            start_stage="x",
            build=lambda _j, _t: _turn(_function_agent(body), max_tokens=1000),
        )
    assert not (scratch / "result.json").exists()
    metrics = _metrics(scratch)
    assert metrics["output_truncated"] is True
    assert len(_truncation_warnings(metrics)) == 1
    assert _TRUNCATION in capsys.readouterr().err


async def test_hard_failure_with_truncation_only_in_history_records_no_signal(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The except arm slices the captured messages by len(turn.history): a stale 'length' in the
    # carried history is not this run's cause, so nothing is merged and stderr names no truncation.
    _fake_tracing(monkeypatch, trace_id=None)
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(scratch / "metrics.json"))
    _write_job(scratch, {"model": {**MODEL, "model_attempts": 1}})
    prior = [_request("old"), _response("length", 990, text='{"answer": "cut"}')]
    error = _http(400)

    with pytest.raises(type(error)) as caught:
        await _child().run_child_turn(
            run_name="r",
            start_stage="x",
            build=lambda _j, _t: _turn(
                _real_agent(_ScriptedModel(always=error)), history=prior, max_tokens=1000
            ),
            carry_history=True,
        )
    assert caught.value is error
    path = scratch / "metrics.json"
    metrics = _metrics(scratch) if path.exists() else {}
    assert not metrics.get("output_truncated")
    assert _truncation_warnings(metrics) == []
    assert _TRUNCATION not in capsys.readouterr().err


async def test_hard_truncation_capture_failure_never_masks_the_real_error(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai.exceptions import OutputTokenLimitExceeded

    _fake_tracing(monkeypatch, trace_id=None)
    bad = scratch / "metrics-dir"
    bad.mkdir()
    monkeypatch.setenv("CENTAUR_TURN_METRICS", str(bad))  # unwritable
    _write_job(scratch, {"model": MODEL})

    def body(_m: list[Any], _i: Any) -> Any:
        return _response("length", 1000, text='{"answ')

    with pytest.raises(OutputTokenLimitExceeded):
        await _child().run_child_turn(
            run_name="r", start_stage="x", build=lambda _j, _t: _turn(_function_agent(body))
        )


# --- every child threads the turn's effective max_tokens into ChildTurn --------------------------

_NATIVE_MODEL = {"model_id": "anthropic:claude-opus-5-5", "backend": "native", **BUDGET}


def _with_model(job: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    return {**job, "model": model}


_BUILD_CASES = [_CASES[0], _CASES[2], _CASES[3], _CASES[5], _CASES[8], _CASES[9]]
_BUILD_IDS = [_IDS[_CASES.index(c)] for c in _BUILD_CASES]


@pytest.mark.parametrize(("module_name", "builders", "job"), _BUILD_CASES, ids=_BUILD_IDS)
@pytest.mark.parametrize(
    ("model", "expected"), [(MODEL, 128000), (_NATIVE_MODEL, None)], ids=["gateway", "native"]
)
def test_every_child_build_turn_sets_max_tokens_from_turn_max_tokens(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    builders: tuple[str, ...],
    job: dict[str, Any],
    model: dict[str, Any],
    expected: int | None,
) -> None:
    import importlib

    from centaur.agents import model as model_module

    module = importlib.import_module(module_name)
    _stub_builders(monkeypatch, module, builders, _StubAgent())
    full_job = _with_model(job, model)
    turn = module._build_turn(full_job, SimpleNamespace(instrument=None, trace_id=None))
    assert turn.max_tokens == expected
    assert turn.max_tokens == model_module.turn_max_tokens(
        model_module.ModelTurnConfig.model_validate(model)
    )


# --- every child reads the budget block strictly (config.py is the single home for defaults) -----

_STRICT_KEYS = [
    "request_limit",
    "soft_request_limit",
    "warning_start",
    "tool_retries",
    "loop_window",
    "loop_repeated_call_threshold",
    "loop_repeated_result_threshold",
    "model_attempts",
    "model_backoff_seconds",
    "timeout_seconds",
]


@pytest.mark.parametrize("key", _STRICT_KEYS)
@pytest.mark.parametrize(("module_name", "builders", "job"), _CASES, ids=_IDS)
def test_every_child_fails_the_turn_naming_a_missing_budget_key(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module_name: str,
    builders: tuple[str, ...],
    job: dict[str, Any],
    key: str,
) -> None:
    import importlib

    module = importlib.import_module(module_name)
    _fake_tracing(monkeypatch, trace_id=None)
    agent = _StubAgent({"done": True})
    _stub_builders(monkeypatch, module, builders, agent)
    model = {k: v for k, v in job["model"].items() if k != key}
    _write_job(scratch, {**job, "model": model})
    assert module.main() == 1
    assert repr(key) in capsys.readouterr().err
    assert not (scratch / "result.json").exists()
    assert agent.calls == []  # failed before the model was ever called


def test_budget_kwargs_reads_every_key_strictly() -> None:
    child = _child()
    assert child.budget_kwargs({"model": MODEL}) == {
        "request_limit": 7,
        "soft_request_limit": 5,
        "warning_start": 3,
        "tool_retries": 2,
        "loop_window": 9,
        "loop_repeated_call_threshold": 4,
        "loop_repeated_result_threshold": 2,
    }
    with pytest.raises(ValueError, match="turn payload 'model' block is missing 'tool_retries'"):
        child.budget_kwargs({"model": {k: v for k, v in MODEL.items() if k != "tool_retries"}})


def test_child_turn_requires_a_soft_request_limit() -> None:
    with pytest.raises(TypeError):
        _child().ChildTurn(agent=_StubAgent(), prompt="p", request_limit=7)  # type: ignore[call-arg]


@pytest.mark.parametrize(("module_name", "builders", "job"), _BUILD_CASES, ids=_BUILD_IDS)
def test_every_child_build_turn_threads_the_payload_budget(
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    builders: tuple[str, ...],
    job: dict[str, Any],
) -> None:
    import importlib

    module = importlib.import_module(module_name)
    captured: list[dict[str, Any]] = []
    agent = _StubAgent()
    for name in builders:

        def _fake(*_a: Any, **kw: Any) -> _StubAgent:
            captured.append(kw)
            return agent

        monkeypatch.setattr(module, name, _fake)
    turn = module._build_turn(job, SimpleNamespace(instrument=None, trace_id=None))
    assert turn.request_limit == 7
    assert turn.soft_request_limit == 5
    (kw,) = captured
    for key in (
        "request_limit",
        "soft_request_limit",
        "warning_start",
        "tool_retries",
        "loop_window",
        "loop_repeated_call_threshold",
        "loop_repeated_result_threshold",
    ):
        assert kw[key] == BUDGET[key], key
