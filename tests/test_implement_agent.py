from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import FileSystem, Planning, Shell

from centaur.agents.implement.agent import (
    SANDBOX_GIT_EMAIL,
    SANDBOX_GIT_NAME,
    _coder_shell_env,
    build_discoverer,
    build_implementer,
    build_reviewer,
    build_test_author,
)

pytestmark = pytest.mark.filterwarnings("ignore:Using in-memory token storage")

_COMMON: dict[str, Any] = {
    "model": TestModel(),
    "settings": ModelSettings(),
    "request_limit": 50,
    "soft_request_limit": 40,
    "warning_start": 30,
    "tool_retries": 1,
    "loop_window": 10,
    "loop_repeated_call_threshold": 5,
    "loop_repeated_result_threshold": 3,
    "instrument": None,
}


def _instructions(agent: Any) -> list[str]:
    # The static instruction entries (system prompt), in order. pydantic-ai wraps each str in a
    # SourcedInstruction; unwrap to the raw text.
    return [getattr(si, "instruction", si) for si in agent._instructions]


def _caps(agent: Any) -> list[Any]:
    return list(agent.root_capability.capabilities)


def _has(agent: Any, cap_type: type) -> bool:
    return any(isinstance(c, cap_type) for c in _caps(agent))


def test_writable_coder_turns_carry_planning(tmp_path: Path) -> None:
    # The whole point of dropping compose: the writable coder turns get a live task list (Planning),
    # seeded from the plan via the prompt.
    for build in (build_implementer, build_test_author, build_discoverer):
        agent = build(worktree=tmp_path, shell_env={}, **_COMMON)
        assert _has(agent, Planning), f"{build.__name__} should carry Planning"


def test_repo_guide_is_pinned_in_instructions_not_the_prompt(tmp_path: Path) -> None:
    # The repo guide is stable for the whole run, so it belongs in the pinned system prompt (never
    # compacted away mid-turn) rather than a per-turn user-prompt section. The writable coder turns
    # that consume a guide (implement, write_tests) must carry it as a SEPARATE instruction entry.
    from centaur.agents.prompting import repo_guide_section

    guide = repo_guide_section("SUMMARY-XYZ orientation\n- [test] unit: `pytest` (src/**)")
    for build in (build_implementer, build_test_author):
        agent = build(
            worktree=tmp_path,
            shell_env={},
            pinned=[guide],
            **_COMMON,
        )
        instrs = _instructions(agent)
        assert len(instrs) >= 2, f"{build.__name__} should pin the base + guide instructions"
        assert any("SUMMARY-XYZ orientation" in i for i in instrs), build.__name__
        # The guide is its own entry, below the base instructions — not fused into the template.
        assert instrs[-1].startswith("<repo_guide>"), build.__name__


def test_repo_guide_with_literal_braces_survives_instruction_formatting(tmp_path: Path) -> None:
    # Regression: the base template owns the one `{request_limit}` placeholder and is .format()ed;
    # the guide carries literal braces (YAML/code) and MUST be a separate, unformatted entry, or
    # .format() would raise KeyError on e.g. `{image}`. Pin it verbatim.
    from centaur.agents.prompting import repo_guide_section

    guide = repo_guide_section("build: { image: foo } env ${BUILD_FLAG} and {curly}")
    agent = build_implementer(worktree=tmp_path, shell_env={}, pinned=[guide], **_COMMON)
    assert any("{ image: foo }" in i and "{curly}" in i for i in _instructions(agent))


def test_discoverer_gets_no_repo_guide_instruction(tmp_path: Path) -> None:
    # discover PRODUCES the guide; it must not be handed one (none exists yet). Only the base
    # instructions are pinned.
    agent = build_discoverer(worktree=tmp_path, shell_env={}, **_COMMON)
    instrs = _instructions(agent)
    assert not any("<repo_guide>" in i for i in instrs)


def _toolset_names(agent: Any) -> set[str]:
    names: set[str] = set()
    for ts in getattr(agent, "toolsets", []) or []:
        for attr in ("tools", "_tools"):
            tools = getattr(ts, attr, None)
            if isinstance(tools, dict):
                names.update(tools)
    return names


def test_reviewer_is_read_only_and_has_no_planning(tmp_path: Path) -> None:
    # Review is a read-only turn: it runs no tests and maintains no task list, so it carries no
    # Planning capability (unlike the writable coder turns).
    agent = build_reviewer(worktree=tmp_path, shell_env={}, **_COMMON)
    assert not _has(agent, Planning)


def test_reviewer_arms_read_only_files_and_a_shell_for_git(tmp_path: Path) -> None:
    # The reviewer works out the change itself with git in its isolated session clone: read-only
    # file tools plus a shell. The parent-computed diff toolset is gone.
    agent = build_reviewer(worktree=tmp_path, shell_env={"PATH": "/usr/bin"}, **_COMMON)
    assert _has(agent, FileSystem)
    fs = next(c for c in _caps(agent) if isinstance(c, FileSystem))
    assert fs.read_only is True
    assert _has(agent, Shell)
    names = _toolset_names(agent)
    assert "diff_for_file" not in names
    assert "list_changed_files" not in names


def test_reviewer_shell_env_disables_optional_git_locks(tmp_path: Path) -> None:
    # `git status` on the read-only mount must never try to write .git/index.lock.
    agent = build_reviewer(worktree=tmp_path, shell_env={"PATH": "/usr/bin"}, **_COMMON)
    envs: list[dict[str, str]] = []
    for cap in _caps(agent):
        env = getattr(cap, "env", None)
        if env:
            envs.append(dict(env))
    assert envs, "the reviewer's shell must get an explicit env"
    assert any(e.get("GIT_OPTIONAL_LOCKS") == "0" and e.get("PATH") == "/usr/bin" for e in envs)


def test_reviewer_instructions_direct_git_against_the_base_sha(tmp_path: Path) -> None:
    agent = build_reviewer(worktree=tmp_path, shell_env={}, **_COMMON)
    text = "\n".join(_instructions(agent))
    assert "git status" in text
    assert "git diff" in text
    assert "base" in text.lower()
    assert "diff_for_file" not in text
    assert "list_changed_files" not in text


def test_implementer_instructions_cover_git_against_the_base_sha(tmp_path: Path) -> None:
    agent = build_implementer(worktree=tmp_path, shell_env={}, **_COMMON)
    text = "\n".join(_instructions(agent))
    assert "git diff" in text
    assert "git status" in text
    assert "push" in text.lower()


def test_coder_shell_env_passes_through_resolved_set_and_adds_home(tmp_path: Path) -> None:
    # _coder_shell_env takes the parent-resolved shell_safe set VERBATIM (one source,
    # buildenv.resolve_shell_env) and only adds the workspace-local HOME/XDG it owns. It does not
    # read os.environ or keep an allow-list: the set is secret-free by construction upstream.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    shell_env = {
        "TMPDIR": str(scratch),
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "localhost",
        "NODE_USE_ENV_PROXY": "1",
        "SSL_CERT_FILE": "/etc/ssl/custom-ca.pem",
        "REQUESTS_CA_BUNDLE": "/etc/ssl/custom-ca.pem",
        "DEVELOPER_DIR": "/Library/Developer/CommandLineTools",
    }

    env = _coder_shell_env(shell_env)

    # The resolved set is passed through unchanged.
    for key, value in shell_env.items():
        assert env[key] == value
    # Writable HOME under TMPDIR (not /var/empty), with XDG dirs beneath it, and it exists.
    assert env["HOME"] == str(scratch / "coder-home")
    assert env["HOME"] != "/var/empty"
    assert Path(env["HOME"]).is_dir()
    assert env["XDG_CACHE_HOME"].startswith(env["HOME"])
    assert env["XDG_DATA_HOME"].startswith(env["HOME"])
    assert env["XDG_CONFIG_HOME"].startswith(env["HOME"])


def test_coder_shell_env_gives_git_the_sandbox_identity(tmp_path: Path) -> None:
    # A commit the model makes itself must not carry an identity git guesses from the hostname (the
    # coder HOME has no operator gitconfig). The coder HOME's .gitconfig names the sandbox identity,
    # so plain `git commit` in the coder shell is authored as centaur-sandbox.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = _coder_shell_env({"TMPDIR": str(scratch)})
    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        "PATH": os.environ["PATH"],
        "HOME": env["HOME"],
        "XDG_CONFIG_HOME": env["XDG_CONFIG_HOME"],
        "GIT_CONFIG_NOSYSTEM": "1",
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, env=git_env, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    (repo / "f.txt").write_text("x\n")
    git("add", "-A")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "child commit")
    assert git("log", "-1", "--format=%an <%ae>") == f"{SANDBOX_GIT_NAME} <{SANDBOX_GIT_EMAIL}>"
    assert git("log", "-1", "--format=%cn <%ce>") == f"{SANDBOX_GIT_NAME} <{SANDBOX_GIT_EMAIL}>"


def test_coder_shell_env_adds_only_home_when_given_nothing(tmp_path: Path) -> None:
    # An empty resolved set (older payload / absent) still yields a usable HOME/XDG; it just falls
    # back to the process TMPDIR for the home root. No secrets can appear — none were passed in.
    env = _coder_shell_env({})
    assert env["HOME"].endswith("coder-home")
    assert Path(env["HOME"]).is_dir()
    assert "CENTAUR_MODEL_KEY" not in env
    assert "NONO_PROXY_TOKEN" not in env


# --- the child-built model + generic settings are threaded through unchanged ---------------------


def test_builders_use_the_given_model_and_settings(tmp_path: Path) -> None:
    settings = ModelSettings(thinking="medium", cache=True)
    for build in (build_implementer, build_test_author, build_discoverer):
        kw = {**_COMMON, "settings": settings}
        agent = build(worktree=tmp_path, shell_env={}, **kw)
        assert agent.model is _COMMON["model"], build.__name__
        assert agent.model_settings == settings, build.__name__
