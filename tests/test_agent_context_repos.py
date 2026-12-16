"""The read-only ``context_*`` toolset over clone-based context repos (agents/context_repos.py).

Each tool takes a repo name (as listed in the payload) plus a path relative to that repo's root;
every path is resolved and must stay under that root, so ``..`` and symlink escapes are refused
with a ``ModelRetry`` naming the allowed repos.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import ModelRetry


def context_repo_toolset(roots: dict[str, Path]) -> Any:
    # Imported per test so a missing module fails each case, not the whole file's collection.
    from centaur.agents.context_repos import context_repo_toolset as build

    return build(roots)


REPO = "github.com/acme/brain"
TOOLS = {"context_list_directory", "context_read_file", "context_find_files"}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    repo = tmp_path / "brain"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "NOTES.md").write_text("first line\nCONTEXT-MARK second\n")
    (repo / "README.md").write_text("readme\n")
    (tmp_path / "secret.txt").write_text("OUTSIDE-MARK\n")
    return repo


def _tools(roots: dict[str, Path]) -> dict[str, Any]:
    toolset = context_repo_toolset(roots)
    assert toolset is not None
    return {name: tool.function for name, tool in toolset.tools.items()}


async def _call(fn: Any, **kwargs: Any) -> Any:
    out = fn(**kwargs)
    return await out if inspect.isawaitable(out) else out


def test_empty_roots_yield_no_toolset() -> None:
    assert context_repo_toolset({}) is None


def test_toolset_offers_exactly_the_three_read_only_tools(root: Path) -> None:
    assert set(_tools({REPO: root})) == TOOLS


async def test_read_file_returns_the_file_content(root: Path) -> None:
    out = str(
        await _call(_tools({REPO: root})["context_read_file"], repo=REPO, path="docs/NOTES.md")
    )
    assert "first line" in out
    assert "CONTEXT-MARK second" in out


async def test_list_directory_lists_the_entries(root: Path) -> None:
    tools = _tools({REPO: root})
    top = str(await _call(tools["context_list_directory"], repo=REPO))
    assert "README.md" in top and "docs" in top
    docs = str(await _call(tools["context_list_directory"], repo=REPO, path="docs"))
    assert "NOTES.md" in docs


async def test_find_files_matches_by_glob(root: Path) -> None:
    out = str(await _call(_tools({REPO: root})["context_find_files"], repo=REPO, pattern="**/*.md"))
    assert "docs/NOTES.md" in out
    assert "README.md" in out


async def test_read_file_offset_reaches_lines_past_the_byte_cap(root: Path) -> None:
    # Regression: the byte cap must bound the RETURNED window, not truncate the file before the
    # offset is applied. A late line in a >200KB file must still be readable (not a false EOF).
    big = root / "big.txt"
    big.write_text("".join(f"line {i} " + "x" * 92 + "\n" for i in range(3000)))
    assert big.stat().st_size > 200_000
    fn = _tools({REPO: root})["context_read_file"]
    out = str(await _call(fn, repo=REPO, path="big.txt", offset=2500, limit=1))
    assert "2501\tline 2500 " in out


@pytest.mark.parametrize("tool", sorted(TOOLS))
async def test_dotdot_escape_is_refused_naming_allowed_repos(root: Path, tool: str) -> None:
    fn = _tools({REPO: root})[tool]
    kwargs: dict[str, Any] = {"repo": REPO}
    if tool == "context_find_files":
        kwargs["pattern"] = "../*.txt"
    else:
        kwargs["path"] = "../secret.txt" if tool == "context_read_file" else ".."
    try:
        out = await _call(fn, **kwargs)
    except ModelRetry as exc:
        assert REPO in str(exc)
    else:
        # A glob must never surface a file outside the root, even if it doesn't raise.
        assert tool == "context_find_files"
        assert "secret.txt" not in str(out)


async def test_symlink_escape_is_refused(root: Path, tmp_path: Path) -> None:
    (root / "leak").symlink_to(tmp_path / "secret.txt")
    (root / "leakdir").symlink_to(tmp_path)
    tools = _tools({REPO: root})
    with pytest.raises(ModelRetry, match=REPO):
        await _call(tools["context_read_file"], repo=REPO, path="leak")
    with pytest.raises(ModelRetry, match=REPO):
        await _call(tools["context_read_file"], repo=REPO, path="leakdir/secret.txt")
    with pytest.raises(ModelRetry, match=REPO):
        await _call(tools["context_list_directory"], repo=REPO, path="leakdir")


async def test_absolute_path_outside_root_is_refused(root: Path, tmp_path: Path) -> None:
    with pytest.raises(ModelRetry, match=REPO):
        await _call(
            _tools({REPO: root})["context_read_file"],
            repo=REPO,
            path=str(tmp_path / "secret.txt"),
        )


@pytest.mark.parametrize("tool", sorted(TOOLS))
async def test_unknown_repo_is_refused(root: Path, tool: str) -> None:
    fn = _tools({REPO: root})[tool]
    kwargs: dict[str, Any] = {"repo": "github.com/acme/unknown"}
    if tool == "context_find_files":
        kwargs["pattern"] = "*"
    elif tool == "context_read_file":
        kwargs["path"] = "README.md"
    with pytest.raises(ModelRetry, match=REPO):
        await _call(fn, **kwargs)


async def test_each_repo_is_confined_to_its_own_root(root: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "OTHER.md").write_text("OTHER-MARK\n")
    tools = _tools({REPO: root, "github.com/acme/other": other})
    out = str(
        await _call(tools["context_read_file"], repo="github.com/acme/other", path="OTHER.md")
    )
    assert "OTHER-MARK" in out
    # The same relative path under the OTHER repo's name never reaches this repo's files.
    try:
        missing = await _call(tools["context_read_file"], repo=REPO, path="OTHER.md")
    except ModelRetry:
        return
    assert "OTHER-MARK" not in str(missing)
