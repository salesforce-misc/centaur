"""Read-only ``context_*`` tools over the clone-based context repos (runs in the sandboxed child).

A context repo is optional reference grounding: the parent shallow-clones each configured
``context_repos`` entry read-only and mounts it as an extra read root; the payload lists each as
``{"repo": <name>, "path": <checkout>}``. The harness file tools are bound to the target worktree,
so these three small tools read the context checkouts instead, each taking the repo name plus a path
relative to that repo's root. Every path is resolved (following symlinks) and must stay under that
repo's root, so ``..``, absolute and symlink escapes are refused with a ``ModelRetry`` naming the
allowed repos. The sandbox read roots remain the outer boundary.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic_ai import ModelRetry
from pydantic_ai.toolsets import FunctionToolset

_log = logging.getLogger(__name__)

# Caps that keep one tool return from flooding the context window.
_MAX_READ_LINES = 2000
_MAX_READ_BYTES = 200_000
_MAX_FIND_RESULTS = 500


def context_repo_toolset(roots: Mapping[str, Path]) -> FunctionToolset[None] | None:
    """The ``context_*`` toolset over ``roots`` (repo name -> checkout), or None when empty."""
    if not roots:
        return None
    resolved = {name: Path(path).resolve() for name, path in roots.items()}
    allowed = ", ".join(sorted(resolved))

    def _root(repo: str) -> Path:
        if repo not in resolved:
            raise ModelRetry(f"Unknown context repo {repo!r}; available repos: {allowed}")
        return resolved[repo]

    def _inside(repo: str, path: str) -> Path:
        root = _root(repo)
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            # Record the confinement denial. This is a model tool-call guard, not the security
            # boundary (the sandbox read roots are), but a denial is still worth a structured line.
            _log.warning(
                "context repo access denied: repo=%s requested_path=%s action=read outcome=denied",
                repo,
                path,
            )
            raise ModelRetry(
                f"Path {path!r} is outside context repo {repo!r}; paths must stay inside one of: "
                f"{allowed}"
            )
        return target

    def context_list_directory(repo: str, path: str = ".") -> str:
        """List the entries of a directory in a context repo (directories end with ``/``).

        Args:
            repo: The context repo name, as listed in the <context_repos> section.
            path: A directory path relative to that repo's root.
        """
        target = _inside(repo, path)
        if not target.is_dir():
            raise ModelRetry(f"{path!r} is not a directory in context repo {repo!r}")
        entries = sorted(
            f"{child.name}/" if child.is_dir() else child.name
            for child in target.iterdir()
            if child.name != ".git"
        )
        return "\n".join(entries) or "(empty directory)"

    def context_read_file(
        repo: str, path: str, offset: int = 0, limit: int = _MAX_READ_LINES
    ) -> str:
        """Read a text file from a context repo, with 1-based line numbers.

        Args:
            repo: The context repo name, as listed in the <context_repos> section.
            path: A file path relative to that repo's root.
            offset: Number of lines to skip (0-based).
            limit: Maximum number of lines to return.
        """
        target = _inside(repo, path)
        if not target.is_file():
            raise ModelRetry(f"{path!r} is not a file in context repo {repo!r}")
        # Decode the whole file, then window by line BEFORE the byte cap, so a late offset is not
        # lost to a head-of-file truncation; the byte cap then bounds the returned window alone.
        data = target.read_bytes().decode("utf-8", errors="replace")
        lines = data.splitlines()
        start = max(offset, 0)
        window = lines[start : start + max(1, min(limit, _MAX_READ_LINES))]
        rendered = "\n".join(f"{start + i + 1}\t{line}" for i, line in enumerate(window))
        if len(rendered.encode("utf-8")) > _MAX_READ_BYTES:
            rendered = rendered.encode("utf-8")[:_MAX_READ_BYTES].decode("utf-8", errors="ignore")
        return rendered

    def context_find_files(repo: str, pattern: str) -> str:
        """Find files in a context repo by glob pattern (e.g. ``**/*.md``), relative to its root.

        Args:
            repo: The context repo name, as listed in the <context_repos> section.
            pattern: A relative glob pattern.
        """
        root = _root(repo)
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ModelRetry(
                f"Pattern {pattern!r} must be relative and stay inside one of: {allowed}"
            )
        found: list[str] = []
        for match in sorted(root.glob(pattern)):
            rel = match.relative_to(root)
            if ".git" in rel.parts or not match.resolve().is_relative_to(root):
                continue
            found.append(rel.as_posix())
            if len(found) >= _MAX_FIND_RESULTS:
                break
        return "\n".join(found) or "(no matches)"

    return FunctionToolset([context_list_directory, context_read_file, context_find_files])


def context_roots(job: Mapping[str, Any]) -> dict[str, Path]:
    """The payload's ``context_repos`` entries as repo name -> checkout path (empty when absent)."""
    return {str(e["repo"]): Path(str(e["path"])) for e in job.get("context_repos") or ()}
