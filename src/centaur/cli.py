"""The ``centaur`` command-line entrypoint: a thin dispatcher over the factory's subcommands.

``centaur`` is the single installed console script (``[project.scripts]``). Its subcommands:

* ``centaur mcp`` runs the MCP server over stdio (see :mod:`centaur.server`).
* ``centaur configure {anthropic,openai,openrouter,gateway}`` writes the config file the server
  requires (see :mod:`centaur.configure`).

A future entrypoint (e.g. ``observe``) is a one-line addition to :data:`_COMMANDS` plus a small
handler, without reshaping the surface.

This module is deliberately thin: argument parsing + dispatch only. Each subcommand delegates to the
module that owns the behaviour, so ``server.py`` stays independently runnable.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable


def _no_arguments(_parser: argparse.ArgumentParser) -> None:
    """A subcommand that takes no arguments."""


def _run_mcp(_args: argparse.Namespace) -> None:
    """Run the MCP server over stdio (the ``centaur mcp`` subcommand)."""
    from centaur.server import main as _serve

    _serve()


def _configure_arguments(parser: argparse.ArgumentParser) -> None:
    from centaur.configure import CONFIGURE_CHOICES

    parser.add_argument("choice", choices=CONFIGURE_CHOICES, help="The model provider to use.")
    parser.add_argument("--url", help="The gateway's base URL (required for gateway only).")
    parser.add_argument(
        "--api-key-command",
        help="A command whose stdout is the provider's API key (default: its env var).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing config (the old file moves to config.toml.bak).",
    )


def _run_configure(args: argparse.Namespace) -> None:
    """Write the config file (the ``centaur configure`` subcommand)."""
    import sys

    from centaur.config import ConfigError
    from centaur.configure import configure

    try:
        code = configure(
            args.choice, url=args.url, api_key_command=args.api_key_command, force=args.force
        )
    except ConfigError as exc:
        print(f"centaur configure: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if code:
        raise SystemExit(code)


# Dispatch table: subcommand name -> (help text, add_arguments, handler). Adding a future
# subcommand (observe, ...) is a one-line entry here plus its handlers.
_COMMANDS: dict[
    str,
    tuple[str, Callable[[argparse.ArgumentParser], None], Callable[[argparse.Namespace], None]],
] = {
    "mcp": ("Run the MCP server over stdio.", _no_arguments, _run_mcp),
    "configure": (
        "Write the centaur config file for a model provider.",
        _configure_arguments,
        _run_configure,
    ),
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="centaur", description="centaur local software factory.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (help_text, add_arguments, _handler) in _COMMANDS.items():
        # allow_abbrev=False: a prefix like ``--api-key`` must never be read as
        # ``--api-key-command`` (that would write a secret into the config file).
        add_arguments(
            subparsers.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch to the selected subcommand.

    A missing or unknown subcommand makes argparse exit nonzero (via ``SystemExit``).
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _help, _add_arguments, handler = _COMMANDS[args.command]
    handler(args)


if __name__ == "__main__":
    main()
