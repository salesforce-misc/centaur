"""Java: locating the host JDK, the pom's target release, and the system-CA PKCS12 truststore."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

from centaur.sandbox._host import _system_ca_bundle
from centaur.sandbox.buildenv._paths import _require_spacefree

logger = logging.getLogger(__name__)

_TRUSTSTORE_REL = Path("truststore") / "centaur-cacerts.p12"
_TRUSTSTORE_PASSWORD = "changeit"  # conventional public literal, not a secret


def _truststore_flags(deps_root: Path) -> list[str]:
    """JVM truststore flags for the built ``__deps__`` PKCS12, or ``[]`` when it doesn't exist."""
    p12 = deps_root / _TRUSTSTORE_REL
    if not p12.is_file():
        return []
    return [
        f"-Djavax.net.ssl.trustStore={_require_spacefree(p12, 'JDK truststore')}",
        "-Djavax.net.ssl.trustStoreType=PKCS12",
        f"-Djavax.net.ssl.trustStorePassword={_TRUSTSTORE_PASSWORD}",
    ]


_JAVA_HOME_TOOL = "/usr/libexec/java_home"


def _java_home(release: int | None) -> Path | None:
    """The host JDK for ``release`` via ``java_home -v <N>`` (5s timeout), or ``None``."""
    if release is None:
        return None
    try:
        out = subprocess.run(
            [_JAVA_HOME_TOOL, "-v", str(release)],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    found = out.stdout.strip()
    if out.returncode != 0 or not found:
        return None
    path = Path(found)
    return path if path.is_dir() else None


# Root-pom Java release properties, in precedence order.
_POM_RELEASE_PROPS: tuple[str, ...] = (
    "maven.compiler.release",
    "maven.compiler.target",
    "maven.compiler.source",
)


def pom_java_release(worktree: Path) -> int | None:
    """Best-effort Java release from the root ``pom.xml`` properties (release > target > source).

    Accepts ``17`` and legacy ``1.8`` forms; a ``${...}`` reference or no pom yields ``None``.
    """
    try:
        text = (worktree / "pom.xml").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for prop in _POM_RELEASE_PROPS:
        match = re.search(rf"<{re.escape(prop)}>\s*(?:1\.)?(\d+)\s*</{re.escape(prop)}>", text)
        if match:
            return int(match.group(1))
    return None


_PEM_BLOCK = re.compile(r"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", re.DOTALL)


def ensure_jdk_truststore(deps_root: Path, java_home: Path | None) -> Path | None:
    """Build ``__deps__/truststore/centaur-cacerts.p12`` from the system CA bundle once; return it.

    Java verifies TLS against its own ``cacerts`` (it lacks private or corporate roots the system
    bundle may carry), so a PKCS12 of the system bundle is built with ``keytool``
    (``<java_home>/bin/keytool``, else on PATH) — one import per PEM block into a temp store, then
    ``os.replace``'d into place. Returns the existing file without rebuilding; delete the
    ``truststore`` dir to refresh after a bundle rotation. Public certs only.
    Best-effort: any failure returns ``None`` and leaves no file.

    Symlink-safe: ``__deps__`` is sandbox-writable, so a turn could replace the
    ``truststore`` dir or the target with a symlink and redirect this UNSANDBOXED parent write
    outside the cache. We refuse to follow a symlinked truststore dir or target and assert the final
    real path stays under ``deps_root``; a tampered path returns ``None`` without writing through
    it.
    """
    trust_dir = deps_root / _TRUSTSTORE_REL.parent
    target = deps_root / _TRUSTSTORE_REL
    # Never follow a symlinked truststore dir or target (a sandbox turn could plant one to redirect
    # this parent write outside deps_root). lstat does not follow the final component.
    if trust_dir.is_symlink() or target.is_symlink():
        logger.warning("refusing to write JDK truststore through a symlink under %s", trust_dir)
        return None
    if target.is_file():
        return target
    bundle = _system_ca_bundle()
    if bundle is None:
        return None
    keytool: str | None = None
    if java_home is not None and (java_home / "bin" / "keytool").is_file():
        keytool = str(java_home / "bin" / "keytool")
    keytool = keytool or shutil.which("keytool")
    if keytool is None:
        return None
    tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    try:
        blocks = _PEM_BLOCK.findall(bundle.read_text(encoding="utf-8", errors="replace"))
        if not blocks:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        # The dir may have been created/replaced since the lstat check above; re-verify it is not a
        # symlink and its real path is exactly <deps_root>/truststore, so the os.replace below
        # cannot land outside the cache.
        expected = deps_root.resolve() / _TRUSTSTORE_REL.parent
        if trust_dir.is_symlink() or trust_dir.resolve() != expected:
            logger.warning("refusing to write JDK truststore outside the cache: %s", trust_dir)
            return None
        tmp.unlink(missing_ok=True)
        for i, pem in enumerate(blocks):
            out = subprocess.run(
                [
                    keytool,
                    "-importcert",
                    "-noprompt",
                    "-alias",
                    f"ca-{i}",
                    "-storetype",
                    "PKCS12",
                    "-storepass",
                    _TRUSTSTORE_PASSWORD,
                    "-keystore",
                    str(tmp),
                ],
                input=pem + "\n",
                capture_output=True,
                text=True,
                timeout=30,
            )
            if out.returncode != 0:
                logger.warning("keytool failed importing CA %d: %s", i, out.stderr.strip())
                return None
        os.replace(tmp, target)
        return target
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not build the JDK truststore: %s", exc)
        return None
    finally:
        tmp.unlink(missing_ok=True)
