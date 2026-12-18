"""Java: the pom's target release and the PKCS12 truststore (system roots plus intercept CA).

Locating a JDK for a release is host-specific, so it lives with the host providers
(:meth:`centaur.sandbox.host.HostProfile.find_jdk`).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

from centaur.sandbox.buildenv._paths import _require_spacefree

logger = logging.getLogger(__name__)

_TRUSTSTORE_NAME = "centaur-cacerts.p12"
_TRUSTSTORE_PASSWORD = "changeit"  # conventional public literal, not a secret


def _truststore_flags(p12: Path | None) -> list[str]:
    """JVM truststore flags for the built PKCS12 ``p12``, or ``[]`` when there is none."""
    if p12 is None:
        return []
    return [
        f"-Djavax.net.ssl.trustStore={_require_spacefree(p12, 'JDK truststore')}",
        "-Djavax.net.ssl.trustStoreType=PKCS12",
        f"-Djavax.net.ssl.trustStorePassword={_TRUSTSTORE_PASSWORD}",
    ]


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


def ensure_jdk_truststore(trust_dir: Path, java_home: Path | None, bundle: Path) -> Path | None:
    """Build ``trust_dir/centaur-cacerts.p12`` from the CA ``bundle`` once; return it.

    Java verifies TLS against its own ``cacerts``, which lacks nono's intercept CA and any private
    or corporate roots, so a PKCS12 of ``bundle`` (the system roots plus the current intercept CA)
    is built with ``keytool`` (``<java_home>/bin/keytool``, else on PATH): one import per PEM block
    into a temp store, then ``os.replace``'d into place. ``trust_dir`` is parent-owned, granted
    READ to turns and keyed by the intercept CA's fingerprint, so a new CA gets a new store.

    An existing store is reused only when it is a regular file owned by this uid; anything else
    (a symlink, a FIFO, another user's file) is unlinked and rebuilt, never written through.
    Public certs only. Best-effort: any failure returns ``None`` and leaves no file.
    """
    target = trust_dir / _TRUSTSTORE_NAME
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("could not inspect the JDK truststore: %s", exc)
        return None
    else:
        if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
            return target
        logger.warning("rebuilding the JDK truststore %s: not a regular file owned by us", target)
        try:
            target.unlink()
        except OSError as exc:
            logger.warning("could not remove the JDK truststore: %s", exc)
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
