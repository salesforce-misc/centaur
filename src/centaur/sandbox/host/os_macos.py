"""The macOS OS provider: system roots, the Xcode developer dir, the CA bundle, and the JDK."""

from __future__ import annotations

from pathlib import Path

from centaur.sandbox.host.facts import HostFacts
from centaur.sandbox.host.profile import Contribution, JdkLookup

NAME = "macos"

# What a sandboxed turn needs to start Python, load system libraries via the dyld shared cache,
# verify TLS, resolve timezones and run git/coreutils. Nothing under /Users, /Library (beyond Apple)
# or keychains. /usr/share/zoneinfo is a symlink into /var/db/timezone; merge grants the resolved
# target, so following it works.
_READ_DIRS = (
    "/usr/lib",
    "/usr/libexec",
    "/usr/bin",
    "/usr/sbin",
    "/usr/share",
    "/bin",
    "/sbin",
    "/System",
    "/Library/Apple",
    "/private/var/db/dyld",
    "/var/db/dyld",
    "/private/var/select",
    "/private/etc/ssl",
    "/var/db/timezone",
)

# Default active developer dir when ``xcode-select -p`` can't be consulted.
DEFAULT_DEVELOPER_DIR = "/Library/Developer/CommandLineTools"

JAVA_HOME_TOOL = "/usr/libexec/java_home"


def detect(facts: HostFacts) -> bool:
    return facts.platform == "darwin"


def developer_dir(facts: HostFacts) -> Path | None:
    """The active Xcode/CLT developer dir, for the child ``DEVELOPER_DIR``.

    Many ``/usr/bin`` tools (``make``, ``clang``, ``cc``, ``xcrun``, ...) are one Apple
    ``libxcselect`` shim that resolves the developer dir and re-execs the real tool under it. In the
    sandbox that resolution fails and the shim pops the "install command line developer tools"
    dialog. The shim reads ``$DEVELOPER_DIR`` first, so exporting a valid one fixes every shim tool
    at once. Order: ``$DEVELOPER_DIR``, then ``xcode-select -p``, then the CLT default.
    """
    # Env and probe answers are real host paths; the default is an OS location (mapped by facts).
    candidates: list[str | Path] = []
    if env_dir := facts.env.get("DEVELOPER_DIR"):
        candidates.append(Path(env_dir))
    if selected := facts.run(("/usr/bin/xcode-select", "-p")):
        candidates.append(Path(selected))
    candidates.append(DEFAULT_DEVELOPER_DIR)
    for candidate in candidates:
        resolved = facts.resolve(candidate)
        if resolved is not None and resolved.is_dir():
            return resolved
    return None


def _java_home_lookup(facts: HostFacts) -> JdkLookup:
    def lookup(release: int) -> Path | None:
        found = facts.run((JAVA_HOME_TOOL, "-v", str(release)))
        return Path(found) if found else None

    return lookup


def contribute(facts: HostFacts) -> Contribution:
    dev = developer_dir(facts)
    return Contribution(
        read_dirs=(*_READ_DIRS, *((dev,) if dev is not None else ())),
        # The developer-tools git reads these as its system config and aborts on an unreadable one.
        read_files=("/etc/gitconfig", "/etc/gitattributes"),
        rw_files=("/dev/null",),
        # The real developer tools run before the /usr/bin shims, which would swap TMPDIR for an
        # ungranted /var/folders dir. Toolchain dirs (Homebrew git) still go first.
        path_before_system=((dev / "usr" / "bin",) if dev is not None else ()),
        env=({"DEVELOPER_DIR": str(dev)} if dev is not None else {}),
        ca_bundles=("/etc/ssl/cert.pem",),
        jdk_lookups=(_java_home_lookup(facts),),
        userland="bsd",
    )
