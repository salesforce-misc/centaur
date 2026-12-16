"""Shared test fixtures.

An autouse fixture gives every test a throwaway host git identity, so the suite never depends on
(or signs with) the developer's or CI runner's own git config. The rest is shared by the build-env
tests (``test_buildenv*.py``) and ``test_sandbox_runner.py``: a fake nono proxy, the host Maven
``settings.xml``, a Maven worktree built from a pom template, and the ``__deps__``/scratch/settings
helpers. Tests read these through the fixtures, never by importing this module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from centaur.config import LLMConfig, ServerSettings, Settings

_PROXY_URL = "http://nono@127.0.0.1:1234"
_PROXY_TOKEN = "tok-SECRET-proxy"
_HOST_PASSWORD = "hunter2-SECRET-artifacts"
_SETTINGS_NS = "http://maven.apache.org/SETTINGS/1.0.0"

_HOST_SETTINGS_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<settings xmlns="{_SETTINGS_NS}"
          xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
          xsi:schemaLocation="{_SETTINGS_NS} https://maven.apache.org/xsd/settings-1.0.0.xsd">
  <localRepository>/home/dev/.m2/custom-repo</localRepository>
  <offline>false</offline>
  <proxies>
    <proxy>
      <id>corp</id>
      <active>true</active>
      <protocol>https</protocol>
      <host>corp-proxy.example</host>
      <port>8080</port>
    </proxy>
  </proxies>
  <servers>
    <server>
      <id>artifacts</id>
      <username>dev</username>
      <password>{_HOST_PASSWORD}</password>
    </server>
  </servers>
  <mirrors>
    <mirror>
      <id>artifacts-mirror</id>
      <mirrorOf>*</mirrorOf>
      <url>https://repo.example.com/repository/public</url>
    </mirror>
  </mirrors>
  <profiles>
    <profile>
      <id>corp</id>
    </profile>
  </profiles>
  <activeProfiles>
    <activeProfile>corp</activeProfile>
  </activeProfiles>
</settings>
"""

_POM_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.example</groupId>
  <artifactId>svc</artifactId>
  <version>1.0</version>
  <properties>
{props}
  </properties>
</project>
"""


class _FakeProxy:
    """A stand-in for nono's ``ProxyHandle``: routing vars plus the secret ``NONO_PROXY_TOKEN``."""

    def __init__(self, url: str = _PROXY_URL, token: str = _PROXY_TOKEN) -> None:
        self._url = url
        self._token = token

    def sandbox_env(self) -> list[tuple[str, str]]:
        return [("HTTPS_PROXY", self._url), ("NONO_PROXY_TOKEN", self._token)]

    def env_vars(self) -> dict[str, str]:
        return {"HTTPS_PROXY": self._url, "HTTP_PROXY": self._url, "NONO_PROXY_TOKEN": self._token}

    def credential_env_vars(self) -> dict[str, str]:
        """No reverse-proxy routes (nono returns ``{<PREFIX>_BASE_URL: url}`` per route)."""
        return {}

    def shutdown(self) -> None:
        pass


@dataclass(frozen=True)
class FakeProxyFactory:
    """Builds fake proxies; ``url``/``token`` are the defaults a bare ``fake_proxy()`` uses."""

    url: str = _PROXY_URL
    token: str = _PROXY_TOKEN

    def __call__(self, *, url: str | None = None, token: str | None = None) -> _FakeProxy:
        return _FakeProxy(url=url or self.url, token=token or self.token)


@dataclass(frozen=True)
class HostMavenSettings:
    """The host ``~/.m2/settings.xml`` content (plaintext server password) and that password."""

    xml: str = _HOST_SETTINGS_XML
    password: str = _HOST_PASSWORD
    namespace: str = _SETTINGS_NS

    def write(self, home: Path) -> Path:
        """Write the settings under ``<home>/.m2/settings.xml`` and return its path."""
        (home / ".m2").mkdir(parents=True, exist_ok=True)
        path = home / ".m2" / "settings.xml"
        path.write_text(self.xml)
        return path


@pytest.fixture(autouse=True)
def _hermetic_git(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test-owned global git config: an identity, and no commit signing.

    Parent-side commits take the author from the host's global git config, as they should in real
    use. A test must not depend on the machine's config (a fresh CI runner has no identity), nor
    sign with the developer's key. Tests that need a specific identity set their own
    ``GIT_CONFIG_GLOBAL`` on top of this.
    """
    gitconfig = tmp_path_factory.mktemp("git-home") / "gitconfig"
    gitconfig.write_text(
        "[user]\n\tname = Test User\n\temail = test@example.com\n"
        "[commit]\n\tgpgsign = false\n[tag]\n\tgpgsign = false\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def fake_proxy() -> FakeProxyFactory:
    """A factory for fake nono proxies (``fake_proxy()``); exposes the default url/token."""
    return FakeProxyFactory()


@pytest.fixture
def host_settings() -> HostMavenSettings:
    return HostMavenSettings()


@pytest.fixture
def write_pom() -> Callable[[Path, str], Path]:
    """Write a root ``pom.xml`` with the given ``<properties>`` body into a dir; return the dir."""

    def _write(directory: Path, props: str) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "pom.xml").write_text(_POM_TEMPLATE.format(props=props))
        return directory

    return _write


@pytest.fixture
def maven_worktree(tmp_path: Path, write_pom: Callable[[Path, str], Path]) -> Path:
    """A worktree with a root ``pom.xml`` (so it is a Maven build) and no Java release props."""
    return write_pom(tmp_path / "wt", "    <x>1</x>")


@pytest.fixture
def deps_root(tmp_path: Path) -> Path:
    deps = (tmp_path / "state" / "__deps__").resolve()
    deps.mkdir(parents=True, exist_ok=True)
    return deps


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    path = (tmp_path / "scratch").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def build_settings(tmp_path: Path) -> Settings:
    server = ServerSettings(llm=LLMConfig(), state_dir=str(tmp_path / "state"))
    return Settings(path=tmp_path / "config.toml", server=server)
