"""Unit tests for ``centaur.sandbox.buildenv.credentials``: host build credentials -> nono routes.

The parent parses the located host configs (``.npmrc``, ``pip.conf``, ``settings.xml``) and the
``[buildenv]`` index URLs into :class:`CredentialRoute` entries (host, path prefix, kind, value) and
credential-free config text. Routes are scoped to GET/HEAD on ``<prefix>/**`` and kept only for
hosts the turn's egress allow-list permits. Pure: no nono, no network.
"""

from __future__ import annotations

import base64
import configparser
import xml.etree.ElementTree as ET
from typing import Any

import pytest

from centaur.config import ResolvedSandboxPolicy
from centaur.sandbox.buildenv import BuildEnvError

try:
    from centaur.sandbox.buildenv import credentials
except ImportError:  # the module is not implemented yet: each test fails, collection does not
    credentials = None  # type: ignore[assignment]

CredentialRoute = Any

_NS = "http://maven.apache.org/SETTINGS/1.0.0"


def _basic(route: CredentialRoute) -> str:
    assert route.kind == "basic"
    return base64.b64decode(route.value).decode()


def _route(host: str, prefix: str = "/r", value: str = "V") -> CredentialRoute:
    return credentials.CredentialRoute(
        ecosystem="npm", host=host, path_prefix=prefix, kind="bearer", value=value
    )


# ---------------------------------------------------------------------------------------
# endpoint_rules + the route type
# ---------------------------------------------------------------------------------------


def test_endpoint_rules_are_get_and_head_under_the_prefix() -> None:
    assert credentials.endpoint_rules("/npm/group") == [
        ("GET", "/npm/group/**"),
        ("HEAD", "/npm/group/**"),
    ]
    assert credentials.endpoint_rules("") == [("GET", "/**"), ("HEAD", "/**")]


def test_route_repr_and_describe_never_show_the_value() -> None:
    route = _route("reg.example", "/npm/group", value="TOKEN-SECRET-1")
    assert "TOKEN-SECRET-1" not in repr(route)
    assert "TOKEN-SECRET-1" not in str(route)
    described = str(route.describe())
    assert "TOKEN-SECRET-1" not in described
    for part in ("reg.example", "/npm/group", "npm", "bearer"):
        assert part in described


# ---------------------------------------------------------------------------------------
# npm
# ---------------------------------------------------------------------------------------


def test_parse_npmrc_auth_token_is_a_bearer_route_on_the_registry_path() -> None:
    routes, _text = credentials.parse_npmrc("//reg.example/npm/group/:_authToken=T-SECRET\n")
    assert len(routes) == 1
    route = routes[0]
    assert (route.ecosystem, route.host, route.path_prefix) == ("npm", "reg.example", "/npm/group")
    assert route.kind == "bearer"
    assert route.value == "T-SECRET"
    assert credentials.endpoint_rules(route.path_prefix) == [
        ("GET", "/npm/group/**"),
        ("HEAD", "/npm/group/**"),
    ]


def test_parse_npmrc_auth_is_a_basic_route_with_the_value_as_given() -> None:
    b64 = base64.b64encode(b"dev:pw-SECRET").decode()
    routes, _text = credentials.parse_npmrc(f"//reg.example/npm/:_auth={b64}\n")
    assert [(r.host, r.path_prefix, r.kind, r.value) for r in routes] == [
        ("reg.example", "/npm", "basic", b64)
    ]


def test_parse_npmrc_username_and_password_is_basic_of_the_decoded_password() -> None:
    password_b64 = base64.b64encode(b"p-SECRET").decode()
    text = (
        f"//reg.example/npm/group/:username=u\n//reg.example/npm/group/:_password={password_b64}\n"
    )
    routes, _text = credentials.parse_npmrc(text)
    assert len(routes) == 1
    assert (routes[0].host, routes[0].path_prefix) == ("reg.example", "/npm/group")
    assert _basic(routes[0]) == "u:p-SECRET"


def test_parse_npmrc_registry_root_credential_covers_the_whole_host() -> None:
    routes, _text = credentials.parse_npmrc("//reg.example/:_authToken=T\n")
    assert len(routes) == 1
    assert credentials.endpoint_rules(routes[0].path_prefix) == [("GET", "/**"), ("HEAD", "/**")]


def test_parse_npmrc_drops_interpolated_and_unscoped_auth() -> None:
    text = (
        "//reg.example/npm/:_authToken=${NPM_TOKEN}\n"
        "_authToken=UNSCOPED-SECRET\n"
        "_auth=UNSCOPED-B64-SECRET\n"
    )
    routes, clean = credentials.parse_npmrc(text)
    assert list(routes) == []
    assert "UNSCOPED-SECRET" not in clean
    assert "UNSCOPED-B64-SECRET" not in clean
    assert "_authToken" not in clean


def test_parse_npmrc_output_keeps_registry_and_scope_lines_and_drops_auth() -> None:
    password_b64 = base64.b64encode(b"p-SECRET").decode()
    text = (
        "registry=https://reg.example/npm/group/\n"
        "@acme:registry=https://reg.example/npm/acme/\n"
        "//reg.example/npm/group/:_authToken=T-SECRET\n"
        "//reg.example/npm/acme/:_auth=AUTH-SECRET\n"
        "//reg.example/npm/x/:username=u\n"
        f"//reg.example/npm/x/:_password={password_b64}\n"
        "save-exact=true\n"
    )
    _routes, clean = credentials.parse_npmrc(text)
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    assert "registry=https://reg.example/npm/group/" in lines
    assert "@acme:registry=https://reg.example/npm/acme/" in lines
    assert "save-exact=true" in lines
    for secret in ("T-SECRET", "AUTH-SECRET", password_b64):
        assert secret not in clean
    for key in ("_authToken", "_auth", ":username", "_password"):
        assert key not in clean, key


def test_parse_npmrc_strips_userinfo_from_a_registry_url() -> None:
    _routes, clean = credentials.parse_npmrc("registry=https://u:URL-SECRET@reg.example/npm/\n")
    assert "URL-SECRET" not in clean
    assert "registry=https://reg.example/npm/" in clean


def test_npm_registry_credentials_stay_in_routes_and_scoped_auth_wins() -> None:
    routes, clean = credentials.parse_npmrc(
        "registry=https://user:DEFAULT@reg.example/npm/\n"
        '@corp:registry="https://user:IGNORED@reg.example/corp/"\n'
        "//reg.example/corp/:_authToken=SCOPED\n"
        "//reg.example/corp/:key=PRIVATE\nkey=PRIVATE\n; SECRET\naudit=false\ninstall-links=true\n"
    )
    assert clean.splitlines() == [
        "registry=https://reg.example/npm/",
        "@corp:registry=https://reg.example/corp/",
        "audit=false",
        "install-links=true",
    ]
    assert {r.path_prefix: r.value if r.kind == "bearer" else _basic(r) for r in routes} == {
        "/npm": "user:DEFAULT",
        "/corp": "SCOPED",
    }
    assert len(routes) == 2


# ---------------------------------------------------------------------------------------
# pip
# ---------------------------------------------------------------------------------------


def test_parse_pip_conf_index_url_userinfo_is_a_basic_route_on_the_repository_root() -> None:
    text = "[global]\nindex-url = https://u:p-SECRET@nx.example/repository/pypi-all/simple\n"
    routes, _clean = credentials.parse_pip_conf(text)
    assert len(routes) == 1
    route = routes[0]
    assert (route.ecosystem, route.host) == ("pip", "nx.example")
    assert route.path_prefix == "/repository/pypi-all"
    assert _basic(route) == "u:p-SECRET"
    # Package files on the same repository fall inside the route's GET/HEAD rule.
    package = "/repository/pypi-all/packages/ab/cd/pkg-1.0-py3-none-any.whl"
    assert package.startswith(route.path_prefix + "/")
    assert credentials.endpoint_rules(route.path_prefix)[0] == ("GET", "/repository/pypi-all/**")


def test_parse_pip_conf_trailing_slash_simple_is_also_the_repository_root() -> None:
    text = "[global]\nindex-url = https://u:p@nx.example/repository/pypi-all/simple/\n"
    routes, _clean = credentials.parse_pip_conf(text)
    assert [r.path_prefix for r in routes] == ["/repository/pypi-all"]


def test_parse_pip_conf_each_extra_index_url_gets_its_own_route() -> None:
    text = (
        "[global]\n"
        "index-url = https://nx.example/repository/pypi-all/simple\n"
        "extra-index-url =\n"
        "    https://a:A-SECRET@one.example/pypi/simple\n"
        "    https://b:B-SECRET@two.example/repo/simple\n"
    )
    routes, _clean = credentials.parse_pip_conf(text)
    got = sorted((r.host, r.path_prefix, _basic(r)) for r in routes)
    assert got == [("one.example", "/pypi", "a:A-SECRET"), ("two.example", "/repo", "b:B-SECRET")]


def test_parse_pip_conf_decodes_percent_encoded_userinfo() -> None:
    text = "[install]\nindex-url = https://u%40corp:p%3Aw%2FSECRET@nx.example/pypi/simple\n"
    routes, _clean = credentials.parse_pip_conf(text)
    assert len(routes) == 1
    assert _basic(routes[0]) == "u@corp:p:w/SECRET"


def test_parse_pip_conf_output_keeps_index_urls_without_userinfo() -> None:
    text = (
        "[global]\n"
        "index-url = https://u:p-SECRET@nx.example/repository/pypi-all/simple\n"
        "extra-index-url = https://a:A-SECRET@one.example/pypi/simple\n"
        "timeout = 30\n"
    )
    _routes, clean = credentials.parse_pip_conf(text)
    assert "SECRET" not in clean
    parser = configparser.ConfigParser()
    parser.read_string(clean)
    assert parser["global"]["index-url"].strip() == (
        "https://nx.example/repository/pypi-all/simple"
    )
    assert parser["global"]["extra-index-url"].split() == ["https://one.example/pypi/simple"]
    assert parser["global"]["timeout"].strip() == "30"


def test_parse_pip_conf_without_userinfo_yields_no_route() -> None:
    routes, _clean = credentials.parse_pip_conf("[global]\nindex-url = https://pypi.org/simple\n")
    assert list(routes) == []


def test_pip_aliases_and_find_links_preserve_private_downloads() -> None:
    routes, clean = credentials.parse_pip_conf(
        "[global]\nindex_url=https://u:ONE@reg.example/a/simple/\n"
        "extra_index_url=https://u:TWO@reg.example/b/simple/\n"
        "proxy=https://proxy:SECRET@corp.example/\n"
        "[install]\nno_index=true\nfind-links=/local/wheels\n"
        "  https://u:THREE@reg.example/wheels/simple/\n"
    )
    assert {r.path_prefix: _basic(r) for r in routes} == {
        "/a": "u:ONE",
        "/b": "u:TWO",
        "/wheels/simple": "u:THREE",
    }
    staged = configparser.RawConfigParser()
    staged.read_string(clean)
    assert dict(staged["global"]) == {
        "index-url": "https://reg.example/a/simple/",
        "extra-index-url": "https://reg.example/b/simple/",
    }
    assert staged["install"].getboolean("no-index")
    assert staged["install"]["find-links"].split() == [
        "/local/wheels",
        "https://reg.example/wheels/simple/",
    ]


@pytest.mark.parametrize(
    "setting",
    [
        "find-links = https://u:SECRET@reg.example/wheels/index.html",
        "index-url = https://reg.example/simple?token=SECRET",
        "index-url = https://user:SECRET@[broken",
        "index_url = https://u:SECRET@old.example/simple/\nindex-url = https://new.example/",
    ],
)
def test_unsafe_urls_fail_without_logging_credentials(
    setting: str, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(BuildEnvError) as error:
        credentials.parse_pip_conf(f"[global]\n{setting}\n")
    assert "SECRET" not in str(error.value) + caplog.text


# ---------------------------------------------------------------------------------------
# [buildenv] index URLs + strip_userinfo
# ---------------------------------------------------------------------------------------


def test_parse_index_urls_turns_userinfo_into_routes() -> None:
    routes = credentials.parse_index_urls(
        [
            "https://u:IDX-SECRET@nx.example/repository/pypi-all/simple",
            "https://pypi.org/simple",
        ]
    )
    assert [(r.host, r.path_prefix, _basic(r)) for r in routes] == [
        ("nx.example", "/repository/pypi-all", "u:IDX-SECRET")
    ]


def test_strip_userinfo_keeps_scheme_host_port_and_path() -> None:
    assert credentials.strip_userinfo("https://u:p@nx.example:8443/a/simple") == (
        "https://nx.example:8443/a/simple"
    )
    assert credentials.strip_userinfo("https://nx.example/a/") == "https://nx.example/a/"


# ---------------------------------------------------------------------------------------
# Maven
# ---------------------------------------------------------------------------------------

_MAVEN_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<settings xmlns="{_NS}">
  <servers>
    <server><id>mirror-1</id><username>mu</username><password>M-SECRET</password></server>
    <server><id>repo-1</id><username>ru</username><password>R-SECRET</password></server>
    <server><id>plugins-1</id><username>pu</username><password>P-SECRET</password></server>
    <server><id>orphan</id><username>ou</username><password>O-SECRET</password></server>
    <server><id>enc</id><username>eu</username><password>{{COQLCE6DU6GtcS5P=}}</password></server>
    <server><id>env</id><username>${{env.U}}</username><password>${{env.P}}</password></server>
  </servers>
  <mirrors>
    <mirror><id>mirror-1</id><mirrorOf>*</mirrorOf>
      <url>https://repo.example.com/repository/public</url></mirror>
    <mirror><id>enc</id><mirrorOf>x</mirrorOf><url>https://enc.example/m2</url></mirror>
  </mirrors>
  <profiles>
    <profile>
      <id>corp</id>
      <repositories>
        <repository><id>repo-1</id><url>https://other.example/maven2/</url></repository>
        <repository><id>env</id><url>https://env.example/m2</url></repository>
      </repositories>
      <pluginRepositories>
        <pluginRepository><id>plugins-1</id><url>https://plug.example/plugins</url>
        </pluginRepository>
      </pluginRepositories>
    </profile>
  </profiles>
</settings>
"""


def test_parse_maven_servers_matches_server_ids_to_mirror_and_repository_urls() -> None:
    routes = credentials.parse_maven_servers(ET.fromstring(_MAVEN_XML))
    got = sorted((r.ecosystem, r.host, r.path_prefix, _basic(r)) for r in routes)
    assert got == [
        ("maven", "other.example", "/maven2", "ru:R-SECRET"),
        ("maven", "plug.example", "/plugins", "pu:P-SECRET"),
        ("maven", "repo.example.com", "/repository/public", "mu:M-SECRET"),
    ]


def test_maven_shared_repository_and_plugin_repository_use_one_route() -> None:
    root = ET.fromstring(f"""<settings xmlns="{_NS}">
      <servers><server><id>central</id><username>u</username><password>pw</password>
      </server></servers>
      <profiles><profile>
        <repositories><repository><id>central</id><url>https://repo.example/group/</url>
        </repository></repositories>
        <pluginRepositories><pluginRepository><id>central</id>
          <url>https://repo.example/group</url>
        </pluginRepository></pluginRepositories>
      </profile></profiles>
    </settings>""")
    [route] = credentials.parse_maven_servers(root)
    assert (route.host, route.path_prefix, _basic(route)) == ("repo.example", "/group", "u:pw")


def test_maven_mirror_routes_deduplicate_credentials_and_preserve_paths_and_ports() -> None:
    root = ET.fromstring("""<settings><mirrors>
      <mirror><id>a</id><url>https://u:pw@repo.example/group</url></mirror>
      <mirror><id>b</id><url>https://u:pw@REPO.example:443/group/</url></mirror>
      <mirror><id>c</id><url>https://u:pw@repo.example/other/</url></mirror>
      <mirror><id>d</id><url>https://u:pw@repo.example:8443/group</url></mirror>
    </mirrors></settings>""")
    routes = credentials.parse_maven_servers(root)
    assert [(r.host, r.path_prefix) for r in routes] == [
        ("repo.example", "/group"),
        ("repo.example", "/other"),
        ("repo.example:8443", "/group"),
    ]


def test_maven_conflicting_credentials_fail_without_revealing_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = ET.fromstring("""<settings>
      <servers><server><id>a</id><username>alice</username><password>ONE</password>
      </server></servers>
      <mirrors>
        <mirror><id>a</id><url>https://repo.example/group</url></mirror>
        <mirror><id>b</id><url>https://bob:TWO@repo.example/group/</url></mirror>
      </mirrors>
    </settings>""")
    routes = credentials.parse_maven_servers(root)
    assert credentials.routes_for(routes, ResolvedSandboxPolicy(), ()) == ()
    with pytest.raises(BuildEnvError) as error:
        credentials.routes_for(routes, ResolvedSandboxPolicy(allow_all_egress=True), ())
    diagnostic = str(error.value) + caplog.text
    for secret in ("alice", "ONE", "bob", "TWO"):
        assert secret not in diagnostic
    for pair in (b"alice:ONE", b"bob:TWO"):
        assert base64.b64encode(pair).decode() not in diagnostic


def test_parse_maven_servers_drops_unmatched_encrypted_and_interpolated() -> None:
    routes = credentials.parse_maven_servers(ET.fromstring(_MAVEN_XML))
    hosts = {r.host for r in routes}
    assert "enc.example" not in hosts
    assert "env.example" not in hosts
    assert all("O-SECRET" not in base64.b64decode(r.value).decode() for r in routes)


# ---------------------------------------------------------------------------------------
# Allow-list filter
# ---------------------------------------------------------------------------------------


def test_routes_for_keeps_only_hosts_the_policy_permits() -> None:
    policy = ResolvedSandboxPolicy(egress_allow=("reg.example", "*.corp.example"))
    routes = (
        _route("reg.example"),
        _route("nexus.corp.example"),
        _route("gw.model.example"),
        _route("evil.example"),
    )
    kept = credentials.routes_for(routes, policy, ("gw.model.example",))
    assert [r.host for r in kept] == ["reg.example", "nexus.corp.example", "gw.model.example"]


def test_routes_for_with_allow_all_egress_keeps_every_route() -> None:
    policy = ResolvedSandboxPolicy(allow_all_egress=True)
    routes = (_route("reg.example"), _route("evil.example"))
    assert [r.host for r in credentials.routes_for(routes, policy, ())] == [
        "reg.example",
        "evil.example",
    ]


def test_policy_permits_exact_wildcard_derived_and_allow_all() -> None:
    policy = ResolvedSandboxPolicy(egress_allow=("pypi.org", "*.corp.example"))
    assert policy.permits("pypi.org", ())
    assert policy.permits("nexus.corp.example", ())
    assert not policy.permits("corp.example.evil.com", ())
    assert not policy.permits("files.pythonhosted.org", ())
    assert policy.permits("gw.example", ("gw.example",))
    assert ResolvedSandboxPolicy(allow_all_egress=True).permits("anything.example", ())
