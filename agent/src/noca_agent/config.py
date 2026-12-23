# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit TOML/environment configuration; no discovery or network requests."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
import re
import tomllib
from typing import Annotated, Literal, Mapping
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, ValidationError
from pydantic import field_validator, model_validator

from .compatibility import ModelCompatibility, compatibility


PREFIX = "NOCA_AGENT_"
ROLES = ("default", "planner", "computer_use", "browser_use", "terminal_use", "vision")
_ROUTER_URL = "http://host.openshell.internal:8090/v1"
_ROUTER_URLS = frozenset({
    _ROUTER_URL,
    "http://127.0.0.1:8090/v1",
})
_OVERRIDE_FIELDS = ("coordinate_scale", "flat_actions", "constrained_planner_schema",
                    "repair_json_arguments", "parallel_tool_calls", "force_tool_calls", "omit_tool_patterns")


class ConfigurationError(ValueError):
    """Invalid configuration, with a message safe for CLI output."""


class SettingsModel(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


def http_url(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError:
        raise ValueError("expected a valid HTTP(S) URL and port") from None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(char.isspace() for char in value)
    ):
        raise ValueError("expected an HTTP(S) URL without credentials, query or fragment")
    return value.rstrip("/")


def nonblank_string(value: str | None) -> str | None:
    if value is not None:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
    return value


def _compatibility_override():
    # Keep existing config output and checkpoint fingerprints unchanged when unset.
    return Field(default=None, exclude_if=lambda value: value is None)


def _is_model_id(value: str) -> bool:
    # An operator may accidentally paste an endpoint or key into a model field.
    return (len(value) <= 1024
            and re.fullmatch(r"[a-z0-9][a-z0-9._+-]*(?:[/:][a-z0-9][a-z0-9._+-]*)*", value, re.I) is not None
            and not re.search(r"(?:^|[/:])(?:sk-|nvapi-|hf_|ghp_|github_pat_|AIza[\w-]{35})", value, re.I))


def _public_model_id(value: str | None) -> str | None:
    return value if value is None or _is_model_id(value) else "[redacted]"


class ModelSettings(SettingsModel):
    api: Literal["chat", "responses"] = "chat"
    model: str = Field(min_length=1)
    profile_model: str | None = None
    schema_compatibility: Literal["native", "tagged_unions"] = "native"
    base_url: str
    api_key: SecretStr | None = None
    api_key_ref: str | None = None
    api_key_file: Path | None = None
    ca_file: Path | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    context_window: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    reasoning_effort: str | None = None
    # Stream chat requests and assemble the response. Some gateways cut off a non-streamed request
    # after a few minutes, which long thinking can exceed; a streamed response stays open.
    stream: bool = False
    # Optional, per-role escape hatches for custom deployments. Unset values
    # are resolved at use time so they never follow a remapped router alias.
    coordinate_scale: Annotated[int, Field(gt=0, le=1_000_000)] | Literal["pixels"] | None = _compatibility_override()
    flat_actions: bool | None = _compatibility_override()
    constrained_planner_schema: bool | None = _compatibility_override()
    repair_json_arguments: bool | None = _compatibility_override()
    parallel_tool_calls: bool | None = _compatibility_override()
    force_tool_calls: bool | None = _compatibility_override()
    omit_tool_patterns: bool | None = _compatibility_override()

    @field_validator("coordinate_scale", mode="before")
    @classmethod
    def valid_scale(cls, value):
        if value is None or value == "pixels" or type(value) is int:
            return value
        if isinstance(value, str) and re.fullmatch(r"[0-9]{1,7}", value):
            return int(value)  # Environment overrides arrive as strings.
        raise ValueError("coordinate_scale must be an integer or pixels")

    _url = field_validator("base_url")(http_url)

    _names = field_validator("model", "profile_model", "reasoning_effort")(nonblank_string)
    _credential_ref = field_validator("api_key_ref")(nonblank_string)

    @model_validator(mode="after")
    def supported_api(self) -> ModelSettings:
        if (self.api == "responses" and self.profile_model
                and self.profile_model.startswith("anthropic:")):
            raise ValueError("Anthropic profiles do not support api=responses; use api=chat")
        return self

    @model_validator(mode="after")
    def token_budget(self) -> ModelSettings:
        if (self.context_window is not None and self.max_output_tokens is not None
                and self.context_window <= self.max_output_tokens):
            raise ValueError("context_window must exceed max_output_tokens")
        return self


class ServiceSettings(SettingsModel):
    base_host: str | None = None
    computer_use_port: int = Field(default=8000, gt=0, le=65535)
    browser_port: int = Field(default=8001, gt=0, le=65535)
    terminal_use_port: int = Field(default=8002, gt=0, le=65535)
    computer_use_url: str | None = None
    browser_url: str | None = None
    terminal_use_url: str | None = None
    ca_file: Path | None = None
    auth_header: str = "Authorization"
    auth_token: SecretStr | None = None
    auth_token_ref: str | None = None
    auth_token_file: Path | None = None

    _urls = field_validator("computer_use_url", "browser_url", "terminal_use_url")(http_url)
    _credential_ref = field_validator("auth_token_ref")(nonblank_string)

    @field_validator("base_host")
    @classmethod
    def valid_host(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parsed = urlsplit("http://" + value)
            if (not value or value.endswith(":") or any(c in value for c in "/?#@")
                    or any(c.isspace() for c in value)
                    or not parsed.hostname or parsed.port is not None):
                raise ValueError
            http_url("http://" + value)
        except ValueError:
            raise ValueError("expected a hostname or IP without scheme, port or path; bracket IPv6 addresses") from None
        return value

    @model_validator(mode="after")
    def service_urls(self) -> ServiceSettings:
        if self.base_host is not None:
            for name, scheme in (("computer_use", "https"), ("browser", "https"), ("terminal_use", "https")):
                if getattr(self, name + "_url") is None:
                    setattr(self, name + "_url", f"{scheme}://{self.base_host}:{getattr(self, name + '_port')}")
        return self

    @field_validator("auth_header")
    @classmethod
    def valid_header(cls, value: str) -> str:
        if not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", value):
            raise ValueError("invalid HTTP header name")
        return value


class ParserSettings(SettingsModel):
    enabled: bool = False
    model: str = Field(default="noca/parser", min_length=1)
    base_url: str | None = None
    api_key: SecretStr | None = None
    api_key_ref: str | None = None
    api_key_file: Path | None = None
    ca_file: Path | None = None
    timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)

    _url = field_validator("base_url")(http_url)
    _model = field_validator("model")(nonblank_string)
    _credential_ref = field_validator("api_key_ref")(nonblank_string)


class TransferSettings(SettingsModel):
    enabled: bool = True
    relay_socket: Path = Path("/sandbox/.noca/mcp/relay/socket")


class Limits(SettingsModel):
    max_steps: int = Field(default=400, gt=0)
    max_model_requests: int | None = Field(default=None, gt=0)
    max_substeps: int = Field(default=400, gt=0)
    context_compaction_tokens: int | None = Field(default=None, gt=0)
    context_compaction_fraction: float | None = Field(default=None, gt=0, lt=1)
    concurrency: int = Field(default=4, gt=0)
    request_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    # Consecutive corrections per executor tool before the step fails.
    tool_retries: int = Field(default=3, ge=0, le=20)
    # Transient provider failures retried within one prediction; 0 disables.
    model_retries: int = Field(default=4, ge=0, le=20)
    model_retry_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)

    def compaction_threshold(self, model: ModelSettings) -> int | None:
        threshold = self.context_compaction_tokens
        fraction = self.context_compaction_fraction
        if threshold is None and fraction is None:
            return None
        if model.context_window is None:
            if threshold is None:
                raise ConfigurationError("Fraction-based compaction requires context_window or an explicit token threshold")
            return threshold
        if fraction is None:
            return threshold
        usable = model.context_window - (model.max_output_tokens or 4096)
        if usable <= 0:
            if threshold is not None:
                return threshold
            raise ConfigurationError("context_window must leave room for model output")
        window_threshold = max(1, int(usable * fraction))
        return min(threshold, window_threshold) if threshold is not None else window_threshold


class SkillSettings(SettingsModel):
    # Executors see the packaged skill catalog and load skills on demand.
    enabled: bool = True


class MCPOAuthSettings(SettingsModel):
    client_id: str | None = None
    scopes: list[str] = Field(default_factory=list)
    callback_host: Literal['localhost', '127.0.0.1', '::1'] = '127.0.0.1'
    callback_port: int = Field(default=0, ge=0, le=65535)

    _client_id = field_validator("client_id")(nonblank_string)

    @field_validator("scopes")
    @classmethod
    def valid_scopes(cls, scopes):
        if any(not re.fullmatch(r'[!#-\[\]-~]+', scope) for scope in scopes):
            raise ValueError("OAuth scopes must be individual ASCII scope names")
        return scopes


class MCPRelaySettings(SettingsModel):
    socket: Path
    server: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,39}$")


class MCPServerSettings(SettingsModel):
    execution_host: Literal["auto", "host", "agent"] = "auto"
    summary: str = Field(default="MCP tools available through local search.", min_length=1, max_length=600)
    url: str | None = None
    command: str | None = None
    relay: MCPRelaySettings | None = None
    args: list[str] = Field(default_factory=list)
    cwd: Path | None = None
    authorization_ref: str | None = None
    headers_ref: dict[str, str] = Field(default_factory=dict)
    env_ref: dict[str, str] = Field(default_factory=dict)
    authorization: SecretStr | None = None  # Explicit HTTP authorization for existing registries.
    oauth: MCPOAuthSettings | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)
    env_vars: dict[str, str] = Field(default_factory=dict)
    # Explicit concise instructions per tool; full descriptions stay in the catalog.
    tool_usage: dict[str, str] = Field(default_factory=dict)

    _url = field_validator("url")(http_url)
    _nonblank = field_validator("summary", "command")(nonblank_string)
    _credential_ref = field_validator("authorization_ref")(nonblank_string)

    @model_validator(mode="after")
    def transport(self) -> MCPServerSettings:
        """Validate transport selection and its compatible configuration fields."""
        if sum(bool(value) for value in (self.url, self.command, self.relay)) != 1:
            raise ValueError("configure exactly one of url, command or relay")
        if self.relay and (self.args or self.cwd or self.authorization or self.oauth or self.headers_env or self.env_vars):
            raise ValueError("relay routes contain only public connection metadata")
        if self.url and (self.args or self.cwd or self.env_vars):
            raise ValueError("args, cwd and env_vars require a stdio command")
        if self.command and (self.authorization or self.headers_env or self.oauth):
            raise ValueError("authorization and headers_env require an HTTP URL")
        if self.oauth:
            parsed = urlsplit(self.url)
            if parsed.scheme != "https" and parsed.hostname not in ("127.0.0.1", "::1", "localhost"):
                raise ValueError("OAuth requires HTTPS or a loopback HTTP endpoint")
            if self.authorization or any(header.lower() == "authorization" for header in self.headers_env):
                raise ValueError("OAuth cannot be combined with an Authorization header")
        for name in (*self.env_vars.values(), *self.headers_env.values()):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError("environment references must name an environment variable")
        for header in self.headers_env:
            ServiceSettings.valid_header(header)
        for name in self.env_vars:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError("invalid subprocess environment variable name")
        if any(not value.strip() or len(value) > 600 for value in self.tool_usage.values()):
            raise ValueError("tool_usage must contain 1..600 characters per tool")
        return self

    @model_validator(mode="after")
    def credential_sources(self):
        """Validate references and reject conflicting or incompatible sources."""
        from .credentials import REFERENCE
        refs = [*self.headers_ref.values(), *self.env_ref.values()]
        if self.authorization_ref:
            refs.append(self.authorization_ref)
        if any(not REFERENCE.fullmatch(ref) for ref in refs):
            raise ValueError("invalid credential reference")
        if self.authorization_ref and self.authorization is not None:
            raise ValueError("conflicting authorization sources")
        headers = [name.lower() for name in (*self.headers_ref, *self.headers_env)]
        if self.authorization_ref or self.authorization is not None:
            headers.append("authorization")
        if len(headers) != len(set(headers)):
            raise ValueError("conflicting header credential sources")
        for name in self.headers_ref:
            ServiceSettings.valid_header(name)
        for name in self.env_ref:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError("invalid subprocess environment variable name")
        if set(self.headers_ref) & set(self.headers_env) or set(self.env_ref) & set(self.env_vars):
            raise ValueError("conflicting credential sources")
        if self.relay and refs:
            raise ValueError("relay routes cannot contain credential references")
        if self.command and (self.authorization_ref or self.headers_ref):
            raise ValueError("HTTP credential references require a URL")
        if self.url and self.env_ref:
            raise ValueError("environment credential references require a stdio command")
        if self.oauth and (self.authorization_ref or any(k.lower() == "authorization" for k in self.headers_ref)):
            raise ValueError("OAuth cannot be combined with an Authorization reference")
        return self


class MCPSettings(SettingsModel):
    registry_file: Path | None = None
    servers: dict[str, MCPServerSettings] = Field(default_factory=dict)
    max_results: int = Field(default=1, ge=1, le=10)
    description_limit: int = Field(default=600, ge=80, le=600)
    timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)

    @field_validator("servers")
    @classmethod
    def server_names(cls, servers):
        if any(not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name) for name in servers):
            raise ValueError("server names must use 1..40 lowercase letters, digits, underscores or hyphens")
        return servers


class Settings(SettingsModel):
    models: dict[Literal["default", "planner", "computer_use", "browser_use", "terminal_use", "vision"], ModelSettings] = Field(default_factory=dict)
    services: ServiceSettings = Field(default_factory=ServiceSettings)
    parser: ParserSettings = Field(default_factory=ParserSettings)
    limits: Limits = Field(default_factory=Limits)
    skills: SkillSettings = Field(default_factory=SkillSettings)
    transfer: TransferSettings = Field(default_factory=TransferSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)
    state_dir: Path = Field(default_factory=lambda: Path.home() / ".noca-agent")
    # Only inspection needs inactive bindings. They must not affect resumable task fingerprints.
    _inactive_overrides: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_settings(self) -> dict:
        """Return just the selected models and tool behavior, never credentials or endpoints."""
        result = {}
        for role, model in self.models.items():
            result[role] = {
                "model": _public_model_id(model.model),
                "profile_model": _public_model_id(model.profile_model),
                "overrides": model.model_dump(include=set(_OVERRIDE_FIELDS), exclude_none=True),
                "effective": asdict(self.compatibility_for(role)),
            }
            if role in self._inactive_overrides:
                result[role]["inactive_overrides_for"] = _public_model_id(self._inactive_overrides[role])
        return result

    def compatibility_for(self, role: str) -> ModelCompatibility:
        # SDK models may be supplied directly without any configured entry.
        return compatibility(self.models.get(role, self.models.get("default")))

    def model_for(self, role: str) -> ModelSettings:
        if role not in ROLES:
            raise ConfigurationError("Unknown model role")
        if role in self.models:
            return self.models[role]
        if "default" in self.models:
            return self.models["default"]
        raise ConfigurationError(f"Missing models.{role} or models.default")

    def validate_execution(self) -> None:
        for role in ROLES:
            if role != "default":
                self.model_for(role)
        for field in ("computer_use_url", "browser_url", "terminal_use_url"):
            if getattr(self.services, field) is None:
                raise ConfigurationError(f"Missing services.{field}")
        if self.parser.enabled and not self.parser.base_url:
            raise ConfigurationError("Enabled parser requires parser.base_url")
        # Read-only preflight, not a guarantee against races, quotas or runtime
        # sandbox policy. The store must handle actual filesystem failures later.
        try:
            ancestor = self.state_dir
            while not ancestor.exists() and ancestor != ancestor.parent:
                ancestor = ancestor.parent
            if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
                raise ConfigurationError("state_dir requires a writable directory or writable parent directory")
        except OSError:
            raise ConfigurationError("Cannot access state_dir or its parent directory") from None


def _apply_sandbox_models(settings: Settings, overrides: dict, env_keys: set[str]) -> None:
    """Bind manual choices to the exact upstream selected when they were saved."""
    if not isinstance(overrides, dict) or overrides.keys() - set(ROLES):
        raise ConfigurationError("Invalid sandbox model overrides")
    for role, entry in overrides.items():
        if not isinstance(entry, dict) or len(entry) < 2:
            raise ConfigurationError("Invalid sandbox model overrides")
        profile = entry.get("profile_model")
        if not isinstance(profile, str) or not re.fullmatch(r"[a-z0-9_-]+:[^\s]+", profile):
            raise ConfigurationError("Invalid sandbox model profile")
        model = settings.models.get(role)
        for name, value in entry.items():
            if name == "profile_model":
                continue
            if name == "coordinate_scale":
                valid = value == "pixels" or (type(value) is int and 1 <= value <= 1_000_000)
            else:
                valid = name in _OVERRIDE_FIELDS and type(value) is bool
            if not valid:
                raise ConfigurationError("Invalid sandbox model compatibility setting")
        if model is None or model.base_url.rstrip("/") not in _ROUTER_URLS or model.profile_model != profile:
            settings._inactive_overrides[role] = profile
            continue
        for name in _OVERRIDE_FIELDS:
            if name in entry and f"models__{role}__{name}" not in env_keys:
                setattr(model, name, entry[name])


def _model_tables(data: dict):
    models = data.get("models", {})
    if not isinstance(models, dict):
        raise ConfigurationError("Invalid models section")
    return ((role, model) for role, model in models.items() if isinstance(model, dict))


def _router_alias(model: dict) -> str | None:
    url, alias = model.get("base_url"), model.get("model")
    if isinstance(url, str) and url.rstrip("/") in _ROUTER_URLS and isinstance(alias, str):
        return alias.strip()
    return None


def load_settings(
    config_path: Path | None = None,
    *,
    state_dir: Path | None = None,
    mcp_registry_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    resolve_credentials: bool = True,
    model_profiles: Mapping[str, str] | None = None,
) -> Settings:
    """Precedence: defaults < explicit TOML < namespaced environment < CLI paths.

    Relative paths in TOML are based on the file's directory; environment/CLI
    paths are based on cwd. Role overrides are complete model entries, not an
    implicit merge with models.default. Inspection callers can leave credential
    sources unresolved; execution callers retain resolution by default.
    """
    env = os.environ if environ is None else environ
    selected = config_path or (Path(env[PREFIX + "CONFIG"]) if env.get(PREFIX + "CONFIG") else None)
    data: dict = {}
    if selected is not None:
        try:
            selected = selected.expanduser().resolve()
            with selected.open("rb") as handle:
                data = tomllib.load(handle)
        except (OSError, ValueError, RuntimeError):
            raise ConfigurationError("Cannot read configuration: expected a readable, valid TOML file") from None
        _resolve_paths(data, selected.parent)

    file_aliases = {role: _router_alias(model) for role, model in _model_tables(data)}
    env_keys = set()
    overrides = data.pop("sandbox_model_overrides", None)
    for name, value in env.items():
        if not name.startswith(PREFIX) or name == PREFIX + "CONFIG":
            continue
        key_path = name[len(PREFIX):].lower()
        env_keys.add(key_path)
        keys = key_path.split("__")
        cursor = data
        for key in keys[:-1]:
            if key not in cursor:
                cursor[key] = {}
            if not isinstance(cursor[key], dict):
                raise ConfigurationError("Environment override conflicts with a configuration section")
            cursor = cursor[key]
        cursor[keys[-1]] = value

    # A saved router profile belongs to the alias in the file. Use the final
    # alias for previews and drop stale profiles on launch when the route changes.
    if model_profiles is not None and any(not _is_model_id(alias) or not _is_model_id(profile)
                                          for alias, profile in model_profiles.items()):
        raise ConfigurationError("Invalid model identifier in router profiles")
    for role, model in _model_tables(data):
        if f"models__{role}__profile_model" in env_keys:
            continue
        alias = _router_alias(model)
        if alias is not None and model_profiles is not None:
            if alias not in model_profiles:
                raise ConfigurationError("Missing router profile for managed model")
            model["profile_model"] = model_profiles[alias]
        elif alias != file_aliases.get(role):
            model.pop("profile_model", None)
    if state_dir is not None:
        data["state_dir"] = str(state_dir)
    if mcp_registry_file is not None:
        if not isinstance(data.get("mcp", {}), dict):
            raise ConfigurationError("mcp must be a configuration section")
        data.setdefault("mcp", {})["registry_file"] = str(mcp_registry_file)
    _resolve_paths(data, Path.cwd())
    try:
        settings = Settings.model_validate(data)
    except ValidationError as error:
        # Our validator messages are static; Pydantic field messages contain schema
        # constraints. Exclude raw input/context and never stringify the exception.
        fields = ", ".join(
            f"{'.'.join(map(str, item['loc'])) or 'configuration'}: {item['msg']}"
            for item in error.errors(include_input=False, include_context=False)
        )
        raise ConfigurationError(f"Invalid configuration: {fields}") from None
    except RuntimeError:
        raise ConfigurationError("Cannot resolve home directory; configure state_dir explicitly") from None
    if overrides is not None:
        _apply_sandbox_models(settings, overrides, env_keys)
    paths = [settings.services.ca_file, settings.parser.ca_file]
    paths.extend(model.ca_file for model in settings.models.values())
    if any(path is not None and not path.is_file() for path in paths):
        raise ConfigurationError("Configured CA file must exist and be a regular file")
    if settings.state_dir.exists() and not settings.state_dir.is_dir():
        raise ConfigurationError("state_dir must be a directory")
    if settings.mcp.registry_file is not None:
        if not settings.mcp.registry_file.is_file():
            raise ConfigurationError("Configured MCP registry_file must be an existing file")
        import yaml
        try:
            with settings.mcp.registry_file.open(encoding="utf-8") as handle:
                registry = yaml.safe_load(handle)
            if not isinstance(registry, dict) or set(registry) != {"servers"}:
                raise ValueError
            registry_data = {"mcp": {"servers": registry["servers"]}}
            _resolve_paths(registry_data, settings.mcp.registry_file.parent)
            registered = MCPSettings.model_validate(registry_data["mcp"])
            settings.mcp.servers = {**registered.servers, **settings.mcp.servers}
        except (OSError, ValueError, yaml.YAMLError):
            raise ConfigurationError("Invalid MCP registry: expected valid server definitions") from None
    if not resolve_credentials:
        return settings
    from .credentials import resolve_settings
    return resolve_settings(settings)


def _resolve_paths(data: dict, base: Path) -> None:
    """Normalize configured paths while retaining links for credential inspection."""
    for key, value in data.items():
        if isinstance(value, dict) and key not in {"headers_env", "env_vars", "headers_ref", "env_ref", "tool_usage"}:
            _resolve_paths(value, base)
        elif key in {"state_dir", "ca_file", "relay_socket", "registry_file", "cwd", "api_key_file", "auth_token_file"} and isinstance(value, str):
            if not value.strip():
                raise ConfigurationError(f"{key} must not be blank")
            try:
                path = Path(value).expanduser()
                # Credential readers must inspect the original path's links.
                path = base / path
                data[key] = str(path.absolute() if key in {"registry_file", "api_key_file", "auth_token_file"} else path.resolve())
            except (OSError, ValueError, RuntimeError):
                raise ConfigurationError(f"Invalid {key} path") from None
