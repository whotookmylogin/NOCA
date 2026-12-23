# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host credential adapter and narrow runtime-file delivery.

The trusted host CLI owns the backend protocol. Secrets cross the process boundary
over stdin/stdout only; provider diagnostics and secret values never enter errors.
No host vault or credential command is made available to a managed sandbox.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

from pydantic import SecretStr

REFERENCE = re.compile(r"^ncu1:[a-f0-9]{32}:[a-z][a-z0-9_-]{0,31}:[a-f0-9]{64}:[a-f0-9]{32}$")
KEY_PREFIX = b"NCU1:"
MAX_BYTES = 1024 * 1024


def _error(code="credential_backend_unavailable"):
    from .config import ConfigurationError
    return ConfigurationError(code)


def _credential_command() -> str:
    """Keep explicit trusted overrides and reject unsafe POSIX PATH discovery."""
    override = os.environ.get("NOCA_CREDENTIAL_COMMAND")
    command = override or shutil.which("noca")
    if not command or not Path(command).is_absolute():
        raise _error()
    if override or os.name == "nt":
        return command
    try:
        selected = Path(command)
        resolved = selected.resolve(strict=True)
        trusted_owners = {0, os.getuid()}
        for entry in {selected, resolved, *selected.parents, *resolved.parents}:
            info = entry.stat()
            if (entry.lstat().st_uid not in trusted_owners or info.st_uid not in trusted_owners
                    or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
                raise _error("credential_access_denied")
        if not stat.S_ISREG(resolved.stat().st_mode):
            raise _error("credential_access_denied")
        return str(resolved)
    except (OSError, RuntimeError):
        raise _error("credential_access_denied") from None


def _call(arguments, value=None):
    """Invoke the trusted CLI without exposing secret values or provider errors."""
    command = _credential_command()
    root = os.environ.get("NOCA_CREDENTIAL_ROOT") or str(Path.home() / ".noca")
    try:
        result = subprocess.run([command, "credentials", "--root", root, *arguments],
                                input=value, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=8, check=False)
    except (OSError, subprocess.SubprocessError):
        raise _error() from None
    if result.returncode:
        codes = ("credential_missing", "credential_locked", "credential_access_denied",
                 "credential_corrupt", "credential_conflict", "credential_backend_unsupported")
        code = next((code for code in codes if code.encode() in result.stderr), None)
        raise _error(code or "credential_backend_unavailable")
    if len(result.stdout) > MAX_BYTES:
        raise _error("credential_corrupt")
    return result.stdout


def read(reference: str) -> bytes:
    """Resolve a validated credential reference to its original secret bytes."""
    if not REFERENCE.fullmatch(reference):
        raise _error("credential_corrupt")
    return _call(["read", reference, "--raw"])


def create(family: str, resource: str, value: bytes) -> str:
    """Store secret bytes through the host CLI and validate its returned reference."""
    if not value or len(value) > MAX_BYTES:
        raise _error("credential_corrupt")
    result = _call(["put", "--family", family, "--resource", resource], value)
    try:
        reference = json.loads(result)["reference"]
        if not isinstance(reference, str) or not REFERENCE.fullmatch(reference):
            raise ValueError
        return reference
    except (ValueError, KeyError, TypeError):
        raise _error("credential_corrupt") from None


def protect_key(value: bytes) -> bytes:
    import hashlib
    resource = hashlib.sha256(value).hexdigest()
    reference = create("mcp-key", resource, value)
    return KEY_PREFIX + reference.encode("ascii") + b"\n"


def retire_key(value: bytes) -> None:
    """Retire only a key whose owning cache is being removed or lost a race."""
    if value.startswith(KEY_PREFIX):
        try:
            reference = value[len(KEY_PREFIX):].strip().decode("ascii")
        except UnicodeError:
            raise _error("credential_corrupt") from None
        if not REFERENCE.fullmatch(reference):
            raise _error("credential_corrupt")
        _call(["delete", reference, "--force"])


def retire_unpublished_key(value: bytes, temporary, destination) -> None:
    """Best-effort cleanup after failure, preserving keys linked before interruption."""
    try:
        if os.path.samefile(temporary, destination):
            return
    except FileNotFoundError:
        pass
    except OSError:
        return  # Do not retire a key if its published ownership cannot be checked.
    try:
        retire_key(value)
    except Exception:
        pass  # Preserve the original failure if the backend is unavailable too.


def unprotect_key(value: bytes) -> bytes:
    """Resolve protected key markers and reject legacy raw Linux cache keys."""
    if value.startswith(KEY_PREFIX):
        try:
            return read(value[len(KEY_PREFIX):].strip().decode("ascii"))
        except UnicodeError:
            raise _error("credential_corrupt") from None
    if sys.platform == "linux":
        raise _error("credential_migration_required")
    return value


def _runtime_filesystem(descriptor: int) -> str | None:
    """Identify the opened file's Linux mount without interpreting its pathname."""
    mount_id = next((line.split()[1] for line in
                     Path(f"/proc/self/fdinfo/{descriptor}").read_text().splitlines()
                     if line.startswith("mnt_id:")), None)
    if mount_id is not None:
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            left, separator, right = line.partition(" - ")
            fields, filesystem = left.split(), right.split()
            if separator and fields and fields[0] == mount_id and filesystem:
                return filesystem[0]
    return None


def read_runtime_file(path: str | Path) -> bytes:
    """Read an owned private file, requiring a memory filesystem on Linux."""
    try:
        path = Path(os.path.realpath(path))
    except OSError:
        raise _error("credential_access_denied") from None
    try:
        for parent in (path, *path.parents):
            if parent.is_symlink():
                raise _error("credential_access_denied")
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
                    or (os.name != "nt" and info.st_uid != os.getuid())):
                raise _error("credential_access_denied")
            if sys.platform == "linux" and _runtime_filesystem(handle.fileno()) not in {"tmpfs", "ramfs"}:
                raise _error("runtime_credential_requires_memory_filesystem")
            value = handle.read(MAX_BYTES + 1)
        if not value or len(value) > MAX_BYTES:
            raise _error("credential_corrupt")
        return value
    except OSError:
        raise _error("credential_access_denied") from None


def resolve_settings(settings, *, sections=None):
    """Resolve selected sources after parsing; never serialize resolved literals."""
    if sections is None:
        sections = [*settings.models.values(), settings.parser, settings.services]
    for section in sections:
        for field in ("api_key", "auth_token"):
            reference = getattr(section, field + "_ref", None)
            file = getattr(section, field + "_file", None)
            if not reference and not file:
                continue
            if getattr(section, field, None) is not None or (reference and file):
                raise _error("credential_source_conflict")
            value = read(reference) if reference else read_runtime_file(file)
            text = _text(value)
            if "\r" in text or "\n" in text:
                raise _error("credential_invalid_header")
            setattr(section, field, SecretStr(text))
    return settings


def resolve_mcp(server):
    """Resolve MCP header and environment references without mixing sources."""
    names = [name.lower() for name in (*server.headers_ref, *server.headers_env)]
    if server.authorization_ref or server.authorization is not None:
        names.append('authorization')
    if len(names) != len(set(names)):
        raise _error("credential_source_conflict")
    headers = {}
    environment = {}
    reference = getattr(server, "authorization_ref", None)
    if reference:
        if server.authorization is not None:
            raise _error("credential_source_conflict")
        headers["Authorization"] = _text(read(reference))
    for name, ref in getattr(server, "headers_ref", {}).items():
        headers[name] = _text(read(ref))
    for name, ref in getattr(server, "env_ref", {}).items():
        environment[name] = _text(read(ref))
    if any("\r" in value or "\n" in value for value in headers.values()):
        raise _error("credential_invalid_header")
    return headers, environment


def _text(value: bytes) -> str:
    """Decode credential bytes as UTF-8 with sanitized failure reporting."""
    try:
        return value.decode("utf-8")
    except UnicodeError:
        raise _error("credential_corrupt") from None
