# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import signal
import subprocess
import shutil
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx2
from pydantic_ai import ModelRetry, Tool

from noca_agent.clients import ServiceClients
from noca_agent.config import load_settings, TransferSettings
from noca_agent.profiles import PROFILE_INSTRUCTIONS, profile_instructions, profile_tools
from noca_agent.task_command import prepare_workspace, task_command_supported
from test_config import VALID


class ProfileTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.identity = Path(temp.name).resolve()
        self.root = prepare_workspace(self.identity)
        self.addCleanup(shutil.rmtree, self.root)
        config = self.root / "config.toml"
        config.write_text(VALID)
        self.settings = load_settings(config, environ={})
        self.clients = ServiceClients(
            self.settings, transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json={}))
        )
        self.addAsyncCleanup(self.clients.aclose)
        self.tools = {f.__name__: f for f in profile_tools("terminal_use", self.clients, self.identity)}

    @unittest.skipUnless(sys.platform == "linux", "Linux write guard")
    async def test_local_files_are_distinct_from_target_files(self):
        file = self.tools["local_file"]
        await file("write", "nested/result.txt", "hello")
        self.assertEqual((await file("read", "nested/result.txt"))["content"], "hello")
        original_open = Path.open

        def ascii_default(path, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
            return original_open(path, mode, buffering, encoding or "ascii", errors, newline)

        content = "Résumé — 日本語"
        with patch.object(Path, "open", ascii_default):
            await file("write", "nested/unicode.txt", content)
            self.assertEqual((await file("read", "nested/unicode.txt"))["content"], content)
        self.assertEqual((self.root / "nested/unicode.txt").read_bytes(), content.encode("utf-8"))
        with self.assertRaises(ModelRetry):
            await file("write", "../outside", "no")

    @unittest.skipUnless(sys.platform == "linux", "Linux write guard")
    async def test_local_command_retains_exit_code_and_output(self):
        result = await self.tools["local_command"]("echo local-result")
        self.assertEqual(result["return_code"], 0)
        self.assertIn("local-result", result["stdout"])
        self.assertEqual(result["cwd"], str(self.root))

    async def test_transfer_delegates_to_authenticated_broker(self):
        from types import SimpleNamespace
        with patch("noca_agent.transfer.transfer", new_callable=AsyncMock) as send:
            send.return_value = {"state": "completed"}
            result = await self.tools["transfer_artifact"](
                SimpleNamespace(tool_call_id="call-1"), "upload", "input.bin", "input.bin"
            )
            send.assert_awaited_once_with(self.settings, self.identity, "call-1",
                                          "upload", "input.bin", "input.bin", False, None)
            self.assertEqual(result["state"], "completed")

    async def test_terminal_tools_can_omit_local_and_transfer_on_host_os(self):
        names = {f.__name__ for f in profile_tools(
            "terminal_use", self.clients, self.identity,
            include_local_tools=False, include_transfer_tools=False,
        )}
        self.assertEqual(names, {"terminal", "wait"})
        comp = {f.__name__ for f in profile_tools(
            "computer_use", self.clients, self.identity, include_transfer_tools=False,
        )}
        self.assertEqual(comp, {"computer", "computer_action", "accessibility", "wait"})
        instructions = profile_instructions("terminal_use", include_local_tools=False)
        self.assertIn("unavailable on this host", instructions)
        self.assertNotIn("Use task_command for agent-side", instructions)

    async def test_darwin_disables_local_terminal_tools_by_default(self):
        with patch("noca_agent.profiles.task_command_supported", return_value=False):
            names = {f.__name__ for f in profile_tools("terminal_use", self.clients, self.identity)}
            self.assertEqual(names, {"terminal", "transfer_artifact", "transfer_status", "wait"})

    def test_task_command_supported_is_linux_only(self):
        self.assertEqual(task_command_supported(), sys.platform == "linux" and os.uname().machine in ("x86_64", "aarch64"))

    async def test_only_explicit_profile_tools_are_exposed(self):
        self.assertEqual(
            {f.__name__ for f in profile_tools("computer_use", self.clients, self.identity)},
            {"computer", "computer_action", "accessibility", "transfer_artifact", "transfer_status", "wait"},
        )
        self.assertEqual(
            {f.__name__ for f in profile_tools("terminal_use", self.clients, self.identity)},
            {"terminal", "local_file", "task_command", "local_command", "transfer_artifact", "transfer_status", "wait"},
        )
        self.assertEqual(
            {f.__name__ for f in profile_tools("browser_use", self.clients, self.identity)},
            {"browser", "wait"},
        )
        self.assertNotIn("planner", self.tools)
        self.assertNotIn("verifier", self.tools)

    async def test_grid_instructions_and_tool_examples_are_local_to_the_computer_model(self):
        pixels = profile_tools("computer_use", self.clients, self.identity)
        self.settings.models["computer_use"] = self.settings.models["default"].model_copy(
            update={"coordinate_scale": 1})
        grid = profile_tools("computer_use", self.clients, self.identity)
        instructions = profile_instructions("computer_use", 1)
        self.assertIn("0-1 grid", instructions)
        self.assertIn("Do not convert to pixels", instructions)
        self.assertNotIn("screenshot's pixels", instructions)
        self.assertIn("screenshot's pixels", profile_instructions("computer_use"))
        self.assertEqual(profile_instructions("browser_use", 1), PROFILE_INSTRUCTIONS["browser_use"])
        for raw, scaled in zip(pixels[:2], grid[:2]):
            self.assertEqual(raw.__name__, scaled.__name__)
            self.assertEqual(Tool(raw).function_schema.json_schema, Tool(scaled).function_schema.json_schema)
        self.assertIn("screenshot pixels", Tool(pixels[0]).description)
        self.assertIn('"x":30,"y":14', Tool(pixels[1]).description)
        self.assertIn("0-1 screenshot grid", Tool(grid[0]).description)
        self.assertIn("0-1 grid", Tool(grid[1]).description)
        self.assertIn('"x":0.5,"y":0.25', Tool(grid[1]).description)

    async def test_both_command_names_use_the_same_write_guard(self):
        with patch("noca_agent.profiles.run_local_command", new_callable=AsyncMock) as run:
            for name in ("local_command", "task_command"):
                await self.tools[name]("echo hello", timeout=7)
                run.assert_awaited_with(self.identity, "echo hello", 7)
                for command, timeout in (("", 1), ("echo hello", 0), ("echo hello", 3601)):
                    with self.assertRaises(ModelRetry):
                        await self.tools[name](command, timeout)

    @unittest.skipUnless(sys.platform == "linux", "Linux write guard")
    async def test_local_command_reaps_child_after_shell_exits(self):
        # Shell completion cleans up background children before returning.
        pid_file = self.root / "child.pid"
        child = None
        try:
            result = await self.tools["local_command"]("sleep 30 & echo $! > child.pid", timeout=10)
            self.assertEqual(result["return_code"], 0)
            child = int(pid_file.read_text())
            for _ in range(50):
                state = subprocess.run(
                    ["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True
                ).stdout.strip()
                if not state:
                    break
                await asyncio.sleep(0.02)
            self.assertFalse(state, f"Child not reaped: {state}")
        finally:
            if child is None and pid_file.exists():
                child = int(pid_file.read_text())
            if child is not None:
                try:
                    os.kill(child, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    async def test_transfer_config_cannot_contain_ssh_credentials(self):
        from pydantic import ValidationError
        for field in ("host", "username", "password", "identity_file"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                TransferSettings(**{field: "secret"})
