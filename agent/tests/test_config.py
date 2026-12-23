# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from noca_agent.config import ConfigurationError, load_settings


VALID = '''
state_dir = "state"
[models.default]
model = "test-model"
base_url = "https://model.example/v1"
api_key = "model-secret"
[services]
computer_use_url = "https://target.example:8000"
browser_url = "https://target.example:8001"
terminal_use_url = "https://target.example:8002"
auth_token = "service-secret"
'''


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = self.root / "agent.toml"
        self.config.write_text(VALID)

    def test_inspection_is_offline_and_does_not_create_state(self):
        state = self.root / "not-created"
        with patch("socket.socket", side_effect=AssertionError("network")):
            settings = load_settings(state_dir=state, environ={})
        self.assertEqual(settings.models, {})
        self.assertFalse(state.exists())
        with self.assertRaisesRegex(ConfigurationError, "Missing models"):
            settings.validate_execution()

    def test_valid_configuration_and_role_fallback(self):
        settings = load_settings(self.config, environ={})
        settings.validate_execution()
        self.assertEqual(settings.model_for("planner"), settings.models["default"])
        self.assertEqual(settings.model_for("computer_use").model, "test-model")
        self.assertEqual(settings.model_for("browser_use"), settings.models["default"])
        with self.assertRaises(ConfigurationError):
            settings.model_for("made-up")

    def test_precedence_and_relative_paths(self):
        self.config.write_text(VALID.replace('state_dir = "state"', 'state_dir = "file-state"'))
        settings = load_settings(self.config, environ={})
        self.assertEqual(settings.state_dir, self.root / "file-state")
        env = {"NOCA_AGENT_CONFIG": str(self.config),
               "NOCA_AGENT_STATE_DIR": "env-state",
               "NOCA_AGENT_MODELS__DEFAULT__MODEL": "env-model",
               "NOCA_AGENT_LIMITS__CONCURRENCY": "2"}
        settings = load_settings(environ=env)
        self.assertEqual(settings.state_dir, Path.cwd() / "env-state")
        self.assertEqual(settings.model_for("planner").model, "env-model")
        self.assertEqual(settings.limits.concurrency, 2)
        settings = load_settings(self.config, state_dir=self.root / "cli-state", environ=env)
        self.assertEqual(settings.state_dir, self.root / "cli-state")

    def test_explicit_config_file_wins_over_env_file(self):
        load_settings(self.config, environ={"NOCA_AGENT_CONFIG": "/missing.toml"}).validate_execution()

    def test_role_override_is_explicit(self):
        self.config.write_text(VALID + '\n[models.planner]\nmodel="planner"\nbase_url="https://planner.example/v1"\n')
        settings = load_settings(self.config, environ={})
        self.assertEqual(settings.model_for("planner").model, "planner")
        self.assertIsNone(settings.model_for("planner").api_key)

    def test_sandbox_overrides_follow_only_the_bound_upstream_and_role(self):
        router = "http://host.openshell.internal:8090/v1"
        upstream = "local:qwen/qwen3.6-35b-a3b"
        header = (f'sandbox_model_overrides = {{default = {{profile_model="{upstream}", '
                  'coordinate_scale="pixels", flat_actions=false, repair_json_arguments=false}}\n')
        base = VALID.replace("https://model.example/v1", router).replace(
            'model = "test-model"', f'model = "noca/general"\nprofile_model = "{upstream}"')
        base += f'\n[models.planner]\nmodel="noca/planning"\nbase_url="{router}"\nprofile_model="{upstream}"\n'
        self.config.write_text(header + base)
        settings = load_settings(self.config, environ={})
        self.assertEqual(settings.model_for("computer_use").model, "noca/general")
        self.assertIsNone(settings.compatibility_for("computer_use").coordinate_scale)
        self.assertFalse(settings.compatibility_for("computer_use").flat_actions)
        self.assertTrue(settings.compatibility_for("planner").flat_actions)
        self.assertTrue(settings.compatibility_for("planner").repair_json_arguments)
        settings = load_settings(self.config, environ={"NOCA_AGENT_MODELS__DEFAULT__COORDINATE_SCALE": "250"})
        self.assertEqual(settings.compatibility_for("computer_use").coordinate_scale, 250)

        for edited in (base.replace(upstream, "anthropic:claude-opus-5-5"),
                       base.replace(upstream, "openai:gpt-6-astra"),
                       base.replace(upstream, "openai:qwen/qwen3.6-35b-a3b"),
                       base.replace(router, "https://other.example/v1")):
            with self.subTest(edited=edited):
                self.config.write_text(edited)
                reference = load_settings(self.config, environ={})
                self.config.write_text(header + edited)
                current = load_settings(self.config, environ={})
                self.assertEqual(current.model_dump(mode="json"), reference.model_dump(mode="json"))
                self.assertEqual(current.model_settings()["default"]["inactive_overrides_for"], upstream)

    def test_sandbox_profiles_follow_the_effective_model_and_endpoint(self):
        router = "http://host.openshell.internal:8090/v1"
        qwen = "local:qwen/qwen3.6-35b-a3b"
        cloud = "anthropic:claude-opus-5-5"
        self.config.write_text(
            f'[models.default]\nmodel="noca/general"\nbase_url="{router}"\nprofile_model="{qwen}"\n'
            f'[sandbox_model_overrides.default]\nprofile_model="{qwen}"\nparallel_tool_calls=false\n')
        switch = {"NOCA_AGENT_MODELS__DEFAULT__MODEL": "noca/cloud"}
        for profiles in (None, {"noca/cloud": cloud}, {"noca/general": qwen, "noca/cloud": cloud}):
            with self.subTest(profiles=profiles):
                settings = load_settings(self.config, environ=switch, model_profiles=profiles)
                role = settings.model_settings()["default"]
                self.assertEqual(role["model"], "noca/cloud")
                self.assertEqual(role["profile_model"], cloud if profiles else None)
                self.assertEqual(role["inactive_overrides_for"], qwen)
                self.assertEqual(role["overrides"], {})
                self.assertIsNone(role["effective"]["coordinate_scale"])

        direct = {"NOCA_AGENT_MODELS__DEFAULT__BASE_URL": "https://other.example/v1"}
        role = load_settings(self.config, environ=direct, model_profiles={}).model_settings()["default"]
        self.assertIsNone(role["profile_model"])
        self.assertEqual(role["overrides"], {})
        explicit = {"NOCA_AGENT_MODELS__DEFAULT__PROFILE_MODEL": "openai:gpt-6-astra", **switch}
        settings = load_settings(self.config, environ=explicit, model_profiles={"noca/cloud": cloud})
        self.assertEqual(settings.models["default"].profile_model, "openai:gpt-6-astra")
        self.assertEqual(settings.model_settings()["default"]["overrides"], {})
        same = {"NOCA_AGENT_MODELS__DEFAULT__BASE_URL": router + "/",
                "NOCA_AGENT_MODELS__DEFAULT__MODEL": "noca/general"}
        self.assertIs(load_settings(self.config, environ=same).models["default"].parallel_tool_calls, False)

    def test_malformed_sandbox_overrides_are_rejected_without_echoing_data(self):
        for entry in ('model="secret"', 'api_key="secret"', 'coordinate_scale=0',
                      'coordinate_scale=true', 'flat_actions="false"', 'retry_flat_actions=true'):
            with self.subTest(entry=entry), self.assertRaises(ConfigurationError) as raised:
                self.config.write_text(VALID + '\n[sandbox_model_overrides.default]\n'
                                       'profile_model="local:qwen"\n' + entry + '\n')
                load_settings(self.config, environ={})
            self.assertNotIn("secret", str(raised.exception))

    def test_browser_override_and_environment_precedence(self):
        self.config.write_text(VALID + '\n[models.browser_use]\nmodel="browser"\nbase_url="https://browser-model.example/v1"\n')
        settings = load_settings(self.config, environ={})
        settings.validate_execution()
        self.assertEqual(settings.model_for("browser_use").model, "browser")
        self.assertIsNone(settings.model_for("browser_use").api_key)
        self.assertEqual(settings.model_for("planner").model, "test-model")
        settings = load_settings(self.config, environ={
            "NOCA_AGENT_MODELS__BROWSER_USE__MODEL": "browser-override",
            "NOCA_AGENT_MODELS__BROWSER_USE__API_KEY": "browser-secret",
        })
        self.assertEqual(settings.model_for("browser_use").model, "browser-override")
        self.assertNotIn("browser-secret", settings.model_dump_json())
        self.assertEqual(settings.model_for("browser_use").api_key.get_secret_value(), "browser-secret")

    def test_partial_browser_override_does_not_inherit_default(self):
        for field, value in (("MODEL", "browser"), ("BASE_URL", "https://browser-model.example")):
            with self.subTest(field=field), self.assertRaises(ConfigurationError):
                load_settings(self.config, environ={"NOCA_AGENT_MODELS__BROWSER_USE__" + field: value})

    def test_explicit_roles_without_default_and_missing_browser(self):
        roles = ("planner", "computer_use", "browser_use", "terminal_use", "vision")
        base = 'state_dir = "state"\n' + VALID[VALID.index('[services]'):]
        def config_for(names):
            return base + ''.join(f'\n[models.{role}]\nmodel="{role}"\nbase_url="https://model.example/v1"\n' for role in names)
        self.config.write_text(config_for(roles))
        load_settings(self.config, environ={}).validate_execution()
        self.config.write_text(config_for(role for role in roles if role != "browser_use"))
        with self.assertRaisesRegex(ConfigurationError, "Missing models.browser_use or models.default"):
            load_settings(self.config, environ={}).validate_execution()

    def test_task_model_request_budget(self):
        self.assertIsNone(load_settings(self.config, environ={}).limits.max_model_requests)
        self.config.write_text(VALID + '\n[limits]\nmax_model_requests=80\n')
        self.assertEqual(load_settings(self.config, environ={}).limits.max_model_requests, 80)
        settings = load_settings(self.config, environ={"NOCA_AGENT_LIMITS__MAX_MODEL_REQUESTS": "120"})
        self.assertEqual(settings.limits.max_model_requests, 120)
        for value in ("0", "-1", "1.5", "inf", "bad"):
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                load_settings(self.config, environ={"NOCA_AGENT_LIMITS__MAX_MODEL_REQUESTS": value})

    def test_redaction_in_json_and_repr(self):
        self.config.write_text(VALID + '\n[parser]\napi_key="parser-secret"\n')
        settings = load_settings(self.config, environ={})
        for output in (json.dumps(settings.model_dump(mode="json")), repr(settings)):
            for secret in ("model-secret", "service-secret", "parser-secret"):
                self.assertNotIn(secret, output)
        self.assertEqual(settings.models["default"].api_key.get_secret_value(), "model-secret")

    def test_invalid_values_do_not_echo_secrets(self):
        for key, value in {
            "LIMITS__CONCURRENCY": "secret-invalid-integer",
            "MODELS__DEFAULT__BASE_URL": "https://user:secret-password@example.com",
            "SERVICES__BROWSER_URL": "https://example.com?token=secret-query",
            "SERVICES__AUTH_HEADER": "secret-header\r\nX: bad",
        }.items():
            with self.subTest(key=key), self.assertRaises(ConfigurationError) as caught:
                load_settings(self.config, environ={"NOCA_AGENT_" + key: value})
            self.assertNotIn(value, str(caught.exception))
            self.assertNotIn("secret-", str(caught.exception))

    def test_unknown_config_and_environment_fields_fail(self):
        for text in ('typo = true\n', '[models.unknown]\nmodel="x"\nbase_url="https://example.com"\n'):
            self.config.write_text(text)
            with self.assertRaises(ConfigurationError):
                load_settings(self.config, environ={})
        with self.assertRaises(ConfigurationError):
            load_settings(environ={"NOCA_AGENT_LIMITS__TYPO": "1"})

    def test_invalid_limits_and_token_budgets(self):
        for key, value in {
            "LIMITS__MAX_STEPS": "0", "LIMITS__CONCURRENCY": "-1",
            "LIMITS__REQUEST_TIMEOUT_SECONDS": "nan",
            "MODELS__DEFAULT__MAX_OUTPUT_TOKENS": "0",
            "MODELS__DEFAULT__TEMPERATURE": "3", "MODELS__DEFAULT__MODEL": " ",
            "PARSER__TIMEOUT_SECONDS": "inf",
        }.items():
            with self.subTest(key=key), self.assertRaises(ConfigurationError):
                load_settings(self.config, environ={"NOCA_AGENT_" + key: value})

    def test_missing_service_and_parser_settings(self):
        self.config.write_text('[models.default]\nmodel="x"\nbase_url="https://example.com"\n')
        with self.assertRaisesRegex(ConfigurationError, "services.computer_use_url"):
            load_settings(self.config, environ={}).validate_execution()
        self.config.write_text(VALID)
        with self.assertRaisesRegex(ConfigurationError, "parser.base_url"):
            load_settings(self.config, environ={"NOCA_AGENT_PARSER__ENABLED": "true"}).validate_execution()

    def test_ca_paths_relative_to_file_and_environment(self):
        ca = self.root / "ca.pem"
        ca.write_text("test CA fixture")
        self.config.write_text(VALID.replace('[services]', '[services]\nca_file="ca.pem"'))
        settings = load_settings(self.config, environ={})
        self.assertEqual(settings.services.ca_file, ca)
        with self.assertRaisesRegex(ConfigurationError, "CA file"):
            load_settings(self.config, environ={"NOCA_AGENT_SERVICES__CA_FILE": "does-not-exist.pem"})

    def test_invalid_files_and_storage(self):
        for text in ('broken = [', 'services = "bad"'):
            self.config.write_text(text)
            with self.assertRaises(ConfigurationError):
                load_settings(self.config, environ={})
        with self.assertRaises(ConfigurationError):
            load_settings(self.root / "missing", environ={})
        with self.assertRaises(ConfigurationError):
            load_settings(state_dir=self.config, environ={})

    def test_invalid_paths_are_clean_errors(self):
        for value in ("", "bad\x00path"):
            with self.subTest(value=repr(value)), self.assertRaises(ConfigurationError):
                load_settings(environ={"NOCA_AGENT_STATE_DIR": value})

    def test_all_configuration_can_come_from_environment(self):
        settings = load_settings(environ={
            "NOCA_AGENT_STATE_DIR": str(self.root / "state"),
            "NOCA_AGENT_MODELS__DEFAULT__MODEL": "local-model",
            "NOCA_AGENT_MODELS__DEFAULT__BASE_URL": "http://localhost:9000/v1",
            "NOCA_AGENT_SERVICES__COMPUTER_USE_URL": "http://localhost:8000",
            "NOCA_AGENT_SERVICES__BROWSER_URL": "https://localhost:8001",
            "NOCA_AGENT_SERVICES__TERMINAL_USE_URL": "https://localhost:8002",
        })
        settings.validate_execution()
        self.assertIsNone(settings.models["default"].api_key)
        self.assertEqual(settings.model_for("vision").model, "local-model")

    def test_execution_checks_storage_without_writing(self):
        settings = load_settings(self.config, state_dir=self.config / "child", environ={})
        with self.assertRaisesRegex(ConfigurationError, "writable"):
            settings.validate_execution()
        settings = load_settings(self.config, state_dir=self.root / "new" / "child", environ={})
        with patch("os.access", return_value=False):
            with self.assertRaisesRegex(ConfigurationError, "writable"):
                settings.validate_execution()
        settings.validate_execution()
        self.assertFalse((self.root / "new").exists())

    def test_model_names_and_reasoning_are_normalized(self):
        settings = load_settings(self.config, environ={
            "NOCA_AGENT_MODELS__DEFAULT__MODEL": " model ",
            "NOCA_AGENT_MODELS__DEFAULT__REASONING_EFFORT": " high ",
            "NOCA_AGENT_PARSER__MODEL": " parser ",
        })
        self.assertEqual(settings.model_for("default").model, "model")
        self.assertEqual(settings.model_for("default").reasoning_effort, "high")
        self.assertEqual(settings.parser.model, "parser")
        for key in ("PARSER__MODEL", "MODELS__DEFAULT__REASONING_EFFORT"):
            with self.subTest(key=key), self.assertRaisesRegex(ConfigurationError, "blank"):
                load_settings(self.config, environ={"NOCA_AGENT_" + key: " "})

    def test_missing_home_is_actionable(self):
        with patch("pathlib.Path.home", side_effect=RuntimeError("unavailable")):
            with self.assertRaisesRegex(ConfigurationError, "configure state_dir"):
                load_settings(environ={})
            self.assertEqual(load_settings(state_dir=self.root, environ={}).state_dir, self.root)


if __name__ == "__main__":
    unittest.main()


class HostRunnerConfigurationTests(unittest.TestCase):
    def test_transfer_enabled_defaults_true_and_can_disable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text(VALID + "\n[transfer]\nenabled = false\n")
            settings = load_settings(path, environ={})
            self.assertFalse(settings.transfer.enabled)
            path.write_text(VALID)
            settings = load_settings(path, environ={})
            self.assertTrue(settings.transfer.enabled)

    def test_router_alias_recognizes_loopback_router_url(self):
        from noca_agent.config import _router_alias
        alias = _router_alias({"base_url": "http://127.0.0.1:8090/v1", "model": "noca/general"})
        self.assertEqual(alias, "noca/general")


class ReviewConfigurationTests(unittest.TestCase):
    def test_optional_model_parameters_and_explicit_token_limits(self):
        from noca_agent.config import ModelSettings
        from pydantic import ValidationError
        values = dict(model="m", base_url="https://example.com/v1")
        model = ModelSettings(**values)
        for field in ("max_output_tokens", "context_window", "temperature"):
            self.assertIsNone(getattr(model, field))
            self.assertNotIn(field, model.model_dump(exclude_none=True))
        self.assertEqual(ModelSettings(**values, max_output_tokens=1024).max_output_tokens, 1024)
        self.assertEqual(ModelSettings(**values, context_window=4096).context_window, 4096)
        self.assertEqual(ModelSettings(**values, temperature=0).temperature, 0)
        with self.assertRaises(ValidationError):
            ModelSettings(**values, max_output_tokens=4096, context_window=4096)

    def test_profile_model_is_optional_and_loads_for_router_aliases(self):
        from noca_agent.config import ModelSettings
        from pydantic import ValidationError
        values = dict(model="noca/general", base_url="https://example.com/v1")
        self.assertIsNone(ModelSettings(**values).profile_model)
        with self.assertRaises(ValidationError):
            ModelSettings(**values, profile_model="   ")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text(VALID.replace('[models.default]',
                            '[models.default]\nprofile_model = "gpt-5.6-sol"'))
            settings = load_settings(path, environ={})
            self.assertEqual(settings.model_for("terminal_use").profile_model, "gpt-5.6-sol")
            settings = load_settings(path, environ={
                "NOCA_AGENT_MODELS__DEFAULT__PROFILE_MODEL": "gpt-4.1"})
            self.assertEqual(settings.model_for("terminal_use").profile_model, "gpt-4.1")

    def test_schema_compatibility_is_explicit_and_scoped_to_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(VALID)
            self.assertEqual(load_settings(config, environ={}).model_for("planner").schema_compatibility, "native")
            config.write_text(VALID + '\n[models.computer_use]\nmodel="computer-model"\n'
                              'base_url="https://computer-model.example/v1"\nschema_compatibility="tagged_unions"\n')
            settings = load_settings(config, environ={})
            self.assertEqual(settings.model_for("computer_use").schema_compatibility, "tagged_unions")
            self.assertEqual(settings.model_for("planner").schema_compatibility, "native")
            settings = load_settings(config, environ={
                "NOCA_AGENT_MODELS__COMPUTER_USE__SCHEMA_COMPATIBILITY": "native"})
            self.assertEqual(settings.model_for("computer_use").schema_compatibility, "native")
            with self.assertRaises(ConfigurationError):
                load_settings(config, environ={
                    "NOCA_AGENT_MODELS__COMPUTER_USE__SCHEMA_COMPATIBILITY": "universal"})

    def test_runtime_service_host_and_explicit_url_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text('[services]\nbase_host="saved.example"\nbrowser_port=9001\n')
            services = load_settings(path, environ={
                "NOCA_AGENT_SERVICES__BASE_HOST": "runtime.example",
                "NOCA_AGENT_SERVICES__TERMINAL_USE_URL": "https://other.example/terminal",
            }).services
            self.assertEqual(services.computer_use_url, "https://runtime.example:8000")
            self.assertEqual(services.browser_url, "https://runtime.example:9001")
            self.assertEqual(services.terminal_use_url, "https://other.example/terminal")

    def test_service_host_and_port_validation(self):
        from noca_agent.config import ServiceSettings
        from pydantic import ValidationError
        for host in ("https://target", "target:8000", "target:", "user@target", "target/path", "", "host name"):
            with self.subTest(host=host), self.assertRaises(ValidationError):
                ServiceSettings(base_host=host)
        self.assertEqual(ServiceSettings(base_host="[::1]").browser_url, "https://[::1]:8001")
        for port in (0, 65536):
            with self.assertRaises(ValidationError):
                ServiceSettings(base_host="target", browser_port=port)
        self.assertIsNone(ServiceSettings().browser_url)
