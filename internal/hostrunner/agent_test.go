// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/NVIDIA/NOCA/internal/hostrunner"
)

func TestRunAgentPassesConfigAndEnvAPIKeys(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "fake-agent.sh")
	logPath := filepath.Join(dir, "env.log")
	body := `#!/bin/sh
echo "$@" >> '` + logPath + `'
env | sort >> '` + logPath + `'
exit 0
`
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("DEFAULT_KEY", "default-secret")
	t.Setenv("PLANNER_KEY", "planner-secret")
	stream := true
	settings := &hostrunner.Settings{
		ConfigPath: filepath.Join(dir, "config.toml"),
		StateDir:   filepath.Join(dir, "state"),
		AgentBin:   script,
		DefaultModel: hostrunner.RoleModel{
			Model: "m", BaseURL: "http://127.0.0.1:8080/v1", APIKeyEnv: "DEFAULT_KEY", Stream: &stream,
		},
		RoleOverrides: map[string]hostrunner.RoleModel{
			"planner": {Model: "p", BaseURL: "http://127.0.0.1:8081/v1", APIKeyEnv: "PLANNER_KEY", Stream: &stream},
		},
	}
	if err := hostrunner.RunAgent(context.Background(), settings, []string{"run", "--task-id", "demo", "--query", "hi", "--mode", "sequential"}, nil, os.Stdout, os.Stderr); err != nil {
		t.Fatal(err)
	}
	logBytes, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	logText := string(logBytes)
	if !strings.Contains(logText, "--config "+settings.ConfigPath) {
		t.Fatalf("missing --config in log: %s", logText)
	}
	if strings.Index(logText, "--config") > strings.Index(logText, " run ") {
		t.Fatalf("--config should precede subcommand args: %s", logText)
	}
	for _, want := range []string{"NOCA_AGENT_MODELS__DEFAULT__API_KEY=default-secret", "NOCA_AGENT_MODELS__PLANNER__API_KEY=planner-secret"} {
		if !strings.Contains(logText, want) {
			t.Fatalf("missing env %q in %s", want, logText)
		}
	}
	configContents, err := os.ReadFile(settings.ConfigPath)
	if err == nil && strings.Contains(string(configContents), "default-secret") {
		t.Fatal("secret leaked into config")
	}
}
