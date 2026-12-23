// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bytes"
	"strings"
	"testing"

	"github.com/spf13/cobra"
)

func TestHostCommandRegistersSubcommands(t *testing.T) {
	foundHost, _, err := rootCmd.Find([]string{"host"})
	if err != nil {
		t.Fatalf("Find(host) error = %v", err)
	}
	expected := []string{
		"controllers", "prepare", "check", "run", "resume", "status", "result", "events",
		"pause", "stop", "respond", "replan", "list", "lite-start", "lite-view", "lite-tools",
		"lite-request", "lite-status", "lite-terminate", "agent",
	}
	names := map[string]bool{}
	for _, command := range foundHost.Commands() {
		names[command.Name()] = true
	}
	for _, name := range expected {
		if !names[name] {
			t.Fatalf("host missing subcommand %q; have %#v", name, names)
		}
	}
	if _, _, err := foundHost.Find([]string{"controllers", "start"}); err != nil {
		t.Fatalf("controllers start missing: %v", err)
	}
}

func TestHostPrepareWarningWritesStderrOnly(t *testing.T) {
	root := t.TempDir()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("NOCA_HOST_AGENT_DIR", root)

	var stdout, stderr bytes.Buffer
	prepare := hostPrepareCmd
	prepare.SetOut(&stdout)
	prepare.SetErr(&stderr)
	prepare.SetArgs([]string{
		"--target", "source",
		"--model", "demo",
		"--base-url", "http://127.0.0.1:8080/v1",
	})
	if err := prepare.ParseFlags(prepare.Flags().Args()); err == nil {
		_ = prepare.ParseFlags([]string{
			"--target", "source",
			"--model", "demo",
			"--base-url", "http://127.0.0.1:8080/v1",
		})
	}
	_ = prepare.Flags().Parse([]string{
		"--target", "source",
		"--model", "demo",
		"--base-url", "http://127.0.0.1:8080/v1",
	})
	// Expect prepare to fail because controllers are not started; stderr should still carry the warning.
	_ = prepare.RunE(prepare, nil)
	if !strings.Contains(stderr.String(), hostUnsandboxedWarning) {
		t.Fatalf("stderr = %q", stderr.String())
	}
	if strings.Contains(stdout.String(), hostUnsandboxedWarning) {
		t.Fatalf("warning leaked to stdout: %q", stdout.String())
	}
}

func TestHostCommandsDoNotReuseConflictingPersistentFlags(t *testing.T) {
	var walk func(cmd *cobra.Command)
	walk = func(cmd *cobra.Command) {
		for _, child := range cmd.Commands() {
			if child.Name() == "stop" && cmd.Name() == "host" {
				if child.PersistentFlags().Lookup("root") != nil {
					t.Fatalf("host stop should not define its own persistent root flag")
				}
			}
			walk(child)
		}
	}
	walk(hostCmd)
}