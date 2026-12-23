// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

func TestRootCommandHasSubcommands(t *testing.T) {
	expected := []string{
		"version", "login", "logout", "status", "upgrade",
		"task", "sandbox", "router", "actions", "vm", "host", "agent-skill", "tui", "mcp",
	}
	names := make(map[string]bool)
	for _, c := range rootCmd.Commands() {
		names[c.Name()] = true
	}
	for _, name := range expected {
		if !names[name] {
			t.Errorf("root command missing subcommand %q", name)
		}
	}
}

func TestRootHelpHidesCompatibilityCommands(t *testing.T) {
	if !rootCmd.CompletionOptions.HiddenDefaultCmd {
		t.Fatal("Cobra's default completion command should be hidden")
	}
	for _, command := range []*cobra.Command{loginCmd, logoutCmd} {
		if !command.Hidden {
			t.Fatalf("%s command should be hidden", command.Name())
		}
	}

	oldOut := rootCmd.OutOrStdout()
	t.Cleanup(func() { rootCmd.SetOut(oldOut) })
	var stdout strings.Builder
	rootCmd.SetOut(&stdout)
	rootCmd.InitDefaultCompletionCmd()
	if err := rootCmd.Help(); err != nil {
		t.Fatalf("Help() error = %v", err)
	}
	help := stdout.String()
	if !strings.Contains(help, "\n  noca [command]\n") {
		t.Fatalf("root help has incorrect command name:\n%s", help)
	}
	for _, command := range []string{"completion", "login", "logout"} {
		if strings.Contains(help, "\n  "+command) {
			t.Fatalf("root help exposes hidden command %q:\n%s", command, help)
		}
	}
}

func TestMCPSubcommands(t *testing.T) {
	names := make(map[string]bool)
	for _, c := range mcpCmd.Commands() {
		names[c.Name()] = true
	}
	expected := []string{"add", "audit", "check", "list", "login", "logout", "relay", "remove"}
	if len(names) != len(expected) {
		t.Fatalf("mcp subcommands = %v, want only %v", names, expected)
	}
	for _, name := range expected {
		if !names[name] {
			t.Fatalf("mcp command missing %q", name)
		}
	}
	if err := mcpCmd.ValidateArgs([]string{"confluence", "setup"}); err == nil {
		t.Fatal("mcp command must reject obsolete server subcommands")
	}
}

func TestLegacyMCPDaemonCommandRemoved(t *testing.T) {
	for _, c := range rootCmd.Commands() {
		if c.Name() == "_mcp-confluence-serve" {
			t.Fatal("root command still exposes the bundled MCP daemon")
		}
	}
}

func TestAgentSkillSubcommands(t *testing.T) {
	expected := []string{"install", "uninstall"}
	names := make(map[string]bool)
	for _, c := range agentSkillCmd.Commands() {
		names[c.Name()] = true
	}
	for _, name := range expected {
		if !names[name] {
			t.Errorf("agent-skill command missing subcommand %q", name)
		}
	}
}

func TestTaskSubcommands(t *testing.T) {
	expected := []string{"start", "stop", "status", "logs", "view", "send"}
	names := make(map[string]bool)
	for _, c := range taskCmd.Commands() {
		names[c.Name()] = true
	}
	for _, name := range expected {
		if !names[name] {
			t.Errorf("task command missing subcommand %q", name)
		}
	}
}

func TestSandboxSubcommands(t *testing.T) {
	expected := []string{
		"create", "destroy", "edit", "list", "status",
		"info", "model", "config", "log", "tools",
	}
	names := make(map[string]bool)
	for _, c := range sandboxCmd.Commands() {
		names[c.Name()] = true
	}
	for _, name := range expected {
		if !names[name] {
			t.Errorf("sandbox command missing subcommand %q", name)
		}
	}
}

func TestVMSubcommands(t *testing.T) {
	expected := []string{"create", "add", "list", "remove", "destroy", "dashboard", "credentials", "tunnel"}
	names := make(map[string]bool)
	for _, c := range vmCmd.Commands() {
		names[c.Name()] = true
	}
	for _, name := range expected {
		if !names[name] {
			t.Errorf("vm command missing subcommand %q", name)
		}
	}
	if names["down"] {
		t.Error("vm command should not keep down as an alias")
	}
}

func TestRouterSubcommands(t *testing.T) {
	expected := []string{"start", "stop", "status", "route", "provider", "probe"}
	names := make(map[string]bool)
	for _, c := range routerCmd.Commands() {
		names[c.Name()] = true
	}
	for _, name := range expected {
		if !names[name] {
			t.Errorf("router command missing subcommand %q", name)
		}
	}
}

func TestDefaultAPIKeyEnv(t *testing.T) {
	tests := []struct {
		providerType string
		want         string
	}{
		{"nvidia", "NVIDIA_API_KEY"},
		{"nvcf", "NVCF_API_KEY"},
		{"openai", "OPENAI_API_KEY"},
		{"anthropic", "ANTHROPIC_API_KEY"},
		{"local", ""},
		{"unknown", ""},
	}

	for _, tt := range tests {
		t.Run(tt.providerType, func(t *testing.T) {
			if got := defaultAPIKeyEnv(tt.providerType); got != tt.want {
				t.Fatalf("defaultAPIKeyEnv(%q) = %q, want %q", tt.providerType, got, tt.want)
			}
		})
	}
}

func TestInitConfigReadsNOCAHome(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	oldCfgFile := cfgFile
	cfgFile = ""
	viper.Reset()
	t.Cleanup(func() { cfgFile = oldCfgFile; viper.Reset() })

	dir := filepath.Join(home, ".noca")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte("noca_services_version: 0.0.66\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	initConfig()
	if got := viper.ConfigFileUsed(); got != path {
		t.Fatalf("config file = %q, want %q", got, path)
	}
}

func TestNOCAServicesVersionEnvironmentOverridesConfig(t *testing.T) {
	oldCfgFile := cfgFile
	cfgFile = filepath.Join(t.TempDir(), "config.yaml")
	viper.Reset()
	t.Setenv("NOCA_SERVICES_VERSION", "")
	t.Cleanup(func() {
		cfgFile = oldCfgFile
		viper.Reset()
	})

	if err := os.WriteFile(cfgFile, []byte("noca_services_version: 0.0.66\n"), 0600); err != nil {
		t.Fatal(err)
	}
	initConfig()
	cmd := &cobra.Command{}
	cmd.Flags().String(serviceTagFlagName, "", "")
	if got := vmServiceVersionFromFlagOrConfig(cmd); got != "0.0.66" {
		t.Fatalf("configured service version = %q, want 0.0.66", got)
	}
	t.Setenv("NOCA_SERVICES_VERSION", "0.0.77")
	if got := vmServiceVersionFromFlagOrConfig(cmd); got != "0.0.77" {
		t.Fatalf("service version with environment override = %q, want 0.0.77", got)
	}
}

func TestInitConfigSetsServicePackageEndpointDefaults(t *testing.T) {
	oldCfgFile := cfgFile
	cfgFile = filepath.Join(t.TempDir(), "config.yaml")
	viper.Reset()
	for _, name := range []string{"SERVICE_RELEASE_API_URL", "SERVICE_PACKAGE_S3_BASE_URI", servicePackageS3URIEnv} {
		t.Setenv(name, "")
	}
	t.Cleanup(func() { cfgFile = oldCfgFile; viper.Reset() })
	initConfig()
	if got := viper.GetString("service_release_api_url"); got != defaultServiceReleaseAPIURL {
		t.Fatalf("service_release_api_url = %q, want %q", got, defaultServiceReleaseAPIURL)
	}
	if got := viper.GetString("service_package_s3_base_uri"); got != defaultServicePackageS3URI {
		t.Fatalf("service_package_s3_base_uri = %q, want %q", got, defaultServicePackageS3URI)
	}
}

func TestInitConfigReadsGitHubReleaseAndBothS3EnvironmentNames(t *testing.T) {
	for _, tc := range []struct{ name, current, legacy, expected string }{
		{"new S3 environment", "s3://new/services", "", "s3://new/services"},
		{"legacy S3 environment", "", "s3://legacy/services", "s3://legacy/services"},
		{"new name takes precedence", "s3://new/services", "s3://legacy/services", "s3://new/services"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			oldCfgFile := cfgFile
			cfgFile = filepath.Join(t.TempDir(), "config.yaml")
			viper.Reset()
			t.Cleanup(func() { cfgFile = oldCfgFile; viper.Reset() })
			t.Setenv("SERVICE_RELEASE_API_URL", "https://mirror.example/releases")
			t.Setenv("NOCA_SERVICE_PACKAGE_S3_BASE_URI", tc.current)
			t.Setenv("SERVICE_PACKAGE_S3_BASE_URI", tc.legacy)
			initConfig()
			if got := viper.GetString("service_release_api_url"); got != "https://mirror.example/releases" {
				t.Fatalf("release API = %q", got)
			}
			if got := servicePackageS3BaseURI(); got != tc.expected {
				t.Fatalf("S3 base URI = %q, want %q", got, tc.expected)
			}
		})
	}
}

func TestReadmeMentionsNOCAServicesVersionForBYOVM(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "docs", "cli", "README.md"))
	if err != nil {
		t.Fatalf("ReadFile() error = %v", err)
	}
	text := string(data)
	for _, fragment := range []string{
		"noca_services_version",
		"unset, `noca vm add` resolves the latest compatible published service release",
		"~/.noca/cache/services/",
		"starts the packaged service binaries directly",
	} {
		if !strings.Contains(text, fragment) {
			t.Fatalf("README missing %q", fragment)
		}
	}
}
