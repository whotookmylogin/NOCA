// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// ResolveAgentBin finds the noca-agent executable.
func ResolveAgentBin(configured string) (string, error) {
	candidates := []string{
		strings.TrimSpace(configured),
		strings.TrimSpace(os.Getenv("NOCA_AGENT_BIN")),
	}
	for _, candidate := range candidates {
		if candidate == "" {
			continue
		}
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			return candidate, nil
		}
		return "", fmt.Errorf("noca-agent binary %q is not executable", candidate)
	}

	repoCandidate := filepath.FromSlash("./agent/.venv/bin/noca-agent")
	if info, err := os.Stat(repoCandidate); err == nil && !info.IsDir() {
		return repoCandidate, nil
	}
	if path, err := exec.LookPath("noca-agent"); err == nil {
		return path, nil
	}
	return "", errors.New("noca-agent not found; install with: cd agent && uv venv --python 3.12 && uv pip install -e .")
}

// RunAgent executes noca-agent with host runner configuration and API keys in the environment only.
func RunAgent(ctx context.Context, settings *Settings, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	if settings == nil {
		return errors.New("settings are required")
	}
	bin, err := ResolveAgentBin(settings.AgentBin)
	if err != nil {
		return err
	}
	argv := []string{"--config", settings.ConfigPath, "--state-dir", settings.StateDir}
	if settings.MCPRegistryFile != "" {
		argv = append(argv, "--mcp-registry", settings.MCPRegistryFile)
	}
	argv = append(argv, args...)

	cmd := exec.CommandContext(ctx, bin, argv...)
	cmd.Stdin = stdin
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	cmd.Env = append(os.Environ(), modelAPIKeyEnv("DEFAULT", settings.DefaultModel)...)
	for role, model := range settings.RoleOverrides {
		cmd.Env = append(cmd.Env, modelAPIKeyEnv(strings.ToUpper(role), model)...)
	}
	if err := cmd.Run(); err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return &AgentExitError{Code: exitErr.ExitCode(), Err: err}
		}
		return err
	}
	return nil
}

// AgentExitError preserves the child exit code from noca-agent.
type AgentExitError struct {
	Code int
	Err  error
}

func (e *AgentExitError) Error() string {
	if e == nil {
		return "noca-agent exited"
	}
	return fmt.Sprintf("noca-agent exited with status %d", e.Code)
}

func (e *AgentExitError) Unwrap() error { return e.Err }

func modelAPIKeyEnv(role string, model RoleModel) []string {
	envName := strings.TrimSpace(model.APIKeyEnv)
	if envName == "" {
		return nil
	}
	value := os.Getenv(envName)
	if value == "" {
		return nil
	}
	return []string{"NOCA_AGENT_MODELS__" + role + "__API_KEY=" + value}
}
