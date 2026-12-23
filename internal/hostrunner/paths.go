// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/NVIDIA/NOCA/internal/config"
)

const rootDirName = "host-agent"

// Layout is the on-disk host runner layout under ~/.noca/host-agent (or NOCA_HOST_AGENT_DIR).
type Layout struct {
	Root string
}

// DefaultRootDir returns the host runner state root.
func DefaultRootDir() string {
	if root := os.Getenv("NOCA_HOST_AGENT_DIR"); root != "" {
		return root
	}
	return filepath.Join(config.Dir(), rootDirName)
}

// NewLayout creates directories for root and returns resolved paths.
func NewLayout(root string) (*Layout, error) {
	if root == "" {
		root = DefaultRootDir()
	}
	canonical, err := CanonicalDir(root)
	if err != nil {
		return nil, err
	}
	return &Layout{Root: canonical}, nil
}

func (l *Layout) ConfigPath() string       { return filepath.Join(l.Root, "config.toml") }
func (l *Layout) SettingsPath() string     { return filepath.Join(l.Root, "settings.json") }
func (l *Layout) TokenPath() string        { return filepath.Join(l.Root, "service-auth-token") }
func (l *Layout) StateDir() string         { return filepath.Join(l.Root, "state") }
func (l *Layout) ControllersDir() string   { return filepath.Join(l.Root, "controllers") }
func (l *Layout) ControllerCAPath() string { return filepath.Join(l.ControllersDir(), "ca.crt") }
func (l *Layout) ControllerTokenPath() string {
	return filepath.Join(l.ControllersDir(), "service-auth-token")
}
func (l *Layout) ControllerStatePath() string {
	return filepath.Join(l.ControllersDir(), "state.json")
}
func (l *Layout) ControllerLogsDir() string { return filepath.Join(l.ControllersDir(), "logs") }

// CanonicalDir creates path with mode 0700 and returns EvalSymlinks(path).
func CanonicalDir(path string) (string, error) {
	if err := os.MkdirAll(path, 0o700); err != nil {
		return "", fmt.Errorf("create directory %q: %w", path, err)
	}
	if err := os.Chmod(path, 0o700); err != nil {
		return "", fmt.Errorf("protect directory %q: %w", path, err)
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", fmt.Errorf("resolve directory %q: %w", path, err)
	}
	return resolved, nil
}

// CanonicalFile returns EvalSymlinks for an existing file or its parent directory.
func CanonicalFile(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	parent := filepath.Dir(abs)
	if _, err := os.Stat(parent); err == nil {
		if parentCanon, err := CanonicalDir(parent); err == nil {
			abs = filepath.Join(parentCanon, filepath.Base(abs))
		}
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return abs, nil
	}
	return resolved, nil
}
