// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/NVIDIA/NOCA/internal/hostrunner"
	"github.com/NVIDIA/NOCA/internal/vm"
)

func TestPrepareSourceTargetWritesTransferDisabledConfig(t *testing.T) {
	root := t.TempDir()
	t.Setenv("NOCA_HOST_AGENT_DIR", root)
	layout, err := hostrunner.NewLayout(root)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(layout.ControllerCAPath()), 0o700); err != nil {
		t.Fatal(err)
	}
	material, err := vm.GenerateServiceTLSMaterial("127.0.0.1", time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(layout.ControllerCAPath(), []byte(material.CACertificate), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(layout.ControllerTokenPath(), []byte("source-token"), 0o600); err != nil {
		t.Fatal(err)
	}

	agentBin := filepath.Join(t.TempDir(), "noca-agent")
	if err := os.WriteFile(agentBin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	settings, err := hostrunner.Prepare(hostrunner.PrepareOptions{
		RootDir: root,
		Target:  "source",
		DefaultModel: hostrunner.RoleModel{
			Model:   "qwen4-35b-a3b",
			BaseURL: "http://127.0.0.1:8080/v1",
		},
		AgentBin: agentBin,
	})
	if err != nil {
		t.Fatal(err)
	}
	configBytes, err := os.ReadFile(settings.ConfigPath)
	if err != nil {
		t.Fatal(err)
	}
	configText := string(configBytes)
	if !strings.Contains(configText, "[transfer]\nenabled = false") && !strings.Contains(configText, "enabled = false") {
		t.Fatalf("config missing transfer disabled: %s", configText)
	}
	if strings.Contains(configText, "source-token") {
		t.Fatalf("config must not embed bearer token")
	}
	tokenBytes, err := os.ReadFile(layout.ControllerTokenPath())
	if err != nil {
		t.Fatal(err)
	}
	if string(tokenBytes) != "source-token" || strings.Contains(string(tokenBytes), "\n") {
		t.Fatalf("token bytes = %q", tokenBytes)
	}
}

func TestPrepareKindLocalForcesLoopback(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	root := filepath.Join(home, "host-agent")
	t.Setenv("NOCA_HOST_AGENT_DIR", root)
	vmPath := filepath.Join(home, ".noca", "vms.yaml")
	store := vm.NewFileStore(vmPath)
	now := time.Now().UTC()
	record := vm.Record{
		ID:               "studio",
		Kind:             vm.KindLocal,
		DisplayName:      "studio",
		Address:          "192.168.1.50",
		ServiceTransport: vm.ServiceTransportHTTPS,
		ServiceAuthToken: "local-token",
		Status:           vm.StatusReady,
		CreatedAt:        now,
		UpdatedAt:        now,
	}
	if err := store.Upsert(record); err != nil {
		t.Fatal(err)
	}
	material, err := vm.GenerateServiceTLSMaterial("127.0.0.1", now)
	if err != nil {
		t.Fatal(err)
	}
	caPath := vm.ServiceTLSCAPath(record.ID)
	if err := os.MkdirAll(filepath.Dir(caPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(caPath, []byte(material.CACertificate), 0o600); err != nil {
		t.Fatal(err)
	}
	agentBin := filepath.Join(t.TempDir(), "noca-agent")
	if err := os.WriteFile(agentBin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	settings, err := hostrunner.Prepare(hostrunner.PrepareOptions{
		RootDir:        root,
		Target:         "studio",
		VMRegistryPath: vmPath,
		AgentBin:       agentBin,
		DefaultModel: hostrunner.RoleModel{
			Model:   "qwen4-35b-a3b",
			BaseURL: "http://127.0.0.1:8080/v1",
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if settings.TargetHost != "127.0.0.1" {
		t.Fatalf("TargetHost = %q", settings.TargetHost)
	}
	tokenBytes, err := os.ReadFile(settings.TokenPath)
	if err != nil {
		t.Fatal(err)
	}
	if string(tokenBytes) != "local-token" {
		t.Fatalf("token = %q", tokenBytes)
	}
}

func TestPrepareUseRouterRendersRouterModels(t *testing.T) {
	root := t.TempDir()
	t.Setenv("NOCA_HOST_AGENT_DIR", root)
	home := t.TempDir()
	t.Setenv("HOME", home)
	nocaDir := filepath.Join(home, ".noca")
	if err := os.MkdirAll(nocaDir, 0o700); err != nil {
		t.Fatal(err)
	}
	routerYAML := `routes:
  "noca/general":
    provider: local
    model: qwen4-35b-a3b
    timeout: 60
  "noca/planning":
    provider: local
    model: inkling-2-mini
    timeout: 60
providers:
  local:
    type: local
    base_url: http://127.0.0.1:8080
`
	if err := os.WriteFile(filepath.Join(nocaDir, "router.yaml"), []byte(routerYAML), 0o600); err != nil {
		t.Fatal(err)
	}
	layout, err := hostrunner.NewLayout(root)
	if err != nil {
		t.Fatal(err)
	}
	material, err := vm.GenerateServiceTLSMaterial("127.0.0.1", time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(layout.ControllerCAPath()), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(layout.ControllerCAPath(), []byte(material.CACertificate), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(layout.ControllerTokenPath(), []byte("tok"), 0o600); err != nil {
		t.Fatal(err)
	}
	agentBin := filepath.Join(t.TempDir(), "noca-agent")
	if err := os.WriteFile(agentBin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	_, err = hostrunner.Prepare(hostrunner.PrepareOptions{RootDir: root, Target: "source", UseRouter: true, AgentBin: agentBin})
	if err != nil {
		t.Fatal(err)
	}
	configBytes, err := os.ReadFile(layout.ConfigPath())
	if err != nil {
		t.Fatal(err)
	}
	text := string(configBytes)
	for _, want := range []string{"noca/general", "noca/planning", "http://127.0.0.1:8090/v1", "local:qwen4-35b-a3b", "local:inkling-2-mini"} {
		if !strings.Contains(text, want) {
			t.Fatalf("config missing %q:\n%s", want, text)
		}
	}
}
