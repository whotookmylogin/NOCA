// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/NVIDIA/NOCA/internal/vm"
)

func TestProbeModelEndpointFindsModelID(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []map[string]string{{"id": "inkling-2-mini"}}})
	}))
	defer server.Close()

	result := ProbeModelEndpoint(context.Background(), "planner", RoleModel{
		Model:   "inkling-2-mini",
		BaseURL: server.URL + "/v1",
	})
	if !result.OK || !result.ModelFound {
		t.Fatalf("result = %#v", result)
	}
}

func TestPinnedServiceClientPinsTLSAndBearer(t *testing.T) {
	material, err := vm.GenerateServiceTLSMaterial("127.0.0.1", time.Now())
	if err != nil {
		t.Fatal(err)
	}
	cert, err := tls.X509KeyPair([]byte(material.ServerCertificate), []byte(material.ServerPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	token := "probe-token"
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer "+token {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		if r.URL.Path != "/health/live" {
			http.NotFound(w, r)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	server.TLS = &tls.Config{Certificates: []tls.Certificate{cert}, MinVersion: tls.VersionTLS12}
	server.StartTLS()
	defer server.Close()

	dir := t.TempDir()
	caPath := filepath.Join(dir, "ca.crt")
	tokenPath := filepath.Join(dir, "token")
	if err := os.WriteFile(caPath, []byte(material.CACertificate), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tokenPath, []byte(token), 0o600); err != nil {
		t.Fatal(err)
	}
	settings := &Settings{CACertPath: caPath, TokenPath: tokenPath}
	client, bearer, err := pinnedServiceClient(settings)
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest(http.MethodGet, server.URL+"/health/live", nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+bearer)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}

	otherMaterial, err := vm.GenerateServiceTLSMaterial("127.0.0.1", time.Now().Add(time.Hour))
	if err != nil {
		t.Fatal(err)
	}
	otherCert, err := tls.X509KeyPair([]byte(otherMaterial.ServerCertificate), []byte(otherMaterial.ServerPrivateKey))
	if err != nil {
		t.Fatal(err)
	}
	otherServer := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	otherServer.TLS = &tls.Config{Certificates: []tls.Certificate{otherCert}, MinVersion: tls.VersionTLS12}
	otherServer.StartTLS()
	defer otherServer.Close()
	badReq, err := http.NewRequest(http.MethodGet, otherServer.URL+"/health/live", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := client.Do(badReq); err == nil || !strings.Contains(err.Error(), "certificate") {
		t.Fatalf("expected TLS pin failure, got %v", err)
	}
}
