// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// ServiceProbeResult captures one controller health probe.
type ServiceProbeResult struct {
	Name    string         `json:"name"`
	URL     string         `json:"url"`
	OK      bool           `json:"ok"`
	Status  int            `json:"status,omitempty"`
	Body    string         `json:"body,omitempty"`
	Error   string         `json:"error,omitempty"`
	Ready   *bool          `json:"ready,omitempty"`
	Details map[string]any `json:"details,omitempty"`
}

// ModelProbeResult captures one model endpoint probe.
type ModelProbeResult struct {
	Role        string `json:"role"`
	BaseURL     string `json:"base_url"`
	Model       string `json:"model"`
	OK          bool   `json:"ok"`
	Status      int    `json:"status,omitempty"`
	ModelFound  bool   `json:"model_found,omitempty"`
	Error       string `json:"error,omitempty"`
	ModelsCount int    `json:"models_count,omitempty"`
}

// ProbeServices checks local controller HTTPS endpoints using pinned TLS and bearer auth.
func ProbeServices(ctx context.Context, settings *Settings) ([]ServiceProbeResult, error) {
	if settings == nil {
		return nil, fmt.Errorf("settings are required")
	}
	client, token, err := pinnedServiceClient(settings)
	if err != nil {
		return nil, err
	}
	host := strings.TrimSpace(settings.TargetHost)
	if host == "" {
		host = "127.0.0.1"
	}
	type endpoint struct {
		name string
		url  string
	}
	endpoints := []endpoint{
		{name: "computer_live", url: fmt.Sprintf("https://%s:8000/health/live", host)},
		{name: "computer_ready", url: fmt.Sprintf("https://%s:8000/health/ready", host)},
		{name: "browser", url: fmt.Sprintf("https://%s:8001/health", host)},
		{name: "terminal", url: fmt.Sprintf("https://%s:8002/health", host)},
	}
	results := make([]ServiceProbeResult, 0, len(endpoints))
	for _, ep := range endpoints {
		result := probeServiceEndpoint(ctx, client, token, ep.name, ep.url)
		if ep.name == "computer_ready" && result.OK && result.Body != "" {
			var payload map[string]any
			if err := json.Unmarshal([]byte(result.Body), &payload); err == nil {
				result.Details = payload
				if ready, ok := payload["ready"].(bool); ok {
					result.Ready = &ready
				}
			}
		}
		results = append(results, result)
	}
	return results, nil
}

func probeServiceEndpoint(ctx context.Context, client *http.Client, token, name, url string) ServiceProbeResult {
	result := ServiceProbeResult{Name: name, URL: url}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		result.Error = err.Error()
		return result
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := client.Do(req)
	if err != nil {
		result.Error = err.Error()
		return result
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	result.Status = resp.StatusCode
	result.Body = strings.TrimSpace(string(body))
	result.OK = resp.StatusCode >= 200 && resp.StatusCode < 300
	if !result.OK {
		result.Error = fmt.Sprintf("HTTP %d", resp.StatusCode)
	}
	return result
}

// ProbeModelEndpoint checks whether the configured model is reachable via GET /models.
func ProbeModelEndpoint(ctx context.Context, role string, model RoleModel) ModelProbeResult {
	result := ModelProbeResult{
		Role:    role,
		BaseURL: strings.TrimSpace(model.BaseURL),
		Model:   strings.TrimSpace(model.Model),
	}
	base := strings.TrimSuffix(result.BaseURL, "/")
	if base == "" {
		result.Error = "base_url is required"
		return result
	}
	url := base + "/models"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		result.Error = err.Error()
		return result
	}
	if env := strings.TrimSpace(model.APIKeyEnv); env != "" {
		if key := os.Getenv(env); key != "" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
	}
	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		result.Error = err.Error()
		return result
	}
	defer resp.Body.Close()
	result.Status = resp.StatusCode
	result.OK = resp.StatusCode >= 200 && resp.StatusCode < 300
	if !result.OK {
		result.Error = fmt.Sprintf("HTTP %d", resp.StatusCode)
		return result
	}
	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err := json.Unmarshal(body, &payload); err != nil {
		result.Error = "decode models response: " + err.Error()
		return result
	}
	result.ModelsCount = len(payload.Data)
	for _, item := range payload.Data {
		if item.ID == result.Model {
			result.ModelFound = true
			break
		}
	}
	return result
}

func pinnedServiceClient(settings *Settings) (*http.Client, string, error) {
	caPEM, err := os.ReadFile(settings.CACertPath)
	if err != nil {
		return nil, "", fmt.Errorf("read CA certificate: %w", err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(caPEM) {
		return nil, "", fmt.Errorf("parse CA certificate")
	}
	tokenBytes, err := os.ReadFile(settings.TokenPath)
	if err != nil {
		return nil, "", fmt.Errorf("read service auth token: %w", err)
	}
	token := strings.TrimSpace(string(tokenBytes))
	transport := &http.Transport{
		TLSClientConfig: &tls.Config{
			RootCAs:    pool,
			MinVersion: tls.VersionTLS12,
		},
	}
	return &http.Client{Transport: transport, Timeout: 20 * time.Second}, token, nil
}
