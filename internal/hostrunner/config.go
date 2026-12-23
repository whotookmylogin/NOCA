// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner

import (
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/NVIDIA/NOCA/internal/config"
	"github.com/NVIDIA/NOCA/internal/router"
	"github.com/NVIDIA/NOCA/internal/vm"
)

const (
	settingsVersion = 1
	routerBaseURL   = "http://127.0.0.1:8090/v1"
)

// RoleModel describes one model endpoint for config generation.
type RoleModel struct {
	Model        string `json:"model"`
	BaseURL      string `json:"base_url"`
	API          string `json:"api,omitempty"`
	ProfileModel string `json:"profile_model,omitempty"`
	APIKeyEnv    string `json:"api_key_env,omitempty"`
	Stream       *bool  `json:"stream,omitempty"`
}

// PrepareOptions controls host runner configuration generation.
type PrepareOptions struct {
	RootDir           string
	Target            string
	DefaultModel      RoleModel
	RoleOverrides     map[string]RoleModel
	UseRouter         bool
	MCPRegistryFile   string
	AgentBin          string
	RequestTimeoutSec float64
	// VMRegistryPath overrides ~/.noca/vms.yaml (used by unit tests).
	VMRegistryPath string
}

// Settings is persisted non-secret host runner metadata.
type Settings struct {
	Version         int                  `json:"version"`
	TargetKind      string               `json:"target_kind"`
	TargetName      string               `json:"target_name"`
	TargetHost      string               `json:"target_host"`
	CACertPath      string               `json:"ca_cert_path"`
	TokenPath       string               `json:"token_path"`
	ConfigPath      string               `json:"config_path"`
	StateDir        string               `json:"state_dir"`
	AgentBin        string               `json:"agent_bin,omitempty"`
	UseRouter       bool                 `json:"use_router,omitempty"`
	DefaultModel    RoleModel            `json:"default_model"`
	RoleOverrides   map[string]RoleModel `json:"role_overrides,omitempty"`
	MCPRegistryFile string               `json:"mcp_registry_file,omitempty"`
}

type targetResolution struct {
	kind      string
	name      string
	host      string
	caPath    string
	tokenPath string
}

// LoadSettings reads persisted host runner metadata from rootDir.
func LoadSettings(rootDir string) (*Settings, error) {
	layout, err := NewLayout(rootDir)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(layout.SettingsPath())
	if err != nil {
		return nil, fmt.Errorf("read settings: %w", err)
	}
	var settings Settings
	if err := json.Unmarshal(data, &settings); err != nil {
		return nil, fmt.Errorf("decode settings: %w", err)
	}
	if settings.Version == 0 {
		settings.Version = settingsVersion
	}
	return &settings, nil
}

// Prepare resolves the controller target, model endpoints, and writes config.toml and settings.json.
func Prepare(opts PrepareOptions) (*Settings, error) {
	layout, err := NewLayout(opts.RootDir)
	if err != nil {
		return nil, err
	}
	stateDir, err := CanonicalDir(layout.StateDir())
	if err != nil {
		return nil, err
	}

	target, err := resolveTarget(layout, strings.TrimSpace(opts.Target), opts.VMRegistryPath)
	if err != nil {
		return nil, err
	}

	defaultModel, roleOverrides, err := resolveModels(opts)
	if err != nil {
		return nil, err
	}

	agentBin, err := ResolveAgentBin(opts.AgentBin)
	if err != nil {
		return nil, err
	}

	caFile, err := CanonicalFile(target.caPath)
	if err != nil {
		return nil, err
	}
	tokenFile, err := CanonicalFile(target.tokenPath)
	if err != nil {
		return nil, err
	}

	requestTimeout := opts.RequestTimeoutSec
	if requestTimeout <= 0 {
		requestTimeout = 120
	}

	configBody := renderConfigTOML(configRenderInput{
		stateDir:          stateDir,
		targetHost:        target.host,
		caFile:            caFile,
		tokenFile:         tokenFile,
		defaultModel:      defaultModel,
		roleOverrides:     roleOverrides,
		mcpRegistryFile:   opts.MCPRegistryFile,
		requestTimeoutSec: requestTimeout,
	})
	if err := writePrivateFile(layout.ConfigPath(), []byte(configBody)); err != nil {
		return nil, fmt.Errorf("write config: %w", err)
	}

	settings := &Settings{
		Version:         settingsVersion,
		TargetKind:      target.kind,
		TargetName:      target.name,
		TargetHost:      target.host,
		CACertPath:      caFile,
		TokenPath:       tokenFile,
		ConfigPath:      layout.ConfigPath(),
		StateDir:        stateDir,
		AgentBin:        agentBin,
		UseRouter:       opts.UseRouter,
		DefaultModel:    defaultModel,
		RoleOverrides:   roleOverrides,
		MCPRegistryFile: opts.MCPRegistryFile,
	}
	settingsJSON, err := json.MarshalIndent(settings, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("encode settings: %w", err)
	}
	settingsJSON = append(settingsJSON, '\n')
	if err := writePrivateFile(layout.SettingsPath(), settingsJSON); err != nil {
		return nil, fmt.Errorf("write settings: %w", err)
	}
	return settings, nil
}

func resolveTarget(layout *Layout, target, vmRegistryPath string) (targetResolution, error) {
	if target == "source" || target == "" && sourceControllersReady(layout) {
		name := "source"
		if target != "" {
			name = target
		}
		if !sourceControllersReady(layout) {
			return targetResolution{}, fmt.Errorf("source controllers are not ready; run `noca host controllers start` first")
		}
		return targetResolution{
			kind:      "source",
			name:      name,
			host:      "127.0.0.1",
			caPath:    layout.ControllerCAPath(),
			tokenPath: layout.ControllerTokenPath(),
		}, nil
	}

	var store *vm.Store
	if vmRegistryPath != "" {
		store = vm.NewFileStore(vmRegistryPath)
	} else {
		store = vm.NewStore(config.VMsPath())
	}
	records, err := store.List()
	if err != nil {
		return targetResolution{}, fmt.Errorf("load vm registry: %w", err)
	}

	if target == "" {
		var locals []vm.Record
		for _, record := range records {
			if record.Kind == vm.KindLocal {
				locals = append(locals, record)
			}
		}
		switch len(locals) {
		case 0:
			return targetResolution{}, fmt.Errorf("target is required; use --target source or a registered vm name")
		case 1:
			target = locals[0].DisplayName
			if target == "" {
				target = locals[0].ID
			}
		default:
			return targetResolution{}, fmt.Errorf("multiple local VMs registered; specify --target")
		}
	}

	record, err := store.Get(target)
	if err != nil {
		return targetResolution{}, err
	}
	switch record.Kind {
	case vm.KindLocal, vm.KindBYOVM:
	default:
		return targetResolution{}, fmt.Errorf("vm %q uses kind %q; host runner supports local and byovm targets only", target, record.Kind)
	}
	if record.ServiceTransport != vm.ServiceTransportHTTPS {
		return targetResolution{}, fmt.Errorf("vm %q must use HTTPS service transport", target)
	}
	token := strings.TrimSpace(record.ServiceAuthToken)
	if token == "" {
		return targetResolution{}, fmt.Errorf("vm %q is missing a service auth token", target)
	}
	caPath := vm.ServiceTLSCAPath(record.ID)
	if _, err := os.Stat(caPath); err != nil {
		return targetResolution{}, fmt.Errorf("vm %q service TLS CA is missing at %s", target, caPath)
	}
	if err := writePrivateFile(layout.TokenPath(), []byte(token)); err != nil {
		return targetResolution{}, fmt.Errorf("write service auth token: %w", err)
	}

	host := strings.TrimSpace(record.Address)
	kind := string(record.Kind)
	if record.Kind == vm.KindLocal {
		host = "127.0.0.1"
	}
	if host == "" {
		return targetResolution{}, fmt.Errorf("vm %q has no service address", target)
	}
	name := record.DisplayName
	if name == "" {
		name = record.ID
	}
	return targetResolution{
		kind:      kind,
		name:      name,
		host:      host,
		caPath:    caPath,
		tokenPath: layout.TokenPath(),
	}, nil
}

func sourceControllersReady(layout *Layout) bool {
	if _, err := os.Stat(layout.ControllerCAPath()); err != nil {
		return false
	}
	if _, err := os.Stat(layout.ControllerTokenPath()); err != nil {
		return false
	}
	return true
}

func resolveModels(opts PrepareOptions) (RoleModel, map[string]RoleModel, error) {
	roleOverrides := make(map[string]RoleModel)
	for role, model := range opts.RoleOverrides {
		roleOverrides[role] = normalizeRoleModel(model)
	}

	if opts.UseRouter {
		cfg, err := router.LoadConfig(config.FilePath("router.yaml"))
		if err != nil && !os.IsNotExist(err) {
			return RoleModel{}, nil, fmt.Errorf("load router config: %w", err)
		}
		if os.IsNotExist(err) {
			fmt.Fprintln(os.Stderr, "Warning: ~/.noca/router.yaml not found; router routes will not refine profile_model values.")
		}
		defaultModel := RoleModel{
			Model:   "noca/general",
			BaseURL: routerBaseURL,
			API:     "chat",
		}
		defaultModel = applyRouterProfile(defaultModel, cfg, "noca/general")
		planner := RoleModel{
			Model:   "noca/planning",
			BaseURL: routerBaseURL,
			API:     "chat",
		}
		planner = applyRouterProfile(planner, cfg, "noca/planning")
		roleOverrides["planner"] = planner
		return normalizeRoleModel(defaultModel), roleOverrides, nil
	}

	defaultModel := normalizeRoleModel(opts.DefaultModel)
	if strings.TrimSpace(defaultModel.Model) == "" || strings.TrimSpace(defaultModel.BaseURL) == "" {
		return RoleModel{}, nil, fmt.Errorf("default model and base_url are required unless --use-router is set")
	}
	if err := validateBaseURL(defaultModel.BaseURL); err != nil {
		return RoleModel{}, nil, err
	}
	warnLlamaServerBaseURL(defaultModel.BaseURL)
	for role, model := range roleOverrides {
		if strings.TrimSpace(model.BaseURL) != "" {
			if err := validateBaseURL(model.BaseURL); err != nil {
				return RoleModel{}, nil, fmt.Errorf("models.%s: %w", role, err)
			}
			warnLlamaServerBaseURL(model.BaseURL)
		}
	}
	return defaultModel, roleOverrides, nil
}

func applyRouterProfile(model RoleModel, cfg router.Config, alias string) RoleModel {
	model = normalizeRoleModel(model)
	if profile := routerProfileModel(cfg, alias); profile != "" {
		model.ProfileModel = profile
	}
	return model
}

func routerProfileModel(cfg router.Config, alias string) string {
	route, ok := cfg.Routes[alias]
	if !ok {
		return ""
	}
	provider := strings.TrimSpace(route.Provider)
	upstream := strings.TrimSpace(route.Model)
	if provider == "" || upstream == "" {
		return ""
	}
	return provider + ":" + upstream
}

func normalizeRoleModel(model RoleModel) RoleModel {
	model.Model = strings.TrimSpace(model.Model)
	model.BaseURL = strings.TrimSpace(model.BaseURL)
	model.API = strings.TrimSpace(model.API)
	if model.API == "" {
		model.API = "chat"
	}
	model.ProfileModel = strings.TrimSpace(model.ProfileModel)
	model.APIKeyEnv = strings.TrimSpace(model.APIKeyEnv)
	if model.Stream == nil {
		stream := true
		model.Stream = &stream
	}
	return model
}

func validateBaseURL(baseURL string) error {
	if !strings.HasPrefix(baseURL, "http://") && !strings.HasPrefix(baseURL, "https://") {
		return fmt.Errorf("base_url must start with http:// or https://")
	}
	return nil
}

func warnLlamaServerBaseURL(baseURL string) {
	if !strings.HasPrefix(baseURL, "http://127.0.0.1:") && !strings.HasPrefix(baseURL, "http://localhost:") {
		return
	}
	if strings.HasSuffix(strings.TrimSuffix(baseURL, "/"), "/v1") {
		return
	}
	fmt.Fprintf(os.Stderr, "Warning: local model base_url %q is missing /v1; noca-agent expects an OpenAI-compatible /v1 prefix.\n", baseURL)
}

type configRenderInput struct {
	stateDir          string
	targetHost        string
	caFile            string
	tokenFile         string
	defaultModel      RoleModel
	roleOverrides     map[string]RoleModel
	mcpRegistryFile   string
	requestTimeoutSec float64
}

func renderConfigTOML(in configRenderInput) string {
	var b strings.Builder
	b.WriteString("state_dir = ")
	b.WriteString(strconv.Quote(in.stateDir))
	b.WriteByte('\n')
	b.WriteByte('\n')

	writeModelSection(&b, "default", in.defaultModel)
	roles := make([]string, 0, len(in.roleOverrides))
	for role := range in.roleOverrides {
		roles = append(roles, role)
	}
	for i := 0; i < len(roles)-1; i++ {
		for j := i + 1; j < len(roles); j++ {
			if roles[j] < roles[i] {
				roles[i], roles[j] = roles[j], roles[i]
			}
		}
	}
	for _, role := range roles {
		writeModelSection(&b, role, in.roleOverrides[role])
	}

	b.WriteString("\n[services]\n")
	b.WriteString("computer_use_url = ")
	b.WriteString(strconv.Quote("https://"+in.targetHost+":8000"))
	b.WriteByte('\n')
	b.WriteString("browser_url = ")
	b.WriteString(strconv.Quote("https://"+in.targetHost+":8001"))
	b.WriteByte('\n')
	b.WriteString("terminal_use_url = ")
	b.WriteString(strconv.Quote("https://"+in.targetHost+":8002"))
	b.WriteByte('\n')
	b.WriteString("ca_file = ")
	b.WriteString(strconv.Quote(in.caFile))
	b.WriteByte('\n')
	b.WriteString("auth_token_file = ")
	b.WriteString(strconv.Quote(in.tokenFile))
	b.WriteByte('\n')
	b.WriteString("timeout_seconds = 60\n")

	b.WriteString("\n[transfer]\n")
	b.WriteString("enabled = false\n")

	b.WriteString("\n[limits]\n")
	b.WriteString("request_timeout_seconds = ")
	b.WriteString(strconv.FormatFloat(in.requestTimeoutSec, 'f', -1, 64))
	b.WriteByte('\n')

	if strings.TrimSpace(in.mcpRegistryFile) != "" {
		if resolved, err := CanonicalFile(strings.TrimSpace(in.mcpRegistryFile)); err == nil {
			in.mcpRegistryFile = resolved
		}
		b.WriteString("\n[mcp]\n")
		b.WriteString("registry_file = ")
		b.WriteString(strconv.Quote(in.mcpRegistryFile))
		b.WriteByte('\n')
	}
	return b.String()
}

func writeModelSection(b *strings.Builder, role string, model RoleModel) {
	model = normalizeRoleModel(model)
	b.WriteString("\n[models.")
	b.WriteString(role)
	b.WriteString("]\n")
	b.WriteString("api = ")
	b.WriteString(strconv.Quote(model.API))
	b.WriteByte('\n')
	b.WriteString("model = ")
	b.WriteString(strconv.Quote(model.Model))
	b.WriteByte('\n')
	if model.ProfileModel != "" {
		b.WriteString("profile_model = ")
		b.WriteString(strconv.Quote(model.ProfileModel))
		b.WriteByte('\n')
	}
	b.WriteString("base_url = ")
	b.WriteString(strconv.Quote(model.BaseURL))
	b.WriteByte('\n')
	b.WriteString("stream = ")
	if model.Stream != nil && *model.Stream {
		b.WriteString("true\n")
	} else {
		b.WriteString("false\n")
	}
}
