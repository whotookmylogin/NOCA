// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package hostrunner

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/NVIDIA/NOCA/internal/vm"
)

// ControllerStartOptions configures local source-mode controller startup.
type ControllerStartOptions struct {
	RootDir            string
	ControllersDir     string
	PythonBin          string
	Host               string
	ComputerPort       int
	BrowserPort        int
	TerminalPort       int
	BrowserExecutable  string
	WaitTimeout        time.Duration
}

// ControllerProcess describes one spawned controller process.
type ControllerProcess struct {
	Name      string    `json:"name"`
	PID       int       `json:"pid"`
	Command   []string  `json:"command"`
	LogPath   string    `json:"log_path"`
	StartedAt time.Time `json:"started_at"`
}

// ControllerState is persisted controller supervisor metadata.
type ControllerState struct {
	Host           string                `json:"host"`
	ComputerPort   int                   `json:"computer_port"`
	BrowserPort    int                   `json:"browser_port"`
	TerminalPort   int                   `json:"terminal_port"`
	ControllersDir string                `json:"controllers_dir"`
	StartedAt      time.Time             `json:"started_at"`
	Processes      []ControllerProcess   `json:"processes"`
}

// ControllerStatusReport aggregates process and HTTPS probe status.
type ControllerStatusReport struct {
	Running   bool                 `json:"running"`
	State     *ControllerState     `json:"state,omitempty"`
	Processes []ControllerProcess  `json:"processes,omitempty"`
	Probes    []ServiceProbeResult `json:"probes,omitempty"`
	ReadyWarn string               `json:"ready_warning,omitempty"`
}

// StartControllers launches local Python controllers bound to loopback HTTPS.
func StartControllers(ctx context.Context, opts ControllerStartOptions) (*ControllerState, error) {
	layout, err := NewLayout(opts.RootDir)
	if err != nil {
		return nil, err
	}
	if existing, err := readControllerState(layout.ControllerStatePath()); err == nil && controllersRunning(existing) {
		return nil, fmt.Errorf("controllers are already running (started %s)", existing.StartedAt.Format(time.RFC3339))
	}

	controllersDir := strings.TrimSpace(opts.ControllersDir)
	if controllersDir == "" {
		if env := strings.TrimSpace(os.Getenv("NOCA_CONTROLLERS_DIR")); env != "" {
			controllersDir = env
		} else {
			controllersDir = "controllers"
		}
	}
	controllersDir, err = filepath.Abs(controllersDir)
	if err != nil {
		return nil, err
	}

	pythonBin := strings.TrimSpace(opts.PythonBin)
	if pythonBin == "" {
		pythonBin = filepath.Join(controllersDir, ".venv", "bin", "python")
	}
	if _, err := os.Stat(pythonBin); err != nil {
		return nil, fmt.Errorf("python interpreter not found at %s; create controllers/.venv first", pythonBin)
	}

	host := strings.TrimSpace(opts.Host)
	if host == "" {
		host = "127.0.0.1"
	}
	computerPort := opts.ComputerPort
	if computerPort == 0 {
		computerPort = 8000
	}
	browserPort := opts.BrowserPort
	if browserPort == 0 {
		browserPort = 8001
	}
	terminalPort := opts.TerminalPort
	if terminalPort == 0 {
		terminalPort = 8002
	}
	waitTimeout := opts.WaitTimeout
	if waitTimeout <= 0 {
		waitTimeout = 20 * time.Second
	}

	controllersRoot, err := CanonicalDir(layout.ControllersDir())
	if err != nil {
		return nil, err
	}
	logsDir, err := CanonicalDir(layout.ControllerLogsDir())
	if err != nil {
		return nil, err
	}
	if err := ensureControllerTLS(controllersRoot, host); err != nil {
		return nil, err
	}
	token, err := ensureControllerToken(layout.ControllerTokenPath())
	if err != nil {
		return nil, err
	}

	certFile := filepath.Join(controllersRoot, "server.crt")
	keyFile := filepath.Join(controllersRoot, "server.key")
	tokenFile := layout.ControllerTokenPath()
	commonEnv := []string{
		"NOCA_SERVICE_TLS_CERT_FILE=" + certFile,
		"NOCA_SERVICE_TLS_KEY_FILE=" + keyFile,
		"NOCA_SERVICE_AUTH_TOKEN_FILE=" + tokenFile,
		"NOCA_SERVICE_AUTH_PUBLIC_DOCS=false",
	}
	profileDir := filepath.Join(controllersRoot, "browser-profile")
	if err := os.MkdirAll(profileDir, 0o700); err != nil {
		return nil, err
	}

	type spawnSpec struct {
		name string
		dir  string
		cmd  []string
		env  []string
		log  string
	}
	specs := []spawnSpec{
		{
			name: "computer",
			dir:  controllersDir,
			cmd:  []string{pythonBin, "-m", "computer_controller.run_server"},
			env: append(commonEnv,
				"COMPUTER_INTERACTION_HOST="+host,
				"COMPUTER_INTERACTION_PORT="+strconv.Itoa(computerPort),
			),
			log: filepath.Join(logsDir, "computer.log"),
		},
		{
			name: "browser",
			dir:  controllersDir,
			cmd:  []string{pythonBin, "browser_controller/launcher.py"},
			env: append(commonEnv,
				"BROWSER_HOST="+host,
				"BROWSER_PORT="+strconv.Itoa(browserPort),
				"BROWSER_USER_DATA_DIR="+profileDir,
			),
			log: filepath.Join(logsDir, "browser.log"),
		},
		{
			name: "terminal",
			dir:  controllersDir,
			cmd:  []string{pythonBin, "terminal_controller/run_server.py"},
			env: append(commonEnv,
				"TERMINAL_HOST="+host,
				"TERMINAL_PORT="+strconv.Itoa(terminalPort),
				"TERMINAL_USE_RELOAD=false",
			),
			log: filepath.Join(logsDir, "terminal.log"),
		},
	}
	if execPath := strings.TrimSpace(opts.BrowserExecutable); execPath != "" {
		specs[1].env = append(specs[1].env, "BROWSER_EXECUTABLE_PATH="+execPath)
	}

	state := &ControllerState{
		Host:           host,
		ComputerPort:   computerPort,
		BrowserPort:    browserPort,
		TerminalPort:   terminalPort,
		ControllersDir: controllersDir,
		StartedAt:      time.Now().UTC(),
	}
	var started []*exec.Cmd
	for _, spec := range specs {
		logFile, err := os.OpenFile(spec.log, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			stopStartedProcesses(started)
			return nil, err
		}
		cmd := exec.CommandContext(ctx, spec.cmd[0], spec.cmd[1:]...)
		cmd.Dir = spec.dir
		cmd.Env = append(os.Environ(), spec.env...)
		cmd.Stdout = logFile
		cmd.Stderr = logFile
		cmd.SysProcAttr = detachedProcessAttributes()
		if err := cmd.Start(); err != nil {
			_ = logFile.Close()
			stopStartedProcesses(started)
			return nil, fmt.Errorf("start %s controller: %w", spec.name, err)
		}
		_ = logFile.Close()
		started = append(started, cmd)
		state.Processes = append(state.Processes, ControllerProcess{
			Name:      spec.name,
			PID:       cmd.Process.Pid,
			Command:   append([]string(nil), spec.cmd...),
			LogPath:   spec.log,
			StartedAt: state.StartedAt,
		})
	}

	if err := waitForControllers(ctx, layout, host, computerPort, browserPort, terminalPort, token, waitTimeout); err != nil {
		stopStartedProcesses(started)
		return nil, err
	}

	if err := writeControllerState(layout.ControllerStatePath(), state); err != nil {
		stopStartedProcesses(started)
		return nil, err
	}
	return state, nil
}

// StopControllers terminates running local controllers.
func StopControllers(rootDir string) error {
	layout, err := NewLayout(rootDir)
	if err != nil {
		return err
	}
	state, err := readControllerState(layout.ControllerStatePath())
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	for _, process := range state.Processes {
		_ = signalProcessGroup(process.PID, syscall.SIGTERM)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if !controllersRunning(state) {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	for _, process := range state.Processes {
		if processAlive(process.PID) {
			_ = signalProcessGroup(process.PID, syscall.SIGKILL)
		}
	}
	return os.Remove(layout.ControllerStatePath())
}

// ControllersStatus reports process liveness and HTTPS health for local controllers.
func ControllersStatus(ctx context.Context, rootDir string) (*ControllerStatusReport, error) {
	layout, err := NewLayout(rootDir)
	if err != nil {
		return nil, err
	}
	state, err := readControllerState(layout.ControllerStatePath())
	if err != nil {
		if os.IsNotExist(err) {
			return &ControllerStatusReport{Running: false}, nil
		}
		return nil, err
	}
	report := &ControllerStatusReport{
		Running:   controllersRunning(state),
		State:     state,
		Processes: state.Processes,
	}
	settings := &Settings{
		TargetHost: state.Host,
		CACertPath: layout.ControllerCAPath(),
		TokenPath:  layout.ControllerTokenPath(),
	}
	probes, err := ProbeServices(ctx, settings)
	if err == nil {
		report.Probes = probes
		for _, probe := range probes {
			if probe.Name != "computer_ready" || probe.Ready == nil || *probe.Ready {
				continue
			}
			report.ReadyWarn = "computer controller /health/ready is not green; grant Screen Recording and Accessibility permissions in System Settings > Privacy & Security for the terminal or Python process running the controllers"
			break
		}
	}
	return report, nil
}

func ensureControllerTLS(dir, host string) error {
	caPath := filepath.Join(dir, "ca.crt")
	certPath := filepath.Join(dir, "server.crt")
	keyPath := filepath.Join(dir, "server.key")
	if fileExists(caPath) && fileExists(certPath) && fileExists(keyPath) {
		return nil
	}
	material, err := vm.GenerateServiceTLSMaterial(host, time.Now().UTC())
	if err != nil {
		return err
	}
	if err := writePrivateFile(caPath, []byte(material.CACertificate)); err != nil {
		return err
	}
	if err := writePrivateFile(certPath, []byte(material.ServerCertificate)); err != nil {
		return err
	}
	return writePrivateFile(keyPath, []byte(material.ServerPrivateKey))
}

func ensureControllerToken(path string) (string, error) {
	if data, err := os.ReadFile(path); err == nil {
		return strings.TrimSpace(string(data)), nil
	}
	var raw [32]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return "", err
	}
	token := hex.EncodeToString(raw[:])
	if err := writePrivateFile(path, []byte(token)); err != nil {
		return "", err
	}
	return token, nil
}

func waitForControllers(ctx context.Context, layout *Layout, host string, computerPort, browserPort, terminalPort int, token string, timeout time.Duration) error {
	settings := &Settings{
		TargetHost: host,
		CACertPath: layout.ControllerCAPath(),
		TokenPath:  layout.ControllerTokenPath(),
	}
	client, bearer, err := pinnedServiceClient(settings)
	if err != nil {
		return err
	}
	_ = token
	_ = bearer
	type target struct {
		name string
		url  string
	}
	targets := []target{
		{name: "computer", url: fmt.Sprintf("https://%s:%d/health/live", host, computerPort)},
		{name: "browser", url: fmt.Sprintf("https://%s:%d/health", host, browserPort)},
		{name: "terminal", url: fmt.Sprintf("https://%s:%d/health", host, terminalPort)},
	}
	deadline := time.Now().Add(timeout)
	var lastErr error
	for time.Now().Before(deadline) {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		allOK := true
		for _, t := range targets {
			result := probeServiceEndpoint(ctx, client, bearer, t.name, t.url)
			if !result.OK {
				allOK = false
				lastErr = fmt.Errorf("%s: %s", t.name, result.Error)
				break
			}
		}
		if allOK {
			ready := probeServiceEndpoint(ctx, client, bearer, "computer_ready", fmt.Sprintf("https://%s:%d/health/ready", host, computerPort))
			if !ready.OK {
				fmt.Fprintln(os.Stderr, "Warning: computer controller /health/ready is not yet healthy; verify Screen Recording and Accessibility permissions on macOS.")
			}
			return nil
		}
		time.Sleep(250 * time.Millisecond)
	}
	return fmt.Errorf("controllers did not become healthy within %s: %v", timeout, lastErr)
}

func writeControllerState(path string, state *ControllerState) error {
	data, err := json.MarshalIndent(state, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return writePrivateFile(path, data)
}

func readControllerState(path string) (*ControllerState, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var state ControllerState
	if err := json.Unmarshal(data, &state); err != nil {
		return nil, err
	}
	return &state, nil
}

func controllersRunning(state *ControllerState) bool {
	if state == nil {
		return false
	}
	for _, process := range state.Processes {
		if processAlive(process.PID) {
			return true
		}
	}
	return false
}

func processAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	proc, err := os.FindProcess(pid)
	if err != nil {
		return false
	}
	err = proc.Signal(syscall.Signal(0))
	return err == nil
}

func stopStartedProcesses(cmds []*exec.Cmd) {
	for _, cmd := range cmds {
		if cmd == nil || cmd.Process == nil {
			continue
		}
		_ = signalProcessGroup(cmd.Process.Pid, syscall.SIGTERM)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		alive := false
		for _, cmd := range cmds {
			if cmd != nil && cmd.Process != nil && processAlive(cmd.Process.Pid) {
				alive = true
				break
			}
		}
		if !alive {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	for _, cmd := range cmds {
		if cmd != nil && cmd.Process != nil {
			_ = signalProcessGroup(cmd.Process.Pid, syscall.SIGKILL)
		}
	}
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
