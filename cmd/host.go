// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/NVIDIA/NOCA/internal/hostrunner"
	"github.com/spf13/cobra"
)

const hostUnsandboxedWarning = "Warning: noca host runs noca-agent directly on the host without OpenShell container isolation."

var hostCmd = &cobra.Command{
	Use:   "host",
	Short: "Run noca-agent directly on the macOS host",
}

var hostControllersCmd = &cobra.Command{
	Use:   "controllers",
	Short: "Manage local source-mode Python controllers",
}

var hostControllersStartCmd = &cobra.Command{
	Use:   "start",
	Short: "Start computer, browser, and terminal controllers on loopback",
	RunE: func(cmd *cobra.Command, args []string) error {
		root, _ := cmd.Flags().GetString("root")
		controllersDir, _ := cmd.Flags().GetString("controllers-dir")
		pythonBin, _ := cmd.Flags().GetString("python")
		host, _ := cmd.Flags().GetString("host")
		computerPort, _ := cmd.Flags().GetInt("computer-port")
		browserPort, _ := cmd.Flags().GetInt("browser-port")
		terminalPort, _ := cmd.Flags().GetInt("terminal-port")
		browserExec, _ := cmd.Flags().GetString("browser-executable")
		state, err := hostrunner.StartControllers(cmd.Context(), hostrunner.ControllerStartOptions{
			RootDir:           root,
			ControllersDir:     controllersDir,
			PythonBin:          pythonBin,
			Host:               host,
			ComputerPort:       computerPort,
			BrowserPort:        browserPort,
			TerminalPort:       terminalPort,
			BrowserExecutable:  browserExec,
			WaitTimeout:        20 * time.Second,
		})
		if err != nil {
			return err
		}
		_, err = fmt.Fprintf(cmd.OutOrStdout(), "Controllers started on %s (%d processes).\n", state.Host, len(state.Processes))
		return err
	},
}

var hostControllersStatusCmd = &cobra.Command{
	Use:   "status",
	Short: "Show local controller process and health status",
	RunE: func(cmd *cobra.Command, args []string) error {
		root, _ := cmd.Flags().GetString("root")
		report, err := hostrunner.ControllersStatus(cmd.Context(), root)
		if err != nil {
			return err
		}
		enc := json.NewEncoder(cmd.OutOrStdout())
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	},
}

var hostControllersStopCmd = &cobra.Command{
	Use:   "stop",
	Short: "Stop local source-mode controllers",
	RunE: func(cmd *cobra.Command, args []string) error {
		root, _ := cmd.Flags().GetString("root")
		if err := hostrunner.StopControllers(root); err != nil {
			return err
		}
		_, err := fmt.Fprintln(cmd.OutOrStdout(), "Controllers stopped.")
		return err
	},
}

var hostPrepareCmd = &cobra.Command{
	Use:   "prepare",
	Short: "Generate host-agent config.toml and settings.json",
	RunE: func(cmd *cobra.Command, args []string) error {
		emitHostUnsandboxedWarning(cmd)
		opts, err := hostPrepareOptions(cmd)
		if err != nil {
			return err
		}
		settings, err := hostrunner.Prepare(opts)
		if err != nil {
			return err
		}
		_, err = fmt.Fprintf(cmd.OutOrStdout(), "Prepared host runner config for target %s (%s).\n", settings.TargetName, settings.TargetKind)
		return err
	},
}

var hostCheckCmd = &cobra.Command{
	Use:   "check",
	Short: "Validate host-agent configuration",
	RunE: func(cmd *cobra.Command, args []string) error {
		root, _ := cmd.Flags().GetString("root")
		probe, _ := cmd.Flags().GetBool("probe")
		settings, err := hostrunner.LoadSettings(root)
		if err != nil {
			return err
		}
		if err := hostrunner.RunAgent(cmd.Context(), settings, []string{"config", "--check"}, cmd.InOrStdin(), cmd.OutOrStdout(), cmd.ErrOrStderr()); err != nil {
			return hostAgentError(err)
		}
		if !probe {
			return nil
		}
		services, err := hostrunner.ProbeServices(cmd.Context(), settings)
		if err != nil {
			return err
		}
		models := []hostrunner.ModelProbeResult{
			hostrunner.ProbeModelEndpoint(cmd.Context(), "default", settings.DefaultModel),
		}
		for role, model := range settings.RoleOverrides {
			models = append(models, hostrunner.ProbeModelEndpoint(cmd.Context(), role, model))
		}
		enc := json.NewEncoder(cmd.OutOrStdout())
		enc.SetIndent("", "  ")
		return enc.Encode(map[string]any{"services": services, "models": models})
	},
}

var (
	hostTaskID         string
	hostQuery          string
	hostMode           string
	hostApproveTools   bool
	hostAfter          int
	hostLimit          int
	hostRequestID      string
	hostAnswer         string
	hostDecision       string
	hostMessage        string
	hostLiteService    string
	hostLitePath       string
	hostLiteBody       string
	hostLiteMethod     string
	hostLiteSessionID  string
	hostLiteTerminateStatus string
)

var hostRunCmd = &cobra.Command{
	Use:   "run",
	Short: "Start a host-agent task",
	RunE:  hostTaskCommand([]string{}, true),
}

var hostResumeCmd = &cobra.Command{
	Use:   "resume",
	Short: "Resume a host-agent task",
	RunE:  hostTaskCommand([]string{}, true),
}

var hostStatusCmd = &cobra.Command{
	Use:   "status",
	Short: "Read host-agent task status",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostResultCmd = &cobra.Command{
	Use:   "result",
	Short: "Read host-agent task result",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostEventsCmd = &cobra.Command{
	Use:   "events",
	Short: "Read host-agent task events",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostPauseCmd = &cobra.Command{
	Use:   "pause",
	Short: "Pause a host-agent task",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostStopCmd = &cobra.Command{
	Use:   "stop",
	Short: "Stop a host-agent task",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostRespondCmd = &cobra.Command{
	Use:   "respond",
	Short: "Respond to a host-agent approval request",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostReplanCmd = &cobra.Command{
	Use:   "replan",
	Short: "Send a replan message to a host-agent task",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostListCmd = &cobra.Command{
	Use:   "list",
	Short: "List persisted host-agent tasks",
	RunE:  hostTaskCommand([]string{}, false),
}

var hostLiteStartCmd = &cobra.Command{
	Use:   "lite-start",
	Short: "Start a Lite session on the host",
	RunE:  hostLiteCommand("lite-start", true),
}

var hostLiteViewCmd = &cobra.Command{
	Use:   "lite-view",
	Short: "Capture a Lite session screenshot",
	RunE:  hostLiteCommand("lite-view", true),
}

var hostLiteToolsCmd = &cobra.Command{
	Use:   "lite-tools",
	Short: "List Lite service routes",
	RunE:  hostLiteCommand("lite-tools", false),
}

var hostLiteRequestCmd = &cobra.Command{
	Use:   "lite-request",
	Short: "Send one Lite service request",
	RunE:  hostLiteCommand("lite-request", true),
}

var hostLiteStatusCmd = &cobra.Command{
	Use:   "lite-status",
	Short: "Show Lite session status",
	RunE:  hostLiteCommand("lite-status", false),
}

var hostLiteTerminateCmd = &cobra.Command{
	Use:   "lite-terminate",
	Short: "End the running Lite session",
	RunE:  hostLiteCommand("lite-terminate", false),
}

var hostAgentCmd = &cobra.Command{
	Use:                "agent",
	Short:              "Run noca-agent with the prepared host configuration",
	DisableFlagParsing: true,
	RunE: func(cmd *cobra.Command, args []string) error {
		emitHostUnsandboxedWarning(cmd)
		settings, err := hostrunner.LoadSettings(hostRootFlag(cmd))
		if err != nil {
			return err
		}
		return hostAgentError(hostrunner.RunAgent(cmd.Context(), settings, args, cmd.InOrStdin(), cmd.OutOrStdout(), cmd.ErrOrStderr()))
	},
}

func init() {
	root := hostrunner.DefaultRootDir()
	hostCmd.PersistentFlags().String("root", root, "Host runner state directory (overridden by NOCA_HOST_AGENT_DIR)")

	hostControllersStartCmd.Flags().String("controllers-dir", "", "Path to controllers checkout")
	hostControllersStartCmd.Flags().String("python", "", "Python interpreter for controllers/.venv")
	hostControllersStartCmd.Flags().String("host", "127.0.0.1", "Bind host for local controllers")
	hostControllersStartCmd.Flags().Int("computer-port", 8000, "Computer controller port")
	hostControllersStartCmd.Flags().Int("browser-port", 8001, "Browser controller port")
	hostControllersStartCmd.Flags().Int("terminal-port", 8002, "Terminal controller port")
	hostControllersStartCmd.Flags().String("browser-executable", "", "Optional browser executable path")
	hostControllersCmd.AddCommand(hostControllersStartCmd, hostControllersStatusCmd, hostControllersStopCmd)

	bindHostPrepareFlags(hostPrepareCmd)
	hostCheckCmd.Flags().Bool("probe", false, "Probe controllers and model /v1/models endpoints")

	for _, command := range []*cobra.Command{hostRunCmd, hostResumeCmd, hostStatusCmd, hostResultCmd, hostEventsCmd, hostPauseCmd, hostStopCmd, hostRespondCmd, hostReplanCmd} {
		command.Flags().StringVar(&hostTaskID, taskIDFlagName, "", "Task identifier")
		_ = command.MarkFlagRequired(taskIDFlagName)
	}
	hostRunCmd.Flags().StringVar(&hostQuery, "query", "", "Task query")
	_ = hostRunCmd.MarkFlagRequired("query")
	hostRunCmd.Flags().StringVar(&hostMode, "mode", "sequential", "Execution mode (sequential|parallel)")
	hostRunCmd.Flags().BoolVar(&hostApproveTools, approveToolsFlagName, false, "Authorize tool execution without approval prompts")
	hostEventsCmd.Flags().IntVar(&hostAfter, afterFlagName, 0, "Exclusive event sequence cursor")
	hostEventsCmd.Flags().IntVar(&hostLimit, limitFlagName, 100, "Maximum events to return")
	hostRespondCmd.Flags().StringVar(&hostRequestID, requestIDFlagName, "", "Approval request identifier")
	_ = hostRespondCmd.MarkFlagRequired(requestIDFlagName)
	hostRespondCmd.Flags().StringVar(&hostAnswer, "answer", "", "Approval answer text")
	hostRespondCmd.Flags().StringVar(&hostDecision, "decision", "", "Approval decision (approve|deny)")
	hostReplanCmd.Flags().StringVar(&hostMessage, "message", "", "Replan message")
	_ = hostReplanCmd.MarkFlagRequired("message")
	hostLiteStartCmd.Flags().StringVar(&hostLiteSessionID, sessionIDFlagName, "", "Lite session identifier")
	hostLiteRequestCmd.Flags().StringVar(&hostLiteService, "service", "", "Lite service (computer|browser|terminal)")
	hostLiteRequestCmd.Flags().StringVar(&hostLiteMethod, "method", "GET", "HTTP method")
	hostLiteRequestCmd.Flags().StringVar(&hostLitePath, "path", "", "Service route path")
	hostLiteRequestCmd.Flags().StringVar(&hostLiteBody, "body", "", "JSON request body")
	_ = hostLiteRequestCmd.MarkFlagRequired("service")
	_ = hostLiteRequestCmd.MarkFlagRequired("path")
	hostLiteTerminateCmd.Flags().StringVar(&hostLiteTerminateStatus, "status", "succeeded", "Terminate status")

	hostCmd.AddCommand(
		hostControllersCmd,
		hostPrepareCmd,
		hostCheckCmd,
		hostRunCmd,
		hostResumeCmd,
		hostStatusCmd,
		hostResultCmd,
		hostEventsCmd,
		hostPauseCmd,
		hostStopCmd,
		hostRespondCmd,
		hostReplanCmd,
		hostListCmd,
		hostLiteStartCmd,
		hostLiteViewCmd,
		hostLiteToolsCmd,
		hostLiteRequestCmd,
		hostLiteStatusCmd,
		hostLiteTerminateCmd,
		hostAgentCmd,
	)
	rootCmd.AddCommand(hostCmd)
}

func bindHostPrepareFlags(cmd *cobra.Command) {
	cmd.Flags().String("target", "", "Controller target (source or registered vm name)")
	cmd.Flags().String("model", "", "Default model id")
	cmd.Flags().String("base-url", "", "Default model base URL")
	cmd.Flags().String("profile-model", "", "Default compatibility profile model")
	cmd.Flags().String("api", "chat", "Default model API mode (chat|responses)")
	cmd.Flags().String("api-key-env", "", "Environment variable holding the default model API key")
	cmd.Flags().Bool("stream", true, "Enable streaming for the default model")
	cmd.Flags().String("planner-model", "", "Planner model id")
	cmd.Flags().String("planner-base-url", "", "Planner model base URL")
	cmd.Flags().String("planner-profile-model", "", "Planner compatibility profile model")
	cmd.Flags().String("vision-model", "", "Vision model id")
	cmd.Flags().String("vision-base-url", "", "Vision model base URL")
	cmd.Flags().String("vision-profile-model", "", "Vision compatibility profile model")
	cmd.Flags().Bool("use-router", false, "Route models through noca router on 127.0.0.1:8090")
	cmd.Flags().String("mcp-registry", "", "Optional MCP servers.yaml path")
	cmd.Flags().String("agent-bin", "", "Explicit noca-agent binary path")
	cmd.Flags().Float64("request-timeout", 120, "Agent request timeout in seconds")
}

func hostPrepareOptions(cmd *cobra.Command) (hostrunner.PrepareOptions, error) {
	root, _ := cmd.Flags().GetString("root")
	target, _ := cmd.Flags().GetString("target")
	useRouter, _ := cmd.Flags().GetBool("use-router")
	mcpRegistry, _ := cmd.Flags().GetString("mcp-registry")
	agentBin, _ := cmd.Flags().GetString("agent-bin")
	requestTimeout, _ := cmd.Flags().GetFloat64("request-timeout")
	stream, _ := cmd.Flags().GetBool("stream")
	model, _ := cmd.Flags().GetString("model")
	baseURL, _ := cmd.Flags().GetString("base-url")
	profileModel, _ := cmd.Flags().GetString("profile-model")
	api, _ := cmd.Flags().GetString("api")
	apiKeyEnv, _ := cmd.Flags().GetString("api-key-env")

	overrides := make(map[string]hostrunner.RoleModel)
	if v, _ := cmd.Flags().GetString("planner-model"); strings.TrimSpace(v) != "" {
		overrides["planner"] = hostRoleFromFlags(cmd, "planner")
	}
	if v, _ := cmd.Flags().GetString("vision-model"); strings.TrimSpace(v) != "" {
		overrides["vision"] = hostRoleFromFlags(cmd, "vision")
	}

	return hostrunner.PrepareOptions{
		RootDir: root,
		Target:  target,
		DefaultModel: hostrunner.RoleModel{
			Model:        model,
			BaseURL:      baseURL,
			API:          api,
			ProfileModel: profileModel,
			APIKeyEnv:    apiKeyEnv,
			Stream:       &stream,
		},
		RoleOverrides:     overrides,
		UseRouter:         useRouter,
		MCPRegistryFile:   mcpRegistry,
		AgentBin:          agentBin,
		RequestTimeoutSec: requestTimeout,
	}, nil
}

func hostRoleFromFlags(cmd *cobra.Command, role string) hostrunner.RoleModel {
	stream := true
	model, _ := cmd.Flags().GetString(role + "-model")
	baseURL, _ := cmd.Flags().GetString(role + "-base-url")
	profile, _ := cmd.Flags().GetString(role + "-profile-model")
	return hostrunner.RoleModel{Model: model, BaseURL: baseURL, ProfileModel: profile, API: "chat", Stream: &stream}
}

func hostRootFlag(cmd *cobra.Command) string {
	root, err := cmd.Flags().GetString("root")
	if err != nil || strings.TrimSpace(root) == "" {
		return hostrunner.DefaultRootDir()
	}
	return root
}

func emitHostUnsandboxedWarning(cmd *cobra.Command) {
	_, _ = fmt.Fprintln(cmd.ErrOrStderr(), hostUnsandboxedWarning)
}

func hostTaskCommand(extra []string, warn bool) func(*cobra.Command, []string) error {
	return func(cmd *cobra.Command, args []string) error {
		if warn {
			emitHostUnsandboxedWarning(cmd)
		}
		settings, err := hostrunner.LoadSettings(hostRootFlag(cmd))
		if err != nil {
			return err
		}
		argv := append([]string{cmd.Name()}, extra...)
		switch cmd.Name() {
		case "run":
			argv = append(argv, "--task-id", hostTaskID, "--query", hostQuery, "--mode", hostMode)
			if hostApproveTools {
				argv = append(argv, "--approve-tools")
			}
		case "resume":
			argv = append(argv, "--task-id", hostTaskID)
		case "status", "result", "pause", "stop":
			argv = append(argv, "--task-id", hostTaskID)
		case "events":
			argv = append(argv, "--task-id", hostTaskID, "--after", strconv.Itoa(hostAfter), "--limit", strconv.Itoa(hostLimit))
		case "respond":
			argv = append(argv, "--task-id", hostTaskID, "--request-id", hostRequestID)
			if hostAnswer != "" {
				argv = append(argv, "--answer", hostAnswer)
			}
			if hostDecision != "" {
				argv = append(argv, "--decision", hostDecision)
			}
		case "replan":
			argv = append(argv, "--task-id", hostTaskID, "--message", hostMessage)
		}
		argv = append(argv, args...)
		return hostAgentError(hostrunner.RunAgent(cmd.Context(), settings, argv, cmd.InOrStdin(), cmd.OutOrStdout(), cmd.ErrOrStderr()))
	}
}

func hostLiteCommand(name string, warn bool) func(*cobra.Command, []string) error {
	return func(cmd *cobra.Command, args []string) error {
		if warn {
			emitHostUnsandboxedWarning(cmd)
		}
		settings, err := hostrunner.LoadSettings(hostRootFlag(cmd))
		if err != nil {
			return err
		}
		argv := []string{name}
		switch name {
		case "lite-start":
			if hostLiteSessionID != "" {
				argv = append(argv, "--session-id", hostLiteSessionID)
			}
		case "lite-request":
			argv = append(argv, "--service", hostLiteService, "--method", strings.ToUpper(hostLiteMethod), "--path", hostLitePath)
			if hostLiteBody != "" {
				argv = append(argv, "--json", hostLiteBody)
			}
		case "lite-terminate":
			argv = append(argv, "--status", hostLiteTerminateStatus)
		case "lite-status":
			if hostLiteSessionID != "" {
				argv = append(argv, "--session-id", hostLiteSessionID)
			}
		}
		return hostAgentError(hostrunner.RunAgent(cmd.Context(), settings, argv, cmd.InOrStdin(), cmd.OutOrStdout(), cmd.ErrOrStderr()))
	}
}

func hostAgentError(err error) error {
	if err == nil {
		return nil
	}
	var exitErr *hostrunner.AgentExitError
	if errors.As(err, &exitErr) {
		os.Exit(exitErr.Code)
	}
	return err
}
