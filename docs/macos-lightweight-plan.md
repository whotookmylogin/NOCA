# Lightweight macOS (Apple Silicon) Architecture & Build Plan

**Status:** Execution-ready design & build plan (Architect pass — no implementation committed yet)  
**Target host:** Apple Silicon macOS (e.g., Mac Studio) running local OpenAI-compatible `llama.cpp` (`llama-server`) endpoints such as **Qwen4 35B A3B** and **Inkling 2 Mini**  
**Goal:** Run the real NOCA planner / executor / assessor / screenshot-targeting / browser / terminal loop on macOS **without Docker/Colima, Cosign, OpenShell, or Multipass**, while leaving the upstream managed OpenShell security model untouched.

---

## Executive Verdict: Viability

**A lightweight macOS path is cleanly viable with a small, additive diff and zero rewrites to NOCA's core engine.**

The two hardest parts of NOCA are **already decoupled** from Docker, Colima, Cosign, OpenShell, and Multipass:

1. **The Python agent (`agent/src/noca_agent/`)** is pure Python 3.12+ (`pydantic-ai-slim`, `httpx2`, `Pillow`, `PyYAML`, `cryptography`, `jsonschema`), talks directly to any OpenAI-compatible endpoint (`base_url` + `model`, no API key needed), ships built-in model compatibility profiles for both `qwen4-35b-a3b` and `inkling-2-mini`, and talks to the three target controllers over standard HTTPS + Bearer auth.
2. **The macOS controllers (`controllers/`)** already ship a complete native Apple Silicon implementation: ScreenCaptureKit (`SCScreenshotManager`) + Quartz + AppKit cursor compositing + Accessibility semantic tree (`pyobjc`) in `computer_controller`, Chrome/Chromium CDP (`browser-use==0.9.1`) in `browser_controller`, persistent `/bin/bash` in `terminal_controller`, and an Aqua-session `launchd` manager (`controllers/run_macos.sh`).
3. **The Go model router (`internal/router/`, `cmd/inference.go`)** runs standalone on `127.0.0.1:8090` with zero Docker/OpenShell dependency (`TestNewSupervisorKeepsRouterAvailableWhenManagedGatewayIsMissing` in `cmd/inference_test.go:231`) and supports `--type local --base-url <url>` with no API key.

Only the **Go CLI's sandbox/task orchestration layer** (`managedgateway`, `sandbox`, `sandboxpkg`, `harnesscli`, `cmd/task.go`, `mcpbroker`, `relay`) hard-requires OpenShell + Docker/Colima + Cosign, plus **four concrete macOS/host-mode snags** inside `agent/` and `controllers/` (all small, surgical fixes documented below).

---

## 1. Codebase Coupling Audit

Every place in the repository coupled to Docker/Colima, Cosign, OpenShell, Multipass, or Linux-only primitives is cataloged below and classified as:
- **Hard (Managed Sandbox Plane):** Required only when using `noca gateway` / `noca sandbox` / `noca task`. Bypassed completely by an opt-in `noca host` runner.
- **Hard (Must Fix for macOS Host Mode):** Breaks or misbehaves even when running `noca-agent` or `controllers/` directly on macOS unless addressed.
- **Optional Layer:** Opt-in or already bypassed by existing code paths.

### 1.1 Coupling Matrix

| Subsystem | Exact Files & Symbols | Coupled Dependency | Classification | Notes / Impact on Lightweight macOS |
|---|---|---|---|---|
| **OpenShell Runtime & Compatibility** | `internal/openshell/compatibility.json`, `internal/openshell/runtime.go`, `internal/managedgateway/scoped_runtime.go` | OpenShell `v0.1.4`, Linux supervisor image (`ghcr.io/nvidia/openshell/supervisor@sha256:...`), `host.openshell.internal` | **Hard (Managed Sandbox Plane)** | Downloads OpenShell CLI + Linux supervisor; not needed if `noca-agent` runs natively on macOS. |
| **Managed Gateway & Docker Socket** | `internal/managedgateway/gateway.go:334-335,653,697-706,1067-1081,1861-1907`, `internal/managedgateway/sandbox_container.go`, `cmd/gateway_managed.go` | Docker / Colima Unix socket (`DOCKER_HOST`), `docker info`, `compute_driver = "docker"`, macOS BusyBox DNS probe (`docker.io/library/busybox@sha256:...`), `docker ps` | **Hard (Managed Sandbox Plane)** | `gateway.toml` explicitly binds OpenShell to Docker; on macOS, `resolveMacOSCallbackHost` spawns a BusyBox container to resolve `host.docker.internal`. Completely bypassed by `noca host`. |
| **Sandbox Image & Cosign Verification** | `internal/sandboxpkg/package.go`, `internal/sandboxpkg/image_verification.go:28-58,81-114`, `internal/sandboxpkg/assets/*`, `security/key.go`, `internal/systemcmd/systemcmd.go:30-35` | Docker (`docker image inspect`, `docker build`), Cosign binary (`/usr/bin/cosign`, `/usr/local/bin/cosign`, `/opt/homebrew/bin/cosign`, `NOCA_COSIGN_BIN`), embedded `security/cosign.pub`, `ghcr.io/nvidia/noca:latest` | **Hard (Managed Sandbox Plane)** | `--skip-image-verification` skips Cosign for dev images, but image build/packaging still depends on Docker + OpenShell. Completely bypassed by `noca host`. |
| **Sandbox Lifecycle & VM Linking** | `internal/sandbox/store.go`, `store_create.go`, `store_list.go:89-114`, `linker.go`, `local_mcp_policy.go`, `local_mcp_registry.go`, `internal/sandboxcfg/base_host.go`, `cmd/sandbox.go:431,452,472`, `cmd/sandbox_config.go`, `cmd/sandbox_upload.go` | `openshell sandbox create/list/upload/exec/policy`, managed gateway must be `LifecycleRunning` | **Hard (Managed Sandbox Plane)** | `store_list.go` reconciles `sandboxes.yaml` against `openshell sandbox list` and prunes non-OpenShell entries. Do **not** shoehorn host runs into `sandboxes.yaml`. |
| **Managed Task CLI** | `internal/harnesscli/client.go`, `internal/harnesscli/native.go:45,101`, `cmd/task.go:714-744` | `openshell sandbox exec -n <target> ... python3 -m noca_agent` | **Hard (Managed Sandbox Plane)** | Every `noca task *` command execs `noca-agent` inside an OpenShell container. `noca host *` replaces this transport with direct local subprocess execution of `noca-agent`. |
| **Protected MCP Relay & Artifact Transfer** | `internal/mcpbroker/runtime.go:23-50`, `internal/relay/*`, `internal/vmrelay/*`, `internal/relayservice/*`, `cmd/mcp_relay.go`, `cmd/transfer.go`, `agent/src/noca_agent/mcp_relay_identity.py:27,50`, `agent/src/noca_agent/transfer.py` | `docker ps`, `docker exec --user 0 ... python3 -I -S`, `openshell sandbox ssh-config`, Linux-only relay identity check | **Optional Layer** (with **Hard macOS snag** in tool advertisement) | Host-local `noca-agent` connects directly to local MCP servers via `mcp.registry_file` without an SSH relay. However, `profiles.py:205,209` advertises `transfer_artifact` / `transfer_status` unconditionally unless gated by `TransferSettings.enabled` (see §3.2). |
| **NeMo Guardrails** | `internal/guardrail/manager.go`, `cmd/guardrail.go` | Docker (`noca/guardrails:0.24.1-py3.12`) | **Optional Layer** | Disabled by default in `router.yaml`; no changes needed. |
| **Multipass VM Orchestration** | `internal/vm/multipass.go`, `internal/vm/manager_create.go`, `cmd/vm.go` (`vm create`) | Multipass (`multipass launch/info/exec`), Ubuntu 24.04 Xfce + noVNC | **Optional Layer** | Only invoked by `noca vm create` / `noca vm add --kind multipass`. Existing `noca vm add local` (`KindLocal`) and `noca vm add --kind byovm` (`KindBYOVM`) never touch Multipass. |
| **TUI & Log Viewer** | `internal/tui/state/cli_backend.go`, `internal/logview/source.go` | Invokes `noca gateway status`, `noca sandbox list`, `harnesscli` | **Optional Layer** | Managed-sandbox UI; out of scope for v1 of `noca host`. |
| **Linux Landlock / Seccomp `task_command` Guard** | `agent/src/noca_agent/task_command.py:37-41`, `agent/src/noca_agent/_write_guard.py:20-21`, `agent/src/noca_agent/profiles.py:92,209`, `agent/src/noca_agent/planner.py:302` | Linux AMD64/ARM64 + Landlock ABI 3+ + `libseccomp.so.2` | **Hard (Must Fix for macOS Host Mode)** | On macOS (`sys.platform == "darwin"`), `run_local_command()` raises `ServiceError("task_write_guard_unavailable")`, yet `profiles.py` still exposes `task_command`, `local_command`, and `local_file`, and `planner.py` tells the LLM to use `task_command`. Causes doomed tool loops on macOS until gated. |
| **Agent Runtime Credential File Rules** | `agent/src/noca_agent/credentials.py:158-199` | Rejects ANY symlink in `(path, *path.parents)`; rejects `\r` or `\n` in `auth_token_file`; requires mode `0600` & current UID | **Hard (Must Fix in Host Config Generator)** | Linux `tmpfs`/`ramfs` check is already gated by `if sys.platform == "linux"`. On macOS, `/var -> /private/var` and `/tmp -> /private/tmp` trigger symlink rejection unless `filepath.EvalSymlinks` is applied, and trailing newlines in `service-auth-token` trigger `credential_invalid_header`. |
| **Hardcoded Router URL in Agent** | `agent/src/noca_agent/config.py:24,446,461`, `agent/src/noca_agent/compatibility.py:82` | `_ROUTER_URL = "http://host.openshell.internal:8090/v1"` | **Hard (Minor Fix for Optional Router Mode)** | Prevents `_router_alias()` and `sandbox_model_overrides` from recognizing loopback `http://127.0.0.1:8090/v1` when a host-native agent uses `noca router`. |
| **Signed Service Packages (`vm add local`)** | `internal/vm/local_services.go`, `internal/vm/macos_services.go`, `internal/vm/service_package_signature.go`, `security/service-package-signing-public.pub` | GitHub Releases (`NVIDIA/NOCA`) + Go stdlib `crypto/ed25519` (NOT Cosign) | **Optional / Fork Risk** | `noca vm add local` works on macOS without Docker/Cosign/OpenShell/SSH, **but** requires a publicly published, NVIDIA-signed `noca-controllers-macos-arm64` release archive (pending per `CHANGELOG.md:41`). Source-mode controller launch is required so forks/dev checkouts aren't blocked. |
| **Controller Bind Address & Localhost Discovery** | `controllers/browser_controller/launcher.py:82`, `controllers/terminal_controller/launcher.py:52`, `internal/vm/local_address.go:32` | `launcher.py` hardcodes `host="0.0.0.0"`; `detectLocalServiceAddress` skips loopback unless `--host 127.0.0.1` is passed | **Hard (Security Fix for Local Mac Mode)** | Hardcoding `0.0.0.0` exposes ports `8001` and `8002` on the Mac Studio's LAN interface. Honoring `BROWSER_HOST` / `TERMINAL_HOST` (default `0.0.0.0`, set to `127.0.0.1` in local source mode) fixes this cleanly. Note: `internal/vm/service_tls.go:88-89` **already** includes `DNSNames: ["localhost"]` and `IPAddresses: ["127.0.0.1"]` in every generated server cert. |
| **Credential Store on macOS** | `internal/credentials/store.go:243`, `internal/credentials/runtime_other.go` | Linux Secret Service / `systemd-creds` | **Already Decoupled** | `credentials.Enabled()` returns `false` on macOS unless `credential-store.json` exists; `vm.Store` uses `~/.noca/credentials.json` (`0600`) natively. |
| **Model Router (`noca router`)** | `internal/router/config.go:215,341,352`, `internal/router/translator_openai.go:45`, `internal/inferenceendpoint/endpoint.go` | None (pure Go HTTP proxy on `127.0.0.1:8090`) | **Already Decoupled** | Note URL join trap: `translator_openai.go:45` appends `/v1/chat/completions`, so router local provider `base_url` must be `http://127.0.0.1:8080` (**no `/v1`**), while direct `noca-agent` `base_url` must be `http://127.0.0.1:8080/v1` (**with `/v1`**). |

---

## 2. Lightweight macOS Architecture Options & Tradeoffs

### Option A (Recommended Primary): Opt-in Native Host Runner (`noca host`) + Local or BYOVM Target Controllers

Run `noca-agent` directly in a macOS Python 3.12 virtualenv (`uv`) orchestrated by a new, additive `noca host` Go CLI subcommand tree (`internal/hostrunner/` + `cmd/host.go`). Support **two controller target backends** through the exact same `noca host prepare` interface:

1. **Same-Mac Local Controllers (`--target source` or `--target <local-vm-name>`):**
   - **Source mode (`noca host controllers start`):** Launches `computer_controller`, `browser_controller`, and `terminal_controller` from `controllers/.venv` bound to `127.0.0.1:8000-8002` with auto-generated loopback ECDSA P-256 TLS certs (reusing `vm.GenerateServiceTLSMaterial`) and a random `0600` bearer token. Works immediately from a `git clone` with zero dependency on signed NVIDIA release archives.
   - **Packaged mode (`noca vm add local --host 127.0.0.1`):** Works out of the box once signed `macos-arm64` archives are published, using Aqua `launchd` (`controllers/run_macos.sh`).
2. **Isolated Apple Silicon VM Target via Existing BYOVM (`--target <byovm-name>`):**
   - Because `noca host prepare --target <name>` reads any `KindLocal` **or** `KindBYOVM` record from `vms.yaml` (using `127.0.0.1` for `KindLocal` and `record.Address` for `KindBYOVM`, plus `vm.ServiceTLSCAPath(record.ID)`), a Mac Studio user who wants OS-level desktop isolation can spin up a disposable Apple Silicon macOS or Linux VM with **Tart** or **Lume** (native Apple `Virtualization.framework`, fast copy-on-write snapshots), register it with existing `noca vm add --kind byovm`, and point `noca host prepare --target <vm>` at it — still with **zero Docker, Colima, Cosign, OpenShell, or Multipass**.

**Inference topology for Mac Studio (`llama.cpp`):**
- **Direct single-endpoint mode (simplest):** `noca-agent` talks directly to `http://127.0.0.1:8080/v1` (e.g., Qwen4 35B A3B running on `llama-server`). Zero router process needed.
- **Direct multi-role mode (no router needed):** `noca host prepare` supports optional per-role flags (`--planner-model`, `--planner-base-url`, `--planner-profile-model`, `--vision-model`, `--vision-base-url`, etc.) so `models.planner` can hit Inkling 2 Mini on `http://127.0.0.1:8081/v1` while `models.default` (computer_use / browser_use / terminal_use) hits Qwen4 35B A3B on `http://127.0.0.1:8080/v1`.
- **Optional NOCA Router mode (`--use-router`):** Uses existing `noca router` on `http://127.0.0.1:8090/v1` (`noca/planning` + `noca/general`) for users who already configure providers/routes via `noca router`.

### Option B (Evaluated & Deferred): Dedicated Tart / Lume Driver Inside `internal/vm/`
- **Idea:** Add a new `KindTart` / `KindLume` lifecycle manager alongside `internal/vm/multipass.go`.
- **Why deferred from v1:** External CLI/image churn in Tart/Lume is orthogonal to removing Docker/Colima/Cosign/OpenShell from the agent plane. Supporting `KindBYOVM` in `noca host prepare` already gives full Tart/Lume compatibility in ~10 lines of Go without coupling NOCA to a third-party VM CLI. Can be added later as a follow-up if desired.

### Option C (Rejected): Swapping Docker/Colima for Podman or Apple `container` CLI Under OpenShell
- **Why rejected:** OpenShell `v0.1.4` (`internal/managedgateway/gateway.go`) hardcodes `compute_driver = "docker"`, Unix `DOCKER_HOST`, BusyBox DNS probing, and a Linux supervisor image. Replacing Docker underneath OpenShell still requires a Linux container VM, OpenShell gateway, supervisor image, and Cosign verification — failing the core goal of a lightweight native macOS stack.

### Option D (Rejected): Mixing Unsandboxed Host Execution Into `noca sandbox` / `noca task`
- **Why rejected:** `internal/sandbox/store_list.go` treats `openshell sandbox list` as the source of truth, `cmd/sandbox.go` and `cmd/task.go` fail closed without a running OpenShell gateway, and mixing unsandboxed host runs into `noca sandbox` blurs a critical security boundary. A dedicated `noca host` command tree keeps the trust boundary explicit and makes rebasing against upstream `NVIDIA/NOCA` nearly conflict-free.

### Honest Tradeoffs Comparison

| Dimension | Upstream Managed (Docker/Colima + OpenShell + Cosign) | Option A1: `noca host` + Same-Mac Controllers | Option A2: `noca host` + Tart/Lume BYOVM |
|---|---|---|---|
| **Dependencies on macOS** | Docker/Colima VM + OpenShell + Cosign + GHCR image + Multipass/VM | Go + Python 3.12 (`uv`) + Chrome + `llama-server` | Same + Tart or Lume (`Virtualization.framework`) |
| **Memory & Startup Overhead** | High (Linux container VM + OpenShell supervisor + optional Multipass VM) | Minimal (~150–300 MB for Python agent + 3 FastAPI services; leaves Mac Studio unified memory free for 35B+ GGUF models) | Moderate (one native Apple Silicon VM; still zero Docker/OpenShell) |
| **Agent Process Isolation** | Strong (OpenShell Linux container + Landlock `task_command` + network policy) | **None** (runs as current macOS user; `task_command` disabled on macOS; fails closed on approvals by default) | **None on agent**, **Strong on desktop/OS target** (snapshot/rollback VM boundary) |
| **Desktop / File Blast Radius** | Isolated to target VM | **High** — acts on logged-in macOS Aqua session & user files (mitigate with default approval prompts, `127.0.0.1` binding, or dedicated macOS user account) | **Low** — isolated to disposable VM desktop & filesystem |
| **Local `llama.cpp` Friction** | High (`host.docker.internal` / `host.openshell.internal` / OpenShell policy) | **Zero** (direct `http://127.0.0.1:8080/v1`, streaming, no API key) | **Zero** (agent stays on host next to `llama-server`) |
| **Upstream Mergeability** | Baseline | **Very High** (additive `internal/hostrunner/`, `cmd/host.go`, plus ~60 lines of guarded changes in `agent/` and `controllers/`) | **Very High** (same code as A1) |

### Local `llama.cpp` Compatibility Notes (Qwen4 35B A3B & Inkling 2 Mini)

1. **Built-in compatibility profiles already exist** (`agent/src/noca_agent/compatibility.py:21-52`):
   - `qwen4-35b-a3b` matches `_QWEN_FLAT` -> `flat_actions=True`, `constrained_planner_schema=True`, `repair_json_arguments=True`, `retry_without_patterns=True` (`coordinate_scale="pixels"`).
   - `inkling-2-mini` matches `constrained_planner_schema=True` (`coordinate_scale="pixels"`).
   - `agent/examples/models/qwen4-35b-a3b.toml` and `agent/examples/models/inkling-2-mini.toml` already exist as reference configs.
2. **Model ID / `--alias` trap with `llama-server`:**
   - `compatibility.py:64-72` matches canonical names (`qwen4-35b-a3b`, `inkling-2-mini`) after stripping provider prefixes (`provider:model` or `org/model`).
   - If `llama-server` is launched without `--alias` (e.g., serving `Qwen4-35B-A3B-Q4_K_M.gguf`), `compatibility()` falls back to default OpenAI settings (`flat_actions=None`, `constrained_planner_schema=False`), which degrades Qwen4 tool calling!
   - **Fix in our plan:** `noca host prepare` exposes `--profile-model` (and `--planner-profile-model`, etc.) written to `profile_model = "local:qwen4-35b-a3b"` / `"local:inkling-2-mini"` in `config.toml`, AND docs recommend launching `llama-server --alias qwen4-35b-a3b --jinja` (Jinja chat template is required by `llama.cpp` for OpenAI tool-calling).
3. **API mode & streaming:**
   - `llama-server` implements `/v1/chat/completions` (`api = "chat"`), NOT OpenAI Responses API (`api = "responses"`). `noca host prepare` defaults to `api = "chat"` and `stream = true` (prevents HTTP timeouts during long thinking/reasoning generations; `StreamingChatModel` in `agent/src/noca_agent/executor.py:340` handles streamed assembly transparently).
4. **Vision (`mmproj`) requirement for `computer_use`:**
   - Screenshot observation passes image content blocks in chat messages. Qwen4 35B A3B / Inkling 2 Mini must be served with their multimodal projector (`--mmproj ...`) for `computer_use` visual targeting, OR a vision-capable model can be configured on `[models.computer_use]` / `[models.vision]` while a text-only model serves `[models.planner]` / `[models.terminal_use]`.

---

## 3. Execution-Ready File-by-File Build Plan

Implement in the exact order below (Steps 1 -> 5). Every file path, symbol, flag, and invariant is specified so no architectural guessing is required.

---

### Step 1: Minimal Export in `internal/vm` (1 file modified)

#### Modify `internal/vm/service_tls.go`
- **Change:** Export `generateServiceTLSMaterial` as `GenerateServiceTLSMaterial(host string, now time.Time) (*ServiceTLSMaterial, error)` (or add an exported wrapper calling `generateServiceTLSMaterial`).
- **Why:** Allows `internal/hostrunner` to generate loopback ECDSA P-256 CA + server TLS certificates (`DNSNames: ["localhost"]`, `IPAddresses: ["127.0.0.1"]`) with identical X.509 properties as `noca vm add local`, without duplicating certificate generation code.
- **No behavior change** to any existing `internal/vm` callers.

---

### Step 2: Surgical Python Agent Fixes for macOS & Host Mode (5 files modified, 2 test files updated/added)

Keep all Linux security guarantees 100% intact. Never fall back to an unguarded `task_command` shell.

#### 2.1 Modify `agent/src/noca_agent/task_command.py`
- **Add helper function:**
  ```python
  def task_command_supported() -> bool:
      """Return True only on Linux architectures where Landlock+seccomp write guard is available."""
      return sys.platform == "linux" and platform.machine() in ("x86_64", "aarch64")
  ```
  (Import `platform` at top of module.)
- **Keep `run_local_command()` strictly fail-closed** at lines 37–41 (`if sys.platform != "linux": raise ServiceError("task_write_guard_unavailable", ...)`). Do NOT weaken it.

#### 2.2 Modify `agent/src/noca_agent/config.py`
1. **Line 24 (`_ROUTER_URL` -> `_ROUTER_URLS`):**
   - Replace single `_ROUTER_URL` equality checks at lines 446 and 463 with membership in:
     ```python
     _ROUTER_URLS = frozenset({
         "http://host.openshell.internal:8090/v1",
         "http://127.0.0.1:8090/v1",
     })
     ```
     (Keep `_ROUTER_URL = "http://host.openshell.internal:8090/v1"` exported if any internal caller/test imports `_ROUTER_URL` directly.)
2. **Line 202 (`TransferSettings`):**
   - Add `enabled: bool = True` to `TransferSettings`:
     ```python
     class TransferSettings(SettingsModel):
         enabled: bool = True
         relay_socket: Path = Path("/sandbox/.noca/mcp/relay/socket")
     ```
   - Default `True` preserves 100% backward compatibility with all existing configs and tests. When `noca host prepare` writes `[transfer]\nenabled = false`, host-mode agents won't expose unusable OpenShell relay tools.

#### 2.3 Modify `agent/src/noca_agent/profiles.py`
1. Import `task_command_supported` from `.task_command`.
2. **Update `profile_instructions` signature (line 96):**
   ```python
   def profile_instructions(
       profile: str,
       scale: int | None = None,
       *,
       include_local_tools: bool | None = None,
       include_transfer_tools: bool = True,
   ) -> str:
   ```
   - When `include_local_tools is None`, default to `task_command_supported()`.
   - When `profile == "terminal_use"` and `not include_local_tools`: return a dedicated instruction string for target-only terminal mode that omits mentions of `task_command`, `local_file`, and `local_command` and explicitly instructs the executor to run commands and file operations via `terminal` (on the target controller).
   - When `not include_transfer_tools`: strip/omit any instruction sentence telling the model to use `transfer_artifact`.
   - When `include_local_tools=True` and `include_transfer_tools=True` (Linux default): return the **exact** existing `PROFILE_INSTRUCTIONS[profile]` string so `test_profiles.py:103` passes unchanged.
3. **Update `profile_tools` signature (line 118):**
   ```python
   def profile_tools(
       profile: str,
       clients: ServiceClients,
       workspace: Path,
       *,
       include_local_tools: bool | None = None,
       include_transfer_tools: bool = True,
   ):
   ```
   - When `include_local_tools is None`, default to `task_command_supported()`.
   - For `"computer_use"`: include `transfer_artifact, transfer_status` only if `include_transfer_tools` is `True`.
   - For `"terminal_use"`:
     - Always include `clients.terminal` and `wait`.
     - Include `local_file, task_command, local_command` only if `include_local_tools` is `True`.
     - Include `transfer_artifact, transfer_status` only if `include_transfer_tools` is `True`.
   - For `"browser_use"`: unchanged (`[clients.browser, wait]`).

#### 2.4 Modify `agent/src/noca_agent/executor.py`
- Import `task_command_supported` from `.task_command`.
- At line 997:
  ```python
  local_tools = task_command_supported()
  transfer_tools = settings.transfer.enabled
  guidance = profile_instructions(
      profile,
      scale,
      include_local_tools=local_tools,
      include_transfer_tools=transfer_tools,
  )
  ```
- At line 1015:
  ```python
  tools=[
      *profile_tools(
          profile,
          clients,
          workspace,
          include_local_tools=local_tools,
          include_transfer_tools=transfer_tools,
      ),
      inspect_image,
      step_details,
      recall_context,
      *(visual_tools(hooks.observations, scale) if profile == "computer_use" else []),
  ],
  ```

#### 2.5 Modify `agent/src/noca_agent/orchestrator.py` (or `planner.py`)
- In `orchestrator.py` where `execution_context` / `_context()` is assembled (around line 625):
  - When `not task_command_supported()` (e.g., macOS host execution), include an explicit note in `execution_environment` (e.g., `"local_task_command_available": False`, `"terminal_note": "task_command is unavailable on this host OS; assign shell and file work to terminal_use using the target terminal tool."`), and when `not self.settings.transfer.enabled`, note `"transfer_artifact_available": False`.
  - This respects `planner.py:299` (`"Respect the supplied execution_environment capabilities and restrictions"`) without altering the base `PLAN_INSTRUCTIONS` string or breaking existing planner prompt snapshot tests.

#### 2.6 Add / Update Python Tests (`agent/tests/test_profiles.py`, `agent/tests/test_config.py`)
- In `test_profiles.py`:
  - Verify `profile_tools("terminal_use", ..., include_local_tools=False, include_transfer_tools=False)` returns ONLY `{"terminal", "wait"}`.
  - Verify `profile_tools("computer_use", ..., include_transfer_tools=False)` returns `{"computer", "computer_action", "accessibility", "wait"}`.
  - Verify `profile_instructions("terminal_use", include_local_tools=False)` does NOT mention `task_command` or `local_file`.
  - Verify monkeypatching `noca_agent.task_command.sys.platform = "darwin"` causes `task_command_supported()` to return `False` and `profile_tools("terminal_use", ...)` to omit `task_command` / `local_command` / `local_file`.
- In `test_config.py`:
  - Verify `[transfer]\nenabled = false` parses cleanly and defaults to `True` when omitted.
  - Verify `_router_alias` recognizes `http://127.0.0.1:8090/v1` in addition to `http://host.openshell.internal:8090/v1`.

---

### Step 3: Surgical Controller Loopback-Bind Fix (2 files modified)

#### 3.1 Modify `controllers/browser_controller/launcher.py`
- Around lines 80–88:
  ```python
  host = os.getenv("BROWSER_HOST", "0.0.0.0")
  port = int(os.getenv("BROWSER_PORT", "8001"))
  uvicorn.run(
      app,
      host=host,
      port=port,
      log_level="info",
      ws="websockets",
      ws_max_size=1024 * 1024 * 1024,
      **tls_kwargs,
  )
  ```
- Preserves default `0.0.0.0:8001` for remote/VM targets; enables `BROWSER_HOST=127.0.0.1` for local Mac Studio runs.

#### 3.2 Modify `controllers/terminal_controller/launcher.py`
- Around lines 46–58: read `host = os.getenv("TERMINAL_HOST", "0.0.0.0")` and `port = int(os.getenv("TERMINAL_PORT", "8002"))` (matching `terminal_controller/core/config.py` and `run_server.py`) and log `scheme://host:port`.
- Note: `computer_controller/run_server.py` already honors `COMPUTER_INTERACTION_HOST` and `COMPUTER_INTERACTION_PORT`.

---

### Step 4: New Go Package `internal/hostrunner` (5 new files + unit tests)

Create `internal/hostrunner/` with **zero imports** of `internal/openshell`, `internal/managedgateway`, `internal/sandbox`, `internal/sandboxpkg`, `internal/mcpbroker`, or `internal/guardrail`.

#### 4.1 `internal/hostrunner/paths.go`
Defines deterministic host-runner filesystem layout under `~/.noca/host-agent/` (overridable via `Options.Dir` or `NOCA_HOST_AGENT_DIR` for tests):
- `RootDir`: `~/.noca/host-agent` (mode `0700`)
- `ConfigPath`: `<root>/config.toml` (mode `0600`)
- `SettingsPath`: `<root>/settings.json` (mode `0600`, stores non-secret metadata only)
- `TokenPath`: `<root>/service-auth-token` (mode `0600`, **raw token bytes with NO trailing newline** to satisfy `agent/src/noca_agent/credentials.py:195`)
- `StateDir`: `<root>/state` (mode `0700`)
- `ControllersDir`: `<root>/controllers` (mode `0700`) containing:
  - `ca.crt` (`0600`), `server.crt` (`0600`), `server.key` (`0600`)
  - `service-auth-token` (`0600`, raw token bytes, no trailing newline)
  - `state.json` (`0600`, PIDs + start timestamps + bound host/ports + controllers repo dir)
  - `logs/computer.log`, `logs/browser.log`, `logs/terminal.log`
- **Critical macOS symlink invariant:** Provide helper `CanonicalDir(path string) (string, error)` that creates `path` (`0700`) and returns `filepath.EvalSymlinks(path)`. Every absolute path written into `config.toml` (`auth_token_file`, `ca_file`, `state_dir`, `mcp.registry_file`) MUST pass through `CanonicalDir` / `filepath.EvalSymlinks` so macOS `/var -> /private/var` or `/tmp -> /private/tmp` never trips `credentials.py:162-164`.

#### 4.2 `internal/hostrunner/config.go`
- **Types:**
  ```go
  type RoleModel struct {
      Model        string `json:"model"`
      BaseURL      string `json:"base_url"`
      API          string `json:"api,omitempty"`           // "chat" (default) or "responses"
      ProfileModel string `json:"profile_model,omitempty"` // e.g. "local:qwen4-35b-a3b"
      APIKeyEnv    string `json:"api_key_env,omitempty"`   // env var NAME only, never value
      Stream       *bool  `json:"stream,omitempty"`        // default true
  }

  type PrepareOptions struct {
      RootDir           string               // default ~/.noca/host-agent
      Target            string               // "source" (default if source controllers active), or registered VM name (KindLocal or KindBYOVM)
      DefaultModel      RoleModel            // required unless UseRouter=true
      RoleOverrides     map[string]RoleModel // optional keys: "planner", "computer_use", "browser_use", "terminal_use", "vision"
      UseRouter         bool                 // if true, points default -> noca/general and planner -> noca/planning at http://127.0.0.1:8090/v1
      MCPRegistryFile   string               // optional path to servers.yaml
      AgentBin          string               // optional explicit path to noca-agent binary
      RequestTimeoutSec float64              // default 120 (generous for local 35B+ llama.cpp inference)
  }

  type Settings struct {
      Version         int                  `json:"version"`
      TargetKind      string               `json:"target_kind"` // "source", "local", or "byovm"
      TargetName      string               `json:"target_name"`
      TargetHost      string               `json:"target_host"` // "127.0.0.1" for source/local; record.Address for byovm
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
  ```
- **Target resolution (`Prepare`):**
  1. If `Target == "source"`: verify `<root>/controllers/ca.crt` and `<root>/controllers/service-auth-token` exist (if not, return actionable error telling user to run `noca host controllers start`). Set `TargetHost = "127.0.0.1"`.
  2. Otherwise, load `vm.NewStore()` and look up `record` by `Target` (or auto-select the single `KindLocal` record if `Target == ""` and no source controllers exist):
     - Accept `vm.KindLocal` (use `TargetHost = "127.0.0.1"` so loopback works even when the Mac's LAN IP changes) AND `vm.KindBYOVM` (use `TargetHost = record.Address`, enabling Tart/Lume VMs).
     - Reject `vm.KindMultipass` with a clear message (or allow any `ServiceTransportHTTPS` BYOVM; keeping `KindLocal` + `KindBYOVM` explicit is cleanest).
     - Require `record.ServiceTransport == vm.ServiceTransportHTTPS` and non-empty `record.ServiceAuthToken` and existing `vm.ServiceTLSCAPath(record.ID)`.
     - Write `strings.TrimSpace(record.ServiceAuthToken)` (strictly NO trailing newline!) atomically to `<root>/service-auth-token` (`0600`).
- **Model resolution (`Prepare`):**
  - If `UseRouter == true`:
    - Load `~/.noca/router.yaml` via `router.LoadConfig(...)` (optional check: warn if missing or no routes configured).
    - Set `[models.default]` -> `base_url = "http://127.0.0.1:8090/v1"`, `model = "noca/general"`, `api = "chat"`, `stream = true`, and populate `profile_model` from the resolved route (`<provider>:<upstream_model>`) if present.
    - Set `[models.planner]` -> `base_url = "http://127.0.0.1:8090/v1"`, `model = "noca/planning"`, `api = "chat"`, `stream = true`, with resolved `profile_model` if present.
  - Otherwise:
    - Validate `DefaultModel.Model != ""` and `DefaultModel.BaseURL != ""` (must be `http://` or `https://`; warn on stderr if `base_url` looks like a local `llama-server` URL missing `/v1`, e.g., `http://127.0.0.1:8080`, without mutating silently or provide clear validation).
    - Default `API = "chat"`, `Stream = true`.
- **Generated `config.toml` schema (strictly matches `agent/src/noca_agent/config.py`, which has `extra="forbid"`!):**
  ```toml
  state_dir = "/Users/<user>/.noca/host-agent/state"

  [models.default]
  api = "chat"
  model = "qwen4-35b-a3b"
  profile_model = "local:qwen4-35b-a3b"
  base_url = "http://127.0.0.1:8080/v1"
  stream = true

  # Optional per-role override (e.g., Inkling 2 Mini planner on a second llama-server)
  [models.planner]
  api = "chat"
  model = "inkling-2-mini"
  profile_model = "local:inkling-2-mini"
  base_url = "http://127.0.0.1:8081/v1"
  stream = true

  [services]
  computer_use_url = "https://127.0.0.1:8000"
  browser_url = "https://127.0.0.1:8001"
  terminal_use_url = "https://127.0.0.1:8002"
  ca_file = "/Users/<user>/.noca/host-agent/controllers/ca.crt"
  auth_token_file = "/Users/<user>/.noca/host-agent/service-auth-token"
  timeout_seconds = 60

  [transfer]
  enabled = false

  [limits]
  request_timeout_seconds = 120
  ```
  - If `MCPRegistryFile != ""`, also emit:
    ```toml
    [mcp]
    registry_file = "<resolved-path>"
    ```
  - **Strict security invariants:**
    - Use proper TOML string escaping (use `strconv.Quote` or `github.com/pelletier/go-toml/v2` if already in `go.mod`; check `go.mod` before adding any new dependency — `strconv.Quote` for basic strings avoids adding any dependency!).
    - NEVER write literal API keys or bearer tokens into `config.toml` or `settings.json`.
    - Atomic write (`os.CreateTemp` in target dir -> `Chmod(0600)` -> write -> `Sync` -> `Close` -> `Rename`) so partial files or world-readable permissions never exist.

#### 4.3 `internal/hostrunner/controllers.go`
Local source-mode controller supervisor so Mac Studio users can run `controllers/` straight from a fork checkout without needing NVIDIA's signed GitHub Release archives:
- `StartControllers(ctx, ControllerStartOptions) (*ControllerState, error)`:
  - Options: `RootDir`, `ControllersDir` (default: detect `./controllers` or `NOCA_CONTROLLERS_DIR`), `PythonBin` (default: `<ControllersDir>/.venv/bin/python`), `Host` (default `"127.0.0.1"`), `ComputerPort` (`8000`), `BrowserPort` (`8001`), `TerminalPort` (`8002`), `BrowserExecutable` (optional), `WaitTimeout` (`20s`).
  - Refuse if already running (check PIDs alive & owned by current user).
  - Ensure TLS material (`ca.crt`, `server.crt`, `server.key`) exists in `<root>/controllers/` using `vm.GenerateServiceTLSMaterial(opts.Host, time.Now())` (`0600`), and generate a 32-byte crypto-random hex bearer token into `<root>/controllers/service-auth-token` (`0600`, **NO trailing newline**).
  - Spawn 3 detached background processes (`Setsid: true` on Unix) with stdout/stderr redirected to `<root>/controllers/logs/{computer,browser,terminal}.log`:
    1. **Computer controller:** `python -m computer_controller.run_server` with `cwd = <ControllersDir>` and env:
       - `COMPUTER_INTERACTION_HOST=<host>`, `COMPUTER_INTERACTION_PORT=<computerPort>`
       - `NOCA_SERVICE_TLS_CERT_FILE=<server.crt>`, `NOCA_SERVICE_TLS_KEY_FILE=<server.key>`
       - `NOCA_SERVICE_AUTH_TOKEN_FILE=<service-auth-token>`, `NOCA_SERVICE_AUTH_PUBLIC_DOCS=false`
    2. **Browser controller:** `python browser_controller/launcher.py` with `cwd = <ControllersDir>` and env:
       - `BROWSER_HOST=<host>`, `BROWSER_PORT=<browserPort>`
       - `BROWSER_USER_DATA_DIR=<root>/controllers/browser-profile`
       - `BROWSER_EXECUTABLE_PATH=<BrowserExecutable>` (if set)
       - Same `NOCA_SERVICE_TLS_*` and `NOCA_SERVICE_AUTH_*` env vars.
    3. **Terminal controller:** `python terminal_controller/run_server.py` with `cwd = <ControllersDir>` and env:
       - `TERMINAL_HOST=<host>`, `TERMINAL_PORT=<terminalPort>`, `TERMINAL_USE_RELOAD=false`
       - Same `NOCA_SERVICE_TLS_*` and `NOCA_SERVICE_AUTH_*` env vars.
  - Persist `state.json` (`0600`) with PIDs, command metadata, ports, and log paths.
  - Poll `/health/live` (port 8000) and `/health` (ports 8001, 8002) with the generated CA + bearer token until all 3 respond or `WaitTimeout` expires (on timeout, kill spawned children, include last lines of failing log in error).
  - Also probe `/health/ready` on port 8000 (non-fatal warning if Screen Recording or Accessibility permissions are not yet granted on macOS — print the exact permission names and macOS Privacy & Security pane instructions!).
- `StopControllers(rootDir string) error`:
  - Read `state.json`, send `SIGTERM` to each running process group (wait up to 5s, then `SIGKILL`), remove `state.json`.
- `ControllersStatus(ctx, rootDir string) (*ControllerStatusReport, error)`:
  - Reports process liveness + live HTTPS probe results for all 3 controllers + `/health/ready` permission diagnostics.

#### 4.4 `internal/hostrunner/agent.go`
- `ResolveAgentBin(configured string) (string, error)`:
  - Resolution order: explicit `configured` -> `NOCA_AGENT_BIN` env -> `./agent/.venv/bin/noca-agent` (if executable) -> `exec.LookPath("noca-agent")`.
  - If not found, return clear setup instructions (`cd agent && uv venv --python 3.12 && uv pip install -e .`).
- `RunAgent(ctx, settings *Settings, args []string, stdin io.Reader, stdout, stderr io.Writer) error`:
  - Invokes `<agentBin> --config <settings.ConfigPath> <args...>`.
  - Injects API keys ONLY via process environment (never on disk or argv):
    - If `settings.DefaultModel.APIKeyEnv != ""` -> read `os.Getenv(name)`, pass as `NOCA_AGENT_MODELS__DEFAULT__API_KEY=<val>`.
    - For each role in `settings.RoleOverrides` with `APIKeyEnv != ""` -> pass `NOCA_AGENT_MODELS__<UPPER_ROLE>__API_KEY=<val>`.
  - Propagates exact exit code from `noca-agent` so scripting and JSON output work identically to `noca-agent`.

#### 4.5 `internal/hostrunner/probe.go`
- `ProbeServices(ctx, settings *Settings) ([]ServiceProbeResult, error)`:
  - Builds an `*http.Client` pinned strictly to `settings.CACertPath` (`x509.CertPool`, `MinVersion: tls.VersionTLS12`), with `Authorization: Bearer <token>`.
  - Probes:
    - `https://<host>:8000/health/live` and `https://<host>:8000/health/ready` (parses JSON permission diagnostics on macOS: `screen_recording`, `accessibility`, `session_unlocked` if returned)
    - `https://<host>:8001/health`
    - `https://<host>:8002/health`
- `ProbeModelEndpoint(ctx, role string, model RoleModel) ModelProbeResult`:
  - Non-mutating `GET <base_url>/models` check (with Bearer header if `APIKeyEnv` is set) to verify `llama-server` (or `noca router`) is reachable and report whether `model.Model` appears in the returned model list (helpful when `llama-server` is missing `--alias`!).

#### 4.6 Unit Tests (`internal/hostrunner/*_test.go`)
- `config_test.go`:
  - `Prepare` with `KindLocal` record -> forces `127.0.0.1`, writes `0600` token with **no trailing newline**, resolves symlinks on paths, writes `[transfer]\nenabled = false`, omits secrets from `config.toml` and `settings.json`.
  - `Prepare` with `KindBYOVM` record -> uses `record.Address` (validating Tart/Lume BYOVM flow).
  - `Prepare` with `Target="source"` -> uses `<root>/controllers/ca.crt` and token.
  - `Prepare` with per-role overrides (`planner` = Inkling 2 Mini on `:8081`, `default` = Qwen4 35B A3B on `:8080`) -> renders both `[models.default]` and `[models.planner]` with `profile_model`.
  - `Prepare` with `UseRouter=true` -> renders `http://127.0.0.1:8090/v1` with `noca/general` and `noca/planning`.
  - Symlink resolution test: create temp dir via symlink, verify paths in `config.toml` contain the `EvalSymlinks`-resolved real path.
- `probe_test.go`:
  - Local `httptest.NewUnstartedServer` using `vm.GenerateServiceTLSMaterial("127.0.0.1", time.Now())` -> verifies TLS pinning, Bearer token header, `/health/live`, `/health/ready`, and `/v1/models` probe.
- `agent_test.go`:
  - Fake executable script asserting `--config <path>` comes before subcommand args and `NOCA_AGENT_MODELS__DEFAULT__API_KEY` (and `NOCA_AGENT_MODELS__PLANNER__API_KEY`) are passed only in env, never in TOML.

---

### Step 5: New Go CLI Surface (`cmd/host.go`, `cmd/host_test.go`)

Add `cmd/host.go` and register `hostCmd` on `rootCmd` in `init()`. **Zero edits** to `cmd/gateway_managed.go`, `cmd/sandbox.go`, `cmd/task.go`, or `cmd/vm.go`.

#### Command Tree & Exact Flags

```text
noca host
├── controllers
│   ├── start   [--controllers-dir <dir>] [--python <path>] [--host 127.0.0.1]
│   │           [--computer-port 8000] [--browser-port 8001] [--terminal-port 8002]
│   │           [--browser-executable <path>]
│   ├── status
│   └── stop
├── prepare     [--target <source|vm-name>]
│               [--model <id>] [--base-url <url>] [--profile-model <provider:model>]
│               [--api chat|responses] [--api-key-env <ENV>] [--stream=true]
│               [--planner-model <id>] [--planner-base-url <url>] [--planner-profile-model <id>]
│               [--vision-model <id>] [--vision-base-url <url>] [--vision-profile-model <id>]
│               [--use-router]
│               [--mcp-registry <path>] [--agent-bin <path>] [--request-timeout 120]
├── check       [--probe]            # Runs `noca-agent config --check`; `--probe` also probes controllers + /v1/models
├── run         --task-id <id> --query <text> [--mode sequential|parallel] [--approve-tools]
├── resume      --task-id <id>
├── status      --task-id <id>
├── result      --task-id <id>
├── events      --task-id <id> [--after 0] [--limit 100]
├── pause       --task-id <id>
├── stop        --task-id <id>
├── respond     --task-id <id> --request-id <id> (--answer <text> | --decision approve|deny)
├── replan      --task-id <id> --message <text>
├── list
├── lite-start  [--task-id <id>]
├── lite-view   --task-id <id>
├── lite-tools
├── lite-request --task-id <id> --service <computer|browser|terminal> --path <route> [--body <json>]
├── lite-status --task-id <id>
├── lite-terminate --task-id <id> [--status succeeded|failed|interrupted]
└── agent       -- <raw noca-agent args...>
```

#### CLI Behavior & UX Guardrails
1. **Explicit unsandboxed warning (stderr only, never stdout):** On `prepare`, `run`, `resume`, `lite-start`, `lite-request`, `lite-view`, and `agent`, emit a single concise warning line to `os.Stderr`:
   `Warning: noca host runs noca-agent directly on the host without OpenShell container isolation.`
   Keep `os.Stdout` clean so JSON output from `noca-agent` stays machine-parseable!
2. **Default-safe execution:** `noca host run` defaults `--mode sequential` and **does NOT set `--approve-tools`** unless the user explicitly passes `--approve-tools`.
3. **End-to-end operator workflow on Mac Studio (zero Docker/Colima/Cosign/OpenShell/Multipass):**
   ```bash
   # 1. Start llama.cpp on the Mac Studio (example: Qwen4 35B A3B + optional Inkling 2 Mini)
   llama-server -m /models/Qwen4-35B-A3B-Q4_K_M.gguf --mmproj /models/mmproj-Qwen4.gguf \
     --alias qwen4-35b-a3b --jinja --host 127.0.0.1 --port 8080 -c 65536
   # Optional second server for planner role:
   llama-server -m /models/Inkling-2-Mini-Q4_K_M.gguf \
     --alias inkling-2-mini --jinja --host 127.0.0.1 --port 8081 -c 65536

   # 2. One-time Python env setup (from repo root)
   (cd agent && uv venv --python 3.12 && uv pip install -e .)
   (cd controllers && uv venv --python 3.12 && uv pip install -r requirements.txt)

   # 3. Start local macOS controllers bound strictly to 127.0.0.1:8000-8002
   noca host controllers start

   # 4. Prepare host runner config (single-model OR dual-model)
   noca host prepare \
     --target source \
     --model qwen4-35b-a3b \
     --base-url http://127.0.0.1:8080/v1 \
     --profile-model local:qwen4-35b-a3b \
     --planner-model inkling-2-mini \
     --planner-base-url http://127.0.0.1:8081/v1 \
     --planner-profile-model local:inkling-2-mini

   # 5. Verify config, macOS permissions (/health/ready), and llama-server /v1/models
   noca host check --probe

   # 6. Run a real NOCA task (approval-gated by default; add --approve-tools for autonomous mode)
   noca host run --task-id demo-1 --query "Open Example Domain in Chrome and read the heading"
   ```
   *(And for Option A2 isolation with a Tart/Lume VM: register the VM once with `noca vm add --kind byovm ...`, then run `noca host prepare --target <vm-name> ...` — no `controllers start` on the host Mac!)*

#### CLI Tests (`cmd/host_test.go`)
- Verify `hostCmd` and all subcommands register on `rootCmd` without flag collisions.
- Verify `noca host prepare` and `noca host check` work with `NOCA_HOST_AGENT_DIR` + `HOME` pointed to `t.TempDir()` and **zero** Docker, Cosign, OpenShell, or Multipass binaries in `PATH` (`t.Setenv("PATH", ...)`).
- Verify warning goes to `stderr` only and does not corrupt `stdout` JSON.

---

## 4. Verification Plan

### 4.1 Automated Checks Runnable on Linux CI / Cloud VM (Builder Pass)
1. **Go unit & integration tests:**
   ```bash
   go test ./internal/hostrunner/... ./cmd/... ./internal/vm/...
   go test ./...
   ```
2. **Go cross-compilation sanity check for Apple Silicon macOS:**
   ```bash
   GOOS=darwin GOARCH=arm64 go build ./...
   ```
3. **Python agent tests (including new non-Linux / transfer-disabled cases):**
   ```bash
   (cd agent && pytest tests/test_profiles.py tests/test_config.py tests/test_task_command.py)
   ```
4. **Python controller syntax / unit checks:**
   ```bash
   python3 -m py_compile controllers/browser_controller/launcher.py controllers/terminal_controller/launcher.py
   ```
5. **Zero-Docker / Zero-OpenShell / Zero-Cosign isolation test:**
   - Run `noca host prepare` + `noca host check` (with fake `noca-agent` or real Python `noca-agent config --check`) with `PATH` stripped of `docker`, `colima`, `cosign`, `openshell`, and `multipass`.

### 4.2 Manual Runtime Testing Required on Real Apple Silicon macOS (Cannot Be Verified on Linux)

The builder pass on Linux **cannot** test the following; they must be verified live on the Mac Studio:

1. **macOS TCC Permissions & Aqua Session (`computer_controller` on `:8000`):**
   - Confirm `noca host controllers start` runs inside an unlocked GUI Aqua session (not headless SSH) and that Screen Recording + Accessibility permissions granted to the terminal / Python binary turn `/health/ready` green.
   - Verify `SCScreenshotManager` screenshot capture, Quartz cursor compositing, click/type/hotkey injection, and Accessibility semantic tree (`pyobjc`) work end-to-end on Apple Silicon.
2. **macOS Controller Dependency Installation (`controllers/.venv`):**
   - Verify `uv pip install -r controllers/requirements.txt` succeeds cleanly on `darwin/arm64` Python 3.12 (specifically `pyobjc-framework-ScreenCaptureKit`, `pyobjc-framework-Quartz`, `pyobjc-framework-ApplicationServices`, `browser-use==0.9.1`).
3. **macOS Chrome / CDP Launch (`browser_controller` on `:8001`):**
   - Verify `browser_controller` detects `/Applications/Google Chrome.app` (or `--browser-executable`) and binds strictly to `127.0.0.1:8001` (`lsof -iTCP:8001 -sTCP:LISTEN` shows `127.0.0.1`, not `*`).
4. **Symlink & Token Strictness on APFS:**
   - Verify `noca-agent --config ~/.noca/host-agent/config.toml config --check` passes `credentials.py` symlink and newline checks on macOS (including when `TMPDIR` is under `/var/folders/...` -> `/private/var/folders/...`).
5. **Live `llama-server` Tool Calling & Visual Targeting Loop (Qwen4 35B A3B & Inkling 2 Mini):**
   - Run a real `noca host lite-view` + `noca host run` against live `llama-server` (`--jinja --alias qwen4-35b-a3b` and `--alias inkling-2-mini`) to verify:
     - Streaming chat completion assembly (`StreamingChatModel`),
     - Flat action schema & JSON argument repair on Qwen4 35B A3B,
     - Constrained planner schema on Inkling 2 Mini,
     - Screenshot zoom / pixel coordinate clicking accuracy on Retina HiDPI displays (logical points vs backing-pixel scaling in `controllers/computer_controller/platforms/macos/visual.py`),
     - Absence of any `task_write_guard_unavailable` or `transfer_artifact` errors during `terminal_use` / `computer_use` tasks.
6. **Optional Option A2 Verification (Tart / Lume BYOVM):**
   - Register a Tart or Lume macOS/Linux VM with `noca vm add --kind byovm`, run `noca host prepare --target <vm>`, and execute a task targeting the isolated VM while `llama-server` and `noca-agent` run natively on the Mac Studio host.
