# macOS host runner (`noca host`)

Run NOCA on an Apple Silicon Mac **without Docker, Colima, Cosign, or OpenShell**. The agent runs natively via Python (`noca-agent`); target controllers run on loopback (`127.0.0.1:8000–8002`) or on a registered BYOVM (Tart/Lume).

See `docs/macos-lightweight-plan.md` for the full architecture audit and design rationale.

## Prerequisites (Mac Studio)

- macOS 14+ on Apple Silicon, unlocked Aqua session
- Go `noca` CLI built from this repo
- Python 3.12+ with `uv`
- Google Chrome (for browser tasks)
- Local OpenAI-compatible endpoint (`llama-server`, MLX, etc.) on e.g. `http://127.0.0.1:8010/v1`

Grant **Screen Recording** and **Accessibility** to the terminal/Python process that runs the computer controller.

## One-time setup

```bash
# From repo root
cd agent && uv venv --python 3.12 && uv pip install -e .
cd ../controllers && uv venv --python 3.12 && uv pip install -r requirements.txt
```

Optional packaged controllers instead of source mode:

```bash
noca vm add local --host 127.0.0.1
noca vm services start --vm <name>
```

## Source-mode controllers (loopback)

```bash
noca host controllers start --host 127.0.0.1
noca host controllers status
```

This writes TLS material and a bearer token under `~/.noca/host-agent/controllers/`.

## Prepare agent config

**Single local model (direct `llama-server`):**

```bash
noca host prepare \
  --target source \
  --model qwen4-35b-a3b \
  --base-url http://127.0.0.1:8010/v1 \
  --profile-model local:qwen4-35b-a3b
```

**Dual models (planner + vision) on separate ports:**

```bash
noca host prepare \
  --target source \
  --model qwen4-35b-a3b \
  --base-url http://127.0.0.1:8010/v1 \
  --profile-model local:qwen4-35b-a3b \
  --planner-model inkling-2-mini \
  --planner-base-url http://127.0.0.1:8011/v1 \
  --planner-profile-model local:inkling-2-mini
```

**Optional NOCA router** (when `~/.noca/router.yaml` defines `noca/general` and `noca/planning`):

```bash
noca host prepare --target source --use-router
```

**Isolated VM target (Tart/Lume BYOVM):**

```bash
noca vm add --kind byovm --name lab --address <vm-ip> ...
noca host prepare --target lab --model ... --base-url ...
```

## Verify and run

```bash
noca host check --probe
noca host run --task-id demo-1 --query "Open example.com in Chrome" --mode sequential
noca host status --task-id demo-1
noca host events --task-id demo-1
```

Add `--approve-tools` only when you intend autonomous tool execution without per-action approval.

## Configuration layout

| Path | Purpose |
|------|---------|
| `~/.noca/host-agent/config.toml` | `noca-agent` config (no secrets in file) |
| `~/.noca/host-agent/settings.json` | Host runner metadata |
| `~/.noca/host-agent/service-auth-token` | Controller bearer token (`0600`, no trailing newline) |
| `~/.noca/host-agent/state/` | Task store |

Override root with `NOCA_HOST_AGENT_DIR` for tests.

## `llama-server` notes

- Use `--alias qwen4-35b-a3b` / `--alias inkling-2-mini` so `profile_model` compatibility profiles apply.
- Router provider `base_url` must omit `/v1`; direct agent `base_url` must include `/v1`.
- For `computer_use`, serve vision models with `--mmproj` when required.

## Security

`noca host` runs **outside** OpenShell isolation. Controllers act as the logged-in macOS user. Prefer loopback binding (`127.0.0.1`), default approval gating, and a dedicated macOS user account for autonomous runs.