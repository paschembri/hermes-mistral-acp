# Mistral Vibe ACP for Hermes Agent

A community model provider that uses the local Mistral Vibe CLI over Agent Client Protocol (ACP). Hermes owns the conversation, structured tool calls, approvals, execution and streaming display. This is an independent integration, not endorsed by Mistral or Nous Research. It does not use the separate `mistral-vibe` HTTP plugin.

## Install

Requires Hermes Agent **0.23.4 or newer** (developed against **1.0.0**), `uv`, and **Mistral Vibe 3.1.2**. The release was tested on macOS. Install and sign in to Vibe first:

```sh
uv tool install mistral-vibe==3.1.2
vibe --setup
hermes plugins install Thorballer/hermes-mistral-acp --enable
```

Select **Mistral Vibe (ACP)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mistral-acp -m deepseek-v4-1-flash-1017`. Model choices are Mistral Large 4, GLM 5.3, GLM 5.3 Flash, and DeepSeek V4.1 Flash, subject to Vibe's session model configuration and your Mistral account. The plugin only accepts a model that the Vibe session actually offers (its fetched catalog plus any `[[models]]` you define); it rejects anything else rather than silently switching. Aliases: `large`, `glm`, `glm-flash`, and `deepseek`.

Vibe's built-in default is only `mistral-medium-3.5`; the rest come from the catalog it fetches with your key and caches at `~/.vibe/model_catalog_cache.json`. If the catalog is not available (offline container, restricted key), define the model yourself in **Vibe's** config, `~/.vibe/config.toml` (not Hermes's `config.yaml`), using the exact alias the plugin requests:

```toml
[[models]]
name = "mistral-large-4"        # wire name the Mistral API accepts for your account
alias = "mistral-large-4"       # the string the plugin asks for (also: zai-glm-5-3, zai-glm-5-3-flash, deepseek-v4-1-flash-1017)
provider = "mistral"
```

Then `hermes -z 'Reply with OK.' --provider mistral-acp -m mistral-large-4` works. If your account is not entitled to that model the API call itself will fail — that is an account limit, not the plugin.

## Security, privacy and compatibility

- Each request is sent over stdio to an installed Vibe subprocess. Vibe itself reads its own configuration and sign-in, and its backend makes the inference calls to Mistral. This plugin does not open Vibe's credential files or the system keychain directly; nothing is copied into Hermes's credential pool. The process does not inherit a Hermes `MISTRAL_API_KEY`. A separately configured Vibe account or API key is controlled by Vibe.
- A version-checked Python shim changes behavior only inside the launched Vibe process. It uses Vibe's session-scoped model pick for model selection, disables Vibe prompt execution on this transport, and disables Vibe tools, connectors and optional telemetry in the child. Structured completions run through Vibe 3.1.2's local Rust harness on the session's own sign-in, without touching Vibe's agent loop or session history. Neither installed Vibe code nor its saved config is edited. If the required version is missing, the plugin fails closed.
- Warm workers are reused only in the local launch profile and separated by model and workspace. Hosted, foreign-profile, and unbound multiplex requests fail closed rather than using the launch user's account. The pool is bounded; idle workers expire after one hour. Each turn gets a fresh ACP session on a warm process, so no conversation state carries between turns and the prompt prefix stays byte-identical for server-side caching. No silent fallback to HTTP or the stock Vibe coding loop. Text and function calls are supported; image inputs are not.
- **Billing is not guaranteed.** Vibe handles authentication and inference. Hermes token counts do not establish the credit bucket charged; confirm usage with Mistral before relying on a subscription allowance.

## Billing and the `--hermes-native` fallback

Mistral's 2026-11-23 allowance change moves usage from third-party tools onto the monthly API allowance, while keeping "the use of Mistral harnesses via ACP with third-party tools" accepted. This plugin is that shape: the agent is Mistral's own `vibe-acp`, and the ACP client is Hermes.

By default the plugin launches stock `vibe-acp` (`default_args` in `__init__.py` ships empty), so Vibe's coding prompt and agent loop run end to end. The one place it can deviate from stock Vibe is `--hermes-native`, which bypasses Vibe's coding prompt and agent loop so Hermes owns the tool loop. Vibe still authenticates, still builds the request with its own backend and request builders, and still sends it — but its agent loop does not run.

If Mistral's classifier requires the Vibe agent loop to have run, that bypass is what would move usage to the API allowance. To get the Hermes-owned structured tool loop, add `--hermes-native` back to `default_args` in `__init__.py`; without it the session is stock Vibe end to end, at the cost of structured tool calls and with the harness's prompt overhead.

Verify empirically after a billing-period reset: note the Vibe Code budget percentage and the API usage figure, run several turns, and re-check. If Vibe moved and API did not, the carve-out applies.

### Headless OIDC sign-in (containers): use the Vibe Code budget, not the API allowance

An API key in `~/.vibe/.env` (`MISTRAL_API_KEY`) bills the **API allowance**. The Vibe Code budget is used only with Vibe's OIDC sign-in. In Vibe 3.1.2 OIDC mode is enabled with `VIBE_CLI_OIDC_ENABLED=1`; the ID/refresh tokens are stored in the **OS keyring** (service `ai.mistral.vibe.oidc`), not in a file. In a headless Linux container there is no Secret Service, so give the `keyring` package a file backend and make sure both `vibe --setup` and the Hermes-launched Vibe child see the same real home:

```sh
# in the container
VIBE_PY="$(dirname "$(readlink -f "$(command -v vibe-acp)")")/python"
"$VIBE_PY" -m pip install keyrings.alt
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring   # stores at $HOME/.local/share/python_keyring/keyring_pass.cfg
export VIBE_CLI_OIDC_ENABLED=1
# publish the OAuth loopback callback (default http://127.0.0.1:8766/callback):
#   docker run -p 8766:8766 ...
vibe --setup        # copy the printed sign-in URL into a browser on your host, sign in
# the redirect lands on the published port and the tokens are saved to the keyring
```

The plugin needs no extra config: the shim restores the real home (`HERMES_REAL_HOME`) as `HOME`/`VIBE_HOME` in the child, so the keyring file and `~/.vibe` resolve where `vibe --setup` wrote them, and with `VIBE_CLI_OIDC_ENABLED=1` the child resolves the OIDC credential (the shim still strips an inherited `MISTRAL_API_KEY`, which OIDC mode ignores anyway). Then:

```sh
hermes -z 'Reply with OK.' --provider mistral-acp -m mistral-medium-3.5
```

Run Hermes with the same exported env (`VIBE_CLI_OIDC_ENABLED=1`, `PYTHON_KEYRING_BACKEND=...`); they are not credentials, so Hermes passes them to the ACP child. Verify the bucket empirically as above.

## Development

This provider builds on Hermes's shared `ACPClient`. Run `PYTHONPATH=/path/to/hermes-agent python3 -m unittest discover -p 'test_*.py'` and `hermes plugins validate "$PWD" --install-deps`. Compatibility with Vibe is pinned because the subprocess shim drives its local Rust harness internals.
