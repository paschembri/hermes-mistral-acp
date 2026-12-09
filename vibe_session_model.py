"""Version-scoped Vibe launcher: opt-in Hermes inference on Vibe's ACP session."""
from importlib.metadata import version
import os
from pathlib import Path
import runpy
import sys


SUPPORTED_VERSION = "3.1.2"


def main():
    installed = version("mistral-vibe")
    if installed != SUPPORTED_VERSION:
        raise SystemExit(
            f"This local Vibe ACP extension supports {SUPPORTED_VERSION}, not {installed}. "
            "Use stock vibe-acp explicitly or review the extension for the new Vibe release."
        )
    native = "--hermes-native" in sys.argv[1:]
    if native:
        sys.argv.remove("--hermes-native")
    # Child-only overrides. The vendor CLI remains the owner of its sign-in;
    # do not inherit a metered key supplied by the Hermes process.
    os.environ.pop("MISTRAL_API_KEY", None)
    os.environ.pop("DEBUG_MODE", None)
    # Inside a container Hermes points the child's HOME at the Hermes profile
    # home, so Vibe would read .env/config from there instead of the real user
    # home where `vibe --setup` wrote them. Restore the real home (Hermes
    # exports it as HERMES_REAL_HOME): VIBE_HOME for Vibe's files, and HOME too
    # so the keyring (which stores OIDC sign-in tokens) resolves under the real
    # home where `vibe --setup` put it.
    real_home = os.environ.get("HERMES_REAL_HOME") or os.environ.get("HOME")
    if real_home:
        os.environ["HOME"] = real_home
        vibe_home = Path(real_home) / ".vibe"
        if vibe_home.is_dir():
            os.environ["VIBE_HOME"] = str(vibe_home)
    os.environ["VIBE_ENABLE_TELEMETRY"] = "false"
    if native:
        # Native mode: Hermes owns the tool loop, so Vibe's own tools, connectors
        # and coding agent stay out of the way. Stock mode leaves them untouched.
        os.environ["VIBE_ENABLE_CONNECTORS"] = "false"
        os.environ["VIBE_DEFAULT_AGENT"] = "ask"
        os.environ["VIBE_DISABLED_TOOLS"] = '["*"]'
    from vibe.acp.entrypoint import main as vibe_main

    if native and not any(flag in sys.argv[1:] for flag in ("--setup", "--help", "-h", "--version", "-v")):
        from vibe.acp.agent import VibeAcpAgent

        # Model selection needs no shim here: Vibe 3.1.2's stock
        # set_config_option routes a model pick through config/model/write,
        # which mirrors it into the session's override layer and refuses a
        # model the session does not offer.
        install = runpy.run_path(str(Path(__file__).with_name("vibe_native_completion.py")))["install"]
        install(VibeAcpAgent)
    vibe_main()


if __name__ == "__main__":
    main()
