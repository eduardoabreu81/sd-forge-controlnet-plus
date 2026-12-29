"""Runs the tests on Forge Neo's own code, on the CPU: set FORGE_NEO to a Forge Neo folder and use its Python."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORGE = os.environ.get("FORGE_NEO")
if not FORGE:
    raise SystemExit("set FORGE_NEO to a Forge Neo folder")

# Forge refuses arguments it does not know, and unittest has its own
os.environ["IGNORE_CMD_ARGS_ERRORS"] = "1"
_argv, sys.argv = sys.argv, [sys.argv[0], "--cpu", "--use-pytorch-cross-attention"]
sys.path[:0] = [FORGE, str(ROOT), str(ROOT / "tests"), os.path.join(FORGE, "modules_forge", "packages")]
from backend import args  # noqa: F401  it reads sys.argv once, here

sys.argv = _argv
