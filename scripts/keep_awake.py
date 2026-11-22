"""Runs a command while asking Windows not to sleep, then exits with the command's return code.

Uses SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) on this process: the request
shows in `powercfg /requests` and ends when this process exits. No power setting is changed.
The display may still turn off.
Usage: .venv/Scripts/python.exe scripts/keep_awake.py -- <command ...>
"""
from __future__ import annotations

import ctypes
import pathlib
import shutil
import subprocess
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def main() -> None:
    cmd = sys.argv[1:]
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit(__doc__)
    exe = pathlib.Path(cmd[0])                     # CreateProcess needs an absolute Windows path
    cmd[0] = str(exe.resolve()) if exe.exists() else (shutil.which(cmd[0]) or cmd[0])
    k = ctypes.windll.kernel32
    if not k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        raise SystemExit("SetThreadExecutionState failed: the machine may sleep")
    print("keep-awake: system sleep blocked while the command runs", flush=True)
    try:
        rc = subprocess.call(cmd)
    finally:
        k.SetThreadExecutionState(ES_CONTINUOUS)
    sys.exit(rc)


if __name__ == "__main__":
    main()
