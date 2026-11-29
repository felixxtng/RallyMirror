"""Run the consolidated local app from any working directory.

Usage: python scripts/run_local.py api|worker|preflight [--device auto|cpu|cuda]
The optional local GPU environment is used only for worker inference.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def interpreter(environment):
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("api", "worker", "preflight"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cpu = interpreter(ROOT / ".venv")
    gpu = interpreter(ROOT / ".runtime/gpu-venv")
    python = gpu if args.service == "worker" and args.device != "cpu" and gpu.is_file() else cpu
    if not python.is_file():
        parser.error("Create the root .venv first; see README.md")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["INFERENCE_DEVICE"] = args.device
    tools = ROOT / ".runtime/tools/ffmpeg"
    if tools.is_dir():
        env["PATH"] = str(tools) + os.pathsep + env.get("PATH", "")
    if args.service != "api" and any(not shutil.which(tool, path=env.get("PATH")) for tool in ("ffmpeg", "ffprobe")):
        parser.error("Install FFmpeg and ffprobe on PATH; see docs/deployment.md")
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime/ultralytics"))
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
    commands = {
        "api": ["uvicorn", "src.deployment.api:create_app", "--factory", "--host", "127.0.0.1", "--port", str(args.port), "--no-access-log"],
        "worker": ["src.deployment.worker"],
        "preflight": ["src.deployment.preflight"],
    }
    try:
        return subprocess.call([str(python), "-u", "-m", *commands[args.service]], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
