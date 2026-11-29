"""Create a source/runtime submission ZIP, excluding local dependencies and jobs.

Run from any directory. The archive is written outside the project by default.
Model weights and intentional website/test assets are included; training photos
are excluded at the project owner's request.
"""
import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {".github", "configs", "court_module", "data", "deployment", "docs",
           "frontend", "models", "scripts", "src", "tests"}
ROOT_FILES = {"README.md", "CLEANUP_REPORT.md", ".gitignore", ".dockerignore",
              "pyproject.toml", "render.yaml"}
SKIP = {".git", ".venv", ".runtime", ".work", "node_modules", "dist", "build",
        "__pycache__", ".pytest_cache", ".ruff_cache", ".vite", "test-results",
        "playwright-report", "htmlcov", "Ultralytics"}


def included(path):
    relative = path.relative_to(ROOT)
    parts = relative.parts
    if any(p in SKIP or p.endswith(".egg-info") for p in parts):
        return False
    if path.is_symlink():
        return False
    if len(parts) == 1:
        return path.name in ROOT_FILES or (path.name.startswith("requirements") and path.suffix == ".txt")
    if parts[0] not in FOLDERS:
        return False
    if parts[:3] == ("court_module", "dataset", "images"):
        return False
    if "outputs" in parts and parts != ("court_module", "outputs", "courts100_run01", "last.pt"):
        return False
    if path.name.startswith(".env") or path.suffix == ".env":
        return path.name.endswith(".example")
    return path.suffix.lower() not in {".pyc", ".pyo", ".log", ".zip", ".sqlite3", ".sqlite", ".db", ".pem", ".key"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
        default=ROOT.parent / ("RallyMirror_Submission_" + date.today().strftime("%Y%m%d") + ".zip"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        parser.error("Write the archive outside the project folder")
    if output.exists():
        parser.error("Archive already exists; choose a fresh --output path")
    files = []
    for directory, directories, names in os.walk(ROOT, followlinks=False):
        directories[:] = sorted(d for d in directories if d not in SKIP and not d.endswith(".egg-info"))
        for name in sorted(names):
            path = Path(directory) / name
            if included(path):
                files.append(path)
    missing = [str(ROOT / p) for p in ("frontend/package-lock.json", "src/analysis_modes.py", "README.md")
               if not (ROOT / p).is_file()]
    models = json.loads((ROOT / "configs/deployment_models.json").read_text(encoding="utf-8"))
    for model in models:
        path = ROOT / model["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != model["sha256"]:
            missing.append(model["path"])
    if missing:
        parser.error("Missing or mismatched submission assets: " + ", ".join(missing))
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    try:
        with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in files:
                name = path.relative_to(ROOT).as_posix()
                contents = path.read_bytes()
                manifest[name] = dict(bytes=len(contents), sha256=hashlib.sha256(contents).hexdigest())
                archive.writestr("RallyMirror/" + name, contents)
            archive.writestr("RallyMirror/SUBMISSION_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
        with zipfile.ZipFile(output) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError("Archive CRC failure: " + bad)
    except Exception:
        # Keep partial output for diagnosis; a fresh output name is required.
        raise
    print(json.dumps(dict(archive=str(output), files=len(files),
                         uncompressed_bytes=sum(item["bytes"] for item in manifest.values()),
                         zip_bytes=output.stat().st_size), indent=2))


if __name__ == "__main__":
    main()
