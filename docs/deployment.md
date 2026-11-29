# Run and deploy RallyMirror

All commands below run from the **project root**. Python analysis has one
source tree, `src/`. The API serves `frontend/dist/` and `/api/*` from the same
origin. A separate worker processes the durable queue sequentially.

## Native Windows setup

Use Python 3.13 and Node.js 24. Install FFmpeg so `ffmpeg` and `ffprobe` are on
PATH (`Get-Command ffmpeg, ffprobe` should find both). On the original development
computer the launcher also discovers preserved tools under `.runtime/tools/ffmpeg/`;
those executables are not included in the submission.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
npm --prefix frontend ci
npm --prefix frontend run build
python scripts/fetch_models.py --check
python scripts/run_local.py preflight
```

The CPU profile pins matching Torch 2.14.1 / torchvision 0.29.2 wheels.
`requirements-api.txt` is the lightweight API dependency set;
`requirements-worker.txt` contains shared inference dependencies;
`requirements-dev.txt` adds test tools. Install a hardware Torch profile first.

Keep both terminals running:

```powershell
# Terminal 1
python scripts/run_local.py api
```

```powershell
# Terminal 2
python scripts/run_local.py worker --device cpu
```

Open **http://127.0.0.1:8000/**. The launcher selects the root environment,
sets the project working directory, and discovers the original local FFmpeg
installation if available. Both services must receive the same `JOB_ROOT`,
`DATABASE_URL` and access settings. Defaults use `outputs/deployment/` and SQLite.
The application does not automatically load `.env` files. Set PowerShell
variables explicitly in **both** terminals, for example:

```powershell
$env:APP_ACCESS_TOKEN = 'your-private-team-key'
```

Do not put server secrets in frontend `VITE_*` variables. The API binds to
loopback by default. `python scripts/run_local.py api --port 8001` changes its
port; Vite's `RALLYMIRROR_API_URL` can point to a development API on that port.

### NVIDIA GPU on another computer

Use a compatible NVIDIA CUDA 12.8 driver and a separate environment:

```powershell
python -m venv .runtime/gpu-venv
.\.runtime\gpu-venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.runtime\gpu-venv\Scripts\python.exe -m pip install -r requirements-worker.txt
.\.runtime\gpu-venv\Scripts\python.exe -c "import torch; print(torch.__version__); assert torch.cuda.is_available()"
python scripts/run_local.py worker --device cuda
```

The GPU profile uses Torch 2.11.0 / torchvision 0.26.0 with CUDA 12.8. MediaPipe
and video encoding still use CPU. On this original computer the existing GPU
environment was relocated and its dependency link repaired; it shares common
packages with root `.venv`. Do not copy virtual environments between computers.

## Inputs, modes and results

Modes are `combined`, `court`, `tracking`, `pose`, `racket`, `shuttle`, `phases`.
The API stores the mode with the job; workers execute the required dependencies.
Phase analysis needs court, pose, racket and shuttle context.

Default limits are 200 MiB, 60 seconds, 1-60 fps, with no rotation metadata.
Inputs are resized with aspect-preserving letterboxing onto 1280x720 before
analysis. Output is silent H.264/yuv420p MP4 with faststart and the original
frame rate. Phase features were developed around 30 fps; acceptance of another
rate is not evidence of equal phase quality.

Each job has its own subprocess/workspace, tracker state and timeout. Reports
record module availability, warnings, model hashes and stage times. Counts of
predictions are not accuracy scores. Transfer, queue and startup delays add to
reported inference time; CPU analysis can take much longer than playback.

CLI inference without the API (choose a fresh workspace):

```powershell
# Activate the appropriate environment first; FFmpeg must be on PATH.
python -m src.deployment.pipeline path/to/rally.mp4 outputs/manual01/work outputs/manual01/result.mp4 --device cpu --analysis-mode combined
```

`outputs/deployment/jobs/<UUID>/` stores uploads, reports, video and worker logs.
Private jobs are excluded from submission. If workers were interrupted, stop
all old workers before running `python -m src.deployment.worker --recover` in
the appropriate environment. Recovery marks interrupted jobs failed, rather
than treating partial files as finished. Submit a failed input as a new job
after resolving its logged cause.

## Docker Compose (optional)

Start Docker Desktop's Linux engine. From the root:

```powershell
Copy-Item deployment/local.env.example deployment/local.env
docker compose --env-file deployment/local.env -f deployment/compose.yaml config --quiet
docker compose --env-file deployment/local.env -f deployment/compose.yaml up --build -d
```

Open http://127.0.0.1:8000/. Compose builds React into the lightweight API image
and runs a separate CPU worker with FFmpeg and the six selected models. The
worker verifies model SHA-256 hashes during build/startup. Both services share
a persistent `jobs` volume. `local.env.example` contains Compose settings;
`INFERENCE_DEVICE` is CPU for this image. Setting it to CUDA does not add GPU support.

```powershell
docker compose -f deployment/compose.yaml ps
docker compose -f deployment/compose.yaml logs --tail 80 api worker
docker compose -f deployment/compose.yaml down
```

Normal `down` preserves the named jobs volume. Do not add `--volumes` unless you
intend to erase its jobs. The generated runtime files and dependency folders
are excluded from both submission and Docker contexts.

## Optional cloud deployment

`render.yaml` and `deployment/cloud.env.example` retain the existing optional
API/PostgreSQL, private S3-compatible/R2 storage and Runpod queue configuration.
These are templates, not a deployed service. Review hosting plans and costs
before provisioning. The API and browser share an HTTPS origin; browser media
uses private signed storage URLs. Configure the actual origin in `r2-cors.json`.

The dedicated GPU image is built from the root:

```powershell
docker build -f deployment/Dockerfile.worker.gpu -t YOUR_REGISTRY/rallymirror-worker:VERSION .
```

Verify CUDA and a real upload on the chosen cloud GPU before publishing its
immutable image. Give workers the HTTPS API address, callback secret and scoped
storage credentials; database and Runpod submission credentials belong to the
API. Keep all real secrets outside Git. Configure retention for entire job
prefixes and enforce HTTPS and spending/worker limits on a hosted deployment.

The API provides `/healthz`, job creation, raw PUT upload, start/status and
private video/report result links. Per-job tokens and expiring signed downloads
protect results; HTTP Range playback is supported. Fake-executor contract tests
verify lifecycle behaviour, not prediction quality. See the cleanup report for
checks actually run after consolidation.
