# RallyMirror

Badminton video analysis with court geometry, player tracking, body pose,
racket-centre detection, shuttle tracking and temporal play phases. The React
website offers seven analysis modes, recorded examples and local video comparison.
Uploads run inference; they do not retrain the models.

## Run the full application without Docker

Run commands from this project folder in Windows PowerShell. Use Python 3.13,
Node.js 24 and FFmpeg with both `ffmpeg` and `ffprobe` on PATH.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
npm --prefix frontend ci
npm --prefix frontend run build
python scripts/fetch_models.py --check
python scripts/run_local.py preflight
```

The selected models are supplied in `models/`. If one is missing, run
`python scripts/fetch_models.py` to download and verify the pinned selection.
A checksum mismatch stops the helper without replacing your file.

Start the API and worker in **two terminals**, both from the project root:

```powershell
# Terminal 1
python scripts/run_local.py api
```

```powershell
# Terminal 2: portable CPU setup
python scripts/run_local.py worker --device cpu
```

Open **http://127.0.0.1:8000/**. Both processes share
`outputs/deployment/` for the SQLite queue, uploads, reports and result videos.
Keep the worker running while analysing. CPU inference can take substantially
longer than the input video. A GPU setup is documented in
[deployment instructions](docs/deployment.md).

On the original development computer, `python scripts/run_local.py worker`
uses the preserved local GPU environment when present. That environment and
local FFmpeg tools are machine-specific and excluded from the submission ZIP.

For website development or recorded examples only:

```powershell
npm --prefix frontend run dev
```

Open **http://127.0.0.1:5187/**. Fresh uploads still require the API and worker.

## Project layout

| Folder | Purpose |
| --- | --- |
| `frontend/` | React/TypeScript/Three.js website, public demos and browser tests |
| `src/` | Shared Python analysis, model training, API and worker |
| `models/` | Selected inference weights and model cards |
| `configs/` | Model hashes, tracking and feature configuration |
| `data/` | Shared court calibration and shuttle annotation metadata |
| `court_module/` | Original court study source, label records and checkpoint; training pictures omitted |
| `deployment/` | Docker images, Compose and optional cloud templates |
| `scripts/` | Local launcher, verified model download and example export |
| `tests/` | Integrated Python tests |
| `docs/` | Setup, training, evaluation and submission instructions |
| `outputs/` | Generated private jobs and experiments; excluded from submission |

There is one Python backend at the root. Run Python commands from this folder;
the former `frontend/backend/` copy has been consolidated into `src/`.
The court study remains separate because its 12-point schema includes two
**net-top** points; the integrated floor-calibration model uses a different
schema. See [court study](court_module/README.md) before sharing labels.

## Training and evaluation references

- [Court study and 100-image dataset](court_module/README.md)
- [Integrated court model](src/court/README.md)
- [Shuttle annotations and training](docs/shuttle_training.md)
- [Temporal phase-recognition interface](src/temporal/README.md)
- [Racket model integration and results](docs/racket_integration.md)
- [Racket v006 training package](docs/racket_ownership_v006.md)
- [Racket annotation/review controls](docs/racket_sampled_full_review.md)
- [Submission contents and checks](docs/SUBMISSION.md)
- [Cleanup record](CLEANUP_REPORT.md)

Training pictures are intentionally omitted from this runtime submission at
the owner's request. They are backed up outside the project. Label JSON alone
cannot reproduce training. Raw training datasets remain external dependencies
for the corresponding research workflows.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
npm --prefix frontend test
npm --prefix frontend run build
```

Run the original court study tests separately, as explained in its README.
For browser tests, start the frontend development server, then run
`npm --prefix frontend run test:e2e`. See [deployment](docs/deployment.md) for
Docker Compose, access settings, model verification and optional cloud operation.
