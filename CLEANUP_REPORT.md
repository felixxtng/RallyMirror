# Submission cleanup report

Cleanup completed 29 November 2026 on branch `main`. Subsequent publication
is recorded in Git history.
The project was clean at baseline commit
`0b8c57308e56e0e75cc8da3a975d4245806fcaf9` before this cleanup.

## Result

One authoritative Python backend now lives in root `src/`. The React frontend
uses it, and Docker/native launch instructions point to the same source.
Approximately **2,551.7 MiB (2.49 GiB)** of duplicate, scratch, cached and omitted
training material was moved outside the project into a reversible backup.
Working local environments remain available but are excluded from submission.

The owner requested a **runtime submission without the 100 court training
pictures**. Those images were archived, not permanently destroyed. Selected
inference weights and intentional website images/videos remain supplied.

## Removed or consolidated

| Previous location | Action and reason |
| --- | --- |
| `frontend/backend/` | Removed the duplicate source/config/model tree and second CPU environment after promoting its newer seven-mode API/worker features into root `src/`. |
| `frontend/deployment/` | Consolidated Compose and CPU deployment into root `deployment/`; kept a distinct optional GPU Dockerfile. |
| `frontend/scripts/fetch-models.py` | Moved to root `scripts/fetch_models.py`, using root model paths. |
| `frontend/scripts/build-examples.py` | Moved to root `scripts/build_examples.py`, using shared Python code and root experiment output. |
| `frontend/DEPLOYMENT.md` | Replaced overlapping instructions with root `docs/deployment.md`. |
| `frontend/QA.md` | Preserved earlier results in `docs/frontend-verification-history.md`, clearly dated. |
| `frontend/.dockerignore` | Removed obsolete nested Docker context; root `.dockerignore` defines the consolidated context. |
| `src/deployment/web/` | Removed the obsolete upload-only HTML page; the API serves the built React website. |
| `frontend/.work/` | Archived reference-site clones, old frontend versions, previews, temporary test trees and build scratch. |
| `frontend/.runtime/` | Archived old logs/benchmark scratch after moving the working GPU environment and FFmpeg tools to root `.runtime/`. |
| `court_module/dataset/images/` | Archived all 100 training images at the owner's request; ordinary app inference does not read them. |
| `court_module/data_test_court/`, `court_module/outputs/court_view_audit/`, `training videos/` | Removed obsolete/empty local folders after checking contents. |
| Cache/build/test folders | Archived `__pycache__`, pytest cache, browser reports, temporary package build output and generated Ultralytics settings. |

Exact source/destination/file-count/byte records are in the external backup's
`migration/moved_items.json`. No source was removed merely for having a similar
filename: root `src/court/` and the original study use different point schemas.

## Preserved and repaired

- All six selected model weights still match `configs/deployment_models.json`.
- The original study checkpoint `court_module/outputs/courts100_run01/last.pt`
  and annotation/provenance records remain. The study's source and 100 annotation
  records were recovered from the existing `court-detection` branch, because
  they were missing from `main`. They are preserved separately from integrated labels.
- Before archival, all 100 training pictures decoded successfully and no exact
  or identical-pixel duplicates were found. Label status reports 90 usable
  records and ten needing review; all are train records, with no held-out set.
  Since images are now omitted, future training/review requires restoring them.
- Shared shuttle labels, calibration JSON, model cards and research tools remain.
- Website posters, example videos, fonts/licences and browser-test fixtures remain
  because the application or tests use them.
- Existing private website jobs/database were relocated from the duplicate
  backend into root `outputs/deployment/`; they are excluded from submission.
- Local CUDA environment is now `.runtime/gpu-venv/`, linked to shared packages
  in root `.venv/`. CUDA 12.8 Torch 2.11.0/torchvision 0.26.0 and RTX 5050 access
  were checked after relocation. FFmpeg tools are in `.runtime/tools/ffmpeg/`.
- `scripts/run_local.py` launches the API/worker from the root and discovers
  local tools. CPU/GPU dependency profiles and one setup guide replace conflicting paths.
- Package discovery now includes the Python subpackages; a wheel build succeeded.
- CI paths now cover frontend changes, mode contracts and model helper tests.

## Checks actually completed after consolidation

| Check | Result |
| --- | --- |
| Integrated Python suite | 326 passed, 1 skipped; optional real pose sample is absent |
| Original court-study suite, isolated process | 15 passed |
| Frontend unit tests | 37 passed |
| Frontend production build | Passed TypeScript and Vite |
| Edge desktop/mobile browser suite | 40 passed |
| Model manifest/helper | All six selected SHA-256 hashes matched |
| Native combined GPU inference | Real 4-second/120-frame source rally completed in 68.467 s; all six modules produced outputs |
| Native API -> queue -> worker -> result | Fresh real court upload succeeded; signed video Range request returned HTTP 206 |
| Docker Compose configuration | Valid |
| Consolidated API Docker image | Built successfully |
| Consolidated CPU worker Docker image | Built successfully, including model preflight |
| Python wheel build | Succeeded with nested `src` packages |
| Git whitespace check | Passed |

The GPU inference report and API smoke evidence are in `docs/evidence/`.
These are execution checks, not new model-accuracy measurements. Browser job
contract cases use explicit test doubles; the separately listed real inference
checks load the selected models. The optional cloud GPU Docker image was not
built/deployed as part of this cleanup. Vite retains a non-failing warning about
the lazily loaded Three.js chunk size.

## Submission ZIP and local backup

The ZIP is created outside the project as `RallyMirror_Submission_20261129.zip`.
It includes source, selected model weights, intentional web/test assets,
documentation, annotation records and a per-file SHA-256 manifest.
It excludes `.git`, environments, `node_modules`, generated `dist`, caches,
private jobs/uploads, real secrets, external backups and the omitted training pictures.
Use the root README to regenerate dependencies/build output and run the app.

Recreate an archive with a fresh output filename:

```powershell
python scripts/package_submission.py --output ../RallyMirror_Submission_new.zip
```

Backup folder beside the project:
`RallyMirror_cleanup_backup_20261129_162632`.
It contains the baseline Git archive and every removed directory/file. The
preserved GPU environment, FFmpeg tools and job database were relocated within
the project instead of duplicated into the backup. Do not submit the backup.
