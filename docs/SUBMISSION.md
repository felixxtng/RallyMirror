# Submission contents and reproduction

This is a runtime-oriented source submission. It includes the website, shared
Python analysis/training code, six selected inference models, configuration,
intentional demo media, model cards, tests and documentation. The original
court study checkpoint and small annotation/provenance JSON records remain.

The 100 court training images were intentionally moved outside the project at
the owner's request: they are not needed to run the trained application. The
JSON alone cannot reproduce annotation review/training. Original raw training
videos and other external research datasets are not added by this cleanup.

## Start the application

Follow [the root README](../README.md) for Python 3.13, Node.js 24, FFmpeg,
CPU dependency installation, frontend build and two-terminal launch. No Docker
is required. [Deployment](deployment.md) documents optional GPU and Docker paths.
Selected weights are verified with `python scripts/fetch_models.py --check`.
Do not replace model hashes to silence a mismatch.

## Archive exclusions

The submission ZIP omits `.git`, virtual environments, `node_modules`, generated
`dist`, local `.runtime` tools/caches, test reports, private uploads/results,
actual environment secrets and the external cleanup backup. Dependencies and
production website output are regenerated using the documented commands.
Small website demo videos/posters and browser-test fixtures are intentional
application/test assets and remain included.

## Evidence and limitations

[The cleanup report](../CLEANUP_REPORT.md) lists actual checks and removed items.
The original court labels contain 100 train records, with 90 usable according
to their label statuses and ten needing review; no held-out court set is supplied.
The integrated model uses its own floor-point schema. Prediction overlays and
module counts demonstrate execution, not independently measured accuracy.
Model-specific evaluation scope belongs to the corresponding model cards/docs.
