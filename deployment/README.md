# Deployment files

Use [the deployment guide](../docs/deployment.md) from the project root.

- `Dockerfile.api`: builds React and serves it with the FastAPI API.
- `Dockerfile.worker`: local CPU inference worker with selected models/FFmpeg.
- `Dockerfile.worker.gpu`: optional Runpod CUDA 12.8 worker.
- `compose.yaml`: local API and worker sharing one persistent jobs volume.
- `local.env.example` / `cloud.env.example`: configuration examples, not secrets.
- `r2-cors.json`: optional cloud bucket CORS template; replace its origin.
- `../render.yaml`: optional cloud API/PostgreSQL blueprint.
