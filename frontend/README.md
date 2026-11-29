# RallyMirror Studio frontend

React, TypeScript and Three.js website. Python analysis lives in the project
root `src/`; deployment files and model tools also live at the root.

From the project root:

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open http://127.0.0.1:5187/. The recorded examples and two-video comparison
work without a Python server. Uploads require the API and worker described in
[the project README](../README.md) and [deployment guide](../docs/deployment.md).
Vite proxies `/api` and `/healthz` to port 8000; `RALLYMIRROR_API_URL` can change
that target. Keep server credentials out of `VITE_*` variables.

| Location | Contents |
| --- | --- |
| `src/` | Pages, components, API client, styling and unit tests |
| `public/` | Intentional demo videos, posters, reports, fonts and licences |
| `tests/` | Desktop/mobile browser tests and media fixture |
| `scripts/performance.mjs` | Browser rendering measurements |
| `dist/` | Generated production site, rebuilt with `npm run build` |

Seven example views share one real prediction run; they are demonstrations,
not independent accuracy evaluations. `public/media/demo-provenance.json`
records their source and hashes. Videos/posters for each mode are intentionally
separate assets. [Historical verification](../docs/frontend-verification-history.md)
records earlier measurements; [cleanup verification](../CLEANUP_REPORT.md)
records checks after consolidation.

From `frontend/`: `npm test`, `npm run build`, and (with the dev server running)
`npm run test:e2e`. Example regeneration runs from the project root:
`python scripts/build_examples.py path/to/raw-rally.mp4 --device cpu`.
