# Sour Water Fault Diagnostics

An interactive dashboard for uploaded, standardized sour-water simulation readings. The hosted API scores each submitted row using a model trained on the public SWTU training split in Kaggle. The historical timeline demo uses a separate synthetic telemetry model.

- `sour-water-vercel/` is the browser frontend. Import this repository on Vercel and select that directory as the Root Directory with the Other framework preset. Its rewrites send `/api/*` to the hosted Cloudflare Worker.
- `sour-water-web/` is the Cloudflare Worker and a standalone copy of the frontend. Register the worker project in Sites and add its project ID in `.openai/hosting.json`, then run `npm run build`. The Worker entry point is `dist/server/index.js`. Alternatively, reuse the current hosted API via the Vercel config.
- `sour-water-fdd/` contains the private Python/FastAPI historian replay package, engineering specification documents, and Kaggle benchmark code.

The public classifier accepts up to 1,000 rows in the 26-column standardized SWTU CSV format. Use the sample CSV from the website and upload it yourself. Modify values or reorder rows to observe input-dependent predictions. Raw refinery historian data belongs in the authorized private deployment. A validated site model and the full document-based engineering report are separate deliverables.
