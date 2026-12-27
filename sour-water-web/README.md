# Sour Water Fault Diagnostics · Web demo

Hosted front end and a server-side inference API implemented as a Cloudflare Worker. The build embeds only the synthetic model, example telemetry, and evaluation report. The worker recomputes the scores when the replay endpoint is called. No uploads or plant connection are enabled in this demo. The original FastAPI distribution supports private, authorized historian exports and candidate site models.

Build with `npm run build`. The Worker entry point is `dist/server/index.js` and service readiness is at `/healthz`.

## Public data upload

POST a UTF-8 CSV with the 26 standardized Nogueira SWTU feature columns to
`/api/v1/classify`. The endpoint accepts at most 1,000 data rows in 512 KiB, ignores
an optional CLASS column, preserves row order, and returns one prediction for each
submitted row. It does not store uploaded files.

The model is trained in Kaggle using the upstream published train split. The
held-out results and dataset source revision are served at `/api/v1/classify/model`.
The synthetic timeline and the public SWTU upload use separate models. Use only
standardized simulation data for the public endpoint. The model cannot infer plant
operating KPIs from these standardized columns.
