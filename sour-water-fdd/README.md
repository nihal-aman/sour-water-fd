# Fault Detection and Diagnosis in Sour Water Treatment Units

A deployable, offline telemetry replay tool for sour-water stripper engineering review. It detects deviations from a calibrated baseline, presents likely matches to labeled fault examples, and records when measurement quality or model coverage prevents scoring. The release includes a FastAPI service, browser dashboard, historian CSV adapter, training CLI, evaluation CLI, and a container definition.

The bundled model and data are synthetic. A site model must be fitted and validated on authorized refinery records. The service has no plant control interface and does not issue operating instructions or replace site alarms, procedures, or independent protection systems.

## Run the evaluation release

From the extracted project folder, using Python 3.13:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the local dashboard](http://127.0.0.1:8000/) and select **Replay synthetic example**. Inspect the normalized score, alerts, unknown diagnoses and data-quality gaps. Export the score rows and evidence as JSON. The model panel lists supported unit and mode combinations and summarizes the held-out demo replay. No inputs or results are uploaded to third parties or written to disk by the service.

## What the model does

1. It checks configured tag identity, per-unit time order, episode identity, numeric quality, explicit timestamp offsets and cadence. Missing, invalid, out-of-range or flatlined model inputs lead to **Unscored**. A measurement range in the profile is a data-quality bound. Configure it wide enough to retain valid abnormal measurements.
2. It builds causal, overlapping windows from contiguous telemetry within one unit, operating mode and episode. The features are each tag's window mean and change between the first and last thirds. Gaps, mode transitions and quality failures restart the window and persistence state.
3. For each supported unit and mode, it robustly scales features using normal training windows. It estimates a regularized covariance and scores multivariate distance from the normal center. The alert threshold is an upper empirical order statistic from separate normal calibration telemetry.
4. Persistence requires consecutive exceedances before an **Alert**. **Watch** is an exceedance below persistence. **Within baseline** means the model did not produce an alert at that sample. Recovery requires consecutive readings within threshold. These states are model outputs, with no implication about the site's actual safety or product quality.
5. During a breach inside an alert, the model compares the scaled features with labeled signatures. Each signature needs independent training and calibration episodes. It reports **Unknown** if distances are too large, the nearest alternatives are too close, or no labeled signature exists. Distance is not a calibrated probability. Evidence is the largest scaled feature deviations, not a causal explanation.

Intermittent lab assays should be held out of this synchronous feature schema unless an approved engineering pipeline can align them causally. Asynchronous lab readings can support labels and independent outcome checks. Avoid backfilling lab results across the time at which they first became available. Offline reads begin with a fresh window at each batch boundary.

## Fit and evaluate with refinery data

Keep refinery exports in an authorized restricted directory outside the source tree and container build context. Before modeling, agree on tag identifiers, units and measurement bases, cadence, clock and quality bits, mode assignments, independently adjudicated incident boundaries, and which faults the data can actually identify. Unit and mode are supplied metadata. The release does not infer plant mode.

The canonical CSV uses a header and one timestamped wide row per sample:

```text
timestamp,unit,mode,episode,label,feed_flow,steam_flow,column_pressure,column_dp,bottom_temp,overhead_temp,bottom_level,feed_temp
```

The tags shown match the synthetic profile. A reviewed site profile can configure different tags. Order is flexible and the scoring API accepts an optional `label` column, which it ignores. For training and evaluation, use `normal` for reviewed normal data, agreed fault codes for labeled incidents, and `unknown` for independently flagged incidents outside the modeled taxonomy. Unit, mode, episode and fault codes are case-sensitive. Provide a unique episode identifier per unit for each campaign or incident sequence. Timestamps must include the timezone and strictly increase per unit. Put ambiguous or unreviewed intervals in separate files until labels are available. Input files are limited to 16 MiB and 50,000 records per split or replay.

Use [the example mapping](examples/historian-mapping.json) as a template for a wide historian export. The adapter applies explicit affine unit conversions and translates unacceptable quality codes into missing measurements. It does not resample, interpolate, infer units, or repair timestamps.

```sh
python cli.py prepare --profile site-data/profile.json --mapping site-data/mapping.json \
  --input site-data/historian-export.csv --output site-data/telemetry.csv
```

Prepare three chronological, non-overlapping subsets per unit, with disjoint episodes. Preserve process regimes, controller changes and sensor maintenance when defining splits. Fit on training data, choose the model's operating point with calibration data, then reserve a later holdout for independent evaluation. If you tune after seeing holdout results, reserve a new holdout.

```sh
python cli.py train --profile site-data/profile.json --train site-data/train.csv \
  --calibration site-data/calibration.csv --source site_candidate --output site-artifacts/model.json

python cli.py evaluate --model site-artifacts/model.json --train site-data/train.csv \
  --calibration site-data/calibration.csv --test site-data/holdout.csv \
  --criteria site-data/acceptance-criteria.json --output site-artifacts/holdout-report.json
```

The model manifest records training and calibration file digests and the evaluator checks them before replay. It reports overall and per-unit/mode coverage, false alert episodes per 24 nominal labeled normal hours, incident recall, first named diagnosis accuracy, unknown abstention, and observed latency to alert and to the first named diagnosis. The first named diagnosis metric includes missed and abstained known incidents in the denominator. Fault classification may trail the first anomaly alert. Held-out coverage excludes warmup and poor-quality readings from the numerator while retaining them in the denominator. False-alert rate uses logged normal sample counts, excluding gaps with no rows, and is expressed as a normalized rate rather than a calendar-day tally.

Agree on acceptance criteria before opening the holdout. The [example criteria](examples/acceptance-criteria.json) illustrate the JSON format and are for synthetic software checks only. The CLI returns code 2 when supplied criteria fail, and writes the report either way. The criteria check each required mode and each required fault class. Cover representative campaigns, mild and gradual faults, concurrent events, unknown causes, analyzer lag, sensor drift, dropouts, rebuilds and legitimate transitions. Review event misses and false alerts individually before a shadow-mode trial. Faults with inadequate labeled data remain unsupported hypotheses. Window-level threshold calibration does not establish a guaranteed field false-alarm rate because successive windows are dependent.

## Deployment

To run a reviewed site candidate locally, point the service to its JSON artifact. The API exposes model coverage at `GET /api/v1/model`, readiness at `GET /healthz`, and batch inference at `POST /api/v1/replay` with a `text/csv` request body. The synthetic API requires an explicit `?synthetic_replay=true` opt-in for uploaded CSVs. The CLI supports batch scoring without a web service.

```sh
SWS_MODEL_PATH=site-artifacts/model.json python -m uvicorn app:app --host 127.0.0.1 --port 8000

python cli.py score --model site-artifacts/model.json --input site-data/telemetry.csv \
  --output site-artifacts/predictions.json
```

For container deployment with a local host port:

```sh
docker build -t sour-water-fdd .
docker run --rm --read-only --tmpfs /tmp -p 127.0.0.1:8000:8000 sour-water-fdd
```

Mount a separate site model into the container at a path readable by UID 65532 and set `SWS_MODEL_PATH` to that path. Keep the scoring service on an approved internal network. If it is served under a nonlocal hostname, set the exact hostname in `SWS_ALLOWED_HOSTS` along with `127.0.0.1` for the container health check. The app requires `SWS_HTTP_PASSWORD` of at least 16 characters for nonlocal hosts and checks HTTP Basic auth with username `review`. Supply the password through your deployment secret configuration. Put a TLS and authorized access layer in front of the service, set reverse-proxy body/read time limits, restrict model-file access, and keep refinery records out of public hosting and CI. Deployment does not authorize using the model for plant decisions.

## Verify and reproduce

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python cli.py demo --output artifacts
npm ci
CHROME=/path/to/chrome npm run test:browser
```

Run the browser test with the demo server started at port 8000, or set `SWS_URL`. The GitHub Actions workflow runs tests against the included synthetic artifacts. Set `SWS_SITE_URL` to a second local service loaded with a site-candidate artifact fitted only from the included synthetic data to exercise the upload flow without refinery records.

The bundled holdout includes two modeled modes and 38 injected incidents, including six unknown incidents. It tests strong injected shifts plus quality failures and gaps. The release report is [artifacts/evaluation.json](artifacts/evaluation.json). A separate [stress report](artifacts/stress.json) measures recall and named diagnosis as injected signatures weaken across three seeds, with the model held fixed. Reproduce it with `python cli.py stress-demo --output artifacts/stress.json`. These results describe synthetic behavior only.

## Research and implementation references

- The European Commission refinery reference describes single- and two-stage stripping and the surrounding refinery interfaces. Plant configuration informs the input profile and supported modes. [Refining of Mineral Oil and Gas BREF](https://bureau-industrial-transformation.jrc.ec.europa.eu/sites/default/files/2019-11/REF_BREF_2015.pdf#page=575)
- A published sour-water soft-sensor study highlights differing sampling intervals between process telemetry and outcome measurements. This tool keeps asynchronous laboratory quality observations out of the default synchronous detector. [A deep learning based soft sensor for a sour water stripping plant](https://www.iris.unict.it/handle/20.500.11769/316423)
- Tennessee Eastman implementations informed the two-stage architecture, normal-only calibration, and episode-level splits. Their datasets, model weights and reported accuracy are specific to a different process. [Two-stage Tennessee Eastman project](https://github.com/demakha/2-Stage-Fault-detection-Model-Prepared-on-Tennessee-Eastman-Data) · [Industrial anomaly detection project](https://github.com/juyeoput/industrial-anomaly-detection) · [Rieth et al. benchmark dataset](https://doi.org/10.7910/DVN/6C3JR1)
- Independent test, evaluation, verification and validation informed the release and site acceptance separation. [NIST AI Risk Management Framework](https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf)
