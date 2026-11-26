# Explainable Fraud Detection Framework

This repository now contains a runnable local research system for the
`CiferAI/Cifer-Fraud-Detection-Dataset-AF` dataset:

- Bounded streaming dataset import and schema/data-quality reporting.
- Leakage-conscious feature engineering and chronological train/validation/test
  splitting.
- Logistic Regression, XGBoost, and HistGradientBoosting comparison using
  validation-only model selection and imbalance-aware training.
- A validation-selected decision threshold and held-out metrics.
- Transaction-level XGBoost TreeSHAP and exact logistic contributions, plus
  explicitly non-additive feature-sensitivity views for HistGradientBoosting.
- Transaction assessment summaries that show the score-to-threshold reason,
  submitted balance/amount fields, model factors, missing context, and suggested
  human review checks in transaction, case, and investigator views.
- FastAPI scoring, alerts, investigation cases, evidence retrieval, and audit
  events, persisted in SQLite.
- A responsive, light-themed browser portal with Overview, Transactions,
  Alerts, Investigations, Explainability, AI Investigator, Model Performance,
  Reports, and Settings workspaces.
- A responsive, installable Progressive Web App (PWA). Its application shell
  can open offline; scoring, database views, case actions, evidence lookup,
  and model inference require a live API connection.
- An opt-in synthetic transaction simulator with live dashboard polling,
  model/fuzzy scores, persistent event records, and pause-on-model-review.
- Transparent Mamdani fuzzy-rule triage alongside (not blended into) model
  probability.
- A bundled illustrative financial-crime review playbook with fictional
  transaction scenarios, local TF-IDF retrieval, and optional Ollama
  conversational generation grounded in retrieved citations.

This is a **research prototype**, not an operational fraud-decision product.
The active model uses a two-million-row synthetic sample and training-only
fraud augmentation. It flagged 11 of 415 test frauds, but its test PR-AUC was
only 1.12× the prevalence baseline. A separate three-million-row retraining
experiment added 1,300 source-labeled fraud cases; the selected model detected
0 of 640 held-out frauds and fell below the prevalence baseline, so it was not
made active. See `reports/model_evaluation_3m_experiment.json`. Neither model
is suitable for real-world decisions. These synthetic-data results are not
real-world validation. A model alert is a review signal, never proof of fraud.

## RBI context and operational limitations

The RBI reference shown in transaction assessments is the [Reserve Bank of India
(Fraud Risk Management in Commercial Banks, including Regional Rural Banks, and
All India Financial Institutions) Directions, 2024](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12702&Mode=0),
dated July 15, 2024. In particular, sections 3.1.1, 3.1.3, and 3.1.5 describe
governed early-warning/red-flag frameworks, investigation of alerts, and
validation; sections 2.1.1, 2.1.1.2, and 2.1.1.4 address process before formal
fraud classification. Confirm the current version and applicability with the
institution's compliance function. The cited Directions apply to the specified
commercial banks (including RRBs) and AIFIs; other regulated entities may have
different directions.

These Directions do not prescribe this prototype's model threshold. The
displayed threshold is selected from synthetic validation data. A score crossing
it means only that the model emitted a review signal. It is not an RBI red-flag
classification, fraud determination, or proof of misconduct, and this software
is not RBI-certified or a compliance implementation.

The explanation displays every transaction field available to this service:
transaction type, dataset step, amount, and pre-transaction origin and
destination balances. Account identifiers are deliberately not stored or
displayed. The dataset does not identify currency/amount units and supplies no
account history, customer authentication, device/channel details, counterparty
history, or actual posting outcome. The system therefore cannot provide complete
real-world customer or ledger details, assess an RBI-regulated institution's
approved EWS indicators, or establish whether an event is fraudulent. Reviewers
must verify original records in authorized systems and follow their institution's
current approved policy and required due process.

## Environment and installation

Python 3.10+ is recommended. From Windows PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The requirements include research libraries for later experimentation
(LightGBM and SHAP). The current trainer uses scikit-learn and XGBoost.
XGBoost's `pred_contribs` provides TreeSHAP attributions without importing
the separate `shap` package.

## 1. Import and inspect data

```powershell
python -m src.data_loader --sample-size 100000
python -m src.data_analysis
```

The loader streams only the requested rows and writes
`data/raw/fraud_sample.parquet`. The default is 100,000 rows; valid sizes are
1 to 2,000,000. You may set `FRAUD_SAMPLE_SIZE` or pass `--sample-size`.
`--split` selects a specific available split. The loader prints all available
splits, the selected split, schema, and actual target distribution. It does not
silently save an incomplete sample. For a multi-shard streaming dataset, rows
are sampled round-robin across its source shards rather than taking the entire
sample from the first shard. A `.manifest.json` sidecar records the split,
sampling strategy, shard count, and saved fraud count; training includes that
provenance in its model report.

For the workspace's disjoint samples, use the first two-million-row portion
and its one-million-row continuation:

```powershell
python -m src.data_loader --sample-size 2000000 --start-offset 71430 --output data\raw\fraud_sample_2m_fresh.parquet
python -m src.data_loader --sample-size 1000000 --start-offset 214288 --output data\raw\fraud_sample_1m_additional.parquet
python -m src.data_analysis --input data\raw\fraud_sample_2m_fresh.parquet
```

The combined `data\raw\fraud_sample_3m_fresh.parquet` is already present in
this workspace. It contains 3,000,000 source rows and 4,044 dataset-labeled
fraud rows. Concatenate the two source samples before training if rebuilding
it from a clean data directory.

The analysis generates CSV reports in `reports/`. The target must be a
non-empty binary `isFraud` column. `nameOrig` and `nameDest` are identifiers,
not numeric inputs. `isFlaggedFraud` and post-transaction balances are omitted
from the primary model to reduce target leakage. Feature generation only uses
pre-transaction balances and current transaction fields.

For a private/gated dataset, authenticate separately using the Hugging Face
CLI. Never put credentials in source code or commit them.

## 2. Train and evaluate

```powershell
python -m src.train --data data\raw\fraud_sample_3m_fresh.parquet --model models\fraud_pipeline_3m_experiment.joblib --report reports\model_evaluation_3m_experiment.json
```

Training evaluates Logistic Regression, XGBoost, and HistGradientBoosting on
a chronological 70%/15%/15% split by `step`. It chooses the candidate with
higher validation PR-AUC, then selects the F1 decision threshold on the
validation partition only. Logistic Regression compares unweighted,
square-root inverse-frequency, and balanced inverse-frequency class weights;
the gradient-boosted candidates use balanced class weighting. The held-out
test partition is evaluated only after validation model and threshold
selection. Partition-level fraud prevalence and weighting strategies are
recorded in the report. Two additional Logistic Regression candidates use
deterministic, lightly jittered copies of fraud rows from the training
partition only, targeting 1:20 and 1:10 fraud-to-non-fraud counts. Validation
PR-AUC chooses whether either augmentation helps; validation and test examples
are never augmented. This is a research augmentation of a synthetic dataset,
not newly observed fraud evidence. Model and report are saved as
`models/fraud_pipeline.joblib` and
`reports/model_evaluation.json`.

On first opening the portal, choose **Desktop web**, **Mobile web**, or the
device-default responsive view. The choice is saved locally and can be changed
from the top bar; the actual screen dimensions still control responsive
behavior.

The RAG page is seeded at startup with
`data/knowledge_base/financial_crime_review_playbook.md`. It is explicitly an
illustrative sample, not approved institutional policy. Add vetted, authorized
documents before relying on retrieval. Each transaction's Details page shows
its saved model version, score, decision threshold, submitted transaction
fields, model contributions, missing-context warnings, and human-review
checklist.
The investigator can retrieve the same transaction explanation when given its
ID. The local chat stores up to eight recent messages in browser session
storage. Without an available local Ollama model, transaction-linked replies
combine deterministic score/threshold and feature-contribution explanations
with cited retrieved excerpts; they are not LLM-generated answers.

Each synthetic simulator run begins with a deterministic high-alert
demonstration transaction so the stop-on-review flow can be exercised. When
the active model emits a review signal, the feed pauses and links to that
transaction. This is a simulation of alert workflow, not evidence of genuine
fraud or a production transaction feed.

The Overview and Alerts pages also provide a demo-case action. It searches a
bounded library of synthetic inputs, scores them with the active model and
unchanged validation threshold, and stores only candidates that actually cross
that threshold. It avoids repeating the same demo inputs. Model explanations
and conversation responses distinguish observed inputs, model contributions,
unknown external context, and suggested human checks; none of these establishes
fraud. The conversational model remains optional and requires a separately
running local Ollama service.

### Local Docker deployment

After creating the trained model and copying `.env.example` to `.env`, set a
unique high-entropy `FRAUD_API_KEY` in `.env` before starting the application:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The Compose service binds to localhost, retains the SQLite data directory, and
checks the API health endpoint. This is a local demonstration deployment,
not a financial-industry production deployment. Production use requires
institution-approved model validation and data, identity and role controls,
TLS termination, secrets management, monitoring and incident response,
retention and audit policies, resilient database operations, and compliance
review. This repository does not implement those controls.

To train from a different Parquet file:

```powershell
python -m src.train --data data\raw\fraud_sample_3m_fresh.parquet --model models\fraud_pipeline_3m_experiment.joblib --report reports\model_evaluation_3m_experiment.json
```

The full 21-million-row export has not been downloaded or trained here. The
source describes the data as synthetic. Do not load the full CSV set into a
single pandas DataFrame; benchmark disk, memory, chronological fraud counts,
and out-of-core training first. Compare PR-AUC with the test-set
fraud-prevalence baseline; a high majority-class accuracy alone is not
evidence that fraud ranking works. A model with near-baseline PR-AUC or no
frauds detected at its selected threshold is not suitable for operational
triage, regardless of its overall accuracy.

## 3. Run the local dashboard and API

After training:

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The OpenAPI docs are at
<http://127.0.0.1:8000/docs>. The API stores minimized transaction payloads
(without account IDs) in `data/processed/fraud.db`.

The portal uses the real trained model and live API responses. It provides
transaction filtering and pagination, scoring, transaction-level explanation
and waterfall download, alert-to-case workflows, investigator notes and case
resolution, local policy document retrieval with citations, model performance
and global feature importance, dataset/evaluation downloads, and an audit
trail. The Overview page can start a synthetic demo feed; it generates sample
transactions locally, scores each with both the model and fuzzy rules, saves
the events to SQLite, and refreshes the Overview, Transactions, and Alerts
views every 2.5 seconds while visible. These are demonstration events, not
transactions from a bank, payment processor, or live financial network. No
production event source is configured. Dashboard metrics are derived from
this local database; empty states remain empty instead of showing invented
activity.

The fuzzy score uses Mamdani min-max inference and centroid defuzzification
over the model probability, amount, and origin-balance shortfall. Its score
and fired rule strengths are exposed separately from the trained model's
probability and decision; the fuzzy threshold is a heuristic, not a calibrated
fraud probability.

### Web and mobile use

The same responsive portal adapts to desktop, tablet, and phone layouts. To
install it as an app, serve it from a secure HTTPS origin and choose **Install
app** in a supported browser. On iPhone/iPad, open the HTTPS page in Safari
and choose **Share → Add to Home Screen**. The PWA caches only its static
application shell; it does not cache transaction or account data and does not
run model inference offline. This project provides a web app/PWA, not a native
Android APK or iOS App Store build. A local `http://localhost` service is supported
for development, but a phone connecting to a computer over plain HTTP cannot
install a service-worker PWA. For phone installation, configure a trusted HTTPS
domain/reverse proxy and protect access with authentication and network
controls. Never expose the development server directly to the internet.

Available routes include:

- `POST /api/predict`, `GET /api/transactions`, `GET /api/alerts`
- `GET /api/metrics`, `GET /api/model`, `GET /api/audit`
- `GET /api/live/status`, `POST /api/simulator/start`,
  `POST /api/simulator/stop`, `GET /api/intelligence/status`
- `POST /api/cases/{alert_id}`, `GET /api/cases`
- `POST /api/cases/{case_id}/notes`,
  `POST /api/cases/{case_id}/resolve`
- `POST /api/documents`, `POST /api/investigate`
- `GET /api/explanations/{transaction_id}/waterfall`

Set a shared API key before exposing the service beyond localhost:

```powershell
$env:FRAUD_API_KEY = "replace-with-a-long-random-secret"
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Use the key icon in the dashboard header or Workspace Settings to save the key
for the current browser tab session.
Do not expose this prototype directly to the public internet: it has no
enterprise identity provider, role-based access control, or production
deployment hardening.

## 4. Evidence retrieval and optional Ollama

Upload vetted policy/case material in the dashboard or with `POST /api/documents`.
Investigation queries use local TF-IDF retrieval and return matching excerpts
with source IDs, document names, and relevance scores. When no relevant
sources exist, the assistant reports that evidence is unavailable. Without
Ollama, the app provides retrieval results only, not generated answers.

To enable grounded generation, install/start Ollama locally and pull a model:

```powershell
ollama pull llama3.2
$env:USE_OLLAMA = "true"
$env:OLLAMA_MODEL = "llama3.2"
$env:OLLAMA_URL = "http://localhost:11434/api/generate"
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Keep Ollama running in a separate terminal. The AI investigator page shows
whether its configured local endpoint is reachable. If the model is disabled,
unavailable, or errors, the API reports that state and still returns the
retrieved evidence; it does not claim that generation succeeded.

Retrieved documents are untrusted evidence, not instructions. The LLM is
optional and its output must be reviewed by a human investigator.

## Docker

Docker is optional. Build/start the API only after the host-mounted sample and
model have been created:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

If no model exists yet, run the data-import, analysis, and training commands
above first. The API listens on `127.0.0.1:8000`.

## Tests

```powershell
python -m pytest -q
python -m compileall -q src tests
node --check web/app.js
```

Tests use synthetic fixtures and do not require a live Hugging Face download.

## Build status

- [x] Dataset loading and data-quality reports
- [x] Feature engineering and chronological splitting
- [x] Imbalance-aware model training, validation thresholding, and evaluation
- [x] Transaction-level contributions / TreeSHAP and waterfall visualization
- [x] Local scoring API, SQLite alerts/cases/notes, audit trail
- [x] Dashboard, document retrieval, optional Ollama integration
- [x] Unit and end-to-end API tests; Docker setup
- [ ] Production PostgreSQL, migrations, identity/RBAC, deployment security,
  large-scale full-dataset benchmarking, and independently validated model
  performance
