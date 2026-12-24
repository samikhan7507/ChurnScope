# ChurnScope

**Predict which telecom customers are about to leave, and why, then decide whom a retention offer is actually worth sending to.**

A complete, tested machine-learning application: reproducible training pipeline, honest evaluation, a cost-based decision threshold, an authenticated API (Google sign-in + admin account) and a light, easy-to-use web app (mint, cream and peach palette, left sidebar, tap-to-choose options, installable).

## Screenshots

Real screenshots of the deployed app (Render), shown at their original size.

**Sign in** with Google or the admin account
![Sign in page](docs/screenshots/live-01-sign-in.png)

**Predict**: describe a customer's plan and bill
![Predict page, plan and bill section](docs/screenshots/live-02-predict-plan.png)

**Predict**: services the customer uses
![Predict page, services section](docs/screenshots/live-03-predict-services.png)

**Result**: risk level, plain-language reading and the reasons behind the score
![Prediction result with drivers](docs/screenshots/live-04-result.png)

<sub>More screens, captured by the automated browser test: [model performance](docs/screenshots/04-model.png) · [batch scoring](docs/screenshots/03-batch.png) · [admin](docs/screenshots/05-admin.png) · [mobile](docs/screenshots/07-mobile-predict.png) · [mobile menu](docs/screenshots/08-mobile-menu.png)</sub>

## Results (real data, held-out test set)

IBM Telco Customer Churn, 7,043 customers. Train 60% / validation 20% / test 20%, stratified. Full detail in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), regenerated from the actual run by `python -m churnscope.model_card`.

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | **0.846** | 0.823 – 0.867 |
| PR-AUC | 0.654 | 0.601 – 0.704 |
| Recall at chosen threshold | 83.2% | 79.1 – 86.8% |
| Precision at chosen threshold | 49.1% | 45.2 – 52.9% |
| Brier score | 0.136 | |
| Top 10% of customers by risk catch | 28.6% of churners (2.9× lift) | |

The simple model won: **logistic regression** (CV AUC 0.850) beat histogram gradient boosting (0.842) on this small tabular dataset. Install the optional extras (`lightgbm`, `xgboost`) and they join the comparison automatically.

**Business value** (illustrative assumptions, editable in `backend/config/config.yaml` and live in the web app): 25% of contacted churners are saved, $40 per contact, 12 months of the customer's own monthly charge kept. On the test set the model nets about **$44.5k** versus **$25.3k** for contacting everyone. With a much cheaper offer, contacting everyone becomes rational. The app shows that trade-off rather than hiding it.

## Quick start

**Easiest (any computer with Python 3.10+):**

```bash
python run.py            # Windows: just double-click start.bat    macOS/Linux: ./start.sh
```

It installs what is missing, creates `backend/.env` if there isn't one (and prints the admin login it made up), trains the model on the included dataset the first time (about 10 seconds), starts everything and opens **http://localhost:8080**.

**Manual:**

```bash
cd backend
pip install -r requirements-dev.txt          # optional: pip install -r requirements-extra.txt
cp .env.example .env                         # skip if backend/.env exists; set SECRET_KEY, ADMIN_EMAIL, ADMIN_PASSWORD
python -m churnscope.train
python -m flask --app wsgi run --port 8000
cd ../frontend && python3 -m http.server 8080    # second terminal, then open http://localhost:8080
```

**Docker:** `cp backend/.env.example backend/.env` (edit it), then `docker compose up --build` and open http://localhost:8080. The container trains a model on first start. Add `--profile monitoring` for Prometheus with alert rules.

### Install it as an app

ChurnScope is an installable web app. In Chrome or Edge click **Install** in the sidebar (or the install icon in the address bar); on Android use *menu, Install app*; on iPhone use *Share, Add to Home Screen*. It then opens in its own window like any other app. The sidebar's *How to install* button shows these steps. Installing needs `localhost` or an `https://` address.

### Signing in

* **Admin:** the account in `ADMIN_EMAIL` / `ADMIN_PASSWORD` (from `.env`, never in the code). Only a salted scrypt hash is stored. Use `ADMIN_PASSWORD_HASH` (generate with `python -m api.hashpw`) in production, and **change the password** if it has ever been shared.
* **Google:** anyone with a verified Google account signs in as an analyst. The admin email also becomes admin through Google. See below to enable it.

### Enabling Google sign-in

1. [Google Cloud Console](https://console.cloud.google.com/) → *APIs & Services* → *OAuth consent screen*: configure it (External; add yourself as a test user while in testing).
2. *Credentials* → *Create credentials* → *OAuth client ID* → type **Web application**.
3. Under *Authorized JavaScript origins* add `http://localhost:5173` (dev), `http://localhost:8080` (Docker) and your production `https://` origin. No redirect URI is needed.
4. Copy the client ID into `backend/.env` as `GOOGLE_CLIENT_ID=...` and restart the API. The button appears automatically. Optionally restrict by company with `GOOGLE_ALLOWED_DOMAINS=mycompany.com`.

The server verifies Google's ID token itself (signature against Google's public keys, audience, issuer, expiry, `email_verified`); the browser is never trusted.

## Architecture

```mermaid
flowchart LR
  B[Browser<br/>static HTML/CSS/JS] -->|/api, Bearer JWT| N[nginx]
  N --> A[Flask API<br/>gunicorn]
  A --> M[(ChurnModel bundle<br/>pipeline + threshold)]
  A --> D[(SQLite<br/>users, history)]
  A -. /metrics .-> P[Prometheus]
  T[churnscope.train] -->|report.json + model.joblib + registry| M
```

```
backend/
  churnscope/   data.py  features.py  modeling.py  evaluate.py  train.py  predict.py  registry.py  model_card.py
  api/          Flask app: auth, validation, routes, model store, metrics
  config/       config.yaml (split sizes, candidates, business assumptions)
  tests/        66 tests
frontend/       no build step: index.html, css/, js/ (ES modules, pages load on demand), PWA manifest + service worker, 10 Node tests
e2e/            Playwright browser test (serves the UI with the production CSP)
monitoring/     Prometheus config + alert rules      docs/  model card, screenshots
```

## What makes the ML sound

| Concern | Approach |
|---|---|
| **Leakage** | Three splits. Models are compared by cross-validation on train; the decision threshold is fitted on validation; the test set is read once, for the final report. |
| **Train/serve skew** | Feature engineering is a fitted sklearn step inside the single pipeline, so one customer scores exactly as in a batch (regression-tested). |
| **Imbalance** | Stratified splits and a cost-based threshold. No `class_weight`, so probabilities stay calibrated (Brier score and calibration curve shown). |
| **Is it worth it?** | Net benefit vs "contact everyone" and "contact nobody", per-customer revenue, with a sensitivity grid and a live explorer. |
| **Uncertainty** | 95% bootstrap CIs on AUC, PR-AUC, precision, recall, F1. |
| **Explanations** | Per-customer what-if attribution against a background sample of real customers ("versus a typical customer"). Not SHAP, and labelled as associative. |
| **Fairness** | Precision / recall / flag rate by gender and senior-citizen status. |
| **Registry** | File-based, with real promote and rollback; every API worker follows registry changes. |

## API

All routes are under `/api`, JSON in and out. Errors are `{"error": {"code", "message"}}`.

| Route | Who | Purpose |
|---|---|---|
| `GET /health`, `GET /ready`, `GET /config` | public | liveness, model readiness, public settings |
| `POST /auth/login`, `POST /auth/google`, `GET /auth/me` | public / user | sessions |
| `POST /predict` | user | probability, risk tier, drivers, suggested actions |
| `POST /explain` | user | drivers only |
| `POST /predict/batch` | user | CSV upload (5 MB / 5,000 rows), per-row errors |
| `GET /model/report`, `GET /history` | user | evaluation report, own history |
| `GET /admin/users`, `PATCH /admin/users/<id>`, `GET /admin/stats` | admin | people and usage |
| `GET /admin/models`, `POST /admin/models/promote`, `POST /admin/models/rollback` | admin | model lifecycle |
| `GET /metrics` | ops | Prometheus text format (optional `METRICS_TOKEN`) |

## Security

Salted scrypt password hashing and identical responses for wrong password and unknown email · login lockout (5 failures / 15 min per client) · HS256 JWT sessions with expiry, re-checked against the database on every request (disabled users are cut off immediately) · Google ID-token verification on the server · CORS allow-list, never `*` · strict validation and normalisation of every field · output escaped in the UI, hostile `customerID` rendering is covered by a browser test · CSV-export formula-injection guard · Content-Security-Policy, `nosniff`, `X-Frame-Options` · no internal error details to clients · non-root container · production mode refuses weak or missing secrets.

## Testing

```bash
cd backend && python -m pytest -q     # 66 tests: pipeline, leakage, skew, evaluation, auth, Google, admin, security
cd frontend && node --test            # 10 tests: formatters, CSV safety, business maths
python e2e/ui_smoke.py                # 29 browser checks, desktop + mobile, under the production CSP
```

Regression tests cover every bug found in the original version (engineered features dropped by the preprocessor, per-batch median skew, threshold tuned on the test set, contradictory tiers, and more).

## Known limitations

* One public sample dataset. It demonstrates the method; it is not evidence of lift in your business.
* Business figures are assumptions. Change them in the config or the explorer.
* Login lockout is in-process (one gunicorn worker by default); use Redis if you scale out. Tokens live in `sessionStorage` and there are no refresh tokens.
* SQLite is fine for one node; use Postgres for more.
* No drift monitoring or scheduled retraining yet, and per-customer explanations are not SHAP.
* Docker files, compose, nginx config and the GitHub workflow were written and syntax-checked but could not be run in the sandbox where this was built. Everything else (backend, tests, UI) was executed.

## Author

**Sami**

| | |
|---|---|
| Email | [samikhan57705@gmail.com](mailto:samikhan57705@gmail.com) |
| GitHub | [github.com/samikhan7507](https://github.com/samikhan7507) |
| LinkedIn | [linkedin.com/in/samikhan07](https://www.linkedin.com/in/samikhan07) |

Questions, feedback and ideas are welcome.

MIT licensed. See [LICENSE](LICENSE).
