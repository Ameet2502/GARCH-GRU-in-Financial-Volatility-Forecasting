# Production guide: Regime-Aware Volatility & VaR Engine v1.1.0

This folder now holds two layers:

- `src/` and `run_experiment_v2.py`: the research code (unchanged in substance).
- `volengine/`: the production layer that trains, signs, approves, serves and monitors the model.

Start with `reports/VALIDATION_REPORT.md` and `reports/MODEL_CARD.md`.

## 1. What the production layer adds

| Area | What it does | Where |
|---|---|---|
| Point-in-time data | Every macro value is used only from its publication date (CPI ~45 days after the reference month starts; daily FRED rates and spreads one trading day late) | `volengine/pit.py` |
| Data checks | Before every forecast: prices present and sane, each series fresh and in a plausible range | `volengine/quality.py` |
| Out-of-domain checks | Inputs far outside the training range, extreme macro z-scores, or ensemble disagreement send the request to the fallback model | `volengine/engine.py` |
| Reproducible training | Fixed seeds, 5-seed ensemble, HMM best-of-10 starts, all fitted numbers stored as JSON | `volengine/training.py`, `volengine/features.py` |
| Model registry | Immutable bundles with SHA-256 hashes; a changed file blocks the model | `volengine/registry.py` |
| Approval workflow | SHADOW, LIMITED, ACTIVE, REVIEW, BLOCKED, RETIRED; the owner cannot approve their own model | `volengine/registry.py` |
| Audit logs | Hash-chained logs of every status change, forecast, outcome and data update | `volengine/audit.py`, `logs/` |
| Risk outputs | 95% and 99% VaR and 97.5% ES (stress-calibrated), in percent and in money | `volengine/risk.py` |
| Validation | Kupiec, Christoffersen, conditional coverage, binomial, Basel traffic light, McNeil-Frey ES test, Diebold-Mariano | `volengine/risk.py` |
| Monitoring | Daily backtests over 250 days, accuracy vs GARCH, input-range and drift checks; REVIEW automatically falls back to GARCH | `volengine/monitoring.py` |
| Operations | CLI, REST API, daily job, historical replay, FRED data refresh that refuses silent revisions | `volengine/cli.py`, `api.py`, `ops.py`, `datafeed.py` |
| Packaging | `requirements.txt`, `pyproject.toml`, `Dockerfile`, `docker-compose.yml`, GitHub Actions CI | project root |
| Public page | Forecast, regime, history and backtests from a cached snapshot, refreshed from FRED | `volengine/live.py`, `page.html` |
| Light runtime | The signed model in NumPy, no PyTorch needed to serve | `volengine/numpy_model.py` |
| Tests | 77 tests: match with PyTorch, risk statistics, look-ahead (truncation invariance), governance, tampering, serving decisions, API | `tests/` |

## 2. Set up on Windows (step by step)

1. Install Python 3.13 from python.org. On the first installer screen, tick **Add python.exe to PATH**.
2. Open the project folder in File Explorer (`Downloads\garch_gru_production_v1\garch_gru`), click the address bar, type `powershell` and press Enter. A blue window opens in that folder.
3. Create a private environment and switch it on:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If Windows blocks the second line, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and run it again.
4. Install the libraries (the first line installs the small CPU-only PyTorch):
   ```powershell
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
5. Check everything works. Both should end without errors:
   ```powershell
   python -m pytest -q
   python -m volengine verify
   ```

## 3. Everyday commands

```powershell
python -m volengine status                          # models and their status
python -m volengine forecast --portfolio 1000000    # today's VaR for a 1,000,000 long position
python -m volengine update-data                     # pull new FRED data (appends only)
python -m volengine run-daily --portfolio 1000000   # forecast + record outcomes + monitor
python -m volengine replay --start 2025-01-01       # rerun history day by day, writes reports/replay.csv
python -m volengine report                          # rewrite MODEL_CARD.md and VALIDATION_REPORT.md
python -m volengine verify                          # check hashes of the model and every log
```

A forecast returns: the served model and why, next-day volatility, VaR 95%, VaR 99% and ES 97.5% (percent and money), the regime probabilities, the champion's and challenger's numbers side by side, and every data and domain check.

## 4. Approval workflow

The trained bundle `vol-20261223-v1` is registered as **SHADOW**: the champion is computed and logged every day, but GARCH(1,1) is served. To serve the champion, a validator who is not the owner approves it:

```powershell
python -m volengine approve vol-20261223-v1 --to ACTIVE --actor "<validator name>" --role validator --reason "<review summary>"
```

The command refuses if the actor is the owner, the role is not `validator`, the validation report failed, or any bundle file has changed. Stopping is easy for anyone in the workflow:

```powershell
python -m volengine set-status vol-20261223-v1 --to BLOCKED --actor "<name>" --role owner --reason "<why>"
```

| Status | Served | Use |
|---|---|---|
| SHADOW | GARCH(1,1); champion logged | new model, parallel run |
| LIMITED | the lower (more conservative) of champion and GARCH VaR | first weeks after approval |
| ACTIVE | champion | normal use |
| REVIEW | GARCH(1,1); champion logged | set automatically by the monitor; needs a validator to return |
| BLOCKED | GARCH(1,1) only | incident or data problem |
| RETIRED | nothing | replaced; kept for audit |

## 5. REST API

```powershell
$env:VOLENGINE_API_KEY = "choose-a-long-secret"
python -m volengine serve --port 8000
```

Then, in a second PowerShell window:

```powershell
$h = @{ "X-API-Key" = "choose-a-long-secret" }
Invoke-RestMethod -Uri http://localhost:8000/health
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/forecast -Headers $h -ContentType "application/json" -Body '{"portfolio_value": 1000000}'
```

Interactive documentation: open `http://localhost:8000/docs` in a browser.

| Endpoint | Purpose |
|---|---|
| `GET /` | public page |
| `GET /public/snapshot` | the page's numbers as JSON, no key needed |
| `GET /health` | liveness, model id and status |
| `GET /v1/model` | bundle hash, data range, validation verdict, headline metrics |
| `POST /v1/forecast` | `{"asof": "YYYY-MM-DD" or null, "portfolio_value": number or null}` |
| `GET /v1/monitor` | latest monitoring report from `run-daily` |
| `GET /v1/audit/verify` | integrity of the bundle and all logs |

A tampered bundle makes `/v1/forecast` return HTTP 503 instead of a number.

## 6. Put it online

### Free hosting on Render

1. Sign in at dashboard.render.com, then **New +**, then **Web Service**.
2. Choose **Public Git Repository**, paste this repo's address and click **Connect**.
3. Set: Name `ameet-volatility-var`, Language **Docker**, Branch `main`, Region **Singapore**, Instance type **Free**. Under **Advanced**, set Health Check Path to `/health`.
4. Click **Deploy Web Service** and wait for **Live** (about 5 minutes).

The address opens the public page: today's VaR, the regime, a year of history and the backtests. The page works straight away on the data stored in this repo. To keep it current, add a free FRED key, because FRED does not answer the keyless download from cloud servers:

1. Create an account at fredaccount.stlouisfed.org, open **API Keys** and click **Request API Key**.
2. In Render, open the service, then **Environment**, then **Add Environment Variable**. Key `FRED_API_KEY`, value your key. Click **Save, rebuild, and deploy**.

New data is then downloaded at start-up and every 6 hours. If a download fails, the page says which date its data stops at. A free server sleeps after 15 minutes without visitors and takes up to a minute to wake.

The `/v1` API stays closed until you add `VOLENGINE_API_KEY` under **Environment**. Anything a free server writes (logs, new data) is lost when it restarts, so use the setup below when the audit log matters.

| Setting | Meaning | In the image |
|---|---|---|
| `VOLENGINE_API_KEY` | key for the `/v1` routes | not set |
| `VOLENGINE_REQUIRE_KEY` | `1` = keep `/v1` closed when no key is set | `1` |
| `FRED_API_KEY` | free key for the official FRED API | not set |
| `VOLENGINE_LIVE_DATA` | `1` = download new FRED data | `1` |
| `VOLENGINE_REFRESH_HOURS` | hours between refreshes | 6 |

### Why it fits a small server

Training needs PyTorch; forecasting does not. `volengine/numpy_model.py` reads the same signed weight files and runs the network in NumPy, which cut memory from 636 MB to about 200 MB. `tests/test_numpy_model.py` compares it with PyTorch on 700 days for all 10 networks (within 0.002%) and with the validated replay file.

### Your own server, with permanent logs

```bash
echo "VOLENGINE_API_KEY=choose-a-long-secret" > .env
docker compose build
docker compose up -d api                    # page and API on port 8000
docker compose run --rm daily               # the daily job: update-data + run-daily
```

`logs/`, `data/` and `reports/` are mounted from the host, so the governance log and history survive container restarts. Schedule the daily job with `deploy/crontab.example` (Linux) or `deploy/run_daily.ps1` in Windows Task Scheduler.

## 7. When the monitor says REVIEW

The service switches to GARCH(1,1) by itself. Then:

1. Read `logs/monitor_latest.json` (or `GET /v1/monitor`) for the rule that fired.
2. Coverage or Basel rule: look at the breach dates in `reports/replay.csv` or the outcomes log; decide with the validator whether it was a one-off shock or a broken model.
3. Return to service only through `approve ... --to ACTIVE` (or LIMITED) by a validator, with the reason recorded.
4. If the model is broken, retrain (`python -m volengine train --owner "<name>"`), which creates a new SHADOW bundle; approving it retires the old one.

## 8. Known limits and open items

- Validation verdict PASS, but the ES rule passes only after a stress calibration chosen after a first look at the test period; see the validation report. Confirm on data after 2026-09-08.
- The replay moves the model to REVIEW on 2026-01-16 after 6 breaches of 99% VaR in 250 days (the April 2025 shock); this is the governance working, and a re-approval policy is still to be decided.
- Local CSV data in this release; a live deployment needs a licensed feed with publication timestamps.
- `verify` warns that the code changed since training. That is expected for v1.1.0: only serving code changed and the tests show identical forecasts, but the validator should still note it before approving.
- The image is built and run inside 512 MB by CI on every push.
