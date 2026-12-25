# Booking & No-Show Prediction System

A production-style booking API and no-show risk prediction system built for a small local business (salon or clinic) with FastAPI, SQLAlchemy 2.0, PostgreSQL, Alembic, JWT authentication, and scikit-learn.

## Problem Statement

Small appointment-based businesses (salons, barbershops, clinics) lose revenue and idle staff hours to two recurring problems:

1. **Double-booking / overbooking** when multiple customers try to reserve the last open spot at the same time.
2. **Unannounced no-shows** that leave high-value time slots unfilled when customers forget or book far in advance.

This system enforces strict slot capacity inside database transactions with row-level locking, enforces a 2-hour cancellation cutoff, and gives the business owner an interpretable no-show probability score per booking so they can follow up proactively.

## Architecture

```mermaid
flowchart LR
    Customer["Customer / Owner Client"] -->|"HTTP / JSON + Bearer JWT"| API["FastAPI App (app/main.py)"]
    API --> Auth["Auth & RBAC (deps.py, security.py)"]
    API --> Services["Booking & Notification Services"]
    API --> ML["ML Predictor (app/ml/predict.py)"]
    Services -->|"SELECT ... FOR UPDATE"| DB[("PostgreSQL 16")]
    Auth --> DB
    ML -->|"joblib artifact (mtime-cached)"| Model[("models/no_show_model.joblib")]
    Seed["scripts/seed_data.py"] --> DB
    Train["python -m app.ml.train"] -->|"Reads finalized bookings"| DB
    Train -->|"Saves pipeline"| Model
```

### API Overview

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Probes DB with `SELECT 1`; returns `200` (`ok`) or `503` (`degraded`). |
| `POST` | `/auth/register` | Public | Registers a new `customer` account (`409` on duplicate email). |
| `POST` | `/auth/login` | Public | Authenticates with JSON `{email, password}` and returns a Bearer JWT. |
| `GET` | `/auth/me` | Authenticated | Returns the current user profile. |
| `GET` | `/services` | Public | Lists active services. |
| `GET` | `/services/{service_id}/slots` | Public | Lists unblocked future slots (`?include_past=true` optional) with remaining capacity. |
| `POST` | `/bookings` | Authenticated | Books a slot inside a locked DB transaction (`409` if full/blocked/past/duplicate). |
| `GET` | `/bookings/me` | Authenticated | Lists the current customer's bookings. |
| `POST` | `/bookings/{booking_id}/cancel` | Authenticated (owner of booking) | Cancels if status is `booked` and ≥ 2 hours before start. |
| `POST` | `/owner/services` | Owner | Creates a new service. |
| `POST` | `/owner/slots` | Owner | Creates a new time slot for a service. |
| `GET` | `/owner/bookings` | Owner | Lists all bookings (`?status=` filter optional). |
| `PATCH` | `/owner/bookings/{booking_id}/status` | Owner | Marks a `booked` appointment as `completed` or `no_show`. |
| `GET` | `/owner/bookings/{booking_id}/risk` | Owner | Returns predicted no-show probability (`503` if model not trained yet). |

Interactive OpenAPI docs are available at `/docs` when the server is running.

### Web UI Pages (Jinja2)

| Path | Description |
|---|---|
| `/` | Browse active services, inspect remaining capacity, and book slots. |
| `/login` | Sign in or register a customer account (stores JWT in `localStorage`). |
| `/my-bookings` | View your bookings and cancel up to 2 hours before start. |
| `/owner` | Create services and time slots, filter bookings, mark `completed` / `no_show`, and check no-show risk scores. |

## Tradeoffs

### Why PostgreSQL?
- **Strong transactional guarantees & row locking**: `SELECT ... FOR UPDATE` locks the exact `TimeSlot` row being booked, preventing race conditions across multiple concurrent API workers without locking the entire database (unlike SQLite's database-level write lock).
- **Relational integrity**: Foreign keys (`ON DELETE RESTRICT`), unique constraints (`email`, `(service_id, starts_at)`), and `CHECK` constraints (`capacity > 0`, `duration_minutes > 0`, `price >= 0`) enforce invariants in the DB layer itself.
- **Right-sized operational complexity**: Small local businesses run comfortably on a single Postgres instance for years, without needing distributed locks or NoSQL eventual-consistency workarounds.

### Why Logistic Regression over Deeper Models?
- **Data volume**: A single salon or clinic typically generates hundreds to a few thousand bookings—not hundreds of thousands. Logistic regression with `StandardScaler` + `OneHotEncoder` resists overfitting where neural nets or large boosted trees memorize noise.
- **Interpretability & calibration**: Well-calibrated probabilities (`predict_proba`) and inspectable feature weights help owners understand *why* a booking is flagged (e.g., long lead time or prior no-shows).
- **Fast, deterministic operations**: Trains in milliseconds on CPU, serializes cleanly with `joblib`, and handles class imbalance via `class_weight="balanced"`.

## How to Run (Docker Compose)

1. **Create `.env` from `.env.example`** and replace all placeholder secrets:
   ```bash
   cp .env.example .env
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
   Set `POSTGRES_PASSWORD`, update `DATABASE_URL` to match, and set `SECRET_KEY` and `SEED_OWNER_PASSWORD`.

2. **Build and start PostgreSQL + the FastAPI app**:
   ```bash
   docker-compose up --build -d
   ```

3. **Run database migrations**:
   ```bash
   docker-compose exec app alembic upgrade head
   ```

4. **Seed synthetic data** (1 owner, 3 services, 1 month of past + upcoming slots, ~300 historical bookings):
   ```bash
   docker-compose exec app python -m scripts.seed_data
   ```

5. **Train the no-show prediction model**:
   ```bash
   docker-compose exec app python -m app.ml.train
   ```

6. **Verify health and open Swagger UI**:
   - Health check: `http://localhost:8000/health`
   - Interactive API docs: `http://localhost:8000/docs`

### Running Locally Without Docker
Install dependencies into a Python 3.11+ virtual environment, point `DATABASE_URL` in `.env` to a running PostgreSQL instance, then run:
```bash
pip install -r requirements.txt
alembic upgrade head
python -m scripts.seed_data
python -m app.ml.train
uvicorn app.main:app --reload
```

## How to Test

Run the full test suite (uses isolated temporary SQLite databases—no running Postgres required):

```bash
python -m pytest
```

Tests cover:
- Health endpoint (`200` reachable, `503` degraded), env config validation, and structured JSON logging.
- SQLAlchemy 2.0 models, constraints, relationships, and Alembic `upgrade head` / `downgrade base`.
- Auth: registration, password hashing, role-escalation protection, login, `/auth/me`, invalid/expired/wrong-secret JWTs, and `require_owner` RBAC.
- Services & slots: RBAC, duplicate conflicts, inactive/blocked/past filtering, and remaining-capacity calculation.
- Bookings: booking lifecycle, blocked/past/inactive/duplicate guards, **multi-threaded service-layer & HTTP-level concurrency race condition tests**, exact 2-hour cancellation boundary, capacity release/re-booking, and owner status transitions.
- ML pipeline: chronological leakage-free feature engineering, min-sample/class validation, `503` untrained behavior, end-to-end training & prediction, unseen `service_type` handling, and mtime-based artifact reload.
- Seed script: realistic no-show rate, capacity invariants, idempotency, and training readiness (`roc_auc > 0.60`).

## Known Limitations

- **Concurrency tests run against SQLite**: Local tests validate transactional locking using SQLite `BEGIN IMMEDIATE`. While the PostgreSQL code path uses `SELECT ... FOR UPDATE`, running the concurrency test against live PostgreSQL in CI is recommended before production launch.
- **No rate limiting or token revocation**: JWTs are stateless (`ACCESS_TOKEN_EXPIRE_MINUTES=60`); there is no refresh-token rotation, blocklist, or login rate limiting.
- **No live notification delivery**: `app/services/notification_service.py` logs structured JSON events as a stub rather than sending emails or SMS reminders.
- **No automated model retraining / monitoring**: Retraining is triggered manually (`python -m app.ml.train`), and there is no scheduled drift monitoring or per-service threshold tuning.
- **Synthetic training signal**: Predictions trained on `scripts/seed_data.py` reflect simulated behavior until replaced with real historical bookings.
- **Browser JWT storage**: The minimal Jinja2 UI stores the Bearer JWT in `localStorage` for simplicity rather than `HttpOnly` SameSite cookies.

## Decisions

All choices not explicitly specified in the prompt are recorded here:

- **Docker Python base image**: `python:3.12-slim` (satisfies Python 3.11+ with mature binary wheels for `psycopg2-binary`, `bcrypt`, and `scikit-learn`).
- **PostgreSQL image**: `postgres:16-alpine` with a `pg_isready` healthcheck and named volume `postgres_data`.
- **`/health` behavior**: Probes database connectivity with `SELECT 1`; returns `200 {"status": "ok", "database": "ok"}` when reachable and `503 {"status": "degraded", "database": "unreachable"}` otherwise. Uses a FastAPI dependency so unit tests can mock the probe cleanly without a live Postgres instance.
- **Lazy settings and DB engine initialization**: `get_settings()`, `get_engine()`, and `get_session_factory()` are cached with `@lru_cache` and called lazily rather than at import time, preventing crashes before tests or scripts inject env vars.
- **No default secrets**: `DATABASE_URL` and `SECRET_KEY` are required fields with no defaults in `Settings`; `.env.example` holds placeholder strings only, and `docker-compose.yml` fails fast if Postgres env vars are unset.
- **Logging**: Standard-library `logging` with a custom `JsonFormatter` emitting single-line JSON to stdout, avoiding extra logging dependencies.
- **Business domain default**: Designed to fit a salon or clinic with configurable `Service` records (`Haircut`, `Coloring`, `Consultation` in seed data).
- **Primary keys & money**: Integer autoincrement PKs across all tables for simplicity; `Numeric(10, 2)` for `Service.price` to avoid floating-point currency rounding bugs.
- **Portable enums**: `UserRole` and `BookingStatus` use `Enum(..., native_enum=False, length=20)` so schema/migrations work identically on PostgreSQL and SQLite with DB-level `CHECK` constraints and simpler future evolution.
- **Time-slot uniqueness & integrity**: Added `UniqueConstraint(service_id, starts_at)` on `time_slots`, positive `CHECK` constraints on `duration_minutes` and `capacity`, non-negative `CHECK` on `price`, and `ON DELETE RESTRICT` on foreign keys to preserve booking history for ML training.
- **Alembic URL resolution**: `alembic.ini` contains no hardcoded `sqlalchemy.url`; `migrations/env.py` loads `DATABASE_URL` from `get_settings()` at runtime (unless explicitly overridden in tests).
- **Timestamp defaults**: `created_at` uses both a Python UTC default and SQL `CURRENT_TIMESTAMP` server default for consistent behavior across PostgreSQL and SQLite.
- **Auth & registration**: `POST /auth/register` always creates `customer` accounts (owners are provisioned via seed script/admin) and normalizes emails with a lightweight regex validator to avoid requiring `email-validator`. `POST /auth/login` accepts JSON `{email, password}` and returns an HS256 Bearer JWT.
- **Password hashing compatibility**: `requirements.txt` pins `bcrypt==4.0.1` so `passlib[bcrypt]` works cleanly in Docker/Python 3.12. In `app/core/security.py`, if `bcrypt >= 4.1` is present (e.g., local Python 3.14), it falls back directly to `bcrypt.hashpw`/`bcrypt.checkpw` while producing standard interoperable `$2b$` hashes.
- **Services & slots API**: `GET /services` and `GET /services/{service_id}/slots` are public (active services, unblocked/future slots by default, with `include_past=true` override); `POST /owner/services` and `POST /owner/slots` require the `owner` role. Slot timestamps must be timezone-aware and are normalized to UTC.
- **Row locking & concurrency**: `booking_service.create_booking` uses `SELECT ... FOR UPDATE` on PostgreSQL and `BEGIN IMMEDIATE` write locks on SQLite (after clearing any prior read snapshot from auth lookup) so concurrent requests cannot exceed `capacity`.
- **Booking & cancellation rules**: Customers cannot hold duplicate active bookings for the same slot; cancellations are allowed only for the booking owner while status is `booked` and at least 2 hours before `starts_at` (conflicts return `409`). Owner status updates allow `booked` → `completed` or `no_show`.
- **Notifications**: `notification_service.py` emits structured JSON log events for confirmations and cancellations as a zero-dependency stub.
- **ML pipeline & leakage prevention**: Only finalized bookings (`completed` → `0`, `no_show` → `1`) are used for training. Rows are processed chronologically so `past_no_show_count` counts strictly prior no-shows for that customer. The scikit-learn `Pipeline` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` + balanced `LogisticRegression`) is saved with `joblib` and cached in memory by file mtime so retraining takes effect without restarts. `GET /owner/bookings/{id}/risk` returns `503` until a model exists. Risk buckets are `low` (`< 0.35`), `medium` (`< 0.65`), `high` (`>= 0.65`).
- **Seed script**: `scripts/seed_data.py` reads `SEED_OWNER_EMAIL` and requires `SEED_OWNER_PASSWORD` from env (no hardcoded passwords), generates random unguessable passwords for synthetic customers, seeds 30 days of past slots (~300 finalized bookings) plus 30 days of future bookable slots, and is fully idempotent.
- **Frontend**: Built with server-rendered Jinja2 templates (`app/templates/`) and a single dependency-free stylesheet (`app/static/styles.css`) calling the existing JWT REST API via `fetch()`. Chosen over React/Vite to avoid a Node build step and keep Docker images minimal.
- **No external CDN assets**: All CSS/JS in the UI is local so pages render cleanly offline and inside restricted environments.
