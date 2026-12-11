# Voyage Concierge Agent

**Smart Multi-City Travel & Budget Concierge built with Google Agent Development Kit (ADK 2.x)**

> **Synthetic Showcase Notice:** This repository uses 100% synthetic flight, hotel, dining, weather, and booking catalogs with zero external payment processing, zero production credentials, and zero proprietary data.

---

## Problem & Solution

**Problem:** Planning a multi-city international trip that balances multi-leg flights, neighborhood-fit hotels, dietary and accessibility constraints, daily transit pacing, seasonal weather, and a strict all-in budget is manual, fragmented across dozens of tabs, and prone to hidden overruns.

**Solution:** **Voyage Concierge Agent** is a production-oriented, multi-agent Concierge system built on **Google ADK 2.x (`Workflow`, `App`, `BasePlugin`, `RequestInput`, `MemoryService`, `ArtifactService`)** that:

1. **Classifies Intent & Routes Dynamically** between fast preference/memory Q&A and full multi-city trip planning.
2. **Fans Out Specialist Research in Parallel** across Flights, Hotels, and Activities/Weather via ADK `Workflow` fan-out and `JoinNode` fan-in.
3. **Eliminates LLM Arithmetic Drift** by verifying every draft itinerary through a deterministic policy & budget calculator paired with an LLM Critic inside a **bounded refinement loop (`max_refinement_iterations = 3`)** that trades down luxury options when caps or red-eye/accessibility constraints are violated.
4. **Remembers Traveler Preferences Across Sessions** using `user:preferences` scoped state and automatic `MemoryService` ingestion (`MemoryPersistencePlugin`), while offloading bulky Markdown itineraries to `ArtifactService`.
5. **Protects High-Impact Actions with Human-in-the-Loop (HITL) Approval** using ADK `RequestInput` + `ResumabilityConfig(is_resumable=True)` and a hard tool-level guardrail lock in `SafetyGuardrailPlugin`.

---

## Architecture

```mermaid
flowchart TD
    U[Traveler Request] --> G[SafetyGuardrailPlugin<br/>PII Scrubbing & Injection Screen]
    G --> IN[intake_router<br/>LlmAgent -> IntakeDecision]
    IN --> DISP{dispatch_intent}

    DISP -- quick_answer --> QC[quick_concierge<br/>Preferences / Memory / Weather]
    QC --> QE[emit_quick_answer]

    DISP -- plan_trip --> PREP[prepare_research_context<br/>Load user:preferences & MemoryService]

    PREP --> FR[flight_research<br/>LlmAgent]
    PREP --> HR[hotel_research<br/>LlmAgent]
    PREP --> AR[activity_research<br/>LlmAgent]

    FR --> JOIN((research_join<br/>JoinNode))
    HR --> JOIN
    AR --> JOIN

    JOIN --> MRG[merge_research_bundle]
    MRG --> SYN[itinerary_synthesizer<br/>LlmAgent + calculate_trip_budget]
    SYN --> DET[deterministic_policy_verifier<br/>Rules Engine + Artifact Offload]
    DET --> CRT[verification_critic<br/>LlmAgent -> VerificationReport]
    CRT --> VRT{verification_router<br/>Deterministic Gate > LLM Critic}

    VRT -- "revise (iter < 3)" --> REF[itinerary_refiner<br/>LlmAgent]
    REF --> DET

    VRT -- ready_for_approval --> HITL[booking_approval_gate<br/>HITL RequestInput Pause/Resume]
    HITL -- approved --> BOOK[execute_reservation<br/>Simulated Booking + Artifact]
    HITL -- declined --> PLAN[finalize_plan_only<br/>Verified Plan Artifact]
```

---

## Evaluation Criteria Mapping

| Criterion | Implementation Highlights | Key Files |
|---|---|---|
| **1. Tool & Interface Design** | Pydantic v2 `ToolEnvelope` & domain schemas; deterministic catalog tools for flights, hotels, activities/weather, exact budget math, and simulated reservations; standalone **MCP stdio server** (`MCPServer`) + ADK `McpToolset` adapter; FastAPI REST API + **A2A AgentCard** (`/.well-known/agent-card.json`). | `voyage_concierge/schemas.py`, `voyage_concierge/tools/`, `voyage_concierge/mcp_server/travel_catalog_server.py`, `app/server.py` |
| **2. Context & Memory** | Four-tier ADK state scoping (`app:`, `user:`, session, `temp:`); pluggable `SessionService` (InMemory / SQL DB / Vertex AI) and `MemoryService` (InMemory / Vertex AI Memory Bank); automatic post-run indexing via `MemoryPersistencePlugin`; `ContextFilterPlugin` context hygiene; Markdown itinerary offloading via `ArtifactService`. | `voyage_concierge/services.py`, `voyage_concierge/tools/memory_tools.py`, `voyage_concierge/plugins/memory_plugin.py` |
| **3. Orchestration & Logic** | Explicit ADK 2.x `Workflow` graph (no deprecated `SequentialAgent`/`ParallelAgent`/`LoopAgent`): intent routing, 3-way parallel fan-out + `JoinNode` fan-in, hybrid deterministic + LLM critic bounded refinement loop (`<= 3` iterations), `RetryConfig`, and resumable `RequestInput` HITL booking gate. | `voyage_concierge/agent.py` |
| **4. Observability & Tracing** | OpenTelemetry `TracerProvider` (OTLP HTTP + Jaeger compose stack + console export), `ObservabilityPlugin` creating per-run/LLM/tool spans, token & USD cost accounting, p95 tool latency histograms, structured JSON logs with `trace_id`/`span_id` + PII redaction, Prometheus `/metrics` & `/metrics/json`, and `SafetyGuardrailPlugin` circuit breakers. | `voyage_concierge/observability/telemetry.py`, `voyage_concierge/plugins/observability_plugin.py`, `voyage_concierge/plugins/guardrails_plugin.py` |
| **5. Infrastructure & CI/CD** | Multi-stage non-root `Dockerfile`, `docker-compose.yml` with Jaeger OTLP UI, parameterized **Terraform IaC** (Cloud Run v2, Artifact Registry, Secret Manager, least-privilege SA, Cloud Monitoring 5xx alert), Vertex AI Agent Engine deployment helper, offline **ADK EvalSet + evaluation harness**, and GitHub Actions **CI + WIF CD** pipelines. | `Dockerfile`, `docker-compose.yml`, `deployment/terraform/`, `evals/`, `.github/workflows/` |

---

## Repository Layout

```text
voyage-concierge-agent/
├── voyage_concierge/
│   ├── __init__.py                  # ADK discovery convention
│   ├── agent.py                     # ADK 2.x Workflow & App (root_agent, app)
│   ├── config.py                    # Env-driven Pydantic Settings
│   ├── schemas.py                   # Pydantic v2 domain & tool contracts
│   ├── services.py                  # Pluggable Session / Memory / Artifact factories
│   ├── data/
│   │   └── synthetic_catalog.py     # Strictly synthetic travel catalog (6 cities)
│   ├── tools/
│   │   ├── flights.py               # Multi-city open-jaw flight search
│   │   ├── hotels.py                # Style/budget/accessibility hotel search
│   │   ├── activities.py            # Dietary-matched activities & seasonal weather
│   │   ├── budget.py                # Deterministic cost calculator & rule verifier
│   │   ├── memory_tools.py          # user:preferences, MemoryService & Artifact helpers
│   │   ├── booking.py               # Guardrail-protected simulated reservation tool
│   │   └── mcp_client.py            # ADK McpToolset adapter
│   ├── mcp_server/
│   │   └── travel_catalog_server.py # Standalone MCP stdio server
│   ├── observability/
│   │   └── telemetry.py             # OTel tracing, JSON logging, PII redaction, MetricsRegistry
│   └── plugins/
│       ├── observability_plugin.py  # Spans, latency histograms, token/cost tracking
│       ├── guardrails_plugin.py     # PII scrubber, injection screen, circuit breaker, HITL lock
│       └── memory_plugin.py         # Automatic post-run MemoryService persistence
├── app/
│   └── server.py                    # FastAPI runtime + A2A AgentCard + HITL resume + /metrics
├── evals/
│   ├── voyage_concierge.evalset.json # Golden trajectory & guardrail scenarios
│   └── run_evals.py                 # Offline CI evaluation runner
├── tests/
│   ├── fakes.py                     # Deterministic FakeLlm for offline ADK tests
│   ├── test_tools.py
│   ├── test_plugins_and_observability.py
│   ├── test_workflow_orchestration.py
│   └── test_api_server.py
├── deployment/
│   ├── deploy_agent_engine.py       # Optional Vertex AI Agent Engine deployer
│   └── terraform/                   # Cloud Run, Artifact Registry, Secret Manager, Monitoring
├── .github/workflows/
│   ├── ci.yml                       # Lint, mypy, security scan, pytest, evals, Docker, Terraform
│   └── cd.yml                       # WIF keyless Cloud Run deploy + smoke test
├── Dockerfile
├── docker-compose.yml               # Local API + Jaeger OTLP Trace UI
├── Makefile
└── pyproject.toml
```

---

## Quickstart

### 1. Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY (Google AI Studio) or Vertex AI project settings
```

### 2. Run Offline Verification (No API Key Required)

```bash
make lint           # ruff check + format check
make typecheck      # mypy static type analysis
make test           # pytest unit & full ADK Workflow integration tests (coverage >= 75%)
make eval           # deterministic ADK trajectory, budget-loop & guardrail evaluation suite
make security-check # credential & key hygiene scan
```

### 3. Run Interactively with ADK Web UI or FastAPI

```bash
# Option A: Official ADK Dev Web UI
adk web .

# Option B: Production FastAPI server (OpenAPI docs at http://localhost:8080/docs)
uvicorn app.server:fastapi_app --host 0.0.0.0 --port 8080 --reload

# Option C: Docker Compose with live OpenTelemetry traces in Jaeger (http://localhost:16686)
GOOGLE_API_KEY=your-key docker compose up --build
```

### 4. Example API Flow (Multi-City Plan + HITL Approval)

```bash
# 1. Inspect A2A Agent Card
curl -s http://localhost:8080/.well-known/agent-card.json | jq .

# 2. Save standing traveler preferences
curl -s -X PUT http://localhost:8080/v1/preferences/demo-user \
  -H "Content-Type: application/json" \
  -d '{"home_airport":"SFO","dietary_requirements":["vegetarian"],"avoid_red_eye":true,"hotel_style":"boutique"}' | jq .

# 3. Request a multi-city itinerary (returns status="awaiting_approval" with function_call_id)
curl -s -X POST http://localhost:8080/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"demo-user","message":"Plan a 4-night Tokyo (2 nights) and Kyoto (2 nights) trip for 2 travelers in October under $4800."}' | jq .

# 4. Approve the HITL booking pause
curl -s -X POST http://localhost:8080/v1/sessions/<SESSION_ID>/resume \
  -H "Content-Type: application/json" \
  -d '{"user_id":"demo-user","function_call_id":"<FUNCTION_CALL_ID>","approved":true,"traveler_note":"Book it!"}' | jq .

# 5. View Prometheus operational metrics
curl -s http://localhost:8080/metrics
```

### 5. Standalone MCP Server

```bash
python -m voyage_concierge.mcp_server.travel_catalog_server
```

---

## Cloud Deployment (Terraform & Agent Engine)

### Cloud Run via Terraform

```bash
cd deployment/terraform
cp terraform.tfvars.example terraform.tfvars
# Populate project_id and container_image in terraform.tfvars
terraform init
terraform plan
terraform apply
```

### Optional: Vertex AI Agent Engine

```bash
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
export AGENT_ENGINE_STAGING_BUCKET="gs://your-staging-bucket"
python deployment/deploy_agent_engine.py
```

---

## Optional Walkthrough Video Outline

If recording a short 3–5 minute demo walkthrough:
1. **Problem & Architecture (45s):** Show the Mermaid workflow diagram in `README.md` explaining parallel research fan-out, deterministic verification loop, and HITL booking approval.
2. **Code Walkthrough (90s):** Highlight `voyage_concierge/agent.py` (`Workflow`, `JoinNode`, `RequestInput`), `voyage_concierge/tools/budget.py` (deterministic verifier), and `voyage_concierge/plugins/` (`ObservabilityPlugin` & `SafetyGuardrailPlugin`).
3. **Live Demo & Traces (90s):** Run `adk web .` or `docker compose up`, plan a multi-city Tokyo & Kyoto trip, approve the HITL pause, and inspect the OpenTelemetry trace tree in Jaeger (`http://localhost:16686`) plus `/metrics`.
4. **Tests, Evals & CI/CD (45s):** Run `make test && make eval` and show `.github/workflows/ci.yml` + `deployment/terraform/main.tf`.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
