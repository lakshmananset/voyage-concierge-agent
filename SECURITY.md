# Security Policy

## Scope & Synthetic Data Guarantee

Voyage Concierge Agent is a strictly synthetic demonstration project:
- All flights, hotels, dining recommendations, weather profiles, and confirmation codes (`VOY-*`) are generated locally from deterministic synthetic fixtures.
- No real payments, external booking systems, or personal traveler data are processed.
- All cloud project IDs, API keys, and service URLs are externalized via environment variables (`.env` is gitignored).

## Built-in Defense-in-Depth Controls

- **PII & Secret Redaction:** `voyage_concierge/observability/telemetry.py` scrubs payment card numbers, SSNs, emails, Bearer tokens, and API key patterns before structured JSON log emission.
- **Prompt Injection & Tool Circuit Breakers:** `SafetyGuardrailPlugin` screens incoming user turns, caps per-invocation tool invocations (`MAX_TOOL_CALLS_PER_TURN`), and blocks reservation execution unless explicit Human-in-the-Loop approval is recorded in session state.
- **Least-Privilege Infrastructure:** The Dockerfile runs as non-root `appuser`, Terraform binds minimal IAM roles to a dedicated Cloud Run service account, and CD authenticates via keyless Workload Identity Federation (WIF).

## Reporting a Vulnerability

Please open a private security advisory in GitHub Security if you discover a vulnerability in this repository.
