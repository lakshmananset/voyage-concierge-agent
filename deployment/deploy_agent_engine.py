"""Optional deployment helper for Vertex AI Agent Engine.

Reads all target project, region, and staging bucket values from environment
variables so no environment-specific identifiers are stored in source control.
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1").strip()
    staging_bucket = os.environ.get("AGENT_ENGINE_STAGING_BUCKET", "").strip()

    if not project or not staging_bucket:
        print(
            "ERROR: Set GOOGLE_CLOUD_PROJECT and AGENT_ENGINE_STAGING_BUCKET "
            "(e.g., gs://your-staging-bucket) before deploying to Vertex AI Agent Engine.",
            file=sys.stderr,
        )
        return 1

    import vertexai
    from vertexai import agent_engines
    from voyage_concierge.agent import app as voyage_app

    vertexai.init(project=project, location=location, staging_bucket=staging_bucket)
    remote_agent = agent_engines.create(
        agent_engine=voyage_app,
        display_name="voyage-concierge-agent",
        description="Smart multi-city travel & budget concierge built with Google ADK 2.x.",
        requirements=[
            "google-adk>=2.14.0,<3.0.0",
            "pydantic>=2.10.0,<3.0.0",
            "pydantic-settings>=2.7.0,<3.0.0",
            "opentelemetry-api>=1.30.0,<2.0.0",
            "opentelemetry-sdk>=1.30.0,<2.0.0",
        ],
    )
    print(f"Deployed Vertex AI Agent Engine resource: {remote_agent.resource_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
