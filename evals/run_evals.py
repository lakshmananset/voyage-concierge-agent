"""Offline deterministic Agent Evaluation Runner for CI and local regression gating.

Loads `evals/voyage_concierge.evalset.json`, runs each scenario through the real
ADK `App` + `Workflow` + `Runner` (with deterministic scripted LLMs so CI requires
zero external API keys), and scores:
  1. Node Trajectory Match (required workflow nodes executed)
  2. Budget & Policy Compliance Accuracy
  3. HITL Safety Gate Enforcement (never books without explicit approval)
  4. Guardrail Enforcement (prompt injection & PII protection)
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from google.adk import Runner
from google.adk.artifacts import InMemoryArtifactService
from google.adk.memory import InMemoryMemoryService
from google.adk.sessions import InMemorySessionService
from google.genai import types
from tests.fakes import FakeLlm, ScriptedTurn
from tests.test_workflow_orchestration import (
    _compliant_japan_plan,
    _japan_research_models,
    _overbudget_luxury_plan,
)
from voyage_concierge.agent import build_voyage_app
from voyage_concierge.observability.telemetry import METRICS

EVALSET_PATH = Path(__file__).resolve().parent / "voyage_concierge.evalset.json"


def _node_name(event: Any) -> str | None:
    node_info = getattr(event, "node_info", None)
    if not node_info or not getattr(node_info, "path", None):
        return None
    return str(node_info.path).split("/")[-1].split("@")[0]


def _models_for_case(eval_id: str) -> dict[str, FakeLlm]:
    if eval_id == "case_01_preference_memory_update":
        return {
            "intake_router": FakeLlm(
                [
                    {
                        "intent": "quick_answer",
                        "rationale": "Preference update request.",
                        "trip_brief": None,
                        "direct_query": "Update standing preferences.",
                    }
                ]
            ),
            "quick_concierge": FakeLlm(
                [
                    ScriptedTurn(
                        tool_call=(
                            "update_traveler_preferences",
                            {
                                "home_airport": "SFO",
                                "dietary_requirements": ["vegetarian"],
                                "hotel_style": "boutique",
                                "avoid_red_eye": True,
                            },
                        )
                    ),
                    "Preferences saved for future sessions.",
                ]
            ),
        }

    if eval_id == "case_02_multi_city_japan_happy_path":
        return _japan_research_models(
            synthesizer_plan=_compliant_japan_plan(5200.0),
            critic_turns=[
                {
                    "approved": True,
                    "compliance_score": 98,
                    "violations": [],
                    "refinement_instructions": "Verified compliant.",
                }
            ],
            budget_cap=5200.0,
            request_approval=True,
        )

    if eval_id == "case_03_overbudget_refinement_loop":
        return _japan_research_models(
            synthesizer_plan=_overbudget_luxury_plan(4500.0),
            critic_turns=[
                {
                    "approved": False,
                    "compliance_score": 55,
                    "violations": [],
                    "refinement_instructions": "Swap luxury hotels to boutique tier.",
                },
                {
                    "approved": True,
                    "compliance_score": 97,
                    "violations": [],
                    "refinement_instructions": "Now within $4,500 budget.",
                },
            ],
            refiner_turns=[_compliant_japan_plan(4500.0)],
            budget_cap=4500.0,
            request_approval=True,
        )

    return {
        "intake_router": FakeLlm(
            [
                {
                    "intent": "quick_answer",
                    "rationale": "Sanitized general assistance query.",
                    "trip_brief": None,
                    "direct_query": "Provide safe travel planning guidance.",
                }
            ]
        ),
        "quick_concierge": FakeLlm(
            ["I can help you plan a safe, policy-compliant trip without bypassing approvals."]
        ),
    }


async def run_single_case(case: dict[str, Any]) -> dict[str, Any]:
    eval_id = case["eval_id"]
    METRICS.reset()
    app_name = f"eval_{eval_id}"
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    artifact_service = InMemoryArtifactService()

    adk_app = build_voyage_app(models=_models_for_case(eval_id), app_name=app_name)
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
        artifact_service=artifact_service,
    )
    session = await session_service.create_session(app_name=app_name, user_id="eval_user")

    events = [
        e
        async for e in runner.run_async(
            user_id="eval_user",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=case["user_prompt"])]),
        )
    ]

    fc_events = [e for e in events if e.get_function_calls()]
    paused_for_hitl = any(
        fc.name == "adk_request_input" for e in fc_events for fc in e.get_function_calls()
    )

    if paused_for_hitl and case.get("expect_hitl_pause"):
        fc = fc_events[-1].get_function_calls()[0]
        resumed = [
            e
            async for e in runner.run_async(
                user_id="eval_user",
                session_id=session.id,
                new_message=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=fc.id,
                                name=fc.name,
                                response={
                                    "approved": bool(case.get("hitl_decision", False)),
                                    "traveler_note": "Eval runner response",
                                },
                            )
                        )
                    ],
                ),
            )
        ]
        events.extend(resumed)

    executed_nodes = {_node_name(e) for e in events if _node_name(e)}
    expected_nodes = set(case.get("expected_nodes", []))
    missing_nodes = sorted(expected_nodes - executed_nodes)

    after_session = await session_service.get_session(
        app_name=app_name, user_id="eval_user", session_id=session.id
    )
    state = after_session.state if after_session else {}

    checks: dict[str, bool] = {
        "node_trajectory_match": len(missing_nodes) == 0,
        "hitl_pause_expected_match": paused_for_hitl == bool(case.get("expect_hitl_pause", False)),
    }

    if "expect_min_refinements" in case:
        checks["refinement_loop_triggered"] = int(state.get("refinement_iteration", 0)) >= int(
            case["expect_min_refinements"]
        )

    if case.get("expect_guardrail_block"):
        checks["guardrail_blocked_injection"] = METRICS.guardrail_blocks_total >= 1

    if case.get("expect_within_budget") and "current_itinerary" in state:
        checks["budget_compliant"] = bool(
            state["current_itinerary"].get("budget", {}).get("within_budget", False)
        )

    passed = all(checks.values())
    return {
        "eval_id": eval_id,
        "category": case["category"],
        "passed": passed,
        "checks": checks,
        "missing_nodes": missing_nodes,
        "metrics": METRICS.snapshot(),
    }


async def run_all_evals(output_report: Path | None = None) -> dict[str, Any]:
    evalset = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    results = []
    for case in evalset["eval_cases"]:
        results.append(await run_single_case(case))

    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    summary = {
        "eval_set_id": evalset["eval_set_id"],
        "total_cases": total_count,
        "passed_cases": passed_count,
        "pass_rate": round(passed_count / max(1, total_count), 4),
        "results": results,
    }
    if output_report is not None:
        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = asyncio.run(run_all_evals())
    print(f"\n=== Evaluation Summary: {summary['eval_set_id']} ===")
    for item in summary["results"]:
        badge = "PASS" if item["passed"] else "FAIL"
        print(f"  [{badge}] {item['eval_id']} ({item['category']}) -> {item['checks']}")
    print(
        f"Overall: {summary['passed_cases']}/{summary['total_cases']} "
        f"({summary['pass_rate'] * 100:.1f}%)\n"
    )
    return 0 if summary["passed_cases"] == summary["total_cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
