"""Standalone Manager Approval Dashboard for Ambient Expense Agent Runtime."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import vertexai
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from google.adk.sessions import VertexAiSessionService
from opentelemetry import propagate, trace
from pydantic import BaseModel, Field
from vertexai import agent_engines

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger("manager_dashboard")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"

# Strictly fixed user_id for Agent Runtime resume calls to prevent session ownership mismatches.
RESUME_USER_ID = "default-user"
REQUEST_INPUT_FN_NAME = "adk_request_input"
RESOURCE_NAME_RE = re.compile(
    r"^projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/reasoningEngines/(?P<engine_id>[^/]+)$"
)


class RuntimeConfig(BaseModel):
    """Resolved GCP and Agent Runtime coordinates from environment variables."""

    project_id: str
    location: str
    agent_engine_id: str
    agent_resource_name: str


class ActionRequest(BaseModel):
    """Manager approval or rejection payload for resuming a paused session."""

    interrupt_id: str = Field(..., min_length=1)
    approved: bool
    reviewer: str = Field(default="Manager", max_length=120)
    comment: str = Field(default="", max_length=1000)


def load_runtime_config() -> RuntimeConfig:
    """Resolve GCP project, region, and Agent Runtime resource identifiers from env vars."""
    raw_runtime_id = (
        os.getenv("AGENT_RUNTIME_ID")
        or os.getenv("REMOTE_AGENT_RUNTIME_ID")
        or os.getenv("AGENT_ENGINE_ID")
        or ""
    ).strip()
    env_project = (
        os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GCP_PROJECT")
        or os.getenv("PROJECT_ID")
        or ""
    ).strip()

    match = RESOURCE_NAME_RE.match(raw_runtime_id)
    if match:
        parsed_project = match.group("project")
        location = match.group("location")
        agent_engine_id = match.group("engine_id")
        project_id = env_project or parsed_project
        agent_resource_name = raw_runtime_id
    else:
        project_id = env_project
        # Prefer explicit regional env vars; ignore "global" since Agent Runtime is regional.
        candidate_location = (
            os.getenv("AGENT_RUNTIME_LOCATION")
            or os.getenv("VERTEX_LOCATION")
            or os.getenv("GCP_REGION")
            or os.getenv("GOOGLE_CLOUD_REGION")
            or os.getenv("LOCATION")
            or os.getenv("GOOGLE_CLOUD_LOCATION")
            or ""
        ).strip()
        location = (
            candidate_location
            if candidate_location and candidate_location.lower() != "global"
            else "us-east1"
        )
        agent_engine_id = raw_runtime_id
        agent_resource_name = (
            f"projects/{project_id}/locations/{location}/reasoningEngines/{agent_engine_id}"
            if project_id and agent_engine_id
            else ""
        )

    if not project_id or not agent_engine_id:
        raise RuntimeError(
            "Missing required environment variables: set GOOGLE_CLOUD_PROJECT "
            "(or GCP_PROJECT) and AGENT_RUNTIME_ID."
        )

    return RuntimeConfig(
        project_id=project_id,
        location=location,
        agent_engine_id=agent_engine_id,
        agent_resource_name=agent_resource_name,
    )


_config: RuntimeConfig | None = None
_session_service: VertexAiSessionService | None = None
_remote_agent: Any | None = None


def get_config() -> RuntimeConfig:
    global _config
    if _config is None:
        _config = load_runtime_config()
    return _config


def get_session_service() -> VertexAiSessionService:
    global _session_service
    if _session_service is None:
        cfg = get_config()
        _session_service = VertexAiSessionService(
            project=cfg.project_id,
            location=cfg.location,
            agent_engine_id=cfg.agent_engine_id,
        )
    return _session_service


def get_remote_agent() -> Any:
    global _remote_agent
    if _remote_agent is None:
        cfg = get_config()
        vertexai.init(project=cfg.project_id, location=cfg.location)
        _remote_agent = agent_engines.get(cfg.agent_resource_name)
    return _remote_agent


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        cfg = get_config()
        logger.info(
            "Manager Dashboard configured for project=%s location=%s engine=%s",
            cfg.project_id,
            cfg.location,
            cfg.agent_engine_id,
        )
    except RuntimeError as exc:
        logger.warning("Startup configuration incomplete: %s", exc)
    yield


app = FastAPI(
    title="Ambient Expense Manager Dashboard",
    description="Human-in-the-loop approval console for the deployed ADK expense workflow.",
    version="0.1.0",
    lifespan=lifespan,
)

_tracer = trace.get_tracer("expense_manager_dashboard")


@app.middleware("http")
async def propagate_trace_context(request: Request, call_next):
    """Extract incoming W3C traceparent headers and wrap requests in an OTel span."""
    parent_ctx = propagate.extract(dict(request.headers))
    with _tracer.start_as_current_span(
        f"dashboard.{request.method} {request.url.path}", context=parent_ctx
    ) as span:
        response = await call_next(request)
        span.set_attribute("http.status_code", response.status_code)
        carrier: dict[str, str] = {}
        propagate.inject(carrier)
        if "traceparent" in carrier:
            response.headers["traceparent"] = carrier["traceparent"]
        return response


def _verify_optional_dashboard_auth(authorization: str | None) -> None:
    """Enforce Secret Manager / env bearer auth when REQUIRE_DASHBOARD_AUTH=true."""
    if os.getenv("REQUIRE_DASHBOARD_AUTH", "").lower() not in ("true", "1", "yes"):
        return
    expected = os.getenv("DASHBOARD_AUTH_SECRET", "").strip()
    if not expected:
        project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        if project_id:
            try:
                from google.cloud import secretmanager

                sm = secretmanager.SecretManagerServiceClient()
                res = sm.access_secret_version(
                    request={
                        "name": f"projects/{project_id}/secrets/dashboard-auth-secret/versions/latest"
                    }
                )
                expected = res.payload.data.decode("utf-8").strip()
            except Exception as exc:
                logger.warning("Failed to load dashboard-auth-secret: %s", exc)
    if not expected or authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized manager action.")


def _extract_risk_level(
    review_summary: str,
    policy_flags: list[str],
    review_result: dict[str, Any] | None = None,
) -> str:
    """Resolve risk badge level from typed review_result first, else Markdown/flags."""
    if isinstance(review_result, dict):
        typed_risk = str(review_result.get("risk_level") or "").strip().lower()
        if typed_risk in ("low", "medium", "high"):
            return typed_risk
    if review_summary:
        match = re.search(
            r"risk\s*level[^a-zA-Z0-9]*(low[\s\-\u2013\u2014]*medium|medium[\s\-\u2013\u2014]*high|high|medium|low)",
            review_summary,
            flags=re.IGNORECASE,
        )
        if match:
            raw = match.group(1).lower()
            if "high" in raw:
                return "high"
            if "medium" in raw:
                return "medium"
            return "low"
    if len(policy_flags) >= 2:
        return "high"
    return "medium"


def _find_unresolved_interrupts(session: Any) -> list[dict[str, Any]]:
    """Scan a session's chronological event stream for unresolved adk_request_input calls."""
    open_calls: dict[str, dict[str, Any]] = {}

    for event in session.events or []:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc and fc.name == REQUEST_INPUT_FN_NAME:
                args = dict(fc.args or {})
                interrupt_id = (
                    fc.id or args.get("interruptId") or args.get("interrupt_id") or ""
                )
                if not interrupt_id:
                    continue
                payload = args.get("payload")
                if not isinstance(payload, dict):
                    payload = {}
                state_expense = (session.state or {}).get("expense_data")
                merged_payload: dict[str, Any] = {}
                if isinstance(state_expense, dict):
                    merged_payload.update(state_expense)
                merged_payload.update(payload)

                policy_flags = merged_payload.get("policy_flags")
                if not isinstance(policy_flags, list):
                    policy_flags = (session.state or {}).get("policy_flags") or []
                review_summary = str(merged_payload.get("review_summary") or "").strip()

                open_calls[interrupt_id] = {
                    "session_id": session.id,
                    "user_id": session.user_id,
                    "interrupt_id": interrupt_id,
                    "message": str(args.get("message") or ""),
                    "last_update_time": getattr(session, "last_update_time", None),
                    "event_timestamp": getattr(event, "timestamp", None),
                    "payload": merged_payload,
                    "expense_id": str(merged_payload.get("expense_id") or interrupt_id),
                    "amount": float(merged_payload.get("amount") or 0.0),
                    "currency": str(merged_payload.get("currency") or "USD"),
                    "submitter": str(merged_payload.get("submitter") or "unknown"),
                    "category": str(merged_payload.get("category") or "other"),
                    "merchant": str(merged_payload.get("merchant") or ""),
                    "description": str(merged_payload.get("description") or ""),
                    "date": str(merged_payload.get("date") or ""),
                    "receipt_attached": bool(
                        merged_payload.get("receipt_attached", True)
                    ),
                    "policy_flags": [str(f) for f in policy_flags],
                    "review_summary": review_summary,
                    "review_result": merged_payload.get("review_result"),
                    "risk_level": _extract_risk_level(
                        review_summary,
                        policy_flags,
                        merged_payload.get("review_result"),
                    ),
                }

            fr = getattr(part, "function_response", None)
            if fr and fr.name == REQUEST_INPUT_FN_NAME and fr.id:
                open_calls.pop(fr.id, None)

    return list(open_calls.values())


def _extract_compliance_review(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract the final compliance review text and structured output from streamed events."""
    text_chunks: list[str] = []
    final_output: dict[str, Any] = {}

    for event in events:
        if not isinstance(event, dict):
            continue
        output = event.get("output")
        if isinstance(output, dict) and output:
            final_output = output

        content = event.get("content")
        if isinstance(content, dict):
            for part in content.get("parts") or []:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        text_chunks.append(text.strip())

    review_text = (
        "\n\n".join(text_chunks)
        or str(final_output.get("message") or "").strip()
        or "Agent resumed the workflow and recorded your compliance decision."
    )
    return {
        "final_review": review_text,
        "output": final_output,
    }


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    """Serve the interactive glassmorphism Manager Dashboard."""
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(
            status_code=500, detail="Dashboard UI file index.html not found."
        )
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Return service health and configured Agent Runtime metadata."""
    try:
        cfg = get_config()
        return {
            "status": "ok",
            "project_id": cfg.project_id,
            "location": cfg.location,
            "agent_engine_id": cfg.agent_engine_id,
            "agent_resource_name": cfg.agent_resource_name,
        }
    except RuntimeError as exc:
        return {"status": "misconfigured", "detail": str(exc)}


@app.get("/api/pending")
async def list_pending_approvals() -> dict[str, Any]:
    """List all unresolved adk_request_input expense approvals across Vertex AI sessions."""
    try:
        cfg = get_config()
        session_service = get_session_service()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        listed = await session_service.list_sessions(app_name=cfg.agent_engine_id)
    except Exception as exc:
        logger.exception("Failed to list Agent Runtime sessions")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to list sessions from VertexAiSessionService: {exc}",
        ) from exc

    semaphore = asyncio.Semaphore(10)

    async def fetch_session_pending(session_summary: Any) -> list[dict[str, Any]]:
        async with semaphore:
            try:
                full_session = await session_service.get_session(
                    app_name=cfg.agent_engine_id,
                    user_id=session_summary.user_id,
                    session_id=session_summary.id,
                )
            except Exception as exc:
                logger.warning(
                    "Skipping session %s (user=%s): %s",
                    session_summary.id,
                    session_summary.user_id,
                    exc,
                )
                return []
            if full_session is None:
                return []
            return _find_unresolved_interrupts(full_session)

    per_session_results = await asyncio.gather(
        *(fetch_session_pending(s) for s in listed.sessions)
    )
    pending_items = [item for batch in per_session_results for item in batch]
    pending_items.sort(
        key=lambda item: float(
            item.get("last_update_time") or item.get("event_timestamp") or 0.0
        ),
        reverse=True,
    )

    total_amount = round(sum(item["amount"] for item in pending_items), 2)
    return {
        "pending": pending_items,
        "count": len(pending_items),
        "total_amount": total_amount,
        "sessions_scanned": len(listed.sessions),
        "project_id": cfg.project_id,
        "location": cfg.location,
        "agent_engine_id": cfg.agent_engine_id,
    }


@app.post("/api/action/{session_id}")
async def submit_manager_action(
    session_id: str,
    action: ActionRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Resume a paused Agent Runtime session with the manager's approval or rejection."""
    _verify_optional_dashboard_auth(authorization)
    try:
        remote_agent = get_remote_agent()
    except Exception as exc:
        logger.exception("Failed to initialize Agent Runtime client")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Pass the Content dict directly as `message` (avoids duplicate `new_message` kwarg errors
    # on AdkApp.async_stream_query) and pin `user_id` strictly to "default-user".
    resume_payload: dict[str, Any] = {
        "role": "user",
        "parts": [
            {
                "function_response": {
                    "id": action.interrupt_id,
                    "name": REQUEST_INPUT_FN_NAME,
                    "response": {
                        "approved": action.approved,
                        "decision": "approve" if action.approved else "reject",
                        "reviewer": action.reviewer.strip() or "Manager",
                        "comment": action.comment.strip(),
                    },
                }
            }
        ],
    }

    streamed_events: list[dict[str, Any]] = []
    try:
        async for event in remote_agent.async_stream_query(
            user_id=RESUME_USER_ID,
            session_id=session_id,
            message=resume_payload,
        ):
            streamed_events.append(event)
    except Exception as exc:
        logger.exception(
            "Failed to resume session %s (interrupt=%s)",
            session_id,
            action.interrupt_id,
        )
        raise HTTPException(
            status_code=502,
            detail=f"Agent Runtime resume failed for session {session_id}: {exc}",
        ) from exc

    extracted = _extract_compliance_review(streamed_events)
    output = extracted["output"]

    return {
        "session_id": session_id,
        "interrupt_id": action.interrupt_id,
        "user_id": RESUME_USER_ID,
        "approved": action.approved,
        "status": output.get("status")
        or ("approved" if action.approved else "rejected"),
        "approval_type": output.get("approval_type") or "human_reviewed",
        "expense_id": output.get("expense_id") or "",
        "reviewer": output.get("reviewer") or action.reviewer,
        "comment": output.get("comment") or action.comment,
        "audit_timestamp": output.get("audit_timestamp") or "",
        "final_review": extracted["final_review"],
        "event_count": len(streamed_events),
        "events": streamed_events,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        reload=False,
    )
