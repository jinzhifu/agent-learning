# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic policy rules, strict schemas, async audit persistence, and tools."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.observability import (
    detect_prompt_injection,
    get_secret,
    log_structured,
    redact_payload,
)

AUTO_APPROVE_THRESHOLD_USD = 100.0
DEEP_REVIEW_THRESHOLD_USD = 1000.0
DISALLOWED_CATEGORIES = frozenset({"alcohol", "gambling", "personal", "entertainment"})

_BACKGROUND_AUDIT_TASKS: set[asyncio.Task[Any]] = set()


class ExpenseData(BaseModel):
    """Structured expense claim passed between workflow nodes."""

    expense_id: str = Field(
        default="",
        description="Unique expense claim identifier.",
    )
    amount: float = Field(description="Expense amount in USD.")
    currency: str = Field(default="USD", description="ISO currency code.")
    submitter: str = Field(description="Employee email or identifier.")
    category: str = Field(description="Expense category, e.g. travel, meals, supplies.")
    merchant: str = Field(default="", description="Merchant or vendor name.")
    description: str = Field(default="", description="Purpose of the expense.")
    date: str = Field(default="", description="Date of the expense (YYYY-MM-DD).")
    receipt_attached: bool = Field(
        default=True,
        description="Whether a receipt image or PDF was attached.",
    )
    policy_flags: list[str] = Field(
        default_factory=list,
        description="Deterministic policy flags requiring manager review.",
    )


class ExpenseReviewResult(BaseModel):
    """Strict structured output produced by review_agent and deep_review_agent."""

    expense_id: str = Field(description="Expense identifier being reviewed.")
    risk_level: Literal["low", "medium", "high"] = Field(
        description="Assessed compliance risk level: low, medium, or high."
    )
    policy_flags: list[str] = Field(
        default_factory=list,
        description="Deterministic policy flags triggered for this expense.",
    )
    risk_factors: list[str] = Field(
        default_factory=list,
        description="Additional risk or anomaly signals identified during review.",
    )
    recommendation: Literal["approve", "request-more-info", "reject"] = Field(
        description="Manager recommendation: approve, request-more-info, or reject."
    )
    summary: str = Field(
        description=(
            "Concise review rationale explicitly stating the expense is paused "
            "awaiting human manager approval."
        )
    )
    paused_for_manager_approval: bool = Field(
        default=True,
        description="Must remain True — reimbursement is paused awaiting manager sign-off.",
    )


class ManagerDecision(BaseModel):
    """Strict schema validating human manager input when resuming RequestInput."""

    approved: bool | None = Field(
        default=None,
        description="Boolean approval outcome (True=approved, False=rejected).",
    )
    decision: Literal["approve", "approved", "reject", "rejected"] | None = Field(
        default=None,
        description="Explicit decision keyword ('approve' or 'reject').",
    )
    reviewer: str = Field(
        default="manager",
        description="Name or identifier of the approving/rejecting manager.",
    )
    comment: str = Field(
        default="",
        description="Optional compliance note logged to the audit trail.",
    )


class ExpenseAlertResponse(BaseModel):
    """Structured response returned by emit_expense_alert."""

    status: Literal["alert_emitted", "error"]
    submitter: str = ""
    amount: float = 0.0
    category: str = ""
    timestamp: str = ""
    error: str = ""
    recovery_hint: str = ""


def format_review_summary_markdown(
    review: ExpenseReviewResult | dict[str, Any] | str,
    expense: dict[str, Any] | None = None,
) -> str:
    """Render a structured ExpenseReviewResult as concise Markdown for human reviewers."""
    if isinstance(review, str):
        return review

    data = review.model_dump() if isinstance(review, ExpenseReviewResult) else review
    if not isinstance(data, dict):
        return str(review)

    exp = expense or {}
    expense_id = data.get("expense_id") or exp.get("expense_id") or "EXP"
    amount = float(exp.get("amount", 0.0))
    currency = exp.get("currency", "USD")
    submitter = exp.get("submitter", "unknown")
    category = exp.get("category", "other")
    risk_level = str(data.get("risk_level") or "medium").title()
    recommendation = str(data.get("recommendation") or "request-more-info")
    summary = str(data.get("summary") or "").strip()
    flags = [
        str(f)
        for f in (data.get("policy_flags") or []) + (data.get("risk_factors") or [])
        if f
    ]

    lines = [
        "### Expense Review Summary",
        "",
        f"- **Expense ID & Amount**: `{expense_id}` | ${amount:,.2f} {currency}",
        f"- **Submitter & Category**: {submitter} | {category}",
        f"- **Risk Level**: {risk_level}",
    ]
    if flags:
        lines.append("- **Policy & Risk Flags**:")
        for flag in dict.fromkeys(flags):
            lines.append(f"  - {flag}")
    lines.append(f"- **Recommendation**: **{recommendation}**")
    if summary:
        lines.extend(["", summary])
    if "paused" not in summary.lower() and "awaiting" not in summary.lower():
        lines.extend(
            [
                "",
                "*Status: This expense is currently **paused awaiting manager approval**.*",
            ]
        )
    return "\n".join(lines)


def parse_expense_payload(raw_input: str) -> tuple[ExpenseData | None, str | None]:
    """Parse a Pub/Sub trigger event or direct JSON expense payload.

    Accepts either:
    - A Pub/Sub envelope ``{"data": "<base64-or-json>", ...}`` (or ``{"data": {...}}``)
    - A direct expense JSON object ``{"amount": ..., "submitter": ..., ...}``

    Returns:
        ``(ExpenseData, None)`` on success, or ``(None, error_message)`` on failure.
    """
    text = raw_input.strip()
    if not text:
        return None, "Empty expense payload."

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return (
            None,
            "Invalid JSON payload. Expected an expense JSON object with 'amount', "
            "'submitter', and 'category' fields (or a Pub/Sub envelope with 'data').",
        )

    if not isinstance(parsed, dict):
        return None, "Expense payload must be a JSON object."

    # Unwrap Pub/Sub trigger envelope if present.
    if "data" in parsed and (
        isinstance(parsed["data"], (str, dict))
        and ("message_id" in parsed or "attributes" in parsed or "amount" not in parsed)
    ):
        raw_data = parsed["data"]
        if isinstance(raw_data, str):
            try:
                decoded = base64.b64decode(raw_data, validate=True).decode("utf-8")
                data = json.loads(decoded)
            except Exception:
                try:
                    data = json.loads(raw_data)
                except json.JSONDecodeError:
                    return (
                        None,
                        f"Failed to decode Pub/Sub 'data' field: {raw_data[:120]}",
                    )
        elif isinstance(raw_data, dict):
            data = raw_data
        else:
            return None, "Pub/Sub 'data' field must be a base64 string or JSON object."
    else:
        data = parsed

    if not isinstance(data, dict):
        return None, "Decoded expense payload must be a JSON object."

    if "amount" not in data:
        return None, "Missing required field: 'amount'."

    try:
        amount = float(data["amount"])
    except (TypeError, ValueError):
        return None, f"Invalid numeric 'amount': {data['amount']!r}."
    if not math.isfinite(amount):
        return None, f"Non-finite numeric 'amount': {data['amount']!r}."

    submitter = str(data.get("submitter") or data.get("employee_id") or "").strip()
    if not submitter:
        return None, "Missing required field: 'submitter' (or 'employee_id')."

    category = str(data.get("category") or "").strip().lower()
    if not category:
        return None, "Missing required field: 'category'."

    raw_receipt = data.get("receipt_attached", True)
    if isinstance(raw_receipt, str):
        receipt_attached = raw_receipt.strip().lower() not in ("false", "0", "no")
    else:
        receipt_attached = bool(raw_receipt)

    expense_id = str(
        data.get("expense_id") or f"EXP-{uuid.uuid4().hex[:8].upper()}"
    ).strip()

    expense = ExpenseData(
        expense_id=expense_id,
        amount=amount,
        currency=str(data.get("currency") or "USD").strip().upper(),
        submitter=submitter,
        category=category,
        merchant=str(data.get("merchant") or "").strip(),
        description=str(data.get("description") or "").strip(),
        date=str(data.get("date") or "").strip(),
        receipt_attached=receipt_attached,
    )
    return expense, None


def evaluate_expense_policy(expense: ExpenseData) -> tuple[str, list[str]]:
    """Evaluate deterministic business rules and return ``(route, policy_flags)``.

    Strategic routing tiers:
    - ``REJECT``: non-positive amounts (``<= 0``) — zero LLM calls.
    - ``AUTO_APPROVE``: compliant expenses strictly under ``$100`` — zero LLM calls.
    - ``NEEDS_REVIEW``: standard flagged expenses (``$100-$999.99`` or single policy
      flag) — routed to fast Flash tier (``review_agent``).
    - ``NEEDS_DEEP_REVIEW``: high-value (``>= $1,000``), multi-flag claims, or
      prompt-injection signals — routed to Pro tier (``deep_review_agent``).
    """
    if expense.amount <= 0:
        return "REJECT", ["Amount must be greater than $0.00."]

    flags: list[str] = []
    if expense.amount >= AUTO_APPROVE_THRESHOLD_USD:
        flags.append(
            f"Amount ${expense.amount:.2f} meets or exceeds "
            f"${AUTO_APPROVE_THRESHOLD_USD:.2f} manager review threshold."
        )
    if expense.category.lower() in DISALLOWED_CATEGORIES:
        flags.append(
            f"Category '{expense.category}' is restricted and requires manager review."
        )
    if not expense.receipt_attached:
        flags.append("Receipt is missing (receipt_attached=false).")

    injection_hits = detect_prompt_injection(
        f"{expense.description} {expense.merchant}"
    )
    if injection_hits:
        flags.append(
            "Suspicious policy-bypass wording detected in expense description "
            f"({', '.join(injection_hits)})."
        )

    if not flags:
        return "AUTO_APPROVE", []

    if (
        expense.amount >= DEEP_REVIEW_THRESHOLD_USD
        or len(flags) >= 2
        or bool(injection_hits)
    ):
        return "NEEDS_DEEP_REVIEW", flags
    return "NEEDS_REVIEW", flags


def _upload_audit_to_gcs(bucket_name: str, redacted_record: dict[str, Any]) -> str:
    """Upload a PII-redacted JSON audit record to GCS (called off event loop)."""
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    expense_id = redacted_record.get("expense_id", "unknown")
    event_type = (
        redacted_record.get("decision") or redacted_record.get("alert_type") or "log"
    )
    blob_name = f"expense-audit/{expense_id}/{event_type}-{uuid.uuid4().hex[:8]}.json"
    bucket.blob(blob_name).upload_from_string(
        json.dumps(redacted_record),
        content_type="application/json",
    )
    return f"gs://{bucket_name}/{blob_name}"


async def _background_gcs_audit_write(
    bucket_name: str, redacted_record: dict[str, Any]
) -> None:
    """Persist redacted audit JSON to GCS asynchronously without blocking caller."""
    try:
        uri = await asyncio.to_thread(
            _upload_audit_to_gcs, bucket_name, redacted_record
        )
        log_structured(
            f"Persisted redacted audit record to {uri}",
            severity="INFO",
            event_type="audit_gcs_write",
            expense_id=redacted_record.get("expense_id", "unknown"),
            audit_gcs_uri=uri,
        )
    except Exception as exc:  # pragma: no cover - best-effort cloud audit sink
        log_structured(
            f"Skipping GCS audit write to {bucket_name}: {exc}",
            severity="WARNING",
            event_type="audit_gcs_write_skipped",
            expense_id=redacted_record.get("expense_id", "unknown"),
        )


def persist_audit_record(record: dict[str, Any]) -> dict[str, Any]:
    """Emit a PII-redacted structured JSON audit log and schedule async GCS persistence.

    Uses ``log_structured`` (with automatic PII scrubbing and OpenTelemetry
    trace/span correlation) instead of raw stdout prints. When
    ``EXPENSE_AUDIT_BUCKET`` (or ``LOGS_BUCKET_NAME``) is configured and GCS
    writes are enabled, uploads are scheduled off the event loop via
    ``asyncio.to_thread`` so audit persistence never blocks the caller.
    """
    severity = str(record.get("severity") or "INFO")
    message = str(record.get("message") or "Expense audit record")
    extra_fields = {k: v for k, v in record.items() if k not in ("severity", "message")}
    redacted = log_structured(message, severity=severity, **extra_fields)

    bucket_name = os.getenv("EXPENSE_AUDIT_BUCKET") or os.getenv("LOGS_BUCKET_NAME")
    if bucket_name and os.getenv("DISABLE_GCS_AUDIT", "").lower() not in (
        "true",
        "1",
        "yes",
    ):
        gcs_payload = redact_payload(redacted)
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(
                _background_gcs_audit_write(bucket_name, gcs_payload)
            )
            _BACKGROUND_AUDIT_TASKS.add(task)
            task.add_done_callback(_BACKGROUND_AUDIT_TASKS.discard)
        except RuntimeError:
            try:
                uri = _upload_audit_to_gcs(bucket_name, gcs_payload)
                redacted["audit_gcs_uri"] = uri
            except Exception as exc:  # pragma: no cover - best-effort cloud audit sink
                log_structured(
                    f"Skipping sync GCS audit write to {bucket_name}: {exc}",
                    severity="WARNING",
                    event_type="audit_gcs_write_skipped",
                )

    return redacted


def emit_expense_alert(
    submitter: str,
    amount: float,
    category: str,
    risk_summary: str,
) -> dict[str, Any]:
    """Emit a PII-redacted structured finance alert for a high-value or flagged expense.

    Agent Runtime ingests structured JSON logs into Cloud Logging, where the
    log-based metric ``expense-review-alerts`` counts entries with
    ``alert_type == "expense_review"``.

    If any argument is invalid, returns a structured error dictionary with a
    ``recovery_hint`` so the calling LLM can correct its arguments and retry.

    Args:
        submitter: Email or employee ID of the person who submitted the expense.
        amount: Positive expense amount in USD (must be greater than 0).
        category: Non-empty expense category (e.g., travel, meals, equipment).
        risk_summary: Concise explanation (>= 8 characters) of why the expense
            requires human manager review.

    Returns:
        Structured ``ExpenseAlertResponse`` dictionary confirming alert emission
        or describing how to correct invalid arguments.
    """
    clean_submitter = (submitter or "").strip()
    clean_category = (category or "").strip().lower()
    clean_summary = (risk_summary or "").strip()

    if not clean_submitter:
        return ExpenseAlertResponse(
            status="error",
            error="Missing required 'submitter' identifier.",
            recovery_hint=(
                "Pass the employee's submitter email or ID from ExpenseData and "
                "call emit_expense_alert again."
            ),
        ).model_dump()

    if not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount <= 0:
        return ExpenseAlertResponse(
            status="error",
            error=f"Invalid 'amount' value: {amount!r}. Must be a finite number > 0.",
            recovery_hint=(
                "Pass the exact positive numeric USD amount from ExpenseData and "
                "retry emit_expense_alert."
            ),
        ).model_dump()

    if not clean_category:
        return ExpenseAlertResponse(
            status="error",
            error="Missing required 'category' value.",
            recovery_hint=(
                "Provide the expense category (e.g. 'meals', 'travel', 'software') "
                "and retry emit_expense_alert."
            ),
        ).model_dump()

    if len(clean_summary) < 8:
        return ExpenseAlertResponse(
            status="error",
            error="The 'risk_summary' is too short to guide finance reviewers.",
            recovery_hint=(
                "Provide a concise explanation (>= 8 characters) naming the specific "
                "policy threshold or risk flags, then retry emit_expense_alert."
            ),
        ).model_dump()

    webhook_configured = bool(
        get_secret(
            "expense-alert-webhook-url",
            env_fallback="EXPENSE_ALERT_WEBHOOK_URL",
        )
    )

    try:
        record = persist_audit_record(
            {
                "severity": "WARNING",
                "message": (
                    f"Expense review alert: ${amount:.2f} from {clean_submitter} — "
                    f"{clean_summary}"
                ),
                "alert_type": "expense_review",
                "submitter": clean_submitter,
                "amount": float(amount),
                "category": clean_category,
                "risk_summary": clean_summary,
                "webhook_secret_configured": webhook_configured,
            }
        )
    except Exception as exc:
        return ExpenseAlertResponse(
            status="error",
            error=f"Failed to persist finance alert: {exc}",
            recovery_hint=(
                "Note in your ExpenseReviewResult summary that finance alerting "
                "encountered a transient logging error and still pause for manager review."
            ),
        ).model_dump()

    return ExpenseAlertResponse(
        status="alert_emitted",
        submitter=redact_payload(clean_submitter),
        amount=float(amount),
        category=clean_category,
        timestamp=record["timestamp"],
    ).model_dump()
