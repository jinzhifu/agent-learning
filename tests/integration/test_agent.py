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

"""Integration tests exercising the ambient expense App via ADK Runner."""

from __future__ import annotations

import json

import pytest
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import app as adk_app


def test_agent_stream_auto_approve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify streaming Runner executes the App + governance plugin for < $100 claims."""
    monkeypatch.setenv("DISABLE_GCS_AUDIT", "true")
    monkeypatch.setenv("DISABLE_ASYNC_MEMORY", "true")

    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    session = session_service.create_session_sync(
        user_id="default-user", app_name=adk_app.name
    )
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
    )

    payload = json.dumps(
        {
            "expense_id": "EXP-INT-42",
            "amount": 42.50,
            "submitter": "bob@company.com",
            "category": "meals",
            "merchant": "Sweetgreen",
            "description": "Team working lunch",
            "date": "2026-12-04",
            "receipt_attached": True,
        }
    )
    message = types.Content(role="user", parts=[types.Part.from_text(text=payload)])

    events = list(
        runner.run(
            new_message=message,
            user_id="default-user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )
    assert len(events) > 0, "Expected at least one streamed event"

    texts = [
        part.text
        for event in events
        if event.content and event.content.parts
        for part in event.content.parts
        if part.text
    ]
    assert any("automatically approved" in t.lower() for t in texts)


def test_agent_stream_rejects_malformed_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-JSON input deterministically routes to reject_invalid."""
    monkeypatch.setenv("DISABLE_GCS_AUDIT", "true")
    monkeypatch.setenv("DISABLE_ASYNC_MEMORY", "true")

    session_service = InMemorySessionService()
    session = session_service.create_session_sync(
        user_id="default-user", app_name=adk_app.name
    )
    runner = Runner(app=adk_app, session_service=session_service)

    message = types.Content(
        role="user", parts=[types.Part.from_text(text="not-valid-expense-json")]
    )
    events = list(
        runner.run(
            new_message=message,
            user_id="default-user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )
    texts = [
        part.text
        for event in events
        if event.content and event.content.parts
        for part in event.content.parts
        if part.text
    ]
    assert any("rejected" in t.lower() for t in texts)
