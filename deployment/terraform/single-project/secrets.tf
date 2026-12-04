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

# ---------------------------------------------------------------------------
# Google Cloud Secret Manager resources & least-privilege accessor bindings
# for the Agent Runtime identity and Manager Dashboard service account.
# ---------------------------------------------------------------------------

resource "google_secret_manager_secret" "expense_alert_webhook" {
  secret_id = "expense-alert-webhook-url"
  project   = var.project_id

  replication {
    auto {}
  }

  depends_on = [resource.google_project_service.services]
}

resource "google_secret_manager_secret" "dashboard_auth_secret" {
  secret_id = "dashboard-auth-secret"
  project   = var.project_id

  replication {
    auto {}
  }

  depends_on = [resource.google_project_service.services]
}

resource "google_secret_manager_secret_iam_member" "agent_webhook_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.expense_alert_webhook.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "principal://${google_vertex_ai_reasoning_engine.app.spec[0].effective_identity}"
}

resource "google_secret_manager_secret_iam_member" "dashboard_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.dashboard_auth_secret.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${data.google_project.project.number}-compute@developer.gserviceaccount.com"
}
