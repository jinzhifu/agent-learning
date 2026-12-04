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
# Pub/Sub topic, dead-letter topic, authenticated push subscription targeting
# Agent Runtime's :streamQuery REST API with payload unwrapping (no_wrapper),
# and Cloud Logging alert metric synchronized with the live GCP pipeline.
# ---------------------------------------------------------------------------

locals {
  agent_runtime_stream_endpoint = "https://${var.region}-aiplatform.googleapis.com/v1/${google_vertex_ai_reasoning_engine.app.name}:streamQuery"
}

resource "google_pubsub_topic" "expense_reports" {
  name    = "expense-reports"
  project = var.project_id

  depends_on = [resource.google_project_service.services]
}

resource "google_pubsub_topic" "expense_dead_letter" {
  name    = "expense-reports-dlq"
  project = var.project_id

  depends_on = [resource.google_project_service.services]
}

resource "google_pubsub_subscription" "expense_dead_letter_sub" {
  name    = "expense-reports-dlq-sub"
  project = var.project_id
  topic   = google_pubsub_topic.expense_dead_letter.id

  depends_on = [google_pubsub_topic.expense_dead_letter]
}

resource "google_service_account" "pubsub_invoker" {
  account_id   = "pubsub-invoker"
  display_name = "Pub/Sub Agent Runtime Invoker"
  project      = var.project_id

  depends_on = [resource.google_project_service.services]
}

resource "google_project_iam_member" "pubsub_invoker_vertex" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.pubsub_invoker.email}"

  depends_on = [resource.google_project_service.services]
}

resource "google_project_service_identity" "pubsub_sa" {
  provider = google-beta
  project  = var.project_id
  service  = "pubsub.googleapis.com"

  depends_on = [resource.google_project_service.services]
}

resource "google_service_account_iam_member" "pubsub_token_creator" {
  service_account_id = google_service_account.pubsub_invoker.name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = "serviceAccount:${google_project_service_identity.pubsub_sa.email}"
}

resource "google_pubsub_topic_iam_member" "dead_letter_publisher" {
  project = var.project_id
  topic   = google_pubsub_topic.expense_dead_letter.name
  role    = "roles/pubsub.publisher"
  member  = "serviceAccount:${google_project_service_identity.pubsub_sa.email}"
}

resource "google_pubsub_subscription" "expense_push" {
  name    = "expense-reports-push"
  project = var.project_id
  topic   = google_pubsub_topic.expense_reports.id

  push_config {
    push_endpoint = local.agent_runtime_stream_endpoint

    no_wrapper {
      write_metadata = false
    }

    oidc_token {
      service_account_email = google_service_account.pubsub_invoker.email
    }
  }

  ack_deadline_seconds = 600

  retry_policy {
    minimum_backoff = "10s"
    maximum_backoff = "600s"
  }

  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.expense_dead_letter.id
    max_delivery_attempts = 5
  }

  depends_on = [
    google_project_iam_member.pubsub_invoker_vertex,
    google_service_account_iam_member.pubsub_token_creator,
    google_pubsub_topic_iam_member.dead_letter_publisher,
  ]
}

resource "google_pubsub_subscription_iam_member" "dead_letter_subscriber" {
  project      = var.project_id
  subscription = google_pubsub_subscription.expense_push.name
  role         = "roles/pubsub.subscriber"
  member       = "serviceAccount:${google_project_service_identity.pubsub_sa.email}"
}

resource "google_logging_metric" "expense_reviews" {
  name    = "expense-review-alerts"
  project = var.project_id

  description = "Counts expense review alerts emitted by the ambient expense agent."

  filter = <<-EOT
    resource.type="aiplatform.googleapis.com/ReasoningEngine"
    jsonPayload.alert_type="expense_review"
  EOT

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
  }

  depends_on = [resource.google_project_service.services]
}

output "expense_reports_topic" {
  description = "Pub/Sub topic receiving incoming expense report events."
  value       = google_pubsub_topic.expense_reports.name
}

output "expense_dead_letter_topic" {
  description = "Dead-letter Pub/Sub topic for failed expense deliveries."
  value       = google_pubsub_topic.expense_dead_letter.name
}

output "expense_push_subscription" {
  description = "Authenticated Pub/Sub push subscription targeting Agent Runtime :streamQuery."
  value       = google_pubsub_subscription.expense_push.name
}
