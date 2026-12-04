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
# Standalone Manager Approval Dashboard (submission_frontend) on Cloud Run v2
# with Vertex AI permissions to query & resume Agent Runtime HITL sessions.
# ---------------------------------------------------------------------------

variable "dashboard_image" {
  description = "Container image URI for the expense-manager-dashboard Cloud Run service."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

resource "google_project_iam_member" "dashboard_aiplatform_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${data.google_project.project.number}-compute@developer.gserviceaccount.com"

  depends_on = [resource.google_project_service.services]
}

resource "google_cloud_run_v2_service" "manager_dashboard" {
  name                = "expense-manager-dashboard"
  location            = var.region
  project             = var.project_id
  deletion_protection = false

  template {
    service_account = "${data.google_project.project.number}-compute@developer.gserviceaccount.com"

    containers {
      image = var.dashboard_image

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "AGENT_RUNTIME_ID"
        value = google_vertex_ai_reasoning_engine.app.name
      }

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }
    }
  }

  lifecycle {
    ignore_changes = [
      template[0].containers[0].image,
      invoker_iam_disabled,
    ]
  }

  depends_on = [
    resource.google_project_service.services,
    google_project_iam_member.dashboard_aiplatform_user,
  ]
}

output "manager_dashboard_url" {
  description = "Cloud Run URL for the Manager Approval Dashboard."
  value       = google_cloud_run_v2_service.manager_dashboard.uri
}
