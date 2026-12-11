locals {
  full_service_name = "${var.service_name}-${var.environment}"
  labels = {
    app         = "voyage-concierge"
    environment = var.environment
    managed_by  = "terraform"
  }
}

resource "google_project_service" "required_apis" {
  for_each = toset([
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "aiplatform.googleapis.com",
    "cloudtrace.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com",
  ])

  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "agent_repo" {
  location      = var.region
  repository_id = "${var.service_name}-containers"
  description   = "Container images for Voyage Concierge Agent"
  format        = "DOCKER"
  labels        = local.labels

  depends_on = [google_project_service.required_apis]
}

resource "google_service_account" "runtime_sa" {
  account_id   = "${var.service_name}-${var.environment}"
  display_name = "Voyage Concierge Runtime Service Account (${var.environment})"
}

# Least-privilege IAM roles for Vertex AI, Cloud Trace, Cloud Logging, and Metrics
resource "google_project_iam_member" "runtime_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
  ])

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_secret_manager_secret" "api_key_secret" {
  secret_id = "${local.full_service_name}-google-api-key"
  labels    = local.labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.required_apis]
}

resource "google_secret_manager_secret_iam_member" "runtime_secret_access" {
  secret_id = google_secret_manager_secret.api_key_secret.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_cloud_run_v2_service" "voyage_service" {
  name     = local.full_service_name
  location = var.region
  labels   = local.labels
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.runtime_sa.email

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "1Gi"
        }
        cpu_idle = true
      }

      env {
        name  = "GOOGLE_GENAI_USE_ENTERPRISE"
        value = "TRUE"
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "VOYAGE_MODEL"
        value = var.voyage_model
      }

      env {
        name  = "OTEL_ENABLED"
        value = "true"
      }

      env {
        name  = "OTEL_SERVICE_NAME"
        value = local.full_service_name
      }

      env {
        name  = "LOG_JSON"
        value = "true"
      }

      startup_probe {
        http_get {
          path = "/healthz"
        }
        initial_delay_seconds = 5
        period_seconds        = 10
        failure_threshold     = 3
      }

      liveness_probe {
        http_get {
          path = "/healthz"
        }
        period_seconds    = 30
        failure_threshold = 3
      }
    }
  }

  depends_on = [
    google_project_service.required_apis,
    google_project_iam_member.runtime_roles,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  count    = var.allow_unauthenticated ? 1 : 0
  name     = google_cloud_run_v2_service.voyage_service.name
  location = google_cloud_run_v2_service.voyage_service.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# Cloud Monitoring alert for elevated 5xx error rates
resource "google_monitoring_alert_policy" "high_5xx_alert" {
  display_name = "${local.full_service_name} — High 5xx Error Rate"
  combiner     = "OR"
  enabled      = true

  conditions {
    display_name = "Cloud Run 5xx request count > 5 over 5 minutes"
    condition_threshold {
      filter          = "resource.type = \"cloud_run_revision\" AND resource.labels.service_name = \"${local.full_service_name}\" AND metric.type = \"run.googleapis.com/request_count\" AND metric.labels.response_code_class = \"5xx\""
      duration        = "300s"
      comparison      = "COMPARISON_GT"
      threshold_value = 5

      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_SUM"
      }
    }
  }

  depends_on = [google_cloud_run_v2_service.voyage_service]
}
