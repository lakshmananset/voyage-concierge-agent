output "service_url" {
  description = "Deployed Cloud Run service HTTPS URL."
  value       = google_cloud_run_v2_service.voyage_service.uri
}

output "agent_card_url" {
  description = "A2A AgentCard discovery URL."
  value       = "${google_cloud_run_v2_service.voyage_service.uri}/.well-known/agent-card.json"
}

output "runtime_service_account" {
  description = "Least-privilege runtime service account email."
  value       = google_service_account.runtime_sa.email
}

output "artifact_registry_repository" {
  description = "Artifact Registry repository name."
  value       = google_artifact_registry_repository.agent_repo.name
}
