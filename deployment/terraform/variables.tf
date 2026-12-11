variable "project_id" {
  description = "Target Google Cloud project ID for deploying Voyage Concierge."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Cloud Run and Artifact Registry."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Deployment environment label (e.g., staging, prod)."
  type        = string
  default     = "staging"
}

variable "service_name" {
  description = "Cloud Run service name."
  type        = string
  default     = "voyage-concierge-agent"
}

variable "container_image" {
  description = "Fully-qualified Artifact Registry container image URI."
  type        = string
}

variable "voyage_model" {
  description = "Gemini model ID used by the Voyage Concierge agents."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "min_instances" {
  description = "Minimum warm Cloud Run instances."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum autoscaled Cloud Run instances."
  type        = number
  default     = 5
}

variable "allow_unauthenticated" {
  description = "Whether to allow public HTTPS invocations (set false for private deployments)."
  type        = bool
  default     = false
}
