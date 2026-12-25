# `make tf-plan` sets these from .env and the command line, as TF_VAR_*.

variable "region" {
  description = "AWS region. us-east-1, because CloudFront needs its certificate there."
  type        = string
  default     = "us-east-1"
}

variable "aws_profile" {
  description = "AWS CLI profile of the PathTrack account."
  type        = string
  default     = "pathtrack"
}

variable "name_suffix" {
  description = "Suffix that makes resource names unique (NAME_SUFFIX in .env)."
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9]{4,8}$", var.name_suffix))
    error_message = "name_suffix must be 4 to 8 lowercase letters or digits."
  }
}

variable "image_tag" {
  description = "ECR tag of the image to run. The Lambda resources exist only when it's set: null after a deploy plans to destroy them."
  type        = string
  default     = null

  validation {
    condition     = var.image_tag == null || can(regex("^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$", var.image_tag))
    error_message = "image_tag must be null or a valid image tag."
  }
}

variable "lambda_architecture" {
  description = "Lambda CPU architecture. It must match the platform the image was built for."
  type        = string
  default     = "arm64"

  validation {
    condition     = contains(["arm64", "x86_64"], var.lambda_architecture)
    error_message = "lambda_architecture must be arm64 or x86_64."
  }
}

variable "lambda_memory_mb" {
  description = "Lambda memory, MB. CPU scales with it."
  type        = number
  default     = 512
}

variable "reserved_concurrency" {
  description = "Most copies of the function that can run at once, which caps cost. -1 reserves nothing, for accounts whose concurrency limit is too low to allow a reservation."
  type        = number
  default     = 5
  nullable    = false

  validation {
    condition     = var.reserved_concurrency >= -1 && floor(var.reserved_concurrency) == var.reserved_concurrency
    error_message = "reserved_concurrency must be -1 (no reservation) or a whole number from 0 up."
  }
}

variable "custom_domain" {
  description = "Domain to serve the API at through CloudFront, such as api.example.com. Null: no certificate or distribution, only the Function URL."
  type        = string
  default     = null

  validation {
    condition     = var.custom_domain == null || can(regex("^([a-z0-9]([a-z0-9-]*[a-z0-9])?\\.)+[a-z]{2,}$", var.custom_domain))
    error_message = "custom_domain must be null or a lowercase domain name, without https:// or a trailing dot."
  }
}

variable "certificate_issued" {
  description = "Set to true once ACM shows the custom domain's certificate as Issued: it adds the CloudFront distribution."
  type        = bool
  default     = false
  nullable    = false
}

variable "ci_publish" {
  description = "Let GitHub Actions on main push images to ECR: adds the GitHub OIDC provider and a push-only role, and keeps 20 images instead of 5."
  type        = bool
  default     = false
  nullable    = false

  validation {
    condition     = !var.ci_publish || (var.github_owner_id != null && var.github_repo_id != null)
    error_message = "ci_publish needs github_owner_id and github_repo_id."
  }
}

variable "github_owner_id" {
  description = "Numeric GitHub ID of the repository's owner, for the CI role's trust policy."
  type        = string
  default     = null

  validation {
    condition     = var.github_owner_id == null || can(regex("^[0-9]+$", var.github_owner_id))
    error_message = "github_owner_id must be null or digits only."
  }
}

variable "github_repo_id" {
  description = "Numeric GitHub ID of the repository, for the CI role's trust policy."
  type        = string
  default     = null

  validation {
    condition     = var.github_repo_id == null || can(regex("^[0-9]+$", var.github_repo_id))
    error_message = "github_repo_id must be null or digits only."
  }
}
