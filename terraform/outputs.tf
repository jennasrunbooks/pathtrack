output "ecr_repository_url" {
  description = "Where `make ecr-push` pushes. Sensitive because it contains the account ID."
  value       = aws_ecr_repository.api.repository_url
  sensitive   = true
}

output "function_url" {
  description = "Public URL of the API; null until the function exists."
  value       = one(aws_lambda_function_url.api[*].function_url)
}
