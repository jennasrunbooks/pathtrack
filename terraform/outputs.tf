output "ecr_repository_url" {
  description = "Where `make ecr-push` pushes. Sensitive because it contains the account ID."
  value       = aws_ecr_repository.api.repository_url
  sensitive   = true
}

output "function_url" {
  description = "Public URL of the API; null until the function exists."
  value       = one(aws_lambda_function_url.api[*].function_url)
}

output "certificate_validation_cname" {
  description = "CNAME to add at the DNS provider so that ACM issues the certificate; null without a custom domain."
  value = one([
    for option in flatten([for cert in aws_acm_certificate.site : tolist(cert.domain_validation_options)]) : {
      name  = option.resource_record_name
      value = option.resource_record_value
    }
  ])
}

output "cloudfront_domain" {
  description = "Where the custom domain's CNAME points (*.cloudfront.net); null until the distribution exists."
  value       = one(aws_cloudfront_distribution.site[*].domain_name)
}

output "ci_publish_role_arn" {
  description = "Role that CI assumes, for the AWS_ECR_ROLE_ARN secret; null unless ci_publish is true. Sensitive because it contains the account ID."
  value       = one(aws_iam_role.ci_publish[*].arn)
  sensitive   = true
}

output "ci_publish_repository" {
  description = "ECR repository name, for the ECR_REPOSITORY secret; null unless ci_publish is true."
  value       = var.ci_publish ? aws_ecr_repository.api.name : null
}
