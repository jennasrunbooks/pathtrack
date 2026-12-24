# The bucket (pt-tfstate-<suffix>) and region come from .env through `make tf-init`.
# use_lockfile: S3-native locking, so there's no DynamoDB table.
terraform {
  backend "s3" {
    key          = "pathtrack/terraform.tfstate"
    use_lockfile = true
    encrypt      = true
  }
}
