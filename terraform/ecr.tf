resource "aws_ecr_repository" "api" {
  name = "pt-ecr-${local.region_code}-${var.name_suffix}"

  # A tag always means one image, so a new image needs a new tag, and Terraform
  # sees the change and updates the function.
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

# Lambda fails if its image is deleted, so the image in use must not expire. With
# CI publishing on merges, not only before a deploy, that takes more room.
locals {
  images_kept = var.ci_publish ? 20 : 5
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last ${local.images_kept} images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = local.images_kept
      }
      action = { type = "expire" }
    }]
  })
}
