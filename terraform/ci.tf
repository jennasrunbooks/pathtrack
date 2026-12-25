# Lets the publish-image workflow push images to ECR with short-lived credentials.
# Nothing here exists unless ci_publish is true (README.md, "Publish from CI").
# CI can only push: the maintainer still deploys, with IMAGE_TAG.

locals {
  github_oidc_host = "token.actions.githubusercontent.com"

  # The repository was created after July 15, 2026, so GitHub puts the owner and
  # repository IDs in the subject. A re-created repository can't match.
  # https://docs.github.com/en/actions/reference/security/oidc
  github_main_subject = var.ci_publish ? "repo:jennasrunbooks@${var.github_owner_id}/pathtrack@${var.github_repo_id}:ref:refs/heads/main" : null
}

# An AWS account can have only one provider per URL. No thumbprint: AWS checks the
# certificate against its own trusted CAs.
resource "aws_iam_openid_connect_provider" "github" {
  count = var.ci_publish ? 1 : 0

  url            = "https://${local.github_oidc_host}"
  client_id_list = ["sts.amazonaws.com"]
}

# Exact matches only: a pull request, another branch or another repository has a
# different subject and is refused.
data "aws_iam_policy_document" "assume_ci_publish" {
  count = var.ci_publish ? 1 : 0

  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github[0].arn]
    }

    condition {
      test     = "StringEquals"
      variable = "${local.github_oidc_host}:aud"
      values   = ["sts.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "${local.github_oidc_host}:sub"
      values   = [local.github_main_subject]
    }
  }
}

# AWS's documented policy for pushing to one repository:
# https://docs.aws.amazon.com/AmazonECR/latest/userguide/image-push-iam.html
data "aws_iam_policy_document" "ci_publish" {
  count = var.ci_publish ? 1 : 0

  # This action doesn't support a narrower resource.
  statement {
    sid       = "LogIn"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  # BatchGetImage reads manifests; the workflow also uses it to look for a tag.
  statement {
    sid = "PushToOneRepository"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [aws_ecr_repository.api.arn]
  }
}

resource "aws_iam_role" "ci_publish" {
  count = var.ci_publish ? 1 : 0

  name               = "pt-ci-publish-role-${var.name_suffix}"
  description        = "GitHub Actions on main: push PathTrack images to ECR"
  assume_role_policy = data.aws_iam_policy_document.assume_ci_publish[0].json
}

resource "aws_iam_role_policy" "ci_publish" {
  count = var.ci_publish ? 1 : 0

  name   = "push-to-ecr"
  role   = aws_iam_role.ci_publish[0].id
  policy = data.aws_iam_policy_document.ci_publish[0].json
}
