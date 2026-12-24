# The resources here are created only when image_tag is set.

locals {
  function_name = "pt-api-${local.region_code}-${var.name_suffix}"
}

data "aws_iam_policy_document" "assume_lambda" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

# AWS's basic logging policy: write to CloudWatch Logs, and nothing else.
data "aws_iam_policy" "lambda_logs" {
  name = "AWSLambdaBasicExecutionRole"
}

resource "aws_iam_role" "api" {
  count = local.deploy_lambda ? 1 : 0

  name               = "pt-api-role-${var.name_suffix}"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

resource "aws_iam_role_policy_attachment" "api_logs" {
  count = local.deploy_lambda ? 1 : 0

  role       = aws_iam_role.api[0].name
  policy_arn = data.aws_iam_policy.lambda_logs.arn
}

# Lambda writes to /aws/lambda/<function name>. Creating the group here sets its
# retention; Lambda would create it with logs kept forever.
resource "aws_cloudwatch_log_group" "api" {
  count = local.deploy_lambda ? 1 : 0

  name              = "/aws/lambda/${local.function_name}"
  retention_in_days = 7
}

resource "aws_lambda_function" "api" {
  count = local.deploy_lambda ? 1 : 0

  function_name = local.function_name
  description   = "PathTrack API: FastAPI + ONNX Runtime behind the Lambda Web Adapter"
  role          = aws_iam_role.api[0].arn

  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
  architectures = [var.lambda_architecture]

  memory_size                    = var.lambda_memory_mb
  timeout                        = 30
  reserved_concurrent_executions = var.reserved_concurrency

  environment {
    variables = {
      PORT = "8080"
    }
  }

  depends_on = [
    aws_cloudwatch_log_group.api,
    aws_iam_role_policy_attachment.api_logs,
  ]
}

# Public on purpose (docs/permissions.md, "Accepted gaps").
resource "aws_lambda_function_url" "api" {
  count = local.deploy_lambda ? 1 : 0

  function_name      = aws_lambda_function.api[0].function_name
  authorization_type = "NONE"
}

# A public URL needs both permissions below, or every request gets a 403:
# https://docs.aws.amazon.com/lambda/latest/dg/urls-auth.html
#
# The provider (6.75) also adds the same two when it creates a NONE URL, but
# doesn't track them. Managed here, they show in the plan and are restored if
# removed. The statement IDs must differ from the provider's
# (FunctionURLAllowPublicAccess, FunctionURLAllowInvokeAction), or the apply can fail.
resource "aws_lambda_permission" "public_url" {
  count = local.deploy_lambda ? 1 : 0

  statement_id           = "PublicInvokeFunctionUrl"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api[0].function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

# The condition limits this one to calls that come through the Function URL.
resource "aws_lambda_permission" "public_invoke_via_url" {
  count = local.deploy_lambda ? 1 : 0

  statement_id             = "PublicInvokeFunctionViaUrl"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.api[0].function_name
  principal                = "*"
  invoked_via_function_url = true
}
