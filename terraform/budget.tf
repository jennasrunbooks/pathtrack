# Covers the whole account, which holds only PathTrack. It alerts; it doesn't stop
# spending. Reserved concurrency is what caps the Lambda.
resource "aws_budgets_budget" "monthly" {
  name         = "pt-budget-${var.name_suffix}"
  budget_type  = "COST"
  limit_amount = "10"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    notification_type          = "ACTUAL"
    comparison_operator        = "GREATER_THAN"
    threshold                  = 50
    threshold_type             = "PERCENTAGE"
    subscriber_email_addresses = [var.budget_email]
  }
}
