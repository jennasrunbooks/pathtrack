# Custom domain: ACM certificate + CloudFront in front of the Function URL.
# Nothing here exists unless custom_domain is set. DNS is at Namecheap, by hand,
# so it takes two applies (README.md, "Custom domain"):
#   1. custom_domain set: the certificate, waiting for its validation CNAME
#   2. certificate_issued = true as well: the distribution

locals {
  create_certificate = var.custom_domain != null

  # The distribution needs an issued certificate and the Function URL as its origin.
  create_cdn = local.create_certificate && var.certificate_issued && local.deploy_lambda

  all_methods = ["GET", "HEAD", "OPTIONS", "PUT", "POST", "PATCH", "DELETE"]
}

# CloudFront only accepts certificates from us-east-1, whatever var.region is.
resource "aws_acm_certificate" "site" {
  count = local.create_certificate ? 1 : 0

  region            = "us-east-1"
  domain_name       = var.custom_domain
  validation_method = "DNS"

  lifecycle {
    create_before_destroy = true
  }
}

# Creates nothing in AWS: it waits until the certificate is issued. The timeout is
# short because step 2 should only run once ACM already shows "Issued".
resource "aws_acm_certificate_validation" "site" {
  count = local.create_cdn ? 1 : 0

  region          = "us-east-1"
  certificate_arn = aws_acm_certificate.site[0].arn

  timeouts {
    create = "10m"
  }
}

data "aws_cloudfront_cache_policy" "disabled" {
  count = local.create_cdn ? 1 : 0

  name = "Managed-CachingDisabled"
}

# A Function URL expects its own domain in the Host header, so CloudFront forwards
# everything except the viewer's Host.
data "aws_cloudfront_origin_request_policy" "all_except_host" {
  count = local.create_cdn ? 1 : 0

  name = "Managed-AllViewerExceptHostHeader"
}

# For the results page. The app sends no Cache-Control, so the managed
# CachingOptimized policy would keep an old page for 24 hours after a deploy.
resource "aws_cloudfront_cache_policy" "page" {
  count = local.create_cdn ? 1 : 0

  name        = "pt-page-${var.name_suffix}"
  comment     = "PathTrack results page, cached for 5 minutes"
  min_ttl     = 0
  default_ttl = 300
  max_ttl     = 300

  parameters_in_cache_key_and_forwarded_to_origin {
    enable_accept_encoding_brotli = true
    enable_accept_encoding_gzip   = true

    cookies_config {
      cookie_behavior = "none"
    }

    headers_config {
      header_behavior = "none"
    }

    query_strings_config {
      query_string_behavior = "none"
    }
  }
}

resource "aws_cloudfront_distribution" "site" {
  count = local.create_cdn ? 1 : 0

  comment         = "pt-cdn-${var.name_suffix}"
  aliases         = [var.custom_domain]
  enabled         = true
  is_ipv6_enabled = true
  http_version    = "http2and3"
  price_class     = "PriceClass_100"

  origin {
    origin_id = "function-url"
    # https://<id>.lambda-url.<region>.on.aws/ -> the domain alone
    domain_name = trimsuffix(trimprefix(aws_lambda_function_url.api[0].function_url, "https://"), "/")

    custom_origin_config {
      http_port              = 80
      https_port             = 443
      origin_protocol_policy = "https-only"
      origin_ssl_protocols   = ["TLSv1.2"]
      origin_read_timeout    = 30 # same as the Lambda's timeout
    }
  }

  # Caching is off unless a path opts in below, so /predict*, /healthz, /docs,
  # /openapi.json, /metrics and any endpoint added later always reach the API.
  default_cache_behavior {
    target_origin_id         = "function-url"
    viewer_protocol_policy   = "redirect-to-https"
    allowed_methods          = local.all_methods
    cached_methods           = ["GET", "HEAD"]
    cache_policy_id          = data.aws_cloudfront_cache_policy.disabled[0].id
    origin_request_policy_id = data.aws_cloudfront_origin_request_policy.all_except_host[0].id
  }

  # The results page only: a pattern without * is an exact match.
  ordered_cache_behavior {
    path_pattern             = "/"
    target_origin_id         = "function-url"
    viewer_protocol_policy   = "redirect-to-https"
    allowed_methods          = local.all_methods
    cached_methods           = ["GET", "HEAD"]
    compress                 = true
    cache_policy_id          = aws_cloudfront_cache_policy.page[0].id
    origin_request_policy_id = data.aws_cloudfront_origin_request_policy.all_except_host[0].id
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    # From the validation resource, so the distribution waits for "Issued".
    acm_certificate_arn      = aws_acm_certificate_validation.site[0].certificate_arn
    ssl_support_method       = "sni-only"
    minimum_protocol_version = "TLSv1.2_2021"
  }
}
