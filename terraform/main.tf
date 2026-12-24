locals {
  # us-east-1 -> use1, for regional names: pt-<component>-use1-<suffix>.
  region_code = join("", regex("^([a-z]+)-([a-z])[a-z]*-([0-9])$", var.region))

  # The first apply has no image yet, so it creates only the repository and budget.
  deploy_lambda = var.image_tag != null
}
