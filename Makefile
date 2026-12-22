# PathTrack Makefile. Run from the repo root, inside the devcontainer unless noted.
# Targets that aren't built yet print the plan line (product-spec.md Section 10)
# that will add them, and exit 1.

SHELL := /bin/bash
.DEFAULT_GOAL := help

TF_DIR     := terraform
CHART_DIR  := helm/charts/pathtrack

# Extract window (product-spec.md §3.6) and per-day guards. MAX_GB and PER_DAY
# can be overridden on the command line, e.g. `MAX_GB=80`.
EXTRACT_START := 2026-10-26
EXTRACT_END   := 2026-11-22
MAX_GB        ?= 60
PER_DAY       ?= 4000

# $(call not_yet,<plan line>)
not_yet = echo "not yet: plan line $(1)" >&2; exit 1

.PHONY: help extract data train train-all serve test lint typecheck \
	docker-build docker-run ecr-push tf-check helm-lint \
	kind-up deploy-kind loadtest down

help: ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | \
		awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

# --- Checks (work now) -------------------------------------------------------

lint: ## Ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

typecheck: ## basedpyright (reads [tool.pyright])
	uv run basedpyright

test: ## Unit tests (needs the train group: pyarrow)
	uv run --group train pytest

tf-check: ## Terraform fmt, validate and tflint (no credentials, no plan)
	@if [ ! -d $(TF_DIR) ]; then \
		echo "tf-check: $(TF_DIR)/ not created yet (plan line 12); nothing to check"; \
		exit 0; \
	fi; \
	set -e; \
	terraform fmt -check -diff -recursive $(TF_DIR) || { \
		echo "::error title=terraform fmt::Files above need formatting. Run 'terraform fmt -recursive $(TF_DIR)' and commit." >&2; \
		exit 1; \
	}; \
	terraform -chdir=$(TF_DIR) init -backend=false; \
	terraform -chdir=$(TF_DIR) validate; \
	tflint --chdir=$(TF_DIR) --init; \
	tflint --chdir=$(TF_DIR)

helm-lint: ## helm lint + helm template (no cluster)
	@if [ ! -d $(CHART_DIR) ]; then \
		echo "helm-lint: $(CHART_DIR)/ not created yet (plan line 13); nothing to check"; \
		exit 0; \
	fi; \
	set -e; \
	helm lint $(CHART_DIR); \
	helm template $(CHART_DIR) >/dev/null

# --- Data ---------------------------------------------------------------------

# Host only: needs the maintainer's Google login and the bq CLI. On the Mac:
# UV_PROJECT_ENVIRONMENT=.venv-mac, so uv doesn't touch the Linux .venv.
extract: ## BigQuery extract (maintainer only, on the host)
	uv run --group train python -m pathtrack.extract \
		--start $(EXTRACT_START) --end $(EXTRACT_END) \
		--max-gb $(MAX_GB) --per-day $(PER_DAY)

data: ## Verify the committed Parquet against SHA256SUMS
	uv run python -m pathtrack.checksums data

# --- Model ----------------------------------------------------------------------

train: ## Train the served model + early-stop classifier, write models/ + web/results.json
	uv run --group train python train.py

train-all: ## Same, plus ridge, the MLP and the GRU for the results table (about 8 min)
	uv run --group train python train.py --all-models

# --- Serving and container (stubs) -------------------------------------------

# Until plan line 9 writes models/model.onnx, use the stub:
#   PATHTRACK_MODEL=tests/fixtures/stub_model.onnx make serve
serve: ## Run the API locally on port PORT (default 8080)
	uv run uvicorn predict:app --port $${PORT:-8080}

docker-build: ## Build the service image (host only)
	@$(call not_yet,11)

docker-run: ## Run the service image locally (host only)
	@$(call not_yet,11)

ecr-push: ## Push the image to ECR (maintainer only, on the host)
	@$(call not_yet,12)

# --- Kubernetes on kind (stubs; maintainer only, on the host) ----------------

kind-up: ## Create the kind cluster
	@$(call not_yet,13)

deploy-kind: ## Install metrics-server, kube-prometheus-stack and the chart
	@$(call not_yet,13)

loadtest: ## Load test to show the HPA scaling out
	@$(call not_yet,13)

down: ## Delete the kind cluster
	@$(call not_yet,13)
