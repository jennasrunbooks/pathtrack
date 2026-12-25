# PathTrack Makefile. Run from the repo root, inside the devcontainer unless noted.
# Targets that aren't built yet print the plan line (product-spec.md Section 10)
# that will add them, and exit 1.

SHELL := /bin/bash
.DEFAULT_GOAL := help

TF_DIR     := terraform
CHART_DIR  := helm/charts/pathtrack

# The kind cluster, and the chart versions `make deploy-kind` installs. Every helm
# call names this cluster's context, so it can't reach another cluster.
KIND_CLUSTER                  := pathtrack
KUBE_CONTEXT                  := kind-$(KIND_CLUSTER)
METRICS_SERVER_VERSION        := 3.14.0
KUBE_PROMETHEUS_STACK_VERSION := 96.9.5

# Extract window (product-spec.md §3.6) and per-day guards. MAX_GB and PER_DAY
# can be overridden on the command line, e.g. `MAX_GB=80`.
EXTRACT_START := 2026-10-26
EXTRACT_END   := 2026-11-22
MAX_GB        ?= 60
PER_DAY       ?= 4000

# Service image tag for the docker-* targets.
IMAGE ?= pathtrack

# Lambda architecture: arm64 or x86_64. Unset means this machine's platform for
# docker-build, and arm64 for ecr-push and tf-plan.
LAMBDA_ARCH ?=

# Defaults for the AWS settings, as in terraform/variables.tf; .env can override them.
DEFAULT_AWS_PROFILE := pathtrack
DEFAULT_AWS_REGION  := us-east-1

# $(call load_env,<required variables>): starts a host-only recipe. Exports the
# settings in .env, and fails with the name of a missing one, never a value.
# AWS_PROFILE, AWS_REGION and NAME_SUFFIX left over in the shell are ignored, so
# they can't point Terraform at another account. OPTIONAL_SETTINGS can also be set
# on the command line, which wins over .env.
OPTIONAL_SETTINGS := IMAGE_TAG LAMBDA_ARCH RESERVED_CONCURRENCY CUSTOM_DOMAIN \
	CERTIFICATE_ISSUED CI_PUBLISH GITHUB_OWNER_ID GITHUB_REPO_ID
define load_env
set -euo pipefail; \
if [ ! -f .env ]; then \
	echo "$@: no .env file; copy .env.example to .env and fill it in" >&2; exit 1; \
fi; \
unset NAME_SUFFIX; \
set -a; \
AWS_PROFILE=$(DEFAULT_AWS_PROFILE); AWS_REGION=$(DEFAULT_AWS_REGION); \
. ./.env; \
$(foreach v,$(OPTIONAL_SETTINGS),$(if $($(v)),$(v)='$($(v))';)) \
set +a; \
for v in AWS_PROFILE AWS_REGION $(1); do \
	if [ -z "$${!v:-}" ]; then echo "$@: $$v is empty or missing in .env" >&2; exit 1; fi; \
done
endef

# $(call not_yet,<plan line>)
not_yet = echo "not yet: plan line $(1)" >&2; exit 1

.PHONY: help extract data train train-all serve test lint typecheck \
	docker-build docker-run docker-check ecr-push bootstrap tf-init tf-plan \
	tf-apply tf-check helm-lint kind-up deploy-kind loadtest down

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

# --- Serving and container ---------------------------------------------------

serve: ## Run the API locally on port PORT (default 8080)
	uv run uvicorn predict:app --port $${PORT:-8080}

# --provenance=false: AWS Lambda rejects the image index that BuildKit's default
# attestations produce. LAMBDA_ARCH=x86_64 (or arm64) builds for that platform.
docker-build: ## Build the service image (host only)
	docker build --provenance=false \
		$(if $(LAMBDA_ARCH),--platform linux/$(patsubst x86_64,amd64,$(LAMBDA_ARCH))) \
		--tag $(IMAGE) .

docker-run: ## Run the image on localhost:PORT, default 8080 (host only)
	docker run --rm --publish $${PORT:-8080}:8080 $(IMAGE)

# Lists packages with importlib: the environment has no pip, so `pip list` would
# show the base image's packages instead.
docker-check: ## Print the image's size and packages; fail on training ones (host only)
	@set -e; \
	docker image inspect --format '{{.Architecture}}, {{.Size}} bytes' $(IMAGE); \
	pkgs="$$(docker run --rm $(IMAGE) python -c \
		'from importlib.metadata import distributions as d; print(*sorted(p.name + "==" + p.version for p in d()), sep="\n")')"; \
	echo "$$pkgs"; \
	if grep -iE '^(torch|xgboost|scikit-learn|pandas|pyarrow|mlflow|onnx)==' <<<"$$pkgs"; then \
		echo "docker-check: training packages in the image" >&2; exit 1; \
	fi

# --- AWS (maintainer only, on the host; steps in terraform/README.md) ---------

bootstrap: ## Create the Terraform state bucket, once per account (host only)
	@$(call load_env); \
	scripts/bootstrap-state.sh

tf-init: ## terraform init with the S3 state bucket from .env (host only)
	@$(call load_env,NAME_SUFFIX); \
	terraform -chdir=$(TF_DIR) init \
		-backend-config="bucket=pt-tfstate-$$NAME_SUFFIX" \
		-backend-config="region=$$AWS_REGION"

# Without IMAGE_TAG the plan has no Lambda: right for the first apply, but after a
# deploy it would destroy the function.
tf-plan: ## Save a Terraform plan; IMAGE_TAG=<tag> includes the Lambda (host only)
	@$(call load_env,NAME_SUFFIX); \
	export TF_VAR_aws_profile="$$AWS_PROFILE" TF_VAR_region="$$AWS_REGION"; \
	export TF_VAR_name_suffix="$$NAME_SUFFIX"; \
	if [ -n "$${IMAGE_TAG:-}" ]; then export TF_VAR_image_tag="$$IMAGE_TAG"; fi; \
	if [ -n "$${LAMBDA_ARCH:-}" ]; then \
		export TF_VAR_lambda_architecture="$$LAMBDA_ARCH"; \
	fi; \
	if [ -n "$${RESERVED_CONCURRENCY:-}" ]; then \
		export TF_VAR_reserved_concurrency="$$RESERVED_CONCURRENCY"; \
	fi; \
	if [ -n "$${CUSTOM_DOMAIN:-}" ]; then \
		export TF_VAR_custom_domain="$$CUSTOM_DOMAIN"; \
	fi; \
	if [ -n "$${CERTIFICATE_ISSUED:-}" ]; then \
		export TF_VAR_certificate_issued="$$CERTIFICATE_ISSUED"; \
	fi; \
	if [ -n "$${CI_PUBLISH:-}" ]; then \
		export TF_VAR_ci_publish="$$CI_PUBLISH"; \
	fi; \
	if [ -n "$${GITHUB_OWNER_ID:-}" ]; then \
		export TF_VAR_github_owner_id="$$GITHUB_OWNER_ID"; \
	fi; \
	if [ -n "$${GITHUB_REPO_ID:-}" ]; then \
		export TF_VAR_github_repo_id="$$GITHUB_REPO_ID"; \
	fi; \
	terraform -chdir=$(TF_DIR) plan -out=tfplan; \
	if [ -z "$${IMAGE_TAG:-}" ]; then \
		echo "tf-plan: no IMAGE_TAG, so this plan has no Lambda." \
			"If one is deployed, applying this plan DESTROYS it," \
			"and the CloudFront distribution with it."; \
	fi

# `terraform apply <plan file>` doesn't ask for confirmation, so this does.
tf-apply: ## Show the saved plan, ask, then apply it (host only)
	@$(call load_env); \
	if [ -n "$${CI:-}" ] || [ ! -t 0 ] || [ ! -t 1 ]; then \
		echo "tf-apply: needs a person at a terminal; not running" >&2; exit 1; \
	fi; \
	if [ ! -f $(TF_DIR)/tfplan ]; then \
		echo "tf-apply: no saved plan; run make tf-plan first" >&2; exit 1; \
	fi; \
	terraform -chdir=$(TF_DIR) show tfplan; \
	read -r -p "Apply this plan? Type yes: " reply; \
	if [ "$$reply" != yes ]; then echo "tf-apply: nothing applied" >&2; exit 1; fi; \
	terraform -chdir=$(TF_DIR) apply tfplan; \
	rm -f $(TF_DIR)/tfplan

# Builds for the Lambda's platform rather than pushing whatever docker-build last
# made. The default tag is <commit>-<architecture>, so it says what's inside.
ecr-push: ## Build the image for the Lambda and push it to ECR (host only)
	@$(call load_env); \
	arch="$${LAMBDA_ARCH:-arm64}"; \
	case "$$arch" in \
		arm64) platform=linux/arm64 ;; \
		x86_64) platform=linux/amd64 ;; \
		*) echo "ecr-push: LAMBDA_ARCH must be arm64 or x86_64" >&2; exit 1 ;; \
	esac; \
	if [ -z "$${IMAGE_TAG:-}" ]; then \
		if [ -n "$$(git status --porcelain)" ]; then \
			echo "ecr-push: uncommitted changes; commit them or set IMAGE_TAG" >&2; \
			exit 1; \
		fi; \
		IMAGE_TAG="$$(git rev-parse --short=12 HEAD)-$$arch"; \
	fi; \
	repo="$$(terraform -chdir=$(TF_DIR) output -raw ecr_repository_url)"; \
	docker build --provenance=false --platform "$$platform" \
		--tag "$$repo:$$IMAGE_TAG" .; \
	aws ecr get-login-password --region "$$AWS_REGION" | \
		docker login --username AWS --password-stdin "$${repo%%/*}"; \
	docker push "$$repo:$$IMAGE_TAG"; \
	echo "Next: make tf-plan tf-apply IMAGE_TAG=$$IMAGE_TAG LAMBDA_ARCH=$$arch"

# --- Kubernetes on kind (maintainer only, on the host; steps in helm/README.md) ---

kind-up: ## Create the kind cluster, if it isn't there (host only)
	@set -euo pipefail; \
	if kind get clusters | grep -qx '$(KIND_CLUSTER)'; then \
		echo "kind-up: cluster $(KIND_CLUSTER) already exists"; \
	else \
		kind create cluster --name $(KIND_CLUSTER) --wait 2m; \
	fi

# Tags the image with its own ID: a changed image gets a new tag, so the pods roll,
# and an unchanged one doesn't. --set-string, because an ID can be all digits.
deploy-kind: docker-build ## Build the image, then install the three Helm releases (host only)
	@set -euo pipefail; \
	id="$$(docker image inspect --format '{{.Id}}' $(IMAGE))"; \
	id="$${id#sha256:}"; tag="$${id:0:12}"; \
	docker tag $(IMAGE) "$(IMAGE):$$tag"; \
	kind load docker-image "$(IMAGE):$$tag" --name $(KIND_CLUSTER); \
	helm upgrade --install metrics-server metrics-server \
		--repo https://kubernetes-sigs.github.io/metrics-server/ \
		--version $(METRICS_SERVER_VERSION) \
		--kube-context $(KUBE_CONTEXT) --namespace kube-system \
		--set 'args={--kubelet-insecure-tls}' --wait --timeout 5m; \
	helm upgrade --install kube-prometheus-stack kube-prometheus-stack \
		--repo https://prometheus-community.github.io/helm-charts \
		--version $(KUBE_PROMETHEUS_STACK_VERSION) \
		--kube-context $(KUBE_CONTEXT) --namespace monitoring --create-namespace \
		--values helm/values/monitoring.yaml --wait --timeout 10m; \
	helm upgrade --install pathtrack $(CHART_DIR) \
		--kube-context $(KUBE_CONTEXT) --namespace pathtrack --create-namespace \
		--set-string image.repository=$(IMAGE) --set-string image.tag="$$tag" \
		--wait --timeout 5m

# A Job can't be changed once it has run, so each run replaces the last one.
loadtest: ## Start the 5-minute load test that makes the HPA add pods (host only)
	@set -euo pipefail; \
	k="kubectl --context $(KUBE_CONTEXT) -n pathtrack"; \
	$$k delete job loadtest --ignore-not-found; \
	$$k create configmap loadtest --from-file=loadtest/loadtest.js \
		--dry-run=client -o yaml | $$k apply -f -; \
	$$k apply -f loadtest/job.yaml; \
	echo "Started: 5 minutes of load. Watch the HPA add pods:"; \
	echo "  $$k get hpa -w"; \
	echo "Save the results. This waits for the run to end, passed or failed:"; \
	echo "  $$k logs -f job/loadtest > docs/images/loadtest-output.txt"; \
	echo "Then see which it was:"; \
	echo "  $$k get job loadtest"

down: ## Delete the kind cluster and everything in it (host only)
	kind delete cluster --name $(KIND_CLUSTER)
