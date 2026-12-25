# Permissions

Who and what can do what in PathTrack, the controls that enforce it, and the gaps we accept on purpose. Roles and the issue → PR flow are in [agent-team.md](agent-team.md); the rules agents follow are in [AGENTS.md](../AGENTS.md).

> Controls marked **(pending)** are planned but not in place yet; the note says which issue adds them.

## Actors

| Actor | Identity | Can | Can't |
|---|---|---|---|
| **Maintainer** (Jenna) | GitHub admin on `jennasrunbooks/pathtrack`; Google account in M-Lab Discuss; AWS account | Merge PRs; edit `.github/`, `.claude/` and the spec; run `make extract`, image builds and pushes, `terraform apply`, kind and Helm; create the submission tag | (nothing technically; by convention, code changes still go through a PR and CI) |
| **Implementer agents** | Claude Code in the devcontainer, as machine user `jksprattler-agent` | Push branches, open PRs, comment on and edit issues, write Terraform, Helm and Dockerfiles | Merge; push to `main`; edit `.github/`, `.claude/` or the spec; query BigQuery; use Docker; reach AWS or a cluster; create tags or releases |
| **QA reviewer** | Claude Code subagent (`.claude/agents/qa-reviewer.md`) | Read files and run checks (`git`, `make`, `uv run`, `gh … view`) | Edit, commit, push, approve |
| **Planner** | Claude in a claude.ai project | Draft the spec and issues; review PR content that Jenna shares | Touch the repo, run queries, apply infrastructure |
| **CI** | GitHub Actions in this repo | Lint, test, build the image, validate Terraform and Helm. From `main` only: push the image to the one ECR repository **(pending: #44)** | Deploy; do anything else in AWS; reach AWS from a pull request; reach BigQuery |
| **Public** | anyone | Call the service's public endpoints; read the repo | Anything else |

## Accepted gaps

Risks we know about and accept, with what limits each one.

| Gap | Why we accept it | What limits it |
|---|---|---|
| **The Lambda Function URL is reachable without CloudFront.** Auth is `NONE` | Restricting it to CloudFront (Origin Access Control + IAM auth) would need a signed payload hash on every `POST /predict` and break the plain `curl` demo | Reserved concurrency 5 caps cost (or the account's own concurrency limit, see [Hosting](#hosting)); the AWS Organization's overall budget covers this account; the service holds no secrets or user data (decision of 2026-12-12) |
| **The devcontainer has open outbound network access** | `uv` needs PyPI and the PyTorch CPU index; `tflint --init` downloads its pinned AWS ruleset | No credentials in the container besides the repo-scoped GitHub token; rootless, all capabilities dropped; AGENTS.md forbids running downloaded binaries (hard rule 10) |
| **Agents can push to any branch except `main`** | The fine-grained token can't be scoped per branch, and each agent needs its own working branches | The `main` ruleset (see [GitHub settings](#github-settings)): every change reaches `main` only through an approved PR that Jenna merges |
| **The maintainer can push directly to `main`** | Admin access, kept for docs and small fixes | Code changes go through a PR and CI by convention |
| **Claude Code guards are best effort** | Hooks and deny rules match command text, not intent | The real limits are credentials and permissions: the agent has no Google, AWS or cluster credentials and no Docker, so a missed match still can't reach them |

## Development-time agent

**Container.** The devcontainer (`.devcontainer/`) runs as the non-root `vscode` user with `--cap-drop=ALL` and `--security-opt=no-new-privileges`. Only the clone's folder is mounted. It has no Docker and no Google, AWS, registry or cluster credentials.

**GitHub token.** A fine-grained personal access token for `jksprattler-agent`, scoped to this repository only:

| Permission | Access |
|---|---|
| Contents | read and write |
| Pull requests | read and write |
| Issues | read and write |
| Metadata | read |
| Workflows | **none**, so pushes that change `.github/workflows/` are rejected |
| Administration | **none**, so the agent can't change settings or branch protection |

The token and git identity come in from the host environment (`GH_TOKEN`, `GIT_AUTHOR_*`); nothing is stored in the repo.

**Claude Code settings (`.claude/settings.json`, human-owned).**

- **Deny rules:** force pushes, `git rebase`, `git tag`, `gh release`, `gh pr merge`; `bq`, `gcloud`, `gsutil`, `aws`; `terraform plan/apply/destroy/import/state`; `kubectl`, `kind`, `helm install/upgrade/uninstall`; `docker`, `podman`; `make extract`; `pip`, `pip3`, `uv pip`. Reading `.env`, `.env.local` and `.env.*.local` (`.env.example` is allowed); editing `.github/`, `.claude/` and `product-spec.md`.
- **Hooks:**
  - `guard_bash.py` blocks the same commands when they're wrapped in a compound command.
  - `guard_splits.py` blocks random or k-fold splitters outside `src/pathtrack/evaluation.py`.
  - `lint_edited.py` runs ruff on each edited Python file or notebook.
  - `session_brief.py` and `issue_context.py` add the plan and the issue's text to the agent's context.

## GitHub settings

- **`main`:** protected by a repository ruleset:
  - changes only through a pull request, with 1 approving review; the last push must be approved, stale approvals are dismissed on push, and review threads must be resolved
  - the approval must come from a code owner: the maintainer, listed in `.github/CODEOWNERS`
  - the `ci-ok` status check must pass
  - no force pushes, no deletion, linear history
- **Merges:** squash only (the only merge method the ruleset allows); only the maintainer merges.
- **Tags and releases:** only the maintainer creates them; `capstone1-submission` marks the graded commit.
- **Dependabot:** version updates for uv, GitHub Actions, Docker and Terraform.

## CI

`.github/workflows/ci.yaml` runs path-aware jobs (lint, test, docker, terraform, helm) on pull requests and on pushes to `main`. Intended permissions:

- `contents: read` only.
- No repository secrets and no cloud credentials in this workflow: the image is built but never pushed, and Terraform runs `validate` and `tflint` only (`init -backend=false`, no plan).
- `ci-ok` is the only required check; it also fails on the `do-not-merge` label.

**Publishing the image (pending: #44).** A separate workflow, `publish-image.yaml`, pushes the image to ECR after a merge to `main` that changes it, or when started by hand on `main`. It's off until the maintainer sets `CI_PUBLISH=true`, applies, and moves the workflow into `.github/` ([steps](../terraform/README.md#publish-from-ci)).

- **Credentials:** no stored AWS keys. GitHub's OIDC token is exchanged for credentials that last 30 minutes. The workflow's permissions are `id-token: write` and `contents: read`.
- **Who can assume the role:** only workflow runs on this repository's `main` branch. The trust policy matches the token's audience and subject exactly, including the owner and repository IDs. Pull requests, other branches and forks are refused.
- **What the role can do:** log in to ECR, and push to the one PathTrack repository, which includes reading image manifests there. It can't delete images, change the Lambda or read the Terraform state, and tags are immutable, so it can't replace an image.
- **Secrets:** `AWS_ECR_ROLE_ARN` and `ECR_REPOSITORY` are names, not credentials. They're stored as secrets so that logs mask them; the account ID is masked too.
- **What's left to trust:** any workflow on `main` that asks for `id-token: write` could assume the role, so the control is the review of what reaches `main`. A pushed image isn't live until the maintainer deploys it.

## Runtime

- **Image:** one container image runs FastAPI + ONNX Runtime with the runtime dependency group only (no torch, xgboost, scikit-learn, pandas or mlflow).
- **User:** the container runs as a non-root user (10001). The app's files belong to root, so it can't change them.
- **Build context:** `.dockerignore` is an allowlist, so `.git`, `data/` and local environment files never reach the image build.
- **Port:** listens on `$PORT` (default 8080).
- **Secrets:** none; the service holds no user data.
- **Endpoints:** all public and unauthenticated (`/predict`, `/predict/example/{name}`, `/`, `/results.json`, `/healthz`, `/metrics`, `/docs`).

## Hosting

ECR, the Lambda, CloudFront and the certificate have been live since Dec 24, 2026; their Terraform is in [`terraform/`](../terraform/README.md). All AWS resources are in `us-east-1`, created by Terraform that the maintainer applies from the host.

- **Lambda:** the container image from a `pt-` ECR repository, 512 MB, Function URL with auth `NONE`, reserved concurrency 5, 7-day log retention.
  - **Who can invoke it:** anyone, through the Function URL only. The function's policy allows `lambda:InvokeFunctionUrl`, and `lambda:InvokeFunction` only for calls that come through the URL.
  - **What it can do in AWS:** write its own logs. Its role has AWS's basic logging policy and nothing else.
  - **Reserved concurrency can be unset** (`RESERVED_CONCURRENCY=-1`). A new AWS account often has a concurrency limit of 10, and AWS then rejects any reservation. The account limit of 10 caps cost in that case.
- **CloudFront + ACM (Should):** `pathtrack.jennasrunbooks.com`, all HTTP methods allowed, HTTP redirected to HTTPS, caching off for everything except `/` (5 minutes). DNS is at Namecheap, maintained by hand.
  - **It isn't an access control.** The Function URL stays public next to it (see [Accepted gaps](#accepted-gaps)), and both share the same concurrency cap.
  - **Off by default:** it exists only when `CUSTOM_DOMAIN` and `CERTIFICATE_ISSUED` are set in `.env`.
- **Cost:** no PathTrack budget; the AWS Organization's overall budget covers this account. Every resource is tagged `project = "pathtrack"` and `managed-by = "terraform"`.
- **State:** in a private, versioned S3 bucket in the same account. Terraform state, saved plans and `*.tfvars` are never committed.
- **Settings:** from the gitignored `.env` on the host. `make tf-apply` shows the saved plan and asks first, and refuses to run in CI or without a terminal.
- **kind (Should):** runs locally on the maintainer's machine only, with nothing exposed publicly. The API and Grafana are reached through `kubectl port-forward`.

## Data

- **Source:** public M-Lab NDT data (CC0 1.0), queried in the `measurement-lab` project, which pays for the queries. The maintainer has no GCP billing account.
- **Who queries:** only the maintainer, through `make extract`, from the host. It dry-runs first, sets a byte cap and writes local files, never BigQuery tables.
- **What's committed:** the filtered Parquet, `SHA256SUMS`, `ATTRIBUTION.md`, `examples/*.json`, small test fixtures and the go/no-go sample in `spike/`. Never `data/raw/`.
- **Personal data:** the extract's field list (spec §3.3) has no client IP addresses; ASN and country code are the only network identifiers kept.
