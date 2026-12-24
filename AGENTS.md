# AGENTS.md — PathTrack

Guidelines for AI coding agents (Claude Code as `jksprattler-agent`) and humans working in this repo.

- **`product-spec.md`** is the source of truth for *what* to build and *when*.
- **This file** is *how* to work here.
- **If the two disagree,** stop and ask. Don't pick one silently.

## Before your first edit on any issue

This file is loaded automatically at the start of every session. The other docs are not, so before you change any file:

1. **Read the issue, including its comments:** `gh issue view <n> --comments`. Comments can change the scope after the issue was written.
2. **Read [docs/agent-team.md](docs/agent-team.md)** if this is your first issue in this clone. It covers roles, the issue → PR flow, and the rules for parallel agents.
3. **Read the spec sections the issue lists,** plus [product-spec.md §10](product-spec.md#10-plan-to-mon-jan-4-2027) for the plan line, its tier (Must / Should / Could) and its target date.
4. **Read the doc for the area you're touching** (see the table below). For example, read `docs/architecture.md` before changing code in `src/pathtrack/`.
5. **Start from an up-to-date `main`:** `git switch main && git pull`, then `git switch -c ws-<n>-<short-desc>`.

In the PR, say which of these you read. If the issue, this file and the spec disagree, comment on the issue and stop; don't guess.

## What PathTrack is

PathTrack is a DataTalksClub ML Zoomcamp 2026 capstone project.

**What it does:**
- **Input:** the measurements an ndt7 speed-test server reports during the first T seconds of a download test (T = 1, 2 or 3 s): bytes acknowledged, RTT, congestion window, retransmissions, BBR's bandwidth estimate.
- **Prediction:** the test's final mean throughput (Mbps), so the test can stop early.

**How it's built:**
- **Data:** M-Lab NDT, ndt7 download tests, Oct 26–Nov 22, 2026 (CC0), extracted from BigQuery and committed as Parquet.
- **Models:** baselines, ridge, XGBoost, and PyTorch neural networks (MLP and GRU). The validation winner is served.
- **Serving:** FastAPI + ONNX Runtime in one container image, deployed to AWS Lambda in `us-east-1` (Function URL, behind CloudFront at `pathtrack.jennasrunbooks.com`) and to Kubernetes on kind with HPA.

**Deadline: Mon Jan 4, 2027, 23:00 UTC.** The course grades the repo against a 16-point rubric (spec Section 9). Every change should move a rubric line or a plan line (spec Section 10) forward. Could-tier work (spec Section 12) waits until after submission.

## Where to read more

| Doc | Read it when |
|---|---|
| [product-spec.md](product-spec.md) | Always. Read the plan line (Section 10) your task names, plus the sections it points to |
| [docs/agent-team.md](docs/agent-team.md) | Before your first issue: roles, how a plan line becomes a merged PR, rules for parallel agents |
| [docs/architecture.md](docs/architecture.md) | Code that crosses module boundaries: data → features → training → ONNX → serving, artifacts, endpoints |
| [docs/permissions.md](docs/permissions.md) | Anything touching tokens, CI permissions, the container, AWS, or the accepted gaps |
| [docs/decisions.md](docs/decisions.md) | Before changing evaluation, features, filters or the model choice: what was decided, and why |
| [data/README.md](data/README.md) | The extract query, window, filters, row counts and checksums |
| [data/ATTRIBUTION.md](data/ATTRIBUTION.md) | Touching the committed data |
| [README.md](README.md), [REVIEWING.md](REVIEWING.md) | Changing anything a peer reviewer runs or reads; both are graded, so keep their commands and links working |
| [docs/proposed-workflows/](docs/proposed-workflows/) | You need a CI or Dependabot change (you can't edit `.github/`, see Hard rules) |

## Stack

| Area | Stack | Location |
|---|---|---|
| Shared library | Python 3.12, NumPy, pandas, PyArrow; package managed with `uv` (src layout, hatchling build) | `src/pathtrack/` |
| Modelling | scikit-learn (ridge), XGBoost, PyTorch (CPU), MLflow (Should); Jupyter for the notebook | `notebook.ipynb`, `train.py` |
| Export | ONNX (`torch.onnx.export`, `onnxmltools` for XGBoost) | `models/model.onnx` |
| Serving | FastAPI, Pydantic v2, uvicorn, ONNX Runtime, prometheus-client | `predict.py`, `web/`, `examples/` |
| Tests | pytest, httpx (FastAPI `TestClient`) | `tests/` |
| Lint / types | Ruff (lint + format), basedpyright (reads `[tool.pyright]`) | settings in `pyproject.toml` |
| Container | Docker; one image for local, Lambda (AWS Lambda Web Adapter) and Kubernetes | `Dockerfile` |
| Cloud | AWS `us-east-1`: Lambda + Function URL + ECR, CloudFront + ACM (Should), Terraform | `terraform/` |
| Kubernetes (Should) | kind, Helm (plain; no Helmfile), metrics-server, kube-prometheus-stack, `hey` or k6 for the load test | `helm/`, `loadtest/` |
| CI | GitHub Actions (path-aware jobs + `ci-ok` gate), Dependabot | `.github/` (human-edited only) |
| Dev environment | Devcontainer (rootless, `--cap-drop=ALL`, no Docker, no Google, AWS or cluster credentials) | `.devcontainer/` |

**Dependency groups** (spec Section 8):
- **runtime:** fastapi, uvicorn, pydantic, numpy, onnxruntime, prometheus-client. Nothing else.
- **`train`:** pandas, pyarrow, scikit-learn, xgboost, torch (CPU index), onnx, onnxmltools, mlflow.
- **`dev`:** jupyter, ipykernel, matplotlib, ruff, basedpyright, pytest, httpx.

## Repository map

```text
product-spec.md  AGENTS.md  README.md  REVIEWING.md  LICENSE  Makefile
pyproject.toml  uv.lock  .python-version   # uv only; no requirements.txt, no pip
notebook.ipynb             # course deliverable: EDA, baselines, ridge, XGBoost, MLP + GRU variations, tuning
train.py                   # course deliverable: trains the chosen model, exports ONNX, writes models/ + web/results.json
predict.py                 # course deliverable: FastAPI app (/, /predict, /predict/example/{name}, /healthz, /metrics, /docs)
sql/extract.sql            # BigQuery extract; run only by the maintainer via `make extract`
src/pathtrack/
  data.py                  # load Parquet, unit conversions, filters, quirks (spec 3.4)
  features.py              # the ONLY place features are computed: cut at T, sequences, aggregates
  evaluation.py            # the ONLY split + metric code: time split, ASN hold-out, MdRE by T
  models.py                # baselines, MLP, GRU definitions
  extract.py               # `make extract` (maintainer only): dry run, byte cap, per-day pull
data/                      # pathtrack_tests.parquet, pathtrack_snapshots.parquet, SHA256SUMS, ATTRIBUTION.md (committed)
data/raw/                  # gitignored; filled by `make extract`
models/                    # model.onnx + feature_spec.json (committed, small)
examples/                  # bundled ndt7 measurement JSON + README with each test's real final throughput
web/                       # static results page served at /
tests/                     # feature parity, ONNX parity, split leakage, metric pinning, API smoke
terraform/                 # Terraform for Lambda, Function URL, ECR, CloudFront + ACM, logs (applied by the maintainer)
helm/                      # Should: charts/pathtrack/ + values/monitoring.yaml; installed by `make deploy-kind`
loadtest/                  # load-test script + results (Should)
scripts/bootstrap-state.sh # creates the S3 state bucket (`make bootstrap`; maintainer only, on the host)
.env.example               # setting names and defaults only (NAME_SUFFIX is the one required); the real .env is gitignored and agents never read it
spike/                     # go/no-go scripts + sample; exploratory, not graded; excluded from ruff + typecheck; don't import from here
docs/                      # architecture.md, permissions.md, agent-team.md, decisions.md, images/, proposed-workflows/
.devcontainer/  Dockerfile  .github/  .claude/
```

## Commands

Run everything from the repo root inside the devcontainer. Prefer `make` targets over ad-hoc commands.

| Task | Command |
|---|---|
| Install / sync the environment | `uv sync --group train` (service-only work: `uv sync`) |
| Unit tests (fast; run before every commit) | `make test` (`uv run --group train pytest`; tests import pyarrow) |
| Lint + format check | `make lint` (`uv run ruff check .` and `uv run ruff format --check .`) |
| Type check | `make typecheck` (`uv run basedpyright`) |
| Auto-fix lint and formatting | `uv run ruff check --fix .` and `uv run ruff format .` |
| Verify the committed data | `make data` (`python -m pathtrack.checksums data`; standard library only, checks `data/` against `SHA256SUMS`) |
| Train + export the final model | `make train` (`uv run python train.py`) |
| Re-run the notebook top to bottom | `uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb` |
| Serve locally | `make serve` (`uv run uvicorn predict:app --port 8080`) |
| Terraform checks (no credentials) | `make tf-check` (`terraform fmt -check -recursive terraform`, `terraform -chdir=terraform init -backend=false && terraform -chdir=terraform validate`, and `tflint --chdir=terraform --init && tflint --chdir=terraform`) |
| Helm checks (no cluster) | `make helm-lint` (`helm lint helm/charts/pathtrack` and `helm template helm/charts/pathtrack`) |
| Add a dependency | `uv add <pkg>` (runtime) · `uv add --group train <pkg>` · `uv add --dev <pkg>` |

**Adding commands:** if a `make` target doesn't exist yet, add it in the same PR instead of documenting a one-off command.

**If `terraform` or `helm` isn't in the devcontainer,** don't install it. CI's `terraform` and `helm` jobs run the same checks; say in the PR that you relied on CI for them.

**What only runs on the host or in CI:**
- **BigQuery:** `make extract` needs the maintainer's Google login. Never run it, `bq` or `gcloud`.
- **Docker:** `make docker-build`, `make docker-run` and `make ecr-push` need Docker, which the devcontainer deliberately doesn't have. Don't try to install it.
- **Infrastructure:** `make bootstrap`, `make tf-init`, `make tf-plan`, `make tf-apply`, `terraform plan` / `apply`, `make kind-up`, `make deploy-kind`, `make loadtest` and anything with `kubectl`, `helm install` or `helm upgrade` are for the maintainer only.

## Hard rules

These are enforced by the devcontainer (no Docker, no cloud credentials), the agent's fine-grained token (one repo, no Workflows permission), Claude Code hooks in `.claude/`, and branch protection on `main` (the `ci-ok` check is required). Don't try to work around a block. Report it.

1. **Never touch real infrastructure or data sources.**
   - No BigQuery queries, no AWS calls, no Terraform plan or apply, no kind cluster, no `kubectl`, `helm install` or `helm upgrade`, no image pushes.
   - You write Terraform, Helm charts and Dockerfiles; the maintainer applies them from the host.
   - No creating, moving or deleting tags or releases. In particular, never touch the `capstone1-submission` tag.
   - You have no Google, AWS, registry or cluster credentials, and that is intended. Don't ask for them or look for them in the environment.
2. **Never commit secrets or raw data.**
   - Don't read or print `.env` or `.env.*` (`.env.example` is fine).
   - Never commit `data/raw/`, `mlruns/`, `.venv*`, `.vscode/`, Terraform state (`*.tfstate*`, `.terraform/`), `*.tfvars`, or credentials or tokens of any kind.
   - The only committed data is `data/pathtrack_tests.parquet`, `data/pathtrack_snapshots.parquet` (with `SHA256SUMS` and `ATTRIBUTION.md`), `examples/*.json`, small test fixtures under `tests/fixtures/`, and the go/no-go sample under `spike/`.
   - Only the PR that changes the extract regenerates the Parquet files and `SHA256SUMS`, from files the maintainer produced.
3. **Don't edit `.github/` or `.claude/`** (workflows, `dependabot.yaml`, hooks, settings, agents).
   - The agent token has no Workflows permission, so pushes that touch `.github/workflows/` are rejected.
   - Instead, put the proposed file in `docs/proposed-workflows/<name>.yaml`, and say in the PR that a human needs to move it.
4. **Never commit to `main`.**
   - Work on a branch, open a PR, and wait for review.
   - Never merge your own PR, and never change branch protection, environments or repo settings.
   - **Keep your branch up to date by merging, never by rebasing.** When `main` moves or the PR shows conflicts:
     1. Run `git fetch origin && git merge origin/main`.
     2. Resolve the conflicts.
     3. Run `make lint` and `make test`.
     4. Commit, then `git push` (a normal push).
   - PRs are squash-merged. Never force-push.
5. **Write all code fresh for this repo.**
   - The course gives 0 points for plagiarism, including re-use of the maintainer's own midterm or other course projects.
   - Don't copy code from other projects, other students, prior course cohorts, or the maintainer's other repos. Patterns (Makefile layout, CI design, Terraform and Helm structure) are fine to follow; code is written here.
   - `spike/` is this repo's own exploratory code. Port from it into `src/pathtrack/` and clean it up, but don't import from `spike/` in graded code.
6. **One feature implementation, one model artifact.**
   - Features are computed only in `src/pathtrack/features.py`. The notebook, `train.py`, `predict.py` and tests all import it. Don't re-implement feature logic inline in the notebook.
   - Any change to it keeps the **feature parity test** green: features the API builds from an example's ndt7 JSON equal the training row exactly.
   - Serving uses only `models/model.onnx`. The **ONNX parity test** checks the ONNX output matches the original model to 1e-4 on a fixed batch.
   - Keep torch, xgboost, scikit-learn, pandas and mlflow out of the runtime group and out of `predict.py`'s imports. That means `features.py` works on **NumPy arrays only**, so serving can import it; pandas stays in `data.py` and the notebook.
7. **Evaluation: split by time and network, and never look past T.**
   - Use `pathtrack.evaluation` for every split and metric. Don't write split code elsewhere.
   - Splits: train Oct 26–Nov 8, validation Nov 9–15, test Nov 16–22, plus the ASN hold-out (10% of ASNs, removed from all three).
   - Never random splits (`train_test_split`, `KFold`, `ShuffleSplit`). Tests from the same network and server are correlated.
   - **No leakage past T:** inputs at T come only from snapshots with `ElapsedTime ≤ T`. Never use end-of-test fields (`a.MeanThroughputMbps` except as the target, `a.MinRTT`, `a.LossRate`, final bytes or duration) as inputs. A test checks this.
   - Tune on validation. The test split and the ASN hold-out are used once, for the final table.
   - Report **median relative error per T** (1, 2, 3 s), plus the share of tests excluded at each T. The headline is T = 1 s.
8. **Train the neural networks, whatever wins.**
   - The MLP and GRU with the spec's variation table (dropout on/off, extra inner layer, learning rate, dropout rate, layer size) are Must-tier, even if XGBoost wins. Don't drop them to save time; say if they're slipping.
   - The served model is the lowest validation MdRE at T = 1 s (T = 2 s breaks ties).
9. **Keep it reproducible for a reviewer on a fresh clone.**
   - Fix seeds everywhere: `random_state=42`, `np.random.default_rng(42)`, `torch.manual_seed(42)`. The final NN is reported over 3 seeds.
   - Pin dependencies through `uv.lock`, and change them only with `uv add` or `uv remove`. Commit `pyproject.toml` and `uv.lock` together.
   - Tests must not need the network, BigQuery, `data/raw/` or a GPU.
10. **Don't download and run binaries or installers from the internet.** Install tools only through `uv` or the devcontainer definition. If a task needs a tool the container doesn't have, stop and ask.
11. **No Could-tier work before submission.** Items in spec Section 12 (probe CronJob, EKS, KServe, SageMaker, suite integration) wait until after line 16 unless the maintainer says otherwise in the issue.

## Conventions

**Python**
- Python 3.12. Ruff settings are in `pyproject.toml` (line length 88; rules E4, E7, E9, F, I, B, UP).
- `make typecheck` must show no errors in the files you changed.
- Type hints on public functions in `src/pathtrack/`. Docstrings say what a function expects and returns, **with units**.
- Catch narrow exceptions (`OSError`, `ValueError`, `KeyError`), never a bare `except`.
- `pathlib` for paths, `with open(...)` for files. No hardcoded absolute paths.

**Data and units**
- M-Lab mixes units: `TCPInfo` times and RTTs are **µs**, `a.MinRTT` is **ms**, `BBRInfo.BW` and `DeliveryRate` are **bytes/s**. Convert once, in `data.py`, to **seconds, ms and Mbps**. Callers never see raw units.
- Filters live in `data.py` (and `sql/extract.sql`), not in callers: keep full-length tests (9–15.5 s) and early exits (final bytes ≥ 240 MB); drop other short tests and zero or missing targets (spec 3.4).
- A zero can mean "missing". Check before treating it as a measurement.
- Feature names are stable. If you rename or add one, regenerate `models/feature_spec.json` in the same PR and say so.

**Modelling**
- Target is `log(MeanThroughputMbps)`. Metrics are computed in Mbps after `exp`.
- Standardization statistics come from the training split only and are saved in `models/feature_spec.json`.
- NN runs save the best checkpoint by validation MdRE. With MLflow (Should), log every variation with its parameters and per-T metrics; `mlruns/` stays gitignored.

**Notebook**
- `notebook.ipynb` is graded. Commit it **with outputs**, after a clean top-to-bottom run (the `nbconvert --execute` command above).
- Sections follow spec Section 9: data prep and EDA, baselines and classic models, neural networks (with the variation table), final model.
- Every plot has a title, axis labels and units. Every result cell has a short markdown sentence saying what it shows.
- Read the committed Parquet only, so reviewers don't need BigQuery.

**API**
- Pydantic models validate every request body. `/predict` accepts the ndt7 measurement JSON shape (`TCPInfo` and `BBRInfo` blocks with `ElapsedTime`). Responses match spec Section 6.
- `expected_error` and `model_version` come from `web/results.json`, never hardcoded. `decision` and `confidence` come from `models/stop.onnx`, at the threshold chosen on validation.
- Load the ONNX session once at startup; listen on `$PORT` (default 8080), which Lambda Web Adapter and Kubernetes both use.
- Keep `/docs` working; reviewers use it.

**Terraform (`terraform/`)**
- AWS resource names start with `pt-` (`pt-api`, `pt-ecr`), and every resource gets tags `project = "pathtrack"` and `managed-by = "terraform"` (via provider `default_tags`).
- Pin the Terraform and provider versions. No hardcoded account IDs or ARNs; use data sources. The region is a variable with default `us-east-1`; the ACM certificate for CloudFront must be in `us-east-1` regardless.
- Regional resource names follow `pt-<component>-use1-<suffix>`; global ones `pt-<component>-<suffix>`.
- The Lambda Function URL uses auth `NONE`; reserved concurrency is a variable, default 5 (spec Section 6). Don't add API Gateway, and don't add Origin Access Control to the Function URL (it breaks unsigned `POST /predict`).
- CloudFront (Should): caching off for `/predict*`, `/healthz`, `/docs` and `/metrics`; all HTTP methods allowed. DNS records live at Namecheap and are added by the maintainer, so Terraform outputs the CNAMEs to add rather than managing DNS.
- State lives in S3 in the dedicated `pathtrack` spoke account (spec §6). `backend.tf` holds only `key`, `use_lockfile = true` and `encrypt = true`; the bucket and region come from `.env` through `make tf-init`. Variables come from `.env` as `TF_VAR_*` through `make tf-plan` / `make tf-apply`. Never add a `backend.hcl`, a `*.tfvars`, or real values to `.env.example`. `terraform validate` must pass with `-backend=false`.
- The AWS provider reads `profile = var.aws_profile` (default `"pathtrack"`) and `region = var.region` (default `"us-east-1"`); no credentials or keys anywhere in the repo.
- tflint runs with the AWS ruleset, configured in `terraform/.tflint.hcl` with the plugin version pinned. `make tf-check` must show no tflint errors. `tflint --init` downloads that pinned plugin; that's the one allowed exception to hard rule 10, and only through `make tf-check`.

**Helm (`helm/`, Should)**
- One chart, `helm/charts/pathtrack`, with Deployment, Service, HPA, readiness and liveness probes on `/healthz`, and requests and limits set.
- Image repository and tag are values; no `latest` in defaults.
- Plain Helm, no Helmfile. `make deploy-kind` runs `helm upgrade --install` for metrics-server, kube-prometheus-stack and `pathtrack`, in that order, each with a pinned `--version` (chart versions live in the Makefile). Monitoring values go in `helm/values/monitoring.yaml`.
- `make helm-lint` passes.

**Writing (README, docs, PR text, notebook markdown)**
- Plain, specific language in US English (license, color, generalize). Avoid overusing "robust". State the numbers, the T, the split and the limitation.
- Credit M-Lab wherever the data is described (*The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22*, CC0). Cite TurboTest as related work, and never claim to match it.
- Don't mention the maintainer's other projects in the README.

**Files**
- Use `.yaml`, not `.yml`.

## Git workflow

1. **One plan line or task per branch and PR.** Start from an up-to-date `main`.
2. **Branch names:**
   - plan work: `ws-<n>-<short-desc>`, where `<n>` is the plan line number in spec Section 10 (e.g. `ws-5-features`)
   - anything else: `fix/<area>-<short-desc>`, `chore/<area>-<short-desc>` or `docs/<short-desc>`
   - areas: `data`, `features`, `notebook`, `train`, `api`, `docker`, `infra`, `k8s`, `ci`, `docs`
3. **Commit messages** follow Conventional Commits, with the area as the scope. For example: `feat(features): add dt and tput_inst to the snapshot sequence`.
4. **Before every commit:** `make lint`, `make typecheck` and `make test` pass. Don't commit failing tests, and don't skip them to get green. If you touched `terraform/` or `helm/`, also `make tf-check` or `make helm-lint` (or say you relied on CI).
   - **QA on high-risk issues (plan lines 4, 5, 8, 9):** before opening the PR, run the `qa-reviewer` subagent (`.claude/agents/qa-reviewer.md`). Fix everything it marks **BLOCK**, re-run it until the verdict is PASS or PASS WITH NOTES, and paste the final report into the PR under `## QA review`. If you think a BLOCK is wrong, say why in the PR and let the maintainer decide.
5. **Push the branch and open a PR** against `main` that:
   - names the plan line, its tier and the rubric criterion it advances (e.g. "Plan line 5 (Must): shared library")
   - summarizes the change and links the spec section it implements
   - lists how it was tested: the commands and their results, including MdRE per T where the change affects metrics
   - calls out any change to features, filters, the evaluation setup, dependencies or committed data
   - lists anything it couldn't verify (Docker, a deploy, a query, the live URL)
   - lists any spec change you think is needed (see below)
   - lists the docs you read before starting
   - for plan lines 4, 5, 8 and 9: includes the `qa-reviewer` report under `## QA review`
6. **Merging:** squash merge is the default, and a human merges.

**The spec:** agents don't edit `product-spec.md`. The maintainer and the planner own it, and the maintainer marks the plan's Status column. Propose changes in the PR description.

**Dependabot PRs:** the maintainer reviews and merges them. Don't merge, rebase or modify them.

## When to stop and ask

- The spec is ambiguous, contradicts itself, or contradicts this file.
- A task needs credentials, a query, Docker, a deploy, a `.github/` change, or a new runtime dependency that isn't in spec Section 8.
- A task needs new or different data (another date range, a column not in the Parquet). Say what and why; the maintainer runs the extract.
- A change would move the headline (MdRE at T = 1 s) by more than 2 percentage points, or would change the splits, filters or target. Report it before building on it, and label the PR `metrics-change` with before/after numbers per T.
- The work for a plan line won't fit its target date. Say so early; the spec says what to cut first (early-stop head, then MLflow, then Kubernetes).
- You've hit the same failure twice. Explain what you tried instead of trying a third variation.

## Instruction files

This file is the only project instructions file. Don't add a `CLAUDE.md`, `.claude/CLAUDE.md` or `CLAUDE.local.md` anywhere in the repo: Claude Code loads `AGENTS.md` only when none of those exist. `.claude/settings.local.json` is personal and gitignored.
