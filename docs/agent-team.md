# Agent team

PathTrack is built by one human (Jenna) and a small team of AI agents. Each agent has a fixed role, its own workspace, and only the access that role needs.

- **[`AGENTS.md`](../AGENTS.md)** holds the rules every implementer follows.
- **[`product-spec.md`](../product-spec.md)** holds what to build and when. Only Jenna and the planner edit it.
- **This file** covers who does what, and how a plan line becomes a merged PR.

**What the course allows.** ML Zoomcamp doesn't forbid AI assistance, but the capstone is graded as Jenna's work. She reviews every PR and must be able to explain every line: in the README, to peer reviewers, and in the learning-in-public posts. Agents speed up the typing. The decisions stay with her, and so does the understanding of the results.

## Roles

| Role | Who | Does | Can't |
|---|---|---|---|
| **Product owner and reviewer** | Jenna | Owns the spec with the planner, and the plan's Status column. Sets priorities, reviews and merges PRs. Runs everything outside the devcontainer: `make extract` (BigQuery), image builds and pushes, `terraform apply`, kind and Helm, branch protection, `.github/` files, Dependabot merges, the `capstone1-submission` tag, and the submission | Nothing technically: as admin she can push straight to `main` when needed (docs, small fixes). Code changes still go through a PR and CI |
| **Planner and second reviewer** | Claude in the claude.ai project "Zoomcamp \| ML" | Drafts and revises the spec with Jenna. Turns plan lines into GitHub issues with acceptance criteria, and gives Jenna the `gh` commands to create them. Reviews PRs against the spec, the rubric and the evaluation rules. Keeps the plan on schedule: flags slips early and says what to cut | Push code, approve or merge PRs, run queries, apply infrastructure |
| **Implementers** | Claude Code in the devcontainer, as machine user `jksprattler-agent` | One issue on one branch, ending in a PR with test evidence. Fixes review comments on the same branch. Writes Terraform, Helm and Dockerfiles, but never applies them | Merge, edit `.github/` or the spec, read `.env`, query BigQuery, use Docker, reach AWS or a cluster, touch tags |
| **QA reviewer** | Claude Code subagent `qa-reviewer` (`.claude/agents/qa-reviewer.md`), started by the implementer | On high-risk issues only (plan lines 4, 5, 8, 9): an independent check of the branch against the issue's acceptance criteria and a fixed checklist: leakage (time split, ASN hold-out, nothing after T), feature parity, ONNX parity, reproducibility. Returns one of three verdicts: **PASS**, **PASS WITH NOTES** (fine to open the PR; the notes go in it), or **BLOCK** (a fail: fix before opening the PR) | Edit files, commit, push, approve or merge. It reports; the implementer fixes |
| **Gatekeepers** | Branch protection on `main`, the required `ci-ok` check, the fine-grained token scope, and the devcontainer (no Docker, no Google or AWS credentials) | Enforce the rules whatever an agent decides | Be bypassed by an agent (blocks are reported, not worked around) |

## Workstreams

The plan lines in spec Section 10 group into five workstreams. The *Owner* column says who does the work, not who merges: Jenna merges everything.

| Workstream | Plan lines | Owner | Main files |
|---|---|---|---|
| **Data and features** | 3 (scaffold), 4 (extract), 5 (shared library) | Implementer. Jenna does the `.github/` and settings parts of line 3, and runs the extract in line 4 | `pyproject.toml`, `Makefile`, `sql/`, `src/pathtrack/`, `data/`, `tests/` |
| **Modelling** | 6, 7, 8 (notebook), 9 (`train.py` + ONNX) | Implementer drafts; Jenna reviews every result | `notebook.ipynb`, `train.py`, `models/`, `web/results.json`, `docs/decisions.md` |
| **Serving** | 10 (`predict.py`), 11 (container) | Implementer writes the code; Jenna builds and runs the image on the Mac | `predict.py`, `examples/`, `web/`, `tests/`, `Dockerfile` |
| **Platform** | 12 (Lambda), 13 (kind + HPA) | Implementer writes Terraform, the Helm chart and the load test; Jenna applies, deploys and takes the screenshots | `terraform/`, `helm/`, `loadtest/` |
| **Delivery** | 14 (README), 15 (reproducibility), 16 (submit) | Jenna, with an implementer drafting the README and `REVIEWING.md` | `README.md`, `REVIEWING.md`, `docs/` |

### What can run in parallel

Most of the plan is a chain: the extract feeds the features, the features feed the notebook, the notebook picks the model, and the model feeds the API. Parallel work is possible only at the points below. Outside them, run one implementer at a time.

| When | Parallel tracks | Why it's safe |
|---|---|---|
| After line 5 merges (Dec 16) | **A:** notebook EDA (line 6) · **B:** `predict.py` skeleton with Pydantic models, `/healthz`, `examples/` and a stub ONNX model, plus API tests (start of line 10) · **C:** the Terraform in `terraform/` and the Helm chart in `helm/`, deployable with the stub image (start of lines 12 and 13) | A only touches `notebook.ipynb`; B only `predict.py`, `examples/`, `tests/test_api.py`; C only `terraform/`, `helm/`. All read the merged `features.py` and don't change it. **C de-risks the Dec 26 Lambda gate** by proving the deploy path before the model exists |
| After line 7 (Dec 20) | **A:** neural networks (line 8) · **B:** `train.py` with XGBoost and its ONNX export, so the export path is proven early (start of line 9) | A only adds notebook sections; B writes `train.py` and `models/`. Only B regenerates `models/` |
| After line 9 (Dec 24) | **A:** finish `predict.py` with the real model (line 10) · **B:** README and `REVIEWING.md` drafts (line 14) | Different files; the drafts link to results that already exist |

## How a plan line becomes a merged PR

1. **Spec.** Every piece of work starts as a line in spec Section 10, with the sections it depends on.
2. **Issue.** The planner turns the line into a GitHub issue, using the template below. Large lines (such as 8) can be split into two or three issues. Each title starts with its plan line (for example `ws-5: shared library`), and the issue goes in the "Capstone 1 submission" milestone. Labels come from the maintainer's labels script (kept outside the repo):
   - **one area:** `data`, `features`, `notebook`, `train`, `api`, `docker`, `infra`, `k8s`, `ci` (`documentation` covers docs work)
   - **ML labels where they apply:** `evaluation`, `experiment`, `metrics-change`
   - **tier:** `must`, `should`, `could`
   - **routing:** `needs-human`, `needs-decision`, `blocked`, `do-not-merge` (makes `ci-ok` fail), `full-ci`
   - **Dependabot:** `dependencies`, `security`
3. **Assignment.** Jenna assigns the issue and starts an implementer in the right clone, on the branch `ws-<n>-<short-desc>`.
4. **Implementation.** The implementer reads `AGENTS.md`, the issue and the spec sections it names. It implements, then runs `make lint`, `make typecheck` and `make test`, plus the notebook run if the notebook changed. It stops and asks whenever a decision belongs to Jenna (`AGENTS.md`, "When to stop and ask").
5. **QA (high-risk issues only).** For plan lines 4, 5, 8 and 9, the implementer runs `qa-reviewer` before opening the PR, fixes anything marked **BLOCK**, re-runs it, and pastes the final report into the PR under `## QA review`.
6. **PR.** The implementer opens a PR that says `Closes #<issue>` and lists:
   - the plan line, tier and rubric criterion it advances
   - decisions made and alternatives rejected
   - test evidence: commands and results, plus MdRE per T where metrics changed
   - anything it couldn't verify (Docker, the live URL, a deploy, a query)
   - proposed spec changes, if any
7. **Review.** CI runs (path-aware, with `ci-ok` as the gate). The planner checks the PR against the spec and the evaluation rules; Jenna checks she can explain it. The implementer pushes fixes to the same branch.
8. **Merge.** Jenna squash-merges, marks the plan line `Done (date)` in the spec when it's complete, and records any decision in `docs/decisions.md`.
9. **Apply (platform lines only).** After a merge that changes `terraform/` or `helm/`, Jenna runs `terraform plan` and `apply`, or `make deploy-kind`, from the host. Agents never apply.
10. **Next issue.** The implementer starts its next issue in a new session, so stale context doesn't carry over.

### Issue template

```markdown
**Plan line:** <n>: <workstream> (tier <M/S/C>, target <date>)
**Rubric:** <criterion> (<points>), or "none"
**Spec sections:** <links>

## Scope
- ...

## Out of scope
- ...

## Acceptance criteria
- [ ] `make lint` and `make test` pass
- [ ] ...  (concrete, checkable: a file exists, a test asserts X, MdRE is reported per T)

## Hand-offs to Jenna
- ...  (anything needing BigQuery, Docker, AWS, kind, .github/, or a decision)
```

## Rules for parallel agents

- **Run agents in parallel where the plan allows,** each in **its own clone** of the repo, on its own branch, in its own devcontainer.
  - **Don't use git worktrees.** The `dev-agent` scripts start one devcontainer per clone directory and mount only that folder.
  - **Each clone has its own `.venv`.**
  - **Clones on the host** are long-lived, one per track. Each new issue is a new branch in that track's clone.

    | Clone | Track | Plan lines | Owns |
    |---|---|---|---|
    | `pathtrack` | Maintainer (Jenna, host only) | 2, 3 (`.github/` part), 4 (running the extract), 11 (image build), 12–13 (apply), 15, 16 | `.github/`, settings, `make extract`, image builds and pushes, `terraform apply`, kind, the tag |
    | `pathtrack-pipeline` | Pipeline | 3, 4 (code), 5, 9 | `pyproject.toml`, `Makefile`, `sql/`, `src/pathtrack/`, `data/`, `train.py`, `models/` |
    | `pathtrack-nb` | Notebook | 6, 7, 8 | `notebook.ipynb`, `docs/decisions.md` |
    | `pathtrack-api` | Serving | 10, 11 (code) | `predict.py`, `examples/`, `web/`, `tests/test_api.py`, `Dockerfile` |
    | `pathtrack-infra` | Platform | 12, 13 (code) | `terraform/`, `helm/`, `loadtest/` |
    | `pathtrack-docs` | Reviewer-facing docs | 14 | `README.md`, `REVIEWING.md`, `docs/images/`, `docs/architecture.md` |

    Each clone is created once with `git clone … ~/src/pathtrack-<track>`, and each issue is a new `git switch -c ws-<n>-<desc>` from an up-to-date `main`.
- **One issue per branch,** one branch per agent. Keep branches current by merging `origin/main`, never by rebasing.
- **One agent at a time on `notebook.ipynb`.**
- **Generated files have one owner per change.** Only the PR that changes the extract regenerates `data/*.parquet` and `SHA256SUMS` (from files Jenna produced). Only the PR that changes training regenerates `models/` and `web/results.json`.
- **Human-only files stay with humans:** `.github/`, `.claude/`, `product-spec.md` (Jenna and the planner), tags, and repo settings. Agents propose `.github/` changes in `docs/proposed-workflows/` and spec changes in the PR description.
- **Report blocks; don't work around them.** A rejected push, a missing tool or a needed credential goes into the PR or issue as a question.
- **Shared decisions go into the repo** (`docs/decisions.md`), not into an agent's session.

## Access

| Who | GitHub | Google Cloud (BigQuery) | AWS / kind | Merge |
|---|---|---|---|---|
| Jenna | Admin on `jennasrunbooks/pathtrack` | Personal account in M-Lab Discuss; queries billed to `measurement-lab`; no billing account of her own | Full, from the Mac host | Yes, after CI and review |
| Planner | None directly; works from the spec and from PR content Jenna shares or links | None | None | No |
| Implementers | Fine-grained PAT for `jksprattler-agent`, this repo only: **Contents**, **Pull requests**, **Issues** read/write; **Metadata** read. No **Workflows**, no **Administration** | None | None | No |

**How the token reaches the agent:** `GH_TOKEN` and `GIT_AUTHOR_*` come into the devcontainer from the host environment; only the clone's folder is mounted; the container runs rootless with `--cap-drop=ALL` and `--security-opt=no-new-privileges`.

## Evidence

- **Tasks:** GitHub issues, each linked to its plan line.
- **Changes:** agent PRs, with decisions and test evidence.
- **Checks:** CI on every PR (lint, tests, image build, Terraform and Helm validation), gating merges through `ci-ok`.
- **Decisions:** `docs/decisions.md`, starting with the Dec 11 go/no-go.
- **Progress:** the spec's plan table, against the Jan 4 deadline.
