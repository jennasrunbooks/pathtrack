#!/usr/bin/env python3
"""PreToolUse guard for Bash: block commands AGENTS.md forbids (exit 2 = block).

Rules match the command itself, not text it carries: heredoc bodies and quoted
strings (commit messages, PR bodies, echo text) are removed before matching, so
"no bq queries" in a PR description doesn't trigger the bq rule.

Tool rules match only in command position (start of the command, or after ; & | ( or
$( ), so `grep kind file` or `ls terraform/` aren't blocked.
"""

import json
import re
import sys

# Command position, plus optional `sudo` / `env VAR=x` / `VAR=x` prefixes.
CMD = r"(?:^|[;&|(]|\$\()\s*(?:sudo\s+|env\s+|\w+=\S*\s+)*"

RULES = [
    # Git and GitHub (hard rules 1 and 4)
    (
        r"\bgit\s+push\b.*(\s--force\b|\s-f\b|\s--force-with-lease\b|\s\+\S)",
        "Force pushes are blocked. Merge origin/main into your branch and push normally "
        "(AGENTS.md hard rule 4).",
    ),
    (
        r"\bgit\s+rebase\b",
        "Rebasing is blocked. Use `git fetch origin && git merge origin/main` "
        "(AGENTS.md hard rule 4).",
    ),
    (
        r"\bgit\s+tag\b|\bgit\s+push\b.*\s--tags\b|\bgh\s+release\b",
        "Tags and releases are maintainer-only (AGENTS.md hard rule 1).",
    ),
    (
        r"\bgh\s+pr\s+merge\b",
        "Agents don't merge PRs. A human squash-merges after review.",
    ),
    # Data sources (hard rule 1)
    (
        CMD + r"(bq|gcloud|gsutil)\b",
        "BigQuery and Google Cloud are maintainer-only. If a task needs data, say so in "
        "the PR and stop (AGENTS.md hard rule 1).",
    ),
    (
        CMD + r"make\b[^;&|]*\bextract\b|-m\s+pathtrack\.extract\b",
        "`make extract` runs on the maintainer's host only (AGENTS.md hard rule 1). "
        "Test extract code with the mocked tests instead.",
    ),
    # Cloud and infrastructure (hard rule 1)
    (
        CMD + r"(aws|sam|cdk)\b",
        "AWS is maintainer-only (AGENTS.md hard rule 1).",
    ),
    (
        CMD
        + r"terraform\s+(-chdir=\S+\s+)?(plan|apply|destroy|import|state|refresh|taint|"
        r"untaint|login|console|output)\b",
        "Only `terraform fmt`, `validate` and `init -backend=false` run here; the "
        "maintainer plans and applies (AGENTS.md hard rule 1). Use `make tf-check`.",
    ),
    (
        CMD + r"terraform\s+(-chdir=\S+\s+)?init\b(?![^;&|]*-backend=false)",
        "`terraform init` needs `-backend=false` here (no credentials). Use "
        "`make tf-check`.",
    ),
    (
        CMD + r"(kubectl|kind|minikube|k9s|helmfile)\b",
        "Clusters are maintainer-only (AGENTS.md hard rule 1). Use `make helm-lint`.",
    ),
    (
        CMD + r"helm\s+(install|upgrade|uninstall|delete|rollback|push|registry)\b",
        "Only `helm lint` and `helm template` run here; the maintainer installs "
        "(AGENTS.md hard rule 1). Use `make helm-lint`.",
    ),
    (
        CMD + r"(docker|podman|nerdctl|buildah)\b",
        "There's no container runtime in the devcontainer, on purpose. Image builds and "
        "pushes run on the maintainer's host and in CI.",
    ),
    (
        CMD
        + r"make\b[^;&|]*\b(docker-build|docker-run|ecr-push|kind-up|deploy-kind|"
        r"loadtest|down|bootstrap|tf-init|tf-plan|tf-apply)\b",
        "That make target runs on the maintainer's host only (AGENTS.md 'Commands').",
    ),
    # Environment and downloads (hard rules 9 and 10)
    (
        CMD + r"(pip3?|uv\s+pip)\s",
        "This project uses uv only. Use `uv add`, `uv add --group train` or "
        "`uv add --dev` (AGENTS.md hard rule 9).",
    ),
    (
        r"\b(curl|wget)\b[^;&]*\|\s*(sudo\s+)?(ba|z|da)?sh\b",
        "Piping a download into a shell is blocked (AGENTS.md hard rule 10).",
    ),
    # Secrets and data (hard rule 2)
    (
        r"(^|[\s;&|(<])(\./)?\.env(?!\.example\b)(\.[\w-]+)?\b",
        "Reading .env files is blocked (AGENTS.md hard rule 2).",
    ),
    (
        r"\bgit\s+(add|commit)\b.*\b(data/raw|mlruns|\.tfstate|\.tfvars)\b",
        "data/raw/, mlruns/, Terraform state and tfvars are never committed "
        "(AGENTS.md hard rule 2).",
    ),
]


_HEREDOC_START = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def strip_text(command: str) -> str:
    """Return the command with heredoc bodies and quoted strings blanked out."""
    lines = command.split("\n")
    out: list[str] = []
    end_marker: str | None = None
    for line in lines:
        if end_marker is not None:
            if line.strip() == end_marker:
                end_marker = None
            continue
        out.append(line)
        start = _HEREDOC_START.search(line)
        if start:
            end_marker = start.group(2)
    text = "\n".join(out)
    text = re.sub(r"'[^']*'", "''", text)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', text)


def check(command: str) -> str | None:
    """Return the block message for a command, or None if it's allowed."""
    stripped = strip_text(command)
    for pattern, message in RULES:
        if re.search(pattern, stripped, re.M):
            return message
    return None


def main() -> int:
    event = json.load(sys.stdin)
    message = check(event.get("tool_input", {}).get("command", ""))
    if message:
        print(f"Blocked by .claude/hooks/guard_bash.py: {message}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
