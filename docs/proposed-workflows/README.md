# Proposed workflows

Agents can't change `.github/`: the agent token has no **Workflows** permission, and `.claude/` settings deny edits there (AGENTS.md, hard rule 3). When a change needs a workflow, Dependabot or other `.github/` file, the agent proposes it here instead.

## How it works

1. **The agent writes the file here,** named after its destination: for example `ci.yaml` for `.github/workflows/ci.yaml`, or `dependabot.yaml` for `.github/dependabot.yaml`.
2. **The first line names the destination:**

   ```yaml
   # PROPOSED: move to .github/workflows/ci.yaml
   ```

3. **The agent's PR says** that a human needs to move the file, and why the change is needed.
4. **The maintainer reviews it and moves it** in her own PR: `git mv` to the destination, removing the `# PROPOSED` line. The file then leaves this directory.

A file here has no effect until it's moved: GitHub reads workflows only from `.github/workflows/`.
