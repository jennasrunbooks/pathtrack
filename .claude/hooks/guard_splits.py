#!/usr/bin/env python3
"""PreToolUse guard: block ad-hoc data splits (AGENTS.md hard rule 7).

PathTrack splits only by time (train Oct 26-Nov 8, validation Nov 9-15, test
Nov 16-22) plus a held-out set of ASNs, and only in src/pathtrack/evaluation.py.
Any other splitter (random, k-fold, shuffle, torch random_split) leaks correlated
tests across sets. A line can opt out with the marker `# pathtrack: allow-split`
(for example a test showing that a random split leaks). evaluation.py and spike/
are exempt.
"""

import json
import re
import sys

BLOCKED = re.compile(
    r"\b(train_test_split|KFold|StratifiedKFold|GroupKFold|StratifiedGroupKFold|"
    r"ShuffleSplit|StratifiedShuffleSplit|GroupShuffleSplit|LeaveOneOut|"
    r"LeaveOneGroupOut|LeavePGroupsOut|RepeatedKFold|RepeatedStratifiedKFold|"
    r"TimeSeriesSplit|random_split)\s*\("
)
MARKER = "pathtrack: allow-split"
EXEMPT = ("src/pathtrack/evaluation.py",)


def new_text(tool_input: dict) -> str:
    parts = [tool_input.get(k, "") for k in ("content", "new_string", "new_source")]
    parts += [e.get("new_string", "") for e in tool_input.get("edits", [])]
    return "\n".join(p for p in parts if isinstance(p, str))


def main() -> int:
    event = json.load(sys.stdin)
    tool_input = event.get("tool_input", {})
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if "/spike/" in path or path.startswith("spike/") or path.endswith(EXEMPT):
        return 0
    for line in new_text(tool_input).splitlines():
        if BLOCKED.search(line) and MARKER not in line:
            print(
                "Blocked by .claude/hooks/guard_splits.py: ad-hoc split found:\n"
                f"  {line.strip()}\n"
                "Splits come only from pathtrack.evaluation: the time split "
                "(Oct 26-Nov 8 / Nov 9-15 / Nov 16-22) plus the ASN hold-out "
                "(AGENTS.md hard rule 7).",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
